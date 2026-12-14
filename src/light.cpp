#include <imgui.h> // before reshade.hpp, which routes ImGui to ReShade's overlay
#include "cpu_timing.hpp"
#include "light.hpp"
#include "capture.hpp"
#include "volumetric.hpp"
#include "dred.hpp"
#include "descriptor_tracking.hpp"
#include "state_tracking.hpp"
#include "paths.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <share.h>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

using namespace reshade::api;

namespace
{
	constexpr const char *EFFECT = "W3VolumetricLight.fx"; // shadow debug view
	// The game's first post-processing draw after DLSS: its t0 is the full-resolution HDR image, and the light goes
	// into it right before this draw
	constexpr uint32_t POST_PS_HASH = 0x382CDBDB;
	// PostShader=<hex> in ReShade.ini overrides it (other game versions, shader replacements); candidates are logged
	// when it is not found
	uint32_t s_post_hash = POST_PS_HASH;
	// Shader replacements (RenoDX) change the hash, so the draw is also told by what it reads: a large RGBA16F image at
	// t0 and the 1x1 exposure at t1. A shader's verdict is settled only once its inputs could be looked at (up to
	// UNSETTLED_LOOKS looks): settled at the first look, a shader first seen without them was lost for the session.
	// (Under s_lists_mutex.)
	struct shader_verdicts
	{
		static constexpr int UNSETTLED_LOOKS = 32;
		std::unordered_map<uint32_t, int> by_hash; // 1 yes, 0 no, below 0: looks so far without its inputs

		bool settled(uint32_t hash, bool &verdict) const
		{
			const auto it = by_hash.find(hash);
			if (it == by_hash.end() || it->second < 0)
				return false;
			verdict = it->second != 0;
			return true;
		}
		bool is(uint32_t hash) const
		{
			bool verdict = false;
			return settled(hash, verdict) && verdict;
		}
		void settle(uint32_t hash, bool verdict)
		{
			if (by_hash.size() < 4096 || by_hash.count(hash) != 0)
				by_hash[hash] = verdict ? 1 : 0;
		}
		void unsettled(uint32_t hash)
		{
			if (by_hash.size() >= 4096 && by_hash.count(hash) == 0)
				return;
			int &looks = by_hash[hash];
			if (--looks <= -UNSETTLED_LOOKS)
				looks = 0;
		}
	};
	shader_verdicts s_post_by_inputs;
	std::atomic<uint32_t> s_post_used { 0 }; // the last post-processing draw's pixel shader
	std::atomic<uint64_t> s_post_seen_frame { 0 };
	constexpr uint32_t F_ROWS = 64; // per-frame constants read from root b0
	constexpr uint32_t V_ROWS = 49; // per-view constants read from root b1
	constexpr uint32_t G_ROWS = 352; // the game's global constants b12 (5632 bytes): environment, weather, sky

	// ------------------------------------------------------------------------------------------ gathered data

	struct frame_data
	{
		float f[F_ROWS][4] = {};
		float v[V_ROWS][4] = {};
		float g[G_ROWS][4] = {};
		bool has_g = false;
		uint64_t g_frame = 0;         // frame b12 was last read in
		uint64_t view_frame = 0;      // frame the main view was last read in (0: never)
		uint64_t view_number = 0;     // counts the main views taken: presents do not tell two of them apart (two frames of the game can be submitted between two presents)
		float cascade[4][4][4] = {};  // world to clip of each cascade, rows
		float viewport[4] = {};       // the main view's viewport (x, y, w, h): with dynamic resolution only part of the depth
		uint64_t cascade_frame[4] = {};
	};

	std::mutex s_data_mutex;
	frame_data s_data;
	std::atomic<uint64_t> s_frame { 1 };


	// ------------------------------------------------------------------------------------------ per command list

	// A root descriptor the game set directly (not through a table), to be set again after the light is rendered
	struct push_entry
	{
		shader_stage stages = shader_stage::all_graphics;
		descriptor_type type = descriptor_type::constant_buffer;
		buffer_range cb = {};
		resource_view view = {};
	};

	struct list_data
	{
		buffer_range root_cb[16] = {}; // graphics root constant buffers by register (space 0)
		bool want_main = false;        // the next draw is the G-buffer pass's: read b0 and b1
		uint8_t main_tries = 0;        // its draws looked at so far
		float viewport[4] = {};
		int want_cascade = -1;         // the next draw goes into this cascade: read its matrix
		uint8_t cascade_tries = 0;     // its draws looked at so far
		std::vector<std::pair<uint64_t, resource_usage>> barriers; // the watched resources' barriers, applied when executed

		uint64_t gfx_pipe = 0;
		uint64_t plain_pipe = 0;                         // known not to be the post-processing draw's: its draws skip the lock
		uint32_t cs_hash = 0;                            // (only while a dump is armed)
		pipeline_layout gfx_layout = { 0 };              // the graphics root signature root_cb is of
		int8_t gfx_reg[capture::LAYOUT_PARAMS] = {};     // its parameters' registers (capture::layout_param_registers)
		std::unordered_map<uint64_t, resource_usage> last_state; // each resource's state after its last barrier here
		bool light_on = false;                           // on when the list began, so all its barriers are in last_state (else a wrong barrier hung the GPU)
		bool injected = false;
		uint64_t injected_target = 0;
		bool post_drawn = false;                         // the post-processing draw was seen in this list
		bool has_post = false;
		uint64_t rt0 = 0;                                // the first render target bound last (its resource)
		uint32_t post_rt_binds = 0;                      // binds of the tone mapper's render target in this list so far
		bool injected_early = false;                     // the light went in at that bind, before the tone mapper's pipeline

		// What this list read, made the frame's when it is submitted: lists are recorded in parallel but submitted in
		// frame order (taken as recorded, the light got another frame's camera)
		bool has_main = false;
		float main_f[F_ROWS][4] = {}, main_v[V_ROWS][4] = {}, main_viewport[4] = {};
		bool has_cascade[4] = {};
		float cascade_rows[4][4][4] = {};
		// The light recorded into this list: its constants, filled again with the frame's data at submission
		bool has_light = false;
		uint64_t light_cb_offset = 0;
		volumetric::constants light_constants = {};

		// The game's compute root arguments that are not tables: our passes replace the compute root signature
		pipeline_layout cs_layout = { 0 };
		std::unordered_map<uint32_t, push_entry> cs_push;
		std::unordered_map<uint32_t, std::pair<uint32_t, std::vector<uint32_t>>> cs_constants; // param: first value, values
	};

	// Shared by the game's threads (the time waited for it is in Details)
	cpu_timing::counted_mutex s_lists_mutex;

	// Each list's data lives on the list (ReShade private data): a list is recorded by one thread at a time, so most
	// events need no lock. The key is new for each load, so data an earlier load left on a list (ReShade reloads
	// add-ons as the game starts) is never taken for ours.
	uint8_t s_list_key[16] = {};

	void make_list_key(HMODULE module)
	{
		LARGE_INTEGER counter = {};
		QueryPerformanceCounter(&counter);
		const uint64_t parts[2] = { static_cast<uint64_t>(counter.QuadPart) ^ (static_cast<uint64_t>(GetCurrentProcessId()) << 40),
			reinterpret_cast<uintptr_t>(module) ^ 0x5456'4C5F'4C49'5354ull }; // ("TVL_LIST")
		std::memcpy(s_list_key, parts, sizeof(s_list_key));
	}

	list_data *find_list(command_list *cmd)
	{
		uint64_t data = 0;
		cmd->get_private_data(s_list_key, &data);
		return reinterpret_cast<list_data *>(static_cast<uintptr_t>(data));
	}

	list_data &list_of(command_list *cmd)
	{
		if (list_data *const ld = find_list(cmd))
			return *ld;
		list_data *const ld = new list_data();
		cmd->set_private_data(s_list_key, reinterpret_cast<uintptr_t>(ld));
		return *ld;
	}
	std::atomic<uint64_t> s_csm { 0 };   // the sun's cascaded shadow map
	std::atomic<uint64_t> s_atlas { 0 }; // the point lights' shadow atlas (t9 of the lighting pass)
	std::atomic<uint64_t> s_cubes { 0 }; // their cube shadow maps (t10)
	std::atomic<uint64_t> s_terrain { 0 }; // written by TERRAIN_SHADOWS_CS_HASH
	std::atomic<uint64_t> s_depth { 0 };
	std::unordered_map<uint64_t, resource_usage> s_states; // after the last executed barrier
	buffer_range s_gbuffer_globals = {}; // b12 as bound for the G-buffer pass (while the game's fog is read)
	uint64_t s_gbuffer_globals_frame = 0; // (in game frames)

	// The game's own frames, counted at its post-processing draws as they are submitted (and one every six presents
	// while there are none: menus, loads). Presents count generated frames too, up to six a frame: windows of 32
	// presents were five of the game's frames at x6, and the light or the fires' glow went out when the game was late.
	std::atomic<uint64_t> s_game_frame { 1 };
	std::atomic<uint64_t> s_game_frame_present { 0 }; // the present when it last went up
	uint64_t game_frame()
	{
		return s_game_frame.load();
	}
	const char *s_globals_source = "not looked for";

	// ------------------------------------------------------------------------------------------ effect side

	effect_runtime *s_runtime = nullptr;
	bool s_debug = false;
	int s_debug_mode = 0;
	float s_bias = 0.0005f;
	float s_strength = 0.4f;

	// The medium follows the game's fog from b12: G[43].x scattering per metre, G[43].y height falloff, G[39..41] the
	// haze's colour toward, across and away from the sun. The sliders scale it.
	bool s_volumetric = true;
	bool s_follow_weather = true;  // copy b12 every frame and take the medium from it
	bool s_before_tone_bind = true; // the light goes in before the tone mapper's pipeline is bound where it can (see s_post_rt); off: at the draw
	float s_density_scale = 10.0f;
	float s_height_scale = 1.5f;
	float s_sun_share = 0.8f;      // share of the haze lit by the sun, taken out in shadow

	// How much of the air in view is sunlit (volumetric::sunlit_share), eased over about 1.5 s. Below OPEN_FULL the
	// shadows in the haze fade, below OPEN_NONE they are gone: indoors they only darkened the room. The sunlit haze
	// stays, so a shaft through a window still shows. Measured: windowless rooms 0%, a cave mouth 2%, rooms with
	// windows 9-20% (43% with big sunny ones), forests at sunset 39-49%, open ground 73%.
	constexpr float OPEN_NONE = 0.05f, OPEN_FULL = 0.30f;
	float s_sunlit_eased = 1.0f;
	float s_open_air = 1.0f;

	// The air in view alone took a street for a room when the camera looked down into the shade: the place is also open
	// where enough points around and above the camera are sunlit (volumetric::openness). A room: both dark.
	constexpr float AROUND_NONE = 0.10f, AROUND_FULL = 0.30f;
	constexpr float COVERED_SUNLIT = 0.02f, COVERED_AROUND = 0.03f; // below both, a place the game calls outdoors is a room
	float s_around_eased = 1.0f;
	// A camera cut in a dialogue shows the same place from another side: both measures are held for a while after one,
	// or the shadows in the haze faded in and out with every shot (taken for flicker). Not after a load or a menu
	// (a cut within a second of the light coming back), where the place is new.
	// Held alone, the guess still jumped to the new shot 4 s into it, and with shots of 5-10 s the haze and the fires'
	// glow changed in every one ("the light turns off and on in cutscenes"). So for DIALOGUE_MS after a cut, past the
	// hold, the measures follow the shot about fifteen times slower (some seconds instead of half of one): a cutscene
	// that does move from the street into a room still gets there.
	constexpr uint64_t CUT_HOLD_MS = 4000, DIALOGUE_MS = 12000;
	constexpr float EASE = 0.05f, EASE_DIALOGUE = 0.003f; // per frame of the game
	std::atomic<uint64_t> s_last_cut_time { 0 };
	std::atomic<uint32_t> s_indoor_flips { 0 }; // times the light went past half way between indoors and out (Details)

	float smooth_between(float value, float low, float high)
	{
		const float t = std::clamp((value - low) / (high - low), 0.0f, 1.0f);
		return t * t * (3.0f - 2.0f * t);
	}

	// Below this height of the shadows' light (z of its direction; dusk, before the moon takes over) the shadow map is
	// all shadow and tells nothing: the place is taken as open
	constexpr float LIGHT_LOWEST = 0.05f;
	float s_light_height = 1.0f;

	// The game's own answer where the companion is installed (.asi, its script, Witcher Native Bridge): 1 indoors, 0
	// outdoors, -1 not known. With it nothing is guessed.
	using get_interior_t = int (*)(uint64_t *age_ms);
	using get_state_t = int (*)();
	using get_wind_t = bool (*)(float *wind, uint64_t *age_ms);
	get_interior_t s_get_interior = nullptr;
	get_state_t s_get_companion_state = nullptr;
	get_wind_t s_get_wind = nullptr; // (none in a companion older than 0.2.5)
	uint64_t s_companion_looked = 0;
	int s_game_interior = -1;
	bool s_covered = false;        // the game says outdoors, but no air in view or around is lit: indoors
	float s_game_open = 1.0f;      // the game's answer, eased
	// Its script tells four times a second from a timer of Geralt's, which stops with the game (photo mode, menus) and
	// may skip in some scenes: the answer was dropped 2 s after the last, the guess took over at once, and where it
	// guessed indoors (photo mode's camera flown into a shade, a close shot of a wall) the light dropped to its indoor
	// strength in one frame, and came back when the script told again. So the last answer is kept while the game is
	// paused and for COMPANION_KEEP_MS otherwise (not after a load: the light stopped for half a second, the place is
	// new), and where it does run out the light eases into the guess.
	constexpr uint64_t COMPANION_FRESH_MS = 2000, COMPANION_KEEP_MS = 30000;
	bool s_from_companion = false; // easing from the game's answer into the guess
	// The game says outdoors and no light reaches the air in view nor around: a room it calls outdoors (a Novigrad
	// tavern). Outdoors in a deep shade (a narrow street, under a cliff, a close shot) this held for a moment too and
	// the light dropped to its indoor strength: so only after COVERED_MS of it in a row, and with the light at least
	// COVERED_LIGHT high (a low sun leaves most of the ground in shadow).
	constexpr uint64_t COVERED_MS = 3000;
	constexpr float COVERED_LIGHT = 0.1f;
	uint64_t s_covered_since = 0;  // GetTickCount64 since when it held (0: not now)

	bool game_paused();

	int game_interior(bool keep_old)
	{
		if (s_get_interior == nullptr)
		{
			const uint64_t now = GetTickCount64();
			if (now - s_companion_looked < 5000)
				return -1;
			s_companion_looked = now;
			if (HMODULE companion = GetModuleHandleW(L"TrueVolumetricLight.asi"))
			{
				s_get_interior = reinterpret_cast<get_interior_t>(GetProcAddress(companion, "TVL_GetInterior"));
				s_get_companion_state = reinterpret_cast<get_state_t>(GetProcAddress(companion, "TVL_GetState"));
				s_get_wind = reinterpret_cast<get_wind_t>(GetProcAddress(companion, "TVL_GetWind"));
			}
			if (s_get_interior == nullptr)
				return -1;
		}
		uint64_t age = 0;
		const int interior = s_get_interior(&age);
		if (age < COMPANION_FRESH_MS)
			return interior;
		return interior >= 0 && keep_old && (game_paused() || age < COMPANION_KEEP_MS) ? interior : -1;
	}

	float open_air_now(float light_height);

	float open_air(float light_height)
	{
		const bool was_open = s_open_air >= 0.5f;
		const float open = open_air_now(light_height);
		if ((open >= 0.5f) != was_open)
			s_indoor_flips++;
		return open;
	}

	float open_air_now(float light_height)
	{
		s_light_height = light_height;
		static uint64_t last_call = 0, resumed = 0;
		const uint64_t time = GetTickCount64(), cut = s_last_cut_time.load();
		if (time - last_call > 500)
			resumed = time;
		last_call = time;
		const bool after_cut = cut > resumed + 1000;
		const bool held = after_cut && time - cut < CUT_HOLD_MS;
		const float ease = after_cut && time - cut < DIALOGUE_MS ? EASE_DIALOGUE : EASE;
		const bool usable = light_height >= LIGHT_LOWEST;
		const float share = usable ? volumetric::sunlit_share() : 1.0f;
		if (share >= 0.0f && !held)
			s_sunlit_eased += (share - s_sunlit_eased) * ease;
		const float around = usable ? volumetric::openness() : 1.0f;
		if (around >= 0.0f && !held)
			s_around_eased += (around - s_around_eased) * ease;
		s_game_interior = game_interior(time - resumed > 1000);
		// Rooms the game calls outdoors (a Novigrad tavern): no lit air in view or around (with the light high enough
		// to tell) for COVERED_MS is taken as indoors
		const bool dark = s_game_interior == 0 && light_height >= COVERED_LIGHT && s_sunlit_eased < COVERED_SUNLIT && s_around_eased < COVERED_AROUND;
		if (!dark)
			s_covered_since = 0;
		else if (s_covered_since == 0)
			s_covered_since = time;
		s_covered = dark && time - s_covered_since >= COVERED_MS;
		if (s_covered)
			s_game_interior = 1;
		if (s_game_interior >= 0)
		{
			s_game_open += ((s_game_interior == 1 ? 0.0f : 1.0f) - s_game_open) * 0.05f;
			s_open_air = s_game_open;
			s_from_companion = true;
			return s_open_air;
		}
		const float guess = std::max(smooth_between(s_sunlit_eased, OPEN_NONE, OPEN_FULL), smooth_between(s_around_eased, AROUND_NONE, AROUND_FULL));
		if (s_from_companion)
		{
			s_game_open += (guess - s_game_open) * 0.05f;
			s_from_companion = std::fabs(guess - s_game_open) > 0.01f;
		}
		else
			s_game_open = guess;
		s_open_air = s_game_open;
		return s_open_air;
	}

	// The same measure for the fires' glow, with a stricter line: a town street at night (a fifth sunlit, by the moon)
	// and an alley at sunset (6%) were taken as indoors. Rooms and caves at night have next to none.
	constexpr float GLOW_INDOORS = 0.01f, GLOW_OUTDOORS = 0.04f;
	float s_glow_outdoors = 1.0f;
	bool s_moonlight = false;

	// By moonlight the measure tells nothing (a street at night is as shaded as a room): the glow takes the outdoor
	// strength. The moon is told by its light, bluer than red: past 1.08 as blue, back below 1.02 (at one line, a grey
	// dawn near it switched the dust's moonlight and the midday haze back and forth)
	float glow_outdoors(const float light_colour[4])
	{
		s_moonlight = light_colour[2] > light_colour[0] * (s_moonlight ? 1.02f : 1.08f);
		// (the game's own answer first, where the companion gives it: after open_air this frame)
		const float target = s_game_interior >= 0 ? (s_game_interior == 1 ? 0.0f : 1.0f) : s_moonlight ? 1.0f :
			std::max(smooth_between(s_sunlit_eased, GLOW_INDOORS, GLOW_OUTDOORS), smooth_between(s_around_eased, AROUND_NONE, AROUND_FULL));
		s_glow_outdoors += (target - s_glow_outdoors) * 0.1f;
		return s_glow_outdoors;
	}

	// The wind the wisps and the dust drift with. Where the companion gives it: the game's own wind by Geralt (its
	// script asks GetWindAtPointForVisuals, what moves the game's grass and trees; found in Beardmo's Immersive World,
	// which hands it to HairWorks), its way and strength. Without: how strong from the game's b12 row G[205].x (0.33 calm,
	// 13.4 in a storm in the user's snapshots of 16 Nov 2026; a guess, from two places at two times of day), the way
	// fixed. Neither: the drift as before 0.2.5's wind (2.85 m/s, the same way). Speed and way eased over a few seconds,
	// so a gust does not jerk the haze; the drift is summed here and the shader takes it as an offset.
	// The strength taken as a storm: the game's own wind is about 0 to 1 (16 Nov 2026, clear days: 0.3 by a village,
	// 0.45 on a shore, 0.85 on an open hill; a thunderstorm 0.98: it hardly goes past 1), the weather's row 0.33 calm to
	// 13.4 in a storm. At 2 the storm drifted the haze 2.7 m/s, little more than a breezy hill; at 1.4 a village's air
	// 1.2 m/s, the hill 3.2, the storm 3.7.
	constexpr float WIND_STORM_GAME = 1.4f, WIND_STORM = 13.4f;
	constexpr float DRIFT_CALM = 0.8f, DRIFT_STORM = 4.5f, DRIFT_UNKNOWN = 2.85f; // the wisps' drift, m/s
	constexpr float DUST_WIND = 0.08f;                 // the dust's share of that, in the open (indoors none)
	int s_wind_source = 0;                             // 0 not known, 1 the companion, 2 the weather's row (guess)
	float s_wind_raw[3] = {};                          // as last given (the companion's vector, or the row in [0])
	float s_wind_speed = DRIFT_UNKNOWN;
	float s_wind_way[2] = { -0.926f, -0.379f };
	double s_wisp_drift[2] = {}, s_dust_drift[2] = {};
	float s_dust_wind = 0.0f;                          // the dust's drift now, m/s (the shader's Dust.w: how much the motes flutter)
	float s_weather_wind_row = -1.0f;                  // that row's .x as last read (Details: to tell whether it is the wind)
	// Which row it is: G[205] on 5.01; patch 5.02's smaller b12 (336 rows) has the same rows from G[187] on 7 rows
	// earlier (its snapshot of 27 Nov 2026: the fog's second set, the sun's colour, the wind's unit vector, the last
	// five rows all 7 up), so G[198]. Told by the buffer's size where the G-buffer pass's b12 is found. On 5.02 its .x
	// is no measure of the wind: 36.9 on a calm dry day in White Orchard, 37.0 there in rain, 13.4 in Novigrad at night,
	// 87 in a storm (the companion's strength 0.48, 0.83, 0.55, 0.98; 2 Dec 2026), so it is shown but not used there.
	constexpr uint32_t WIND_ROW_501 = 205, WIND_ROW_502 = 198;
	std::atomic<uint32_t> s_wind_row { WIND_ROW_501 };

	// The game's own clock, F[0].x in seconds: it stands still while the game is paused (photo mode, menus; in the
	// weather snapshots of 26 Oct it stayed at 26.7 s over three minutes of weather changes in a menu). The wisps'
	// drift, the dust and the fires' flicker go by it, so in photo mode the haze holds its shape while a shot is composed
	// (with a strong wind it drifted away under the camera). The wall clock until it is seen to move, and once where it
	// jumps (a load: back, or ahead by more than half a second).
	double s_game_clock = 0.0;
	float s_last_game_time = -1.0f;
	bool s_game_clock_moves = false;
	uint64_t s_game_clock_moved = 0; // GetTickCount64 when it last moved (Details: paused)

	float game_seconds(const frame_data &data)
	{
		static auto last = std::chrono::steady_clock::now();
		const auto now = std::chrono::steady_clock::now();
		const float wall = std::clamp(std::chrono::duration<float>(now - last).count(), 0.0f, 0.1f);
		last = now;
		const float t = data.f[0][0];
		float dt = wall;
		if (std::isfinite(t) && s_last_game_time >= 0.0f)
		{
			const float d = t - s_last_game_time;
			if (d > 0.0f && d < 0.5f)
			{
				s_game_clock_moves = true;
				s_game_clock_moved = GetTickCount64();
				dt = std::min(d, 0.1f);
			}
			else if (d == 0.0f && s_game_clock_moves)
				dt = 0.0f; // (paused; or no new view this frame, and the time it missed comes with the next)
		}
		if (std::isfinite(t))
			s_last_game_time = t;
		s_game_clock += dt;
		return dt;
	}

	bool game_paused()
	{
		return s_game_clock_moves && GetTickCount64() - s_game_clock_moved > 300;
	}

	void update_wind(const frame_data &data, float dt, float out[4])
	{
		float strength = -1.0f, storm = WIND_STORM, way[2] = { s_wind_way[0], s_wind_way[1] };
		float wind[3] = {};
		uint64_t age = UINT64_MAX;
		s_wind_source = 0;
		const uint32_t wind_row = s_wind_row.load();
		if (data.has_g)
			s_weather_wind_row = data.g[wind_row][0];
		if (s_get_wind != nullptr && s_get_wind(wind, &age) && age < 2000)
		{
			s_wind_source = 1;
			std::memcpy(s_wind_raw, wind, sizeof(wind));
			const float flat = std::sqrt(wind[0] * wind[0] + wind[1] * wind[1]);
			strength = std::sqrt(flat * flat + wind[2] * wind[2]);
			storm = WIND_STORM_GAME;
			if (flat > 1e-4f)
			{
				way[0] = wind[0] / flat;
				way[1] = wind[1] / flat;
			}
		}
		else if (data.has_g && wind_row == WIND_ROW_501)
		{
			const float g = data.g[wind_row][0];
			if (std::isfinite(g) && g >= 0.0f && g <= 40.0f)
			{
				s_wind_source = 2;
				s_wind_raw[0] = g;
				s_wind_raw[1] = s_wind_raw[2] = 0.0f;
				strength = g;
			}
		}
		const float target = strength < 0.0f ? DRIFT_UNKNOWN :
			DRIFT_CALM + (DRIFT_STORM - DRIFT_CALM) * smooth_between(strength, 0.0f, storm);
		const float ease = std::min(1.0f, dt * 0.5f);
		s_wind_speed += (target - s_wind_speed) * ease;
		float wx = s_wind_way[0] + (way[0] - s_wind_way[0]) * ease, wy = s_wind_way[1] + (way[1] - s_wind_way[1]) * ease;
		const float len = std::sqrt(wx * wx + wy * wy);
		if (len > 1e-3f)
		{
			s_wind_way[0] = wx / len;
			s_wind_way[1] = wy / len;
		}
		const float dust = s_wind_speed * DUST_WIND * s_open_air;
		s_dust_wind = dust;
		for (int i = 0; i < 2; ++i)
		{
			s_wisp_drift[i] += s_wind_way[i] * s_wind_speed * dt;
			s_dust_drift[i] += s_wind_way[i] * dust * dt;
			out[i] = static_cast<float>(s_wisp_drift[i]);
			out[2 + i] = static_cast<float>(s_dust_drift[i]);
		}
	}
	float s_haze_max = 0.6f;       // most of a pixel the shadows can take out
	float s_intensity = 0.15f;
	float s_intensity_indoors = 0.05f; // the same indoors (hazy rooms; light in a dark cave where the shadow map has a gap)
	float s_fire_glow = 0.5f;
	float s_fire_glow_indoors = 0.25f; // the same where little of the air in view is sunlit (braziers made a small room very hazy)
	constexpr float FIRE_TURBULENCE = 0.6f; // how much rising noise breaks up that glow (0: round)
	float s_dust = 0.5f;
	float s_wisps = 0.6f;          // banks and wisps of denser and thinner haze, drifting (0: even air)
	float s_sun_glow = 0.6f;       // the light raised toward the sun (forward scattering; 0: as before 0.2.5)
	float s_veil = 0.4f;           // the scene's light spread around by the haze in front of it (0: as before 0.2.6)
	float s_soft_shafts = 0.45f;   // the shafts' edges blurred as the sun's disc blurs them, wider (0: as before 0.2.6)
	float s_sun_colour = 0.75f;    // how much the sunlit haze takes the sun's colour instead of the game's haze colour (0: as before 0.2.6)
	float s_midday = 0.5f;         // density and extra haze with the sun high (a clear noon looked washed out with the sunset's haze)
	constexpr float SUN_LOW = 0.42f, SUN_HIGH = 0.67f; // the sun's height (z: 25 and 42 degrees; noon in Velen is 44)
	float s_midday_now = 1.0f;
	constexpr float DUST_OUTDOORS = 0.5f; // their share in the open (in full sun they look like snow; dust shows in a shaft in a dark room)
	// Rain clears the dust from the open air (a player asked to be rid of it in the rain). Whether it rains: b0's F[6].x,
	// 1 in the user's rain snapshot (26 Oct 2026, 5.01) and in a rainy storm on 5.02, 0 in all 22 others (clear, cloudy,
	// windy, night, caves, rooms); with F[7].y and F[8].xy (4) also changing with it. Eased over RAIN_EASE game seconds
	// either way; the dust under a roof stays
	bool s_dust_in_rain = false;   // keep the dust in the open in the rain (as before 0.2.8)
	constexpr float RAIN_EASE = 4.0f;
	float s_rain_now = 0.0f;       // 0 dry, 1 rain, eased
	float s_rain_flag = -1.0f;     // F[6].x as last read (Details)
	float s_max_distance = 600.0f;
	int s_steps = 32;
	int s_divisor = 2;

	struct quality_preset { const char *name; int divisor; int steps; float distance; };
	const quality_preset s_presets[] = { { "Low", 4, 16, 300.0f }, { "Medium", 2, 24, 400.0f }, { "High", 2, 32, 600.0f }, { "Ultra", 2, 64, 1000.0f } };
	constexpr int CUSTOM = 4;
	int s_preset = 2;

	int matching_preset()
	{
		for (int i = 0; i < CUSTOM; ++i)
			if (s_presets[i].divisor == s_divisor && s_presets[i].steps == s_steps && s_presets[i].distance == s_max_distance)
				return i;
		return CUSTOM;
	}
	bool s_extinction = false; // dim the scene behind (off: the game has its own fog)
	bool s_fire_shadows = false; // the fires' glow in their own shadows (experimental: those shadows come and go with the camera)
	// How many of the game's lights glow at most (the shader's PickLimit: 32 or 128; the setting Fire lights), and how
	// long one's glow takes to fade in or out as it joins or leaves them
	int s_fire_lights = 32;
	constexpr float LIGHT_FADE_SECONDS = 0.5f;
	bool s_shafts_only = false;
	bool s_show_cascades = false;
	bool s_show_atlas = false;
	// The fires' shadows by rays (0.3.0): with ray or path tracing on, the game builds a scene for its rays (a TLAS)
	// each frame, two in fact (only one with the ground; see the shader's PickRayScene); the last ones built are cast
	// into instead of reading its shadow atlas. "By rays" off puts the atlas back (FireShadowsByRays in ReShade.ini,
	// saved since 0.3.1: rays cost far more in towns at night, the atlas is the cheap way).
	bool s_rays_off = false;
	bool s_show_rays = false; // Details: what the rays hit, in the game's scene

	// How far the game keeps small things in its scene for rays: its [Rendering/RT] ProximityTLASObjectAngleSize leaves
	// out what looks smaller than that (0.1: a brazier some 20 m off is not in it, and its shadows by rays change as it
	// comes in). Half as much takes them in twice as far, with about four times as many small things. The game reads it
	// once, at its start, from its config folders: the setting writes (or, as the game has it, removes) a file of the
	// mod's own there, bin\config\platform\pc\tvl_rt_distance.ini, and is read back from it (not from ReShade's ini).
	// It changes the game's own ray and path tracing as much as the fires' shadows here.
	constexpr const wchar_t *RAY_REACH_FILE = L"tvl_rt_distance.ini";
	constexpr const char *RAY_REACH_KEY = "ProximityTLASObjectAngleSize";
	constexpr const char *RAY_REACH_VALUES[] = { nullptr, "0.05", "0.033" };
	int s_ray_reach = 0, s_ray_reach_at_start = 0;
	bool s_ray_reach_failed = false;
	std::string s_ray_reach_others; // other config files of the game that set it too (another mod's)

	std::wstring ray_reach_folder(const wchar_t *sub)
	{
		const std::wstring bin = module_folder(nullptr); // ...\bin\x64_dx12\ (empty if unknown)
		return bin.empty() ? std::wstring() : bin + L"..\\config\\" + sub + L"\\";
	}

	// The key's value in an ini file's text, or a negative number
	float ray_reach_in(const std::wstring &path)
	{
		FILE *f = _wfsopen(path.c_str(), L"rb", _SH_DENYNO);
		if (f == nullptr)
			return -1.0f;
		std::string text(64 * 1024, '\0');
		text.resize(std::fread(text.data(), 1, text.size(), f));
		std::fclose(f);
		std::string lower(text);
		std::transform(lower.begin(), lower.end(), lower.begin(), [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); });
		const size_t at = lower.find("proximitytlasobjectanglesize");
		if (at == std::string::npos)
			return -1.0f;
		const size_t equals = text.find('=', at);
		if (equals == std::string::npos)
			return 0.0f;
		return static_cast<float>(std::atof(text.c_str() + equals + 1));
	}

	void ray_reach_load()
	{
		const std::wstring pc = ray_reach_folder(L"platform\\pc");
		if (pc.empty())
			return;
		const float mine = ray_reach_in(pc + RAY_REACH_FILE);
		s_ray_reach = mine <= 0.0f ? 0 : mine < 0.04f ? 2 : 1;
		s_ray_reach_at_start = s_ray_reach;
		s_ray_reach_others.clear();
		for (const wchar_t *sub : { L"base", L"platform\\pc" })
		{
			const std::wstring folder = ray_reach_folder(sub);
			WIN32_FIND_DATAW found;
			const HANDLE search = FindFirstFileW((folder + L"*.ini").c_str(), &found);
			if (search == INVALID_HANDLE_VALUE)
				continue;
			do
			{
				if (_wcsicmp(found.cFileName, RAY_REACH_FILE) == 0 || ray_reach_in(folder + found.cFileName) < 0.0f)
					continue;
				char name[MAX_PATH];
				WideCharToMultiByte(CP_UTF8, 0, found.cFileName, -1, name, sizeof(name), nullptr, nullptr);
				s_ray_reach_others += s_ray_reach_others.empty() ? "" : ", ";
				s_ray_reach_others += name;
			} while (FindNextFileW(search, &found));
			FindClose(search);
		}
	}

	void ray_reach_save()
	{
		const std::wstring pc = ray_reach_folder(L"platform\\pc");
		const std::wstring path = pc + RAY_REACH_FILE;
		s_ray_reach_failed = pc.empty();
		if (pc.empty())
			return;
		if (s_ray_reach == 0)
		{
			s_ray_reach_failed = !DeleteFileW(path.c_str()) && GetLastError() != ERROR_FILE_NOT_FOUND;
			return;
		}
		FILE *f = nullptr;
		if (_wfopen_s(&f, path.c_str(), L"wb") != 0 || f == nullptr)
		{
			s_ray_reach_failed = true;
			return;
		}
		// (no comment line: whether the game's reader takes them is not known)
		std::fprintf(f, "[Rendering/RT]\r\n%s=%s\r\n", RAY_REACH_KEY, RAY_REACH_VALUES[s_ray_reach]);
		s_ray_reach_failed = std::fclose(f) != 0;
	}
	// The game's scenes for rays (its top level acceleration structures), by address. On 2026-12-08 the GPU hung twice
	// tracing them, each a while after DLSS went from Performance to Quality: in this add-on's ray pass (07:44) and in
	// WET WET WET's pick of the scene (07:52), the two add-ons that trace the game's scenes. Tracing a scene whose memory
	// the game has freed or built something else into can go on forever, without a page fault. Until 0.3.1 any address
	// built in the last 250 ms was taken. Now only the scenes the game built in its latest frame with builds (this frame
	// or the last), and only at an address it has kept building for SCENE_SETTLE_FRAMES frames (a new address, after the
	// game rebuilt its scenes for a new resolution, waits half a second or so); still at most 250 ms old. Each of the
	// game's two scenes goes round three buffers (WET WET WET's scene log, 2026-12-08): an address is built every third
	// frame, so its streak goes on through gaps of up to SCENE_RING_FRAMES (the 0.3.2 test build at first allowed one missed
	// frame: no address ever settled, and the fires' shadows stayed on the atlas).
	struct scene_track
	{
		uint64_t va;                      // its GPU address (0: a free entry)
		uint32_t instances;
		uint64_t first_frame, last_frame; // built from first_frame to last_frame, never more than SCENE_RING_FRAMES apart (our frames: s_scene_frame)
		uint64_t time;                    // GetTickCount64 at the last build
		uint64_t order;                   // s_scene_order at the last build (GetTickCount64 has 16 ms steps: a frame's builds tie)
		uint64_t first_time;              // GetTickCount64 at first_frame
		uint64_t gap;                     // frames between its last two builds (for Details)
		uint64_t builds;                  // builds at this address (for Details)
	};
	// Two scenes of three buffers each on 2026-12-08; in the Chameleon (2026-12-14, 0.3.3-test's list) the game went round
	// more addresses than the 12 kept then, so each came back to a forgotten entry and never settled: 64, and a streak
	// goes on through gaps of up to SCENE_RING_FRAMES / SCENE_GAP_MS
	constexpr uint32_t SCENE_TRACKS = 64;
	// Settled: built SCENE_SETTLE_FRAMES frames in a row over at least SCENE_SETTLE_MS. Until 0.3.2 it was 30 frames: at
	// 20 game frames a second (the Chameleon with path tracing, 2026-12-14) that was 1.5 s, and the scene there moved to
	// new addresses so often that it hardly ever settled (the fires' shadows went between the atlas and the rays)
	constexpr uint64_t SCENE_SETTLE_FRAMES = 6;
	constexpr uint64_t SCENE_SETTLE_MS = 500;
	constexpr uint64_t SCENE_RING_FRAMES = 16;
	constexpr uint64_t SCENE_GAP_MS = 1000;
	constexpr uint64_t SCENE_FRESH_MS = 250; // for use: built at most this long ago (and in the latest frame with builds)
	// After the scene's depth changed (a new render size, a load), as strict as 0.3.2 for this long: while any address
	// settles, no rays (the GPU hangs of 2026-12-08 came after DLSS went from Performance to Quality)
	constexpr uint64_t SCENE_STRICT_MS = 2000;
	std::atomic<uint64_t> s_scene_strict_until { 0 };
	uint64_t s_scene_new_addresses = 0; // addresses first seen or seen again after a gap (s_scene_mutex), for Details
	bool s_scene_beside_settling = false; // the last pick's scenes were taken while another address settled (s_scene_mutex)
	std::mutex s_scene_mutex;
	scene_track s_scene_tracks[SCENE_TRACKS] = {};
	uint64_t s_scene_frame = 1; // counted by next_scene_frame: frames the light went in with a scene built since the last (under the mutex)
	bool s_scene_built = false; // a scene built since next_scene_frame last counted
	uint64_t s_scene_order = 0; // counts the builds
	// What the last frame did with them, for Details: 0 Fire shadows off, 1 from the atlas by choice, 2 no scene, 3 rays,
	// 4 the scene is settling (from the atlas meanwhile)
	std::atomic<uint32_t> s_ray_state { 0 };
	std::atomic<uint32_t> s_ray_instances { 0 };
	std::atomic<bool> s_ray_beside_settling { false };

	bool on_build_acceleration_structure(command_list *, acceleration_structure_type type, acceleration_structure_build_flags, uint32_t input_count,
		const acceleration_structure_build_input *inputs, resource, uint64_t, resource_view, resource_view dest, acceleration_structure_build_mode)
	{
		if (type != acceleration_structure_type::top_level || dest.handle == 0 || input_count == 0 || inputs == nullptr ||
			inputs[0].type != acceleration_structure_build_input_type::instances)
			return false;
		const uint32_t count = inputs[0].instances.count;
		const uint64_t now = GetTickCount64();
		std::lock_guard<std::mutex> lock(s_scene_mutex);
		const uint64_t frame = s_scene_frame;
		s_scene_built = true;
		const uint64_t order = ++s_scene_order;
		scene_track *entry = nullptr, *oldest = &s_scene_tracks[0];
		for (scene_track &e : s_scene_tracks)
		{
			if (e.va == dest.handle)
			{
				entry = &e;
				break;
			}
			if (e.order < oldest->order)
				oldest = &e;
		}
		if (entry == nullptr)
		{
			*oldest = { dest.handle, count, frame, frame, now, order, now, 0, 1 };
			++s_scene_new_addresses;
			return false;
		}
		entry->gap = frame - entry->last_frame;
		++entry->builds;
		if (entry->last_frame + SCENE_RING_FRAMES < frame || now - entry->time > SCENE_GAP_MS)
		{
			entry->first_frame = frame;
			entry->first_time = now;
			++s_scene_new_addresses;
		}
		entry->last_frame = frame;
		entry->instances = count;
		entry->time = now;
		entry->order = order;
		return false;
	}

	// A new frame for the scenes' ages (each time the light goes in, before ray_scenes_now): counted only if the game
	// built a scene since the last, so that going in twice a frame does not age them
	void next_scene_frame()
	{
		std::lock_guard<std::mutex> lock(s_scene_mutex);
		if (s_scene_built)
			++s_scene_frame;
		s_scene_built = false;
	}

	// The game's two scenes of this frame: the larger first, then the other (the same if only one; 0: none). settling:
	// one is built but not long enough yet
	void ray_scenes_now(uint64_t &larger, uint64_t &other, uint32_t &instances, bool &settling)
	{
		larger = other = 0;
		instances = 0;
		settling = false;
		std::lock_guard<std::mutex> lock(s_scene_mutex);
		s_scene_beside_settling = false;
		const uint64_t now = GetTickCount64(), frame = s_scene_frame;
		// The game's latest frame with builds, if it is this one or the last; of the scenes built in it or the frame before
		// (should its two builds fall on both sides of our count), the two built last
		uint64_t latest = 0;
		for (const scene_track &e : s_scene_tracks)
			if (e.va != 0 && now - e.time <= SCENE_FRESH_MS)
				latest = std::max(latest, e.last_frame);
		if (latest == 0 || latest + 1 < frame)
			return;
		const scene_track *found[SCENE_TRACKS] = {}; // the settled ones, the last built first
		uint32_t found_count = 0;
		for (const scene_track &e : s_scene_tracks)
		{
			if (e.va == 0 || e.last_frame + 1 < latest || now - e.time > SCENE_FRESH_MS)
				continue;
			if (frame - e.first_frame < SCENE_SETTLE_FRAMES || now - e.first_time < SCENE_SETTLE_MS)
			{
				settling = true;
				continue;
			}
			uint32_t k = found_count++;
			for (; k > 0 && found[k - 1]->order < e.order; --k)
				found[k] = found[k - 1];
			found[k] = &e;
		}
		if (found_count == 0 || (settling && now < s_scene_strict_until.load()))
			return;
		const scene_track *pick[2] = { found[0], found_count > 1 ? found[1] : found[0] };
		if (settling)
		{
			// One scene is at a new address, settling: the two built last of the settled ones may be one scene's buffers
			// of two frames. The other scene is the latest settled one with a clearly different count (only one of them has
			// the ground in it); none: the first for both, as with one scene
			pick[1] = found[0];
			for (uint32_t k = 1; k < found_count; ++k)
			{
				const uint32_t a = found[0]->instances, b = found[k]->instances;
				if (std::max(a, b) - std::min(a, b) > std::max(a, b) / 20)
				{
					pick[1] = found[k];
					break;
				}
			}
		}
		s_scene_beside_settling = settling;
		settling = false;
		const bool first_larger = pick[0]->instances >= pick[1]->instances;
		larger = first_larger ? pick[0]->va : pick[1]->va;
		other = first_larger ? pick[1]->va : pick[0]->va;
		instances = std::max(pick[0]->instances, pick[1]->instances);
	}

	// For Details: the scenes tracked now, the last built first, as text lines
	std::string scene_list_text()
	{
		std::lock_guard<std::mutex> lock(s_scene_mutex);
		const uint64_t now = GetTickCount64(), frame = s_scene_frame;
		const scene_track *list[SCENE_TRACKS] = {};
		uint32_t count = 0;
		for (const scene_track &e : s_scene_tracks)
		{
			if (e.va == 0 || now - e.time > 5000)
				continue;
			uint32_t k = count++;
			for (; k > 0 && list[k - 1]->order < e.order; --k)
				list[k] = list[k - 1];
			list[k] = &e;
		}
		static uint64_t s_rate_time = 0, s_rate_total = 0;
		static float s_rate = 0.0f;
		if (s_rate_time == 0 || now - s_rate_time >= 1000)
		{
			if (s_rate_time != 0)
				s_rate = static_cast<float>(s_scene_new_addresses - s_rate_total) * 1000.0f / static_cast<float>(now - s_rate_time);
			s_rate_time = now;
			s_rate_total = s_scene_new_addresses;
		}
		char line[160];
		std::snprintf(line, sizeof(line), "  scenes tracked %u, new addresses %.1f a second (%llu since the start)%s", count, s_rate,
			static_cast<unsigned long long>(s_scene_new_addresses), now < s_scene_strict_until.load() ? "; strict after a new render size" : "");
		std::string text = line;
		uint32_t settled_count = 0;
		for (uint32_t k = 0; k < count; ++k)
			if (frame - list[k]->first_frame >= SCENE_SETTLE_FRAMES && now - list[k]->first_time >= SCENE_SETTLE_MS)
				++settled_count;
		// (the two built last: how often the game comes back to an address; the full list of 0.3.3-test was 9 lines)
		uint64_t gaps[2] = {};
		for (uint32_t k = 0; k < count && k < 2; ++k)
			gaps[k] = list[k]->gap;
		std::snprintf(line, sizeof(line), ", settled %u; the last two come back every %llu and %llu frames", settled_count,
			static_cast<unsigned long long>(gaps[0]), static_cast<unsigned long long>(gaps[1]));
		text += line;
		return text;
	}
	// Toggle keys (F5 and F9 left out: the game's quick save and load)
	struct key_choice { const char *name; uint32_t vk; };
	const key_choice s_keys[] = { { "None", 0 }, { "F1", VK_F1 }, { "F2", VK_F2 }, { "F3", VK_F3 }, { "F4", VK_F4 },
		{ "F6", VK_F6 }, { "F7", VK_F7 }, { "F8", VK_F8 }, { "F10", VK_F10 }, { "F11", VK_F11 }, { "F12", VK_F12 },
		{ "Insert", VK_INSERT }, { "Delete", VK_DELETE }, { "End", VK_END }, { "Page Up", VK_PRIOR }, { "Page Down", VK_NEXT },
		{ "Pause", VK_PAUSE }, { "Scroll Lock", VK_SCROLL } };
	int s_toggle_key = 0;

	// The settings, in ReShade.ini under [TrueVolumetricLight] (read from [W3VolumetricLight], the first builds' name,
	// while there is no new section)
	struct float_setting { const char *key; float *value; float low, high; };
	const float_setting s_float_settings[] = {
		{ "Density", &s_density_scale, 0.25f, 20.0f }, { "Height", &s_height_scale, 0.25f, 8.0f },
		{ "HazeShadows", &s_sun_share, 0.0f, 2.0f }, { "HazeShadowsMax", &s_haze_max, 0.0f, 1.0f },
		{ "ExtraHaze", &s_intensity, 0.0f, 2.0f }, { "ExtraHazeIndoors", &s_intensity_indoors, 0.0f, 2.0f },
		{ "MaxDistance", &s_max_distance, 20.0f, 1000.0f },
		{ "FireGlow", &s_fire_glow, 0.0f, 4.0f }, { "FireGlowIndoors", &s_fire_glow_indoors, 0.0f, 4.0f },
		{ "Dust", &s_dust, 0.0f, 4.0f }, { "Midday", &s_midday, 0.0f, 1.0f }, { "Wisps", &s_wisps, 0.0f, 1.0f },
		{ "SunGlow", &s_sun_glow, 0.0f, 2.0f }, { "GlowThroughHaze", &s_veil, 0.0f, 1.0f },
		{ "SunColour", &s_sun_colour, 0.0f, 1.0f }, { "SoftShafts", &s_soft_shafts, 0.0f, 1.0f } };
	constexpr const char *SECTION = "TrueVolumetricLight";

	void load_settings()
	{
		bool enabled = s_volumetric;
		const char *const section = reshade::get_config_value(nullptr, SECTION, "Enabled", enabled) ? SECTION : "W3VolumetricLight";
		reshade::get_config_value(nullptr, section, "Enabled", s_volumetric);
		reshade::get_config_value(nullptr, section, "FollowWeather", s_follow_weather);
		reshade::get_config_value(nullptr, section, "DimBehind", s_extinction);
		reshade::get_config_value(nullptr, section, "FireShadows", s_fire_shadows);
		reshade::get_config_value(nullptr, SECTION, "DustInRain", s_dust_in_rain);
		bool by_rays = !s_rays_off;
		reshade::get_config_value(nullptr, SECTION, "FireShadowsByRays", by_rays);
		s_rays_off = !by_rays;
		if (reshade::get_config_value(nullptr, SECTION, "FireLights", s_fire_lights))
			s_fire_lights = s_fire_lights > 64 ? 128 : 32;
		reshade::get_config_value(nullptr, SECTION, "BeforeToneMapperBind", s_before_tone_bind);
		if (reshade::get_config_value(nullptr, section, "Steps", s_steps))
			s_steps = std::clamp(s_steps, 8, 128);
		if (reshade::get_config_value(nullptr, section, "LightResolution", s_divisor))
			s_divisor = s_divisor == 4 ? 4 : 2;
		uint32_t key = 0;
		char post_shader[16] = "";
		size_t post_shader_size = sizeof(post_shader);
		if (reshade::get_config_value(nullptr, SECTION, "PostShader", post_shader, &post_shader_size) && post_shader[0] != '\0')
		{
			const unsigned long hash = std::strtoul(post_shader, nullptr, 16);
			// 9E42941B was suggested for RenoDX by 0.1.3 and is another draw: the tone mapper is found by its inputs now
			if (hash != 0 && hash != 0x9E42941B)
				s_post_hash = static_cast<uint32_t>(hash);
		}
		if (reshade::get_config_value(nullptr, section, "ToggleKey", key))
			for (int i = 0; i < static_cast<int>(std::size(s_keys)); ++i)
				if (s_keys[i].vk == key)
					s_toggle_key = i;
		for (const float_setting &f : s_float_settings)
		{
			float value = *f.value;
			if (reshade::get_config_value(nullptr, section, f.key, value) && std::isfinite(value))
				*f.value = std::clamp(value, f.low, f.high);
		}
		s_preset = matching_preset();
		ray_reach_load();
	}

	void save_settings()
	{
		reshade::set_config_value(nullptr, SECTION, "Enabled", s_volumetric);
		reshade::set_config_value(nullptr, SECTION, "FollowWeather", s_follow_weather);
		reshade::set_config_value(nullptr, SECTION, "DimBehind", s_extinction);
		reshade::set_config_value(nullptr, SECTION, "FireShadows", s_fire_shadows);
		reshade::set_config_value(nullptr, SECTION, "DustInRain", s_dust_in_rain);
		reshade::set_config_value(nullptr, SECTION, "FireShadowsByRays", !s_rays_off);
		reshade::set_config_value(nullptr, SECTION, "FireLights", s_fire_lights);
		reshade::set_config_value(nullptr, SECTION, "BeforeToneMapperBind", s_before_tone_bind);
		reshade::set_config_value(nullptr, SECTION, "Steps", s_steps);
		reshade::set_config_value(nullptr, SECTION, "LightResolution", s_divisor);
		reshade::set_config_value(nullptr, SECTION, "ToggleKey", s_keys[s_toggle_key].vk);
		for (const float_setting &f : s_float_settings)
			reshade::set_config_value(nullptr, SECTION, f.key, *f.value);
	}

	// The medium of the shadow debug effect (W3VolumetricLight.fx)
	float s_density = 0.003f;
	float s_height = 60.0f;
	float s_anisotropy = 0.6f;

	struct medium
	{
		float density = 0.0f;      // scattering per metre at the camera's height
		float height = 0.0f;       // metres over which it thins out by e
		float colors[3][4] = {};   // the haze's colour toward, across and away from the sun (HDR)
		float sunlight = 1.0f;     // how much sunlight comes through the clouds
		float game_density = 0.0f;
		bool from_game = false;
	};
	medium s_medium; // under s_data_mutex
	float s_depth_rect_used[4] = {};  // the part of the depth last read, and its size (s_data_mutex)
	uint32_t s_depth_size_used[2] = {};
	char s_snapshot_label[64] = "";
	char s_snapshot_status[160] = "";

	// The lighting pass: its compute shader with ray tracing (LIGHTING_CS_HASH) and without, or one found by what it
	// reads (is_lighting_pass)
	constexpr uint32_t LIGHTING_CS_HASH = 0x9A6F318E, LIGHTING_RASTER_CS_HASH = 0xE6A77B56;
	// Developer tool: the lights at b13 dumped into TrueVolumetricLight/lights_dump.txt (1: armed, 2: copied, waiting
	// for the GPU)
	std::atomic<int> s_lights_dump { 0 };
	buffer_range s_lights_range = {}; // under s_lists_mutex
	char s_lights_status[200] = "";

	// (CSPickLights reads the count at row 67 (y), then ten rows a light from row 98: position and radius, position
	// again (another for spot lights), direction, colour, flags, cone. Rows past the count are stale.)
	uint64_t s_lights_range_frame = 0; // when the lighting pass last gave it (under s_lists_mutex)

	bool lights_wanted()
	{
		return (s_volumetric && (s_fire_glow > 0.0f || s_fire_glow_indoors > 0.0f)) || s_lights_dump.load() != 0;
	}

	resource s_csm_copy[4] = {};
	resource_view s_csm_srv[4] = {};
	resource s_depth_copy = {};
	resource_view s_depth_srv = {};
	resource_desc s_csm_desc_used = {}, s_depth_desc_used = {};
	std::mutex s_copy_mutex;            // the copies are made from the game's threads and at the end of the frame
	uint64_t s_depth_copy_frame = 0;    // the last depth copy taken at the game's own copy
	char s_effect_status[160] = "Waiting for the first frame.";

	std::wstring s_shader_path;
	uint64_t s_hdr_frame = 0;

	// What happened at the post-processing draw over the last second, to tell why the light would flicker
	struct inject_counts
	{
		std::atomic<uint32_t> presents { 0 }, rendered { 0 }, repeated { 0 }, no_depth { 0 }, stale_depth { 0 }, no_data { 0 }, no_shadows { 0 };
		std::atomic<uint32_t> cuts { 0 };
		std::atomic<uint32_t> no_history { 0 }; // light without last frame's to blend with, not at a cut (it went grainy for a frame)
		std::atomic<uint32_t> second_image { 0 }; // the light put into a second image in one list (twice the light in the frame)
		std::atomic<uint32_t> not_usable { 0 };   // left out: no image, an image it cannot go into, a camera that cannot be inverted, not rendered
		std::atomic<uint32_t> gbuffer { 0 }, gbuffer_more { 0 };
		// How often the matrices changed: standing still they should not, so a change every few seconds is the flicker
		std::atomic<uint32_t> view_changes { 0 }, sun_changes { 0 }, fog_sun_changes { 0 }, cascade_changes[4] = {};
	};
	// The main view is that of a frame's first G-buffer pass in submission order (raster lighting has about ten a
	// frame); wanted again once a frame's post-processing draw is submitted
	std::atomic<bool> s_want_main_view { true };

	// The light's constants from the frame: camera, sun, cascades, the scene's part of the depth, last frame's camera.
	// Called as the light's list is submitted, in frame order.
	bool fill_frame_constants(volumetric::constants &c, const frame_data &data);
	inject_counts s_counts;
	char s_counts_text[352] = "";
	struct trouble_totals
	{
		uint64_t no_depth = 0, no_data = 0, no_shadows = 0, not_usable = 0, second_draws = 0, image_changes = 0, no_history = 0, indoor_flips = 0, cuts = 0;
		uint64_t seconds = 0, bad_seconds = 0, last_bad = 0;
	};
	trouble_totals s_trouble; // (on_present only, read by Details on the same thread as ReShade's overlay: a torn read only misprints)
	std::atomic<float> s_presents_per_light { 0.0f }; // presents per frame the light went into, over the last second (frame generation: 2 to 6; 0: no light)
	char s_changes_text[160] = "";
	uint64_t s_counts_time = 0;
	uint64_t s_last_target = 0;         // the image the light last went into (under s_lists_mutex)
	std::atomic<uint64_t> s_last_image { 0 }; // the same, for the barriers (read without the lock)
	uint32_t s_target_stable = 0;       // post-processing draws in a row that read that same image (under s_lists_mutex)
	std::atomic<uint32_t> s_target_changes { 0 };
	// Where the light goes in. Any compute work between the tone mapper's SetPipelineState and its draw (even an empty
	// compute pipeline bound there, with this add-on off) made the whole picture pulse between two tone curves on
	// NVIDIA, in some sessions and not others: found by a player who patched the add-on (Nov 2026). ReShade tells of a
	// pipeline after it is bound, so the light went in right in that window, at the draw or (RenoDX) at the bind.
	// The light goes in at the bind of the tone mapper's render target now (OMSetRenderTargets, which the game issues just
	// before its pipeline): after DLSS, which writes the image the tone mapper reads with commands ReShade does not see,
	// right before that bind. (Tried first: the copy into the tone mapper's 1x1 exposure, where the player's empty bind
	// did no harm; it is before DLSS, which wrote the image over: no light at all.) Which bind of that target in the
	// list it is (the same target can be bound earlier for something else) is learnt at the draw: only where the same
	// one came before the draw EARLY_STABLE frames in a row; else at the draw, as before. (s_before_tone_bind, the
	// setting, is with the others above.)
	std::atomic<uint64_t> s_post_rt { 0 }; // the tone mapper's render target
	uint32_t s_post_rt_bind = 0;        // which bind of it in its list came right before the draw (under s_lists_mutex)
	uint32_t s_rt_stable = 0;           // post-processing draws in a row with the same target and bind (under s_lists_mutex)
	constexpr uint32_t EARLY_STABLE = 8;
	std::atomic<uint32_t> s_light_early { 0 }, s_light_at_draw { 0 }; // the last second (Details)
	std::atomic<bool> s_light_was_early { false };
	uint32_t s_early_second = 0, s_at_draw_second = 0; // (on_present, shown in Details)
	// Changes of the depth taken for the scene (the G-buffer pass's), for the light going out with blossoming trees in
	// view: logged, and counted since the start
	std::atomic<uint32_t> s_depth_switches { 0 };
	// Whether the near cascade was drawn since the last submitted post-processing draw, and how many of those in a row
	// had none (the inventory draws no sun shadows)
	std::atomic<bool> s_cascade_since_post { false };
	std::atomic<uint32_t> s_posts_without_cascade { 0 };
	constexpr uint32_t POSTS_WITHOUT_CASCADE = 6; // that many post-processing draws in a row without one: no light
	char s_hdr_status[256] = "Not run yet.";

	// Whether the camera is within any of the cascades as last drawn, or about the near one. The cascades are fitted
	// to what the view saw, and the camera is a corner of that: in photo mode (which draws none while the world stands
	// still) the camera turned put it past 0.9 of them all, and the light went out at some angles (2026-12-08). Twice
	// the near cascade is still a few dozen metres, far from a scene of its own somewhere else.
	bool camera_in_drawn_cascades(const frame_data &data)
	{
		const float *p = data.v[36];
		for (int k = 0; k < 4; ++k)
		{
			if (data.cascade_frame[k] == 0)
				continue;
			const auto row = [&](int r) { const float *m = data.cascade[k][r]; return m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3]; };
			const float limit = k == 0 ? 2.0f : 1.0f;
			if (std::fabs(row(0)) < limit && std::fabs(row(1)) < limit)
				return true;
		}
		return false;
	}

	bool is_csm(const resource_desc &d)
	{
		// Four cascades (three with lower shadow settings), 1024 texels or more
		return d.type == resource_type::texture_2d && d.texture.depth_or_layers >= 3 && d.texture.depth_or_layers <= 4 &&
			d.texture.width >= 1024 && volumetric::depth_read_format(d.texture.format) != format::unknown &&
			(static_cast<uint32_t>(d.usage) & static_cast<uint32_t>(resource_usage::depth_stencil)) != 0;
	}

	bool read_rows(device *dev, const buffer_range &br, uint32_t rows, float (*out)[4])
	{
		if (br.buffer.handle == 0)
			return false;
		const resource_desc d = dev->get_resource_desc(br.buffer);
		if (d.heap != memory_heap::upload || br.offset + rows * 16ull > d.buffer.size)
			return false;
		void *data = nullptr;
		if (!dev->map_buffer_region(br.buffer, br.offset, rows * 16ull, map_access::read_only, &data) || data == nullptr)
			return false;
		std::memcpy(out, data, rows * 16ull);
		dev->unmap_buffer_region(br.buffer);
		return true;
	}

	// Whether count rows from first are all numbers (no NaN or infinity)
	bool finite_rows(const float (*m)[4], uint32_t first, uint32_t count)
	{
		for (uint32_t r = first; r < first + count; ++r)
			for (int c = 0; c < 4; ++c)
				if (!std::isfinite(m[r][c]))
					return false;
		return true;
	}

	// Whether count rows from first could be those of a matrix that places points: all numbers, none of them all but
	// zero (a buffer of something else, or one not written yet)
	bool plausible_rows(const float (*m)[4], uint32_t first, uint32_t count)
	{
		if (!finite_rows(m, first, count))
			return false;
		for (uint32_t r = first; r < first + count; ++r)
			if (std::fabs(m[r][0]) + std::fabs(m[r][1]) + std::fabs(m[r][2]) < 1e-9f)
				return false;
		return true;
	}

	// Inverse of a matrix of rows; false if singular
	bool invert(const float (*m)[4], float (*out)[4])
	{
		double a[4][8];
		for (int r = 0; r < 4; ++r)
			for (int c = 0; c < 8; ++c)
				a[r][c] = c < 4 ? m[r][c] : (c - 4 == r ? 1.0 : 0.0);
		for (int c = 0; c < 4; ++c)
		{
			int pivot = c;
			for (int r = c + 1; r < 4; ++r)
				if (std::fabs(a[r][c]) > std::fabs(a[pivot][c]))
					pivot = r;
			if (std::fabs(a[pivot][c]) < 1e-12)
				return false;
			for (int k = 0; k < 8; ++k)
				std::swap(a[c][k], a[pivot][k]);
			const double inv = 1.0 / a[c][c];
			for (int k = 0; k < 8; ++k)
				a[c][k] *= inv;
			for (int r = 0; r < 4; ++r)
			{
				if (r == c)
					continue;
				const double f = a[r][c];
				for (int k = 0; k < 8; ++k)
					a[r][k] -= f * a[c][k];
			}
		}
		for (int r = 0; r < 4; ++r)
			for (int c = 0; c < 4; ++c)
				out[r][c] = static_cast<float>(a[r][c + 4]);
		return true;
	}

	// ------------------------------------------------------------------------------------------ game events

	// What the light needs at the post-processing draw (gathered under the lists' lock, used after it)
	struct inject_info
	{
		resource target = {};            // the HDR image after DLSS
		resource_usage target_state = resource_usage::shader_resource;
		resource_usage csm_state = resource_usage::shader_resource;
		resource_usage atlas_state = resource_usage::shader_resource;
		resource_usage cubes_state = resource_usage::shader_resource;
		resource_usage terrain_state = resource_usage::shader_resource;
		char state_from[6] = "AAAAA"; // of the image, shadow map, atlas, cubes, terrain: L this list's barriers, E executed, A assumed
		uint64_t gfx_pipe = 0;
		pipeline_layout gfx_layout = { 0 }; // the graphics root signature bound at the draw (as last seen)
		bool rebind_graphics = false;       // the game's graphics tables can be set again (no add-on replays the draw)
		buffer_range globals = {};
		pipeline_layout cs_layout = { 0 };
		std::vector<std::pair<uint32_t, push_entry>> cs_push;
		std::vector<std::pair<uint32_t, std::pair<uint32_t, std::vector<uint32_t>>>> cs_constants;
	};
	void inject_light(command_list *cmd, const inject_info &info);

	// The game's graphics root signature, as its pushes and tables are bound with it (it has no event of its own)
	void graphics_layout_used(list_data &ld, pipeline_layout layout)
	{
		if (ld.gfx_layout.handle == layout.handle)
			return;
		// Another root signature drops every root argument: b0 and b1 of the last one were read as this one's (also when
		// the new one only takes tables: the draw after it read the last pass's b1 as a cascade's)
		std::fill(std::begin(ld.root_cb), std::end(ld.root_cb), buffer_range {});
		ld.gfx_layout = layout;
		capture::layout_param_registers(layout.handle, ld.gfx_reg);
	}

	void on_bind_descriptor_tables(command_list *cmd, shader_stage stages, pipeline_layout layout, uint32_t, uint32_t count, const descriptor_table *, uint32_t, const uint32_t *)
	{
		if (count == 0 || (static_cast<uint32_t>(stages) & static_cast<uint32_t>(shader_stage::all_graphics)) == 0 ||
			(static_cast<uint32_t>(stages) & static_cast<uint32_t>(shader_stage::compute)) != 0)
			return;
		graphics_layout_used(list_of(cmd), layout);
	}

	void on_push_descriptors(command_list *cmd, shader_stage stages, pipeline_layout layout, uint32_t param, const descriptor_table_update &update)
	{
		if (update.count == 0 || update.descriptors == nullptr)
			return;
		const bool compute = (static_cast<uint32_t>(stages) & static_cast<uint32_t>(shader_stage::compute)) != 0 &&
			(static_cast<uint32_t>(stages) & static_cast<uint32_t>(shader_stage::pixel)) == 0;

		// Graphics (most of the game's calls here, several a draw): only the constant buffers by register are kept
		if (!compute)
		{
			list_data &ld = list_of(cmd);
			graphics_layout_used(ld, layout);
			if (update.type == descriptor_type::constant_buffer && param < capture::LAYOUT_PARAMS && ld.gfx_reg[param] >= 0)
				ld.root_cb[ld.gfx_reg[param]] = static_cast<const buffer_range *>(update.descriptors)[0];
			return;
		}

		push_entry entry;
		entry.stages = stages;
		entry.type = update.type;
		switch (update.type)
		{
		case descriptor_type::constant_buffer:
			entry.cb = static_cast<const buffer_range *>(update.descriptors)[0];
			break;
		case descriptor_type::shader_resource_view:
		case descriptor_type::buffer_shader_resource_view:
		case descriptor_type::unordered_access_view:
		case descriptor_type::buffer_unordered_access_view:
			entry.view = static_cast<const resource_view *>(update.descriptors)[0];
			break;
		default:
			return;
		}

		// Compute: the game's root arguments that are not tables, set again after the light's passes
		list_data &ld = list_of(cmd);
		if (ld.cs_layout.handle != layout.handle)
		{
			ld.cs_push.clear();
			ld.cs_constants.clear();
			ld.cs_layout = layout;
		}
		ld.cs_push[param] = entry;
	}

	void on_push_constants(command_list *cmd, shader_stage stages, pipeline_layout layout, uint32_t param, uint32_t first, uint32_t count, const void *values)
	{
		if ((static_cast<uint32_t>(stages) & static_cast<uint32_t>(shader_stage::compute)) == 0 || count == 0 || values == nullptr)
			return;
		list_data &ld = list_of(cmd);
		if (ld.cs_layout.handle != layout.handle)
		{
			ld.cs_push.clear();
			ld.cs_constants.clear();
			ld.cs_layout = layout;
		}
		auto &entry = ld.cs_constants[param];
		if (entry.second.size() < first + count)
			entry.second.resize(first + count);
		std::memcpy(entry.second.data() + first, values, count * sizeof(uint32_t));
		entry.first = 0;
	}

	void after_bind_pipeline(command_list *cmd);

	void on_bind_pipeline(command_list *cmd, pipeline_stage stages, pipeline pipe)
	{
		// SetPipelineState comes with all stages set for graphics and compute alike: a pixel shader tells graphics
		const uint32_t s = static_cast<uint32_t>(stages);
		if ((s & static_cast<uint32_t>(pipeline_stage::pixel_shader)) == 0)
			return;
		if ((s & static_cast<uint32_t>(pipeline_stage::compute_shader)) != 0 && capture::pipeline_ps_hash(pipe.handle) == 0)
		{
			if (s_volumetric)
			{
				const uint32_t hash = capture::pipeline_cs_hash(pipe.handle);
				list_of(cmd).cs_hash = hash;
			}
			return;
		}
		list_of(cmd).gfx_pipe = pipe.handle;
		after_bind_pipeline(cmd);
	}

	// Where the descriptor at a register of the next draw or dispatch sits in its heap, from the bound descriptor
	// tables (find: capture::find_srv_in_tables and the like)
	using find_in_tables = bool (*)(uint64_t layout, uint32_t reg, uint32_t &param, uint32_t &offset);
	bool bound_descriptor(command_list *cmd, bool compute, find_in_tables find, uint32_t reg, descriptor_heap &heap, uint32_t &heap_offset)
	{
		const state_tracking *const state = cmd->get_private_data<state_tracking>();
		if (state == nullptr)
			return false;
		for (const auto &[stages, tables] : state->descriptor_tables)
		{
			const bool tables_compute = (static_cast<uint32_t>(stages) & static_cast<uint32_t>(shader_stage::compute)) != 0;
			if (compute ? !tables_compute : stages != shader_stage::all_graphics)
				continue;
			uint32_t param = 0, offset = 0;
			if (!find(tables.first.handle, reg, param, offset) || param >= tables.second.size() || tables.second[param].handle == 0)
				continue; // (not in these tables: perhaps in others bound for the same kind of work)
			cmd->get_device()->get_descriptor_heap_offset(tables.second[param], offset, 0, &heap, &heap_offset);
			return true;
		}
		return false;
	}

	// The texture (or buffer) of a view the next draw or dispatch reads or writes at a register
	resource bound_resource(command_list *cmd, bool compute, find_in_tables find, uint32_t reg)
	{
		device *const dev = cmd->get_device();
		descriptor_tracking *const tracker = dev->get_private_data<descriptor_tracking>();
		descriptor_heap heap = {};
		uint32_t heap_offset = 0;
		if (tracker == nullptr || !bound_descriptor(cmd, compute, find, reg, heap, heap_offset))
			return {};
		try
		{
			const resource_view view = tracker->get_resource_view(heap, heap_offset);
			return view.handle != 0 ? dev->get_resource_from_view(view) : resource {};
		}
		catch (...)
		{
			return {};
		}
	}

	// The constant buffer the next draw or dispatch reads at b<reg>, when it comes from a descriptor table
	buffer_range bound_cbv(command_list *cmd, bool compute, uint32_t reg)
	{
		descriptor_tracking *const tracker = cmd->get_device()->get_private_data<descriptor_tracking>();
		descriptor_heap heap = {};
		uint32_t heap_offset = 0;
		if (tracker == nullptr || !bound_descriptor(cmd, compute, capture::find_cbv_in_tables, reg, heap, heap_offset))
			return {};
		try
		{
			return tracker->get_buffer_range(heap, heap_offset);
		}
		catch (...)
		{
			return {};
		}
	}

	resource bound_srv_resource(command_list *cmd, uint32_t reg) { return bound_resource(cmd, false, capture::find_srv_in_tables, reg); }
	buffer_range bound_cbv_range(command_list *cmd, uint32_t reg) { return bound_cbv(cmd, false, reg); }
	buffer_range bound_compute_cbv_range(command_list *cmd, uint32_t reg) { return bound_cbv(cmd, true, reg); }
	resource bound_compute_srv_resource(command_list *cmd, uint32_t reg) { return bound_resource(cmd, true, capture::find_srv_in_tables, reg); }
	resource bound_compute_uav_resource(command_list *cmd, uint32_t reg) { return bound_resource(cmd, true, capture::find_uav_in_tables, reg); }
	char s_atlas_text[120] = "not seen", s_cubes_text[120] = "not seen";

	// Whether the dispatch is the game's lighting pass: one of its two shaders, or one that reads the lights at b13 and
	// their shadow atlas at t9 (Darker Nights replaces the shader; other cards may get other builds). Known per shader
	// once looked at. (Under s_lists_mutex.)
	shader_verdicts s_lighting_by_reads;

	bool is_lighting_pass(command_list *cmd, uint32_t hash)
	{
		if (hash == LIGHTING_CS_HASH || hash == LIGHTING_RASTER_CS_HASH)
			return true;
		if (hash == 0)
			return false;
		if (bool known = false; s_lighting_by_reads.settled(hash, known))
			return known;
		const buffer_range lights = bound_compute_cbv_range(cmd, 13);
		const resource atlas = bound_compute_srv_resource(cmd, 9);
		if (lights.buffer.handle == 0 || atlas.handle == 0)
		{
			s_lighting_by_reads.unsettled(hash);
			return false;
		}
		const resource_desc d = cmd->get_device()->get_resource_desc(atlas);
		const bool lighting = lights.size >= uint64_t(volumetric::DUMP_ROWS) * 16 && lights.size <= 65536 &&
			d.type == resource_type::texture_2d && d.texture.depth_or_layers == 1 && d.texture.width >= 1024 &&
			(d.texture.format == format::r16_float || d.texture.format == format::r16_typeless);
		s_lighting_by_reads.settle(hash, lighting);
		if (lighting)
		{
			char text[120];
			std::snprintf(text, sizeof(text), "TrueVolumetricLight: the game's lighting pass found by what it reads: compute shader %08X", hash);
			reshade::log::message(reshade::log::level::info, text);
		}
		return lighting;
	}

	// The game's terrain shadows, written by this shader at u0: five levels of 1024x1024 16-bit heights around the
	// camera (mountains are not in the sun's cascades: the light shone through them). Read as its shadow pass reads
	// them (pixel shader 4A7A44D6).
	constexpr uint32_t TERRAIN_SHADOWS_CS_HASH = 0x146B747C;
	char s_terrain_text[120] = "not seen";

	// The pass that writes the terrain's shadows: by its hash, else by what it writes at u0 (game patch 5.02 rebuilt the
	// game's shaders, the hash no longer matched, and the light shone through mountains again). In a 5.01 frame no other
	// compute shader wrote such a texture. Each shader is judged once its u0 can be read (up to UNSETTLED_LOOKS looks
	// without: judged at the first look, before its u0 was known, a shader was "no" for the whole session) (under
	// s_lists_mutex).
	shader_verdicts s_terrain_by_writes;

	bool is_terrain_pass(command_list *cmd, uint32_t cs_hash)
	{
		if (cs_hash == TERRAIN_SHADOWS_CS_HASH)
			return true;
		if (bool known = false; s_terrain_by_writes.settled(cs_hash, known))
			return known;
		const resource u0 = bound_compute_uav_resource(cmd, 0);
		if (u0.handle == 0)
		{
			s_terrain_by_writes.unsettled(cs_hash);
			return false;
		}
		const resource_desc d = cmd->get_device()->get_resource_desc(u0);
		const bool terrain = d.type == resource_type::texture_2d && d.texture.width == 1024 && d.texture.height == 1024 && d.texture.depth_or_layers == 5 &&
			(d.texture.format == format::r16_unorm || d.texture.format == format::r16_typeless);
		s_terrain_by_writes.settle(cs_hash, terrain);
		if (terrain)
		{
			char text[160];
			std::snprintf(text, sizeof(text), "TrueVolumetricLight: the terrain's shadows found by what they write: compute shader %08X", cs_hash);
			reshade::log::message(reshade::log::level::info, text);
		}
		return terrain;
	}

	// The lighting pass (its lights, their shadows, and in b13 where the terrain's shadows lie) and the pass that
	// writes the terrain's shadows
	bool on_dispatch(command_list *cmd, uint32_t, uint32_t, uint32_t)
	{
		if (!s_volumetric && s_lights_dump.load() == 0)
			return false;
		const list_data *const ld = find_list(cmd);
		if (ld == nullptr || ld->cs_hash == 0)
			return false;
		const uint32_t cs_hash = ld->cs_hash;
		std::lock_guard<cpu_timing::counted_mutex> lock(s_lists_mutex);
		if (is_terrain_pass(cmd, cs_hash))
		{
			const resource terrain = bound_compute_uav_resource(cmd, 0);
			if (terrain.handle != 0 && terrain.handle != s_terrain.load())
			{
				s_terrain = terrain.handle;
				const resource_desc d = cmd->get_device()->get_resource_desc(terrain);
				std::snprintf(s_terrain_text, sizeof(s_terrain_text), "%ux%u, %u level(s), format %u", d.texture.width, d.texture.height,
					d.texture.depth_or_layers, static_cast<unsigned>(d.texture.format));
			}
			return false;
		}
		if (!is_lighting_pass(cmd, cs_hash))
			return false;
		const buffer_range range = bound_compute_cbv_range(cmd, 13);
		// Only a buffer holding every row our shaders read: a root constant buffer is not bounds-checked, and past a
		// smaller one's end the GPU faults (another add-on may bind something else there)
		constexpr uint64_t needed = uint64_t(volumetric::DUMP_ROWS) * 16;
		const uint64_t buffer_size = range.buffer.handle != 0 ? cmd->get_device()->get_resource_desc(range.buffer).buffer.size : 0;
		const bool fits = range.size >= needed && range.offset < buffer_size && buffer_size - range.offset >= needed;
		static bool s_logged_misfit = false;
		if (range.buffer.handle != 0 && !fits && !s_logged_misfit)
		{
			s_logged_misfit = true;
			char text[200];
			std::snprintf(text, sizeof(text), "TrueVolumetricLight: the lighting pass's b13 is not the game's list of lights (%llu bytes at %llu of %llu): no fire glow",
				static_cast<unsigned long long>(range.size), static_cast<unsigned long long>(range.offset), static_cast<unsigned long long>(buffer_size));
			reshade::log::message(reshade::log::level::warning, text);
		}
		if (range.buffer.handle != 0 && fits)
		{
			s_lights_range = range;
			s_lights_range_frame = game_frame();
		}
		// The shadow atlas of the lights, beside them (one 2D texture; render() checks its format)
		const resource atlas = bound_compute_srv_resource(cmd, 9);
		if (atlas.handle != 0 && atlas.handle != s_atlas.load())
		{
			s_atlas = atlas.handle;
			const resource_desc d = cmd->get_device()->get_resource_desc(atlas);
			std::snprintf(s_atlas_text, sizeof(s_atlas_text), "%ux%u, %u layer(s), format %u", d.texture.width, d.texture.height,
				d.texture.depth_or_layers, static_cast<unsigned>(d.texture.format));
		}
		const resource cubes = bound_compute_srv_resource(cmd, 10);
		if (cubes.handle != 0 && cubes.handle != s_cubes.load())
		{
			s_cubes = cubes.handle;
			const resource_desc d = cmd->get_device()->get_resource_desc(cubes);
			std::snprintf(s_cubes_text, sizeof(s_cubes_text), "%ux%u, %u layer(s), format %u", d.texture.width, d.texture.height,
				d.texture.depth_or_layers, static_cast<unsigned>(d.texture.format));
		}
		return false;
	}

	void before_tone_mapper(command_list *cmd, list_data &ld);

	void on_targets(command_list *cmd, uint32_t count, const resource_view *rtvs, resource_view dsv)
	{
		device *const dev = cmd->get_device();
		int cascade = -1;
		bool main = false;
		if (dsv.handle != 0)
		{
			const resource ds = dev->get_resource_from_view(dsv);
			const resource_desc dd = dev->get_resource_desc(ds);
			if (is_csm(dd))
			{
				s_csm = ds.handle;
				cascade = static_cast<int>(dev->get_resource_view_desc(dsv).texture.first_layer);
			}
			else if (count >= 4 && rtvs[0].handle != 0)
			{
				// The G-buffer pass: four or more targets of the depth's size, with a 32-bit float depth (passes of the
				// same shape with 16 or 24-bit depth are not it). No size filter: keeping the largest held on to the
				// loading screen's depth after travel, and DLSS Performance at 1080p renders 960 wide.
				const resource_desc rd = dev->get_resource_desc(dev->get_resource_from_view(rtvs[0]));
				const format depth_format = volumetric::depth_read_format(dd.texture.format);
				if (rd.texture.width == dd.texture.width && rd.texture.height == dd.texture.height && dd.texture.depth_or_layers == 1 &&
					(depth_format == format::r32_float || depth_format == format::r32_float_x8_uint))
				{
					if (const uint64_t was = s_depth.exchange(ds.handle); was != ds.handle)
					{
						// (logged, the first 48; a load or photo mode changes it now and then, more than one a frame is
						// two passes taken for the G-buffer pass in turn)
						// (counted for Details only from one live depth to another: after a load the old one is gone)
						static std::atomic<uint32_t> s_depth_logs { 0 };
						if (was != 0)
							s_depth_switches++;
						s_scene_strict_until = GetTickCount64() + SCENE_STRICT_MS;
						const uint32_t n = ++s_depth_logs;
						if (n <= 48)
						{
							char text[256];
							std::snprintf(text, sizeof(text), "TrueVolumetricLight: the scene's depth is now %llX, %ux%u format %u (a pass with %u targets, the first %ux%u format %u; was %llX; change %u, present %llu)",
								static_cast<unsigned long long>(ds.handle), dd.texture.width, dd.texture.height, static_cast<unsigned>(dd.texture.format), count,
								rd.texture.width, rd.texture.height, static_cast<unsigned>(rd.texture.format), static_cast<unsigned long long>(was), n,
								static_cast<unsigned long long>(s_frame.load()));
							reshade::log::message(n <= 2 || was == 0 ? reshade::log::level::info : reshade::log::level::warning, text);
						}
					}
					main = true;
				}
			}
		}
		list_data &ld = list_of(cmd);
		// The tone mapper's render target: the light goes in at its bind (see s_post_rt)
		ld.rt0 = s_volumetric && count != 0 && rtvs[0].handle != 0 ? dev->get_resource_from_view(rtvs[0]).handle : 0;
		if (ld.rt0 != 0 && ld.rt0 == s_post_rt.load())
		{
			ld.post_rt_binds++;
			before_tone_mapper(cmd, ld);
		}
		ld.want_cascade = cascade < 4 ? cascade : -1;
		ld.cascade_tries = 0;
		ld.want_main = main; // (left set, a later pass's constants were read as the main view's)
		ld.main_tries = 0;
	}

	void on_bind_render_targets(command_list *cmd, uint32_t count, const resource_view *rtvs, resource_view dsv)
	{
		on_targets(cmd, count, rtvs, dsv);
	}

	bool on_begin_render_pass(command_list *cmd, uint32_t count, const render_pass_render_target_desc *rts, const render_pass_depth_stencil_desc *ds, render_pass_flags)
	{
		std::vector<resource_view> views(count);
		for (uint32_t i = 0; i < count; ++i)
			views[i] = rts[i].view;
		on_targets(cmd, count, views.data(), ds != nullptr ? ds->view : resource_view { 0 });
		return false;
	}

	void read_constants(command_list *cmd, list_data &ld);

	// With the post-processing draw not seen for a while, each pixel shader reading a large RGBA16F t0 is logged once
	// as a PostShader candidate (under s_lists_mutex)
	void log_post_candidate(command_list *cmd, uint32_t ps)
	{
		static std::unordered_map<uint32_t, bool> checked;
		if (checked.size() > 4096 || !checked.emplace(ps, true).second)
			return;
		const resource image = bound_srv_resource(cmd, 0);
		if (image.handle == 0)
			return;
		const resource_desc d = cmd->get_device()->get_resource_desc(image);
		if (d.type != resource_type::texture_2d || d.texture.width < 1024 ||
			(d.texture.format != format::r16g16b16a16_float && d.texture.format != format::r16g16b16a16_typeless))
			return;
		char text[200];
		std::snprintf(text, sizeof(text), "TrueVolumetricLight: post-processing draw (pixel shader %08X) not seen; a candidate: pixel shader %08X reads a %ux%u RGBA16F image",
			s_post_hash, ps, d.texture.width, d.texture.height);
		reshade::log::message(reshade::log::level::warning, text);
	}

	bool is_post_by_inputs(command_list *cmd, uint32_t ps)
	{
		if (bool known = false; s_post_by_inputs.settled(ps, known))
			return known;
		device *const dev = cmd->get_device();
		const resource image = bound_srv_resource(cmd, 0);
		if (image.handle == 0)
		{
			s_post_by_inputs.unsettled(ps);
			return false;
		}
		const resource_desc d = dev->get_resource_desc(image);
		bool post = false;
		if (d.type == resource_type::texture_2d && d.texture.width >= 1024 &&
			(d.texture.format == format::r16g16b16a16_float || d.texture.format == format::r16g16b16a16_typeless))
		{
			const resource exposure = bound_srv_resource(cmd, 1);
			if (exposure.handle == 0)
			{
				s_post_by_inputs.unsettled(ps);
				return false;
			}
			const resource_desc e = dev->get_resource_desc(exposure);
			post = e.type == resource_type::texture_2d && e.texture.width == 1 && e.texture.height == 1;
		}
		s_post_by_inputs.settle(ps, post);
		if (post)
		{
			char text[160];
			std::snprintf(text, sizeof(text), "TrueVolumetricLight: post-processing draw found by its inputs: pixel shader %08X", ps);
			reshade::log::message(reshade::log::level::info, text);
		}
		return post;
	}

	// A resource's state where the light goes in: after this list's last barrier on it ('L'), else after the last
	// executed one ('E'), else as assumed ('A') (under s_lists_mutex)
	void find_state(const list_data &ld, uint64_t handle, resource_usage &state, char &from)
	{
		if (const auto st = ld.last_state.find(handle); st != ld.last_state.end())
			state = st->second, from = 'L';
		else if (const auto gs = s_states.find(handle); gs != s_states.end())
			state = gs->second, from = 'E';
	}

	bool draw_replayed(uint32_t ps);

	// What the light needs from the list to go into the image (under s_lists_mutex)
	void prepare_injection(command_list *cmd, list_data &ld, resource target, inject_info &inject)
	{
		ld.injected = true;
		ld.injected_target = target.handle;
		inject.target = target;
		find_state(ld, target.handle, inject.target_state, inject.state_from[0]);
		const char *const state_from = inject.state_from[0] == 'L' ? "this list's barriers" : inject.state_from[0] == 'E' ? "the last executed barrier" : "assumed";
		// Each change of the image the light goes into, in ReShade.log (the first 32): with FSR on AMD it alternated
		// between two sizes and the GPU hung at the switch
		static uint64_t s_logged_target = 0;
		static int s_target_logs = 0;
		if (target.handle != s_logged_target && s_target_logs < 32)
		{
			s_logged_target = target.handle;
			s_target_logs++;
			const resource_desc d = cmd->get_device()->get_resource_desc(target);
			char text[256];
			std::snprintf(text, sizeof(text), "TrueVolumetricLight: light goes into %ux%u format %u (pixel shader %08X), its state 0x%X from %s, image flags 0x%X",
				d.texture.width, d.texture.height, static_cast<unsigned>(d.texture.format), capture::pipeline_ps_hash(ld.gfx_pipe),
				static_cast<unsigned>(inject.target_state), state_from, static_cast<unsigned>(d.flags));
			reshade::log::message(reshade::log::level::info, text);
		}
		find_state(ld, s_csm.load(), inject.csm_state, inject.state_from[1]);
		find_state(ld, s_atlas.load(), inject.atlas_state, inject.state_from[2]);
		find_state(ld, s_cubes.load(), inject.cubes_state, inject.state_from[3]);
		find_state(ld, s_terrain.load(), inject.terrain_state, inject.state_from[4]);
		inject.gfx_pipe = ld.gfx_pipe;
		inject.gfx_layout = ld.gfx_layout;
		inject.rebind_graphics = !draw_replayed(capture::pipeline_ps_hash(ld.gfx_pipe));
		inject.cs_layout = ld.cs_layout;
		inject.cs_push.assign(ld.cs_push.begin(), ld.cs_push.end());
		inject.cs_constants.assign(ld.cs_constants.begin(), ld.cs_constants.end());
		if (s_follow_weather)
		{
			// b12 as bound for this draw, or else for this frame's G-buffer pass (the same buffer all frame)
			inject.globals = bound_cbv_range(cmd, 12);
			s_globals_source = "the post-processing draw";
			// (this frame's or the last one's: the buffer is the game's ring of constants, which older frames' parts of
			// are written over)
			if (inject.globals.buffer.handle == 0 && s_gbuffer_globals_frame != 0 && game_frame() - s_gbuffer_globals_frame <= 2)
			{
				inject.globals = s_gbuffer_globals;
				s_globals_source = "the G-buffer pass";
			}
			if (inject.globals.buffer.handle == 0)
				s_globals_source = "not bound at the post-processing draw or the G-buffer pass";
		}
	}

	bool replaying_addon_loaded();

	// Whether this post-processing draw is replayed by such an add-on. RenoDX swaps the tone mapper for its own, so the
	// game's own shader means nothing replays it, whatever add-ons are loaded: other add-ons are named renodx-* too
	// (Path Traced Hair), and going in at the pipeline's bind with those crashed NVIDIA's driver at every load.
	bool draw_replayed(uint32_t ps)
	{
		return ps != POST_PS_HASH && replaying_addon_loaded();
	}

	void before_draw(command_list *cmd)
	{
		inject_info inject;
		bool do_inject = false;
		{
			list_data *const found = find_list(cmd);
			if (found == nullptr)
				return;
			list_data &ld = *found;
			if (ld.gfx_pipe != 0 && ld.gfx_pipe == ld.plain_pipe && !ld.want_main && ld.want_cascade < 0)
				return;
			std::lock_guard<cpu_timing::counted_mutex> lock(s_lists_mutex);
			// The frame is told by its main view: the game may record the next frame before this one is presented
			const uint32_t ps = ld.gfx_pipe != 0 ? capture::pipeline_ps_hash(ld.gfx_pipe) : 0;
			const bool post = ps != 0 && (ps == s_post_hash || ps == POST_PS_HASH || is_post_by_inputs(cmd, ps));
			if (post)
			{
				ld.has_post = true;
				s_post_used = ps;
				s_post_seen_frame = s_frame.load();
			}
			else if (s_volumetric && ps != 0 && s_frame.load() - s_post_seen_frame.load() > 300)
				log_post_candidate(cmd, ps);
			else if (bool known = false; ps == 0 || (ps != s_post_hash && ps != POST_PS_HASH && s_post_by_inputs.settled(ps, known) && !known))
				ld.plain_pipe = ld.gfx_pipe;
			if (post && s_volumetric && ld.light_on)
			{
				const resource target = bound_srv_resource(cmd, 0);
				if (target.handle == s_last_target)
					s_target_stable = std::min(s_target_stable + 1, 1000u);
				else
				{
					s_last_target = target.handle;
					s_last_image = target.handle;
					s_target_stable = 0;
					s_target_changes++;
				}
				if (ld.post_drawn)
					s_counts.repeated++;
				else
				{
					// The tone mapper's render target, and which bind of it in this list this draw came after
					if (ld.rt0 != 0 && ld.rt0 == s_post_rt.load() && ld.post_rt_binds == s_post_rt_bind)
						s_rt_stable = std::min(s_rt_stable + 1, 1000u);
					else
					{
						// (a new target: its binds were not counted in this list, so the first is guessed and corrected
						// the next frame)
						const bool same_rt = ld.rt0 != 0 && ld.rt0 == s_post_rt.load();
						s_post_rt = ld.rt0;
						s_post_rt_bind = same_rt ? ld.post_rt_binds : 1u;
						s_rt_stable = 0;
					}
					if (ld.injected && ld.injected_early)
						s_light_early++;
					else
						s_light_at_draw++;
				}
				ld.post_drawn = true;
				// Not yet in, or put in at the pipeline's bind into another image. Not again with an add-on that
				// replays this draw (RenoDX): it has read the image already, and a second light would blend with the
				// first one's history.
				if (!ld.injected || (ld.injected_target != target.handle && !draw_replayed(ps)))
				{
					if (ld.injected)
						s_counts.second_image++;
					prepare_injection(cmd, ld, target, inject);
					do_inject = true;
				}
			}
			if (!do_inject)
				read_constants(cmd, ld);
		}
		if (do_inject)
			inject_light(cmd, inject);
	}

	// Whether an add-on that replays the game's draws inside its own draw event is loaded (RenoDX's tone mapper):
	// ReShade calls it before us, so at the draw the image is already read
	bool replaying_addon_loaded()
	{
		static int loaded = -1;
		if (loaded >= 0)
			return loaded != 0;
		loaded = 0;
		for (const HMODULE module : loaded_modules())
			if (_wcsnicmp(module_name(module).c_str(), L"renodx", 6) == 0)
				loaded = 1;
		if (loaded)
			reshade::log::message(reshade::log::level::info, "TrueVolumetricLight: RenoDX found: the light goes in when the post-processing draw's pipeline is bound");
		return loaded != 0;
	}

	// With such an add-on the light goes in at the pipeline's bind, into the image the draw read the frames before
	// (checked again at the draw)
	void after_bind_pipeline(command_list *cmd)
	{
		inject_info inject;
		{
			list_data *const found = find_list(cmd);
			if (found == nullptr || !s_volumetric || !found->light_on || found->injected)
				return;
			list_data &ld = *found;
			std::lock_guard<cpu_timing::counted_mutex> lock(s_lists_mutex);
			if (s_last_target == 0 || s_target_stable < 8)
				return;
			const uint32_t ps = capture::pipeline_ps_hash(ld.gfx_pipe);
			if (ps == 0 || !(ps == s_post_hash || ps == POST_PS_HASH || s_post_by_inputs.is(ps)))
				return;
			if (!draw_replayed(ps))
				return;
			// Only with the image's state known: the game may have moved on to another image (a load, FSR or DLSS
			// starting over), and an assumed state put a wrong barrier on it
			resource_usage known_state = resource_usage::undefined;
			char from = 'A';
			find_state(ld, s_last_target, known_state, from);
			if (from == 'A')
				return;
			prepare_injection(cmd, ld, resource { s_last_target }, inject);
		}
		inject_light(cmd, inject);
	}

	// The light at the bind of the tone mapper's render target, before its pipeline is bound (see s_post_rt): at the
	// bind that came right before the draw the frames before, into the image the draw read then, with its state known
	// (as at the pipeline's bind above). The game's depth copy and DLSS are done by then.
	void before_tone_mapper(command_list *cmd, list_data &ld)
	{
		inject_info inject;
		{
			std::lock_guard<cpu_timing::counted_mutex> lock(s_lists_mutex);
			if (!s_before_tone_bind || !ld.light_on || ld.injected || ld.post_drawn)
				return;
			if (s_rt_stable < EARLY_STABLE || ld.post_rt_binds != s_post_rt_bind || s_last_target == 0 || s_target_stable < EARLY_STABLE)
				return;
			resource_usage known_state = resource_usage::undefined;
			char from = 'A';
			find_state(ld, s_last_target, known_state, from);
			if (from == 'A')
				return;
			prepare_injection(cmd, ld, resource { s_last_target }, inject);
			ld.injected_early = true;
			// b12 as the G-buffer pass had it: what is bound now is the last draw's
			if (s_follow_weather && s_gbuffer_globals_frame != 0 && game_frame() - s_gbuffer_globals_frame <= 2)
			{
				inject.globals = s_gbuffer_globals;
				s_globals_source = "the G-buffer pass";
			}
		}
		if (!s_light_was_early.exchange(true))
			reshade::log::message(reshade::log::level::info, "TrueVolumetricLight: the light goes in at the tone mapper's render target bind, before its pipeline is bound");
		inject_light(cmd, inject);
	}

	// Reads the per-frame, main view and cascade constants at the draws marked for it (under the lists' lock)
	void read_constants(command_list *cmd, list_data &ld)
	{
		if (!ld.want_main && ld.want_cascade < 0)
			return;

		device *const dev = cmd->get_device();
		if (ld.want_cascade >= 0)
		{
			// At the cascade's first draw with b1 set to something like its matrix (up to CASCADE_TRIES draws): with only
			// one draw tried, a pass whose first draw had none kept last frame's matrix for this frame's shadow map, and
			// the shafts jumped aside for a frame
			constexpr uint8_t CASCADE_TRIES = 8;
			float rows[4][4];
			if (read_rows(dev, ld.root_cb[1], 4, rows) && plausible_rows(rows, 0, 3))
			{
				std::memcpy(ld.cascade_rows[ld.want_cascade], rows, sizeof(rows));
				ld.has_cascade[ld.want_cascade] = true;
				ld.want_cascade = -1;
			}
			else if (++ld.cascade_tries >= CASCADE_TRIES)
				ld.want_cascade = -1;
		}
		if (ld.want_main)
		{
			// The list's first G-buffer pass, at its first draw with b0 and b1 set (up to MAIN_TRIES draws), to what looks
			// like the camera and the sun (a root constant buffer has no size: another draw's buffer read as the view
			// would turn the light for a frame)
			constexpr uint8_t MAIN_TRIES = 8;
			if (!ld.has_main && read_rows(dev, ld.root_cb[0], F_ROWS, ld.main_f) && read_rows(dev, ld.root_cb[1], V_ROWS, ld.main_v) &&
				plausible_rows(ld.main_v, 45, 3) && finite_rows(ld.main_v, 36, 1) && finite_rows(ld.main_v, 48, 1) && finite_rows(ld.main_f, 9, 2))
			{
				if (s_follow_weather)
				{
					const buffer_range globals = bound_cbv_range(cmd, 12);
					if (globals.buffer.handle != 0) // (not bound in this list: the one found before is kept)
					{
						s_gbuffer_globals = globals;
						s_gbuffer_globals_frame = game_frame();
						// (logged where it cannot be read whole, the first few times: the game's fog was not read on
						// patch 5.02)
						static int s_globals_logs = 0;
						const uint64_t buffer_size = dev->get_resource_desc(globals.buffer).buffer.size;
						s_wind_row = globals.offset + uint64_t(G_ROWS) * 16 > buffer_size ? WIND_ROW_502 : WIND_ROW_501;
						if (globals.offset + uint64_t(G_ROWS) * 16 > buffer_size && s_globals_logs < 1)
						{
							s_globals_logs++;
							char text[200];
							std::snprintf(text, sizeof(text), "TrueVolumetricLight: the G-buffer pass's b12 is %llu bytes at %llu of a %llu-byte buffer: less than 5.01's %u (patch 5.02): the rows past it read as 0",
								static_cast<unsigned long long>(globals.size), static_cast<unsigned long long>(globals.offset), static_cast<unsigned long long>(buffer_size), G_ROWS * 16);
							reshade::log::message(reshade::log::level::info, text);
						}
					}
				}
				std::memcpy(ld.main_viewport, ld.viewport, sizeof(ld.viewport));
				ld.has_main = true;
			}
			if (ld.has_main || ++ld.main_tries >= MAIN_TRIES)
				ld.want_main = false;
		}
	}

	void on_bind_viewports(command_list *cmd, uint32_t first, uint32_t count, const viewport *viewports)
	{
		if (first != 0 || count == 0 || viewports == nullptr)
			return;
		list_data &ld = list_of(cmd);
		ld.viewport[0] = viewports[0].x;
		ld.viewport[1] = viewports[0].y;
		ld.viewport[2] = viewports[0].width;
		ld.viewport[3] = viewports[0].height;
	}

	bool on_draw(command_list *cmd, uint32_t, uint32_t, uint32_t, uint32_t)
	{
		before_draw(cmd);
		return false;
	}

	bool on_draw_indexed(command_list *cmd, uint32_t, uint32_t, uint32_t, int32_t, uint32_t)
	{
		before_draw(cmd);
		return false;
	}

	void on_barrier(command_list *cmd, uint32_t count, const resource *resources, const resource_usage *old_states, const resource_usage *new_states)
	{
		const uint64_t csm = s_csm.load(), depth = s_depth.load(), atlas = s_atlas.load(), cubes = s_cubes.load(), terrain = s_terrain.load();
		const uint64_t image = s_last_image.load(); // (the image the light last went into: put in from another list, it was assumed)
		list_data &ld = list_of(cmd);
		for (uint32_t i = 0; i < count; ++i)
		{
			if (resources[i].handle == 0)
				continue;
			// An aliasing barrier (ReShade gives it as undefined to general) leaves the resource in the state it had:
			// taken as a new state, the light's own barrier started from one the resource was never in
			if (old_states[i] == resource_usage::undefined && new_states[i] == resource_usage::general)
				continue;
			if (ld.light_on)
				ld.last_state[resources[i].handle] = new_states[i];
			if (resources[i].handle == csm || resources[i].handle == depth || resources[i].handle == atlas || resources[i].handle == cubes ||
				resources[i].handle == terrain || resources[i].handle == image)
				ld.barriers.emplace_back(resources[i].handle, new_states[i]);
		}
	}

	void on_execute(command_queue *queue, command_list *cmd)
	{
		bool has_main = false, has_post = false, has_light = false, has_cascade[4] = {};
		float main_f[F_ROWS][4], main_v[V_ROWS][4], main_viewport[4], cascade_rows[4][4][4];
		uint64_t light_cb_offset = 0;
		volumetric::constants c;
		{
			list_data *const found = find_list(cmd);
			if (found == nullptr)
				return;
			list_data &ld = *found;
			if (!ld.barriers.empty())
			{
				std::lock_guard<cpu_timing::counted_mutex> lock(s_lists_mutex);
				for (const auto &b : ld.barriers)
					s_states[b.first] = b.second;
			}
			ld.barriers.clear();
			if ((has_main = ld.has_main) != false)
			{
				std::memcpy(main_f, ld.main_f, sizeof(main_f));
				std::memcpy(main_v, ld.main_v, sizeof(main_v));
				std::memcpy(main_viewport, ld.main_viewport, sizeof(main_viewport));
				ld.has_main = false;
			}
			for (int k = 0; k < 4; ++k)
				if ((has_cascade[k] = ld.has_cascade[k]) != false)
				{
					std::memcpy(cascade_rows[k], ld.cascade_rows[k], sizeof(cascade_rows[k]));
					ld.has_cascade[k] = false;
				}
			has_post = ld.has_post;
			ld.has_post = false;
			if ((has_light = ld.has_light) != false)
			{
				light_cb_offset = ld.light_cb_offset;
				c = ld.light_constants;
				ld.has_light = false;
			}
		}

		// In the frame's order now: the cascades as drawn, the main view from the frame's first G-buffer pass
		{
			std::lock_guard<std::mutex> lock(s_data_mutex);
			const uint64_t now = s_frame.load();
			for (int k = 0; k < 4; ++k)
				if (has_cascade[k])
				{
					if (std::memcmp(s_data.cascade[k], cascade_rows[k], sizeof(cascade_rows[k])) != 0)
						s_counts.cascade_changes[k]++;
					std::memcpy(s_data.cascade[k], cascade_rows[k], sizeof(cascade_rows[k]));
					s_data.cascade_frame[k] = now;
				}
			if (has_main && s_want_main_view.exchange(false))
			{
				if (std::memcmp(&s_data.v[45], &main_v[45], sizeof(float) * 16) != 0)
					s_counts.view_changes++;
				if (std::memcmp(s_data.f[9], main_f[9], sizeof(float) * 3) != 0)
					s_counts.sun_changes++;
				std::memcpy(s_data.f, main_f, sizeof(main_f));
				std::memcpy(s_data.v, main_v, sizeof(main_v));
				std::memcpy(s_data.viewport, main_viewport, sizeof(main_viewport));
				s_data.view_frame = now;
				s_data.view_number++;
				s_counts.gbuffer++;
			}
			else if (has_main)
				s_counts.gbuffer_more++;
		}

		// The light recorded into this list gets this frame's camera, sun and cascades
		if (has_light)
		{
			frame_data data;
			{
				std::lock_guard<std::mutex> lock(s_data_mutex);
				data = s_data;
			}
			if (fill_frame_constants(c, data))
				volumetric::write_constants(queue->get_device(), light_cb_offset, c);
		}
		if (has_cascade[0])
			s_cascade_since_post = true;
		if (has_post)
		{
			s_game_frame++;
			s_game_frame_present = s_frame.load();
			s_want_main_view = true;
			s_posts_without_cascade = s_cascade_since_post.exchange(false) ? 0 : std::min(s_posts_without_cascade.load() + 1, 1000u);
		}
	}

	void on_reset(command_list *cmd)
	{
		list_data &ld = list_of(cmd);
		ld = list_data();
		ld.light_on = s_volumetric;
	}

	void on_destroy_command_list(command_list *cmd)
	{
		delete find_list(cmd);
		cmd->set_private_data(s_list_key, 0);
	}

	// Copies replaced while frames may still read them (the depth's size changes after loads and photo mode): destroyed
	// 16 presents later and no sooner than a second (with frame generation 16 presents are only a few of the game's
	// frames) (under s_copy_mutex)
	struct retired_copy
	{
		uint64_t frame, time;
		resource res;
		resource_view view;
	};
	std::vector<retired_copy> s_retired_copies;

	void retire_copy(resource &res, resource_view &view)
	{
		if (res.handle != 0 || view.handle != 0)
			s_retired_copies.push_back({ s_frame.load(), GetTickCount64(), res, view });
		res = {};
		view = {};
	}

	// The game destroyed a resource: forget it if it was one we watch (a new one can come at the same address). The
	// lights' and globals' buffers too: read after a loading screen, a freed one likely crashed AMD cards on fast
	// travel from 0.1.11. And its last barrier's state, which a new resource there would inherit.
	void on_destroy_resource(device *, resource res)
	{
		// (for DRED's report: which of the game's resources the light uses it was)
		const char *what = !dred::enabled() || res.handle == 0 ? nullptr : res.handle == s_csm.load() ? "the shadow map" :
			res.handle == s_depth.load() ? "the depth" : res.handle == s_atlas.load() ? "the atlas" : res.handle == s_cubes.load() ? "the cubes" :
			res.handle == s_terrain.load() ? "the terrain's shadows" : nullptr;
		uint64_t handle = res.handle;
		s_csm.compare_exchange_strong(handle, 0);
		handle = res.handle;
		s_depth.compare_exchange_strong(handle, 0);
		handle = res.handle;
		s_atlas.compare_exchange_strong(handle, 0);
		handle = res.handle;
		s_cubes.compare_exchange_strong(handle, 0);
		handle = res.handle;
		s_terrain.compare_exchange_strong(handle, 0);
		{
			std::lock_guard<cpu_timing::counted_mutex> lock(s_lists_mutex);
			if (dred::enabled() && res.handle != 0 && what == nullptr)
				what = res.handle == s_last_target ? "the image the light goes into" : res.handle == s_lights_range.buffer.handle ? "the lights' buffer" :
					res.handle == s_gbuffer_globals.buffer.handle ? "the global constants' buffer" : nullptr;
			if (what != nullptr)
				dred::note("the game destroyed %s (%llX)", what, res.handle);
			if (s_last_target == res.handle)
			{
				s_last_target = 0;
				s_target_stable = 0;
			}
			if (s_lights_range.buffer.handle == res.handle)
			{
				s_lights_range = {};
				s_lights_range_frame = 0;
			}
			if (s_gbuffer_globals.buffer.handle == res.handle)
			{
				s_gbuffer_globals = {};
				s_gbuffer_globals_frame = 0;
			}
			s_states.erase(res.handle);
		}
		volumetric::resource_destroyed(res.handle);
	}

	void on_present(command_queue *queue, swapchain *, const rect *, const rect *, uint32_t, const rect *)
	{
		s_frame++;
		s_counts.presents++;
		if (s_frame.load() - s_game_frame_present.load() >= 6)
		{
			s_game_frame++;
			s_game_frame_present = s_frame.load();
		}
		const uint64_t time = GetTickCount64();
		if (time - s_counts_time >= 1000)
		{
			char changes[160];
			const uint32_t cuts_now = s_counts.cuts.exchange(0);
			std::snprintf(changes, sizeof(changes), "Matrix changes: camera %u (cuts %u), sun %u (fog's sun %u), cascades %u %u %u %u",
				s_counts.view_changes.exchange(0), cuts_now, s_counts.sun_changes.exchange(0), s_counts.fog_sun_changes.exchange(0), s_counts.cascade_changes[0].exchange(0),
				s_counts.cascade_changes[1].exchange(0), s_counts.cascade_changes[2].exchange(0), s_counts.cascade_changes[3].exchange(0));
			std::snprintf(s_changes_text, sizeof(s_changes_text), "%s", changes);
			s_early_second = s_light_early.exchange(0);
			s_at_draw_second = s_light_at_draw.exchange(0);
			const uint32_t presents = s_counts.presents.exchange(0), rendered = s_counts.rendered.exchange(0);
			s_presents_per_light = rendered != 0 ? static_cast<float>(presents) / static_cast<float>(rendered) : 0.0f;
			const uint32_t repeated = s_counts.repeated.exchange(0), second_image = s_counts.second_image.exchange(0), no_depth = s_counts.no_depth.exchange(0),
				stale_depth = s_counts.stale_depth.exchange(0), no_data = s_counts.no_data.exchange(0), no_shadows = s_counts.no_shadows.exchange(0),
				image_changes = s_target_changes.exchange(0);
			std::snprintf(s_counts_text, sizeof(s_counts_text),
				"Last second: %u presents, light rendered %u times, second post-processing draws %u (lit a second image %u), waited for the depth %u, older depth %u, no data %u, no sun shadows %u; image changes %u; G-buffer passes: camera read %u, more of the frame %u",
				presents, rendered, repeated, second_image, no_depth, stale_depth, no_data, no_shadows, image_changes,
				s_counts.gbuffer.exchange(0), s_counts.gbuffer_more.exchange(0));
			// The same summed since the start, for flicker that comes and goes: a report copied after it was seen
			// tells whether the light was left out of frames, lost last frame's light, or switched indoors and out
			trouble_totals &t = s_trouble;
			const uint32_t no_history = s_counts.no_history.exchange(0), flips = s_indoor_flips.exchange(0), not_usable = s_counts.not_usable.exchange(0);
			t.not_usable += not_usable;
			t.no_depth += no_depth;
			t.no_data += no_data;
			t.no_shadows += no_shadows;
			t.second_draws += repeated;
			t.image_changes += image_changes;
			t.no_history += no_history;
			t.indoor_flips += flips;
			t.cuts += cuts_now;
			if (rendered != 0 || presents != 0)
				t.seconds++;
			if (no_depth + no_data + no_shadows + not_usable + repeated + image_changes + no_history + flips != 0)
			{
				t.bad_seconds++;
				t.last_bad = time;
			}
			s_counts_time = time;
		}
		{
			std::lock_guard<std::mutex> lock(s_copy_mutex);
			device *const dev = queue->get_device();
			for (auto it = s_retired_copies.begin(); it != s_retired_copies.end();)
			{
				if (s_frame.load() - it->frame > 16 && time - it->time > 1000)
				{
					if (it->view.handle) dev->destroy_resource_view(it->view);
					if (it->res.handle) dev->destroy_resource(it->res);
					it = s_retired_copies.erase(it);
				}
				else
					++it;
			}
		}
		if (s_volumetric)
			volumetric::update(queue->get_device(), s_shader_path.c_str(), queue->get_timestamp_frequency());
	}

	// ------------------------------------------------------------------------------------------ effect

	void free_copies(device *dev)
	{
		for (int i = 0; i < 4; ++i)
		{
			if (s_csm_srv[i].handle) dev->destroy_resource_view(s_csm_srv[i]);
			if (s_csm_copy[i].handle) dev->destroy_resource(s_csm_copy[i]);
			s_csm_srv[i] = {};
			s_csm_copy[i] = {};
		}
		if (s_depth_srv.handle) dev->destroy_resource_view(s_depth_srv);
		if (s_depth_copy.handle) dev->destroy_resource(s_depth_copy);
		s_depth_srv = {};
		s_depth_copy = {};
		s_csm_desc_used = {};
		s_depth_desc_used = {};
		for (const retired_copy &r : s_retired_copies)
		{
			if (r.view.handle) dev->destroy_resource_view(r.view);
			if (r.res.handle) dev->destroy_resource(r.res);
		}
		s_retired_copies.clear();
	}

	bool same_texture(const resource_desc &a, const resource_desc &b)
	{
		return a.texture.width == b.texture.width && a.texture.height == b.texture.height && a.texture.format == b.texture.format;
	}

	// Our copies of the shadow map's four cascades (single textures, as effects cannot read texture arrays)
	bool ensure_csm_copies(device *dev, const resource_desc &csm)
	{
		if (s_csm_copy[0].handle != 0 && same_texture(csm, s_csm_desc_used))
			return true;
		for (int i = 0; i < 4; ++i)
			retire_copy(s_csm_copy[i], s_csm_srv[i]);
		s_csm_desc_used = {};

		const format typeless = volumetric::depth_typeless_format(csm.texture.format);
		if (typeless == format::unknown)
			return false;
		const resource_usage usage = resource_usage::shader_resource | resource_usage::copy_dest;
		for (int i = 0; i < 4; ++i)
		{
			if (!dev->create_resource(resource_desc(csm.texture.width, csm.texture.height, 1, 1, typeless, 1, memory_heap::default_, usage),
					nullptr, resource_usage::shader_resource, &s_csm_copy[i]) ||
				!dev->create_resource_view(s_csm_copy[i], resource_usage::shader_resource, resource_view_desc(volumetric::depth_read_format(csm.texture.format)), &s_csm_srv[i]))
				return false;
		}
		s_csm_desc_used = csm;
		return true;
	}

	bool ensure_depth_copy(device *dev, const resource_desc &depth)
	{
		if (s_depth_copy.handle != 0 && same_texture(depth, s_depth_desc_used))
			return true;
		retire_copy(s_depth_copy, s_depth_srv);
		s_depth_desc_used = {};

		// Typeless, so that it can be read: a copy from the game's depth (of the same family) goes into it all the same
		const format typeless = volumetric::depth_typeless_format(depth.texture.format);
		if (typeless == format::unknown)
			return false;
		const resource_usage usage = resource_usage::shader_resource | resource_usage::copy_dest;
		if (!dev->create_resource(resource_desc(depth.texture.width, depth.texture.height, 1, 1, typeless, 1, memory_heap::default_, usage),
				nullptr, resource_usage::shader_resource, &s_depth_copy) ||
			!dev->create_resource_view(s_depth_copy, resource_usage::shader_resource,
				resource_view_desc(volumetric::depth_read_format(depth.texture.format)), &s_depth_srv))
			return false;
		s_depth_desc_used = depth;
		char text[96];
		std::snprintf(text, sizeof(text), "TrueVolumetricLight: depth copy made for %ux%u, format %u", depth.texture.width, depth.texture.height,
			static_cast<unsigned>(depth.texture.format));
		reshade::log::message(reshade::log::level::info, text);
		dred::note("%s", text + 21);
		return true;
	}

	// The game copies its depth mid-frame (its memory is reused later, so at the end of the frame it is no longer the
	// depth): our copy is taken right there, already in the copy source state
	void copy_depth_in_game_list(command_list *cmd, resource src)
	{
		if (!(s_debug || s_volumetric) || src.handle == 0 || src.handle != s_depth.load())
			return;
		device *const dev = cmd->get_device();
		std::lock_guard<std::mutex> lock(s_copy_mutex);
		if (!ensure_depth_copy(dev, dev->get_resource_desc(src)))
			return;
		cmd->barrier(s_depth_copy, resource_usage::shader_resource, resource_usage::copy_dest);
		cmd->copy_resource(src, s_depth_copy);
		cmd->barrier(s_depth_copy, resource_usage::copy_dest, resource_usage::shader_resource);
		s_depth_copy_frame = game_frame();
	}

	bool on_copy_resource(command_list *cmd, resource src, resource)
	{
		copy_depth_in_game_list(cmd, src);
		return false;
	}

	bool on_copy_texture_region(command_list *cmd, resource src, uint32_t, const subresource_box *, resource, uint32_t, const subresource_box *, filter_mode)
	{
		copy_depth_in_game_list(cmd, src);
		return false;
	}

	void set_uniform(effect_runtime *runtime, const char *name, const float *values, size_t count)
	{
		const effect_uniform_variable var = runtime->find_uniform_variable(EFFECT, name);
		if (var.handle != 0)
			runtime->set_uniform_value_float(var, values, count);
	}

	// Everything the effects read: the cascades copied into our textures, the depth, the uniforms. False (W3VL_Params.x
	// left 0) while something is missing.
	bool prepare_inputs(effect_runtime *runtime, command_list *cmd)
	{
		float valid[4] = { 0.0f, static_cast<float>(s_debug_mode), s_bias, s_strength };
		frame_data data;
		{
			std::lock_guard<std::mutex> lock(s_data_mutex);
			data = s_data;
		}
		const resource csm = { s_csm.load() }, depth = { s_depth.load() };
		resource_usage csm_state = resource_usage::shader_resource, depth_state = resource_usage::undefined;
		{
			std::lock_guard<cpu_timing::counted_mutex> lock(s_lists_mutex);
			if (const auto it = s_states.find(csm.handle); it != s_states.end())
				csm_state = it->second;
			if (const auto it = s_states.find(depth.handle); it != s_states.end())
				depth_state = it->second;
		}

		device *const dev = runtime->get_device();
		if (data.view_frame == 0 || data.cascade_frame[0] == 0 || csm.handle == 0 || depth.handle == 0)
		{
			std::snprintf(s_effect_status, sizeof(s_effect_status), "No data yet: view %s, cascade 0 %s, shadow map %s, depth %s",
				data.view_frame ? "yes" : "no", data.cascade_frame[0] ? "yes" : "no", csm.handle ? "yes" : "no", depth.handle ? "yes" : "no");
			set_uniform(runtime, "W3VL_Params", valid, 4);
			return false;
		}
		std::lock_guard<std::mutex> copy_lock(s_copy_mutex);
		const resource_desc csm_desc = dev->get_resource_desc(csm), depth_desc = dev->get_resource_desc(depth);
		if (!ensure_csm_copies(dev, csm_desc) || !ensure_depth_copy(dev, depth_desc))
		{
			std::snprintf(s_effect_status, sizeof(s_effect_status), "Could not create the copies");
			set_uniform(runtime, "W3VL_Params", valid, 4);
			return false;
		}
		// The depth comes from the game's own copy halfway through the frame; only without one is it copied here
		const uint64_t now = s_frame.load();
		const bool depth_from_game = s_depth_copy_frame != 0 && game_frame() - s_depth_copy_frame <= 2;
		if (!depth_from_game && depth_state == resource_usage::undefined)
		{
			std::snprintf(s_effect_status, sizeof(s_effect_status), "Depth buffer state unknown yet");
			set_uniform(runtime, "W3VL_Params", valid, 4);
			return false;
		}

		// Copy the cascades (and the depth, see above) from the state the game left them in, and back
		std::vector<resource> res;
		std::vector<resource_usage> from, to;
		auto add = [&](resource r, resource_usage a, resource_usage b) { if (a != b) { res.push_back(r); from.push_back(a); to.push_back(b); } };
		add(csm, csm_state, resource_usage::copy_source);
		for (int i = 0; i < 4; ++i)
			add(s_csm_copy[i], resource_usage::shader_resource, resource_usage::copy_dest);
		if (!depth_from_game)
		{
			add(depth, depth_state, resource_usage::copy_source);
			add(s_depth_copy, resource_usage::shader_resource, resource_usage::copy_dest);
		}
		cmd->barrier(static_cast<uint32_t>(res.size()), res.data(), from.data(), to.data());
		for (uint32_t i = 0; i < 4; ++i)
			cmd->copy_texture_region(csm, i, nullptr, s_csm_copy[i], 0, nullptr);
		if (!depth_from_game)
			cmd->copy_resource(depth, s_depth_copy);
		cmd->barrier(static_cast<uint32_t>(res.size()), res.data(), to.data(), from.data());

		char semantic[32];
		for (int i = 0; i < 4; ++i)
		{
			std::snprintf(semantic, sizeof(semantic), "W3VL_CSM%d", i);
			runtime->update_texture_bindings(semantic, s_csm_srv[i], s_csm_srv[i]);
		}
		runtime->update_texture_bindings("W3VL_DEPTH", s_depth_srv, s_depth_srv);

		// Clip to camera-relative world position: inverse of the main view's camera-relative world to clip, V[45..48]
		float inv[4][4];
		if (!invert(&data.v[45], inv))
		{
			std::snprintf(s_effect_status, sizeof(s_effect_status), "Main view matrix not invertible");
			set_uniform(runtime, "W3VL_Params", valid, 4);
			return false;
		}
		float cascades[16][4];
		for (int c = 0; c < 4; ++c)
		{
			std::memcpy(cascades[c * 4], data.cascade[c], sizeof(data.cascade[c]));
			if (data.cascade_frame[c] == 0)
				cascades[c * 4 + 3][3] = 0.0f; // marks a cascade not seen yet
		}
		valid[0] = 1.0f;
		set_uniform(runtime, "W3VL_InvViewProj", &inv[0][0], 16);
		set_uniform(runtime, "W3VL_CameraPos", data.v[36], 4);
		set_uniform(runtime, "W3VL_Cascades", &cascades[0][0], 64);
		set_uniform(runtime, "W3VL_SunDir", data.f[9], 4);
		set_uniform(runtime, "W3VL_SunColor", data.f[10], 4);
		const float fog[4] = { s_density, s_height, s_anisotropy, s_intensity };
		const float march[4] = { s_max_distance, static_cast<float>(s_steps), s_extinction ? 1.0f : 0.0f, s_shafts_only ? 1.0f : 0.0f };
		set_uniform(runtime, "W3VL_Fog", fog, 4);
		set_uniform(runtime, "W3VL_March", march, 4);
		set_uniform(runtime, "W3VL_Params", valid, 4);

		std::snprintf(s_effect_status, sizeof(s_effect_status), "Running, depth %s. Data age in frames: view %llu, cascades %llu %llu %llu %llu",
			depth_from_game ? "from the game's copy" : "copied at the end of the frame",
			static_cast<unsigned long long>(now - data.view_frame),
			static_cast<unsigned long long>(data.cascade_frame[0] ? now - data.cascade_frame[0] : 0), static_cast<unsigned long long>(data.cascade_frame[1] ? now - data.cascade_frame[1] : 0),
			static_cast<unsigned long long>(data.cascade_frame[2] ? now - data.cascade_frame[2] : 0), static_cast<unsigned long long>(data.cascade_frame[3] ? now - data.cascade_frame[3] : 0));
		return true;
	}

	void on_begin_effects(effect_runtime *runtime, command_list *cmd, resource_view, resource_view)
	{
		if (runtime == s_runtime && s_debug)
			prepare_inputs(runtime, cmd);
	}

	void hdr_status(const char *text)
	{
		std::snprintf(s_hdr_status, sizeof(s_hdr_status), "%s", text);
	}

	// The medium from the game's fog (a clear day's until read), eased over about a second so weather changes, loads
	// and sliders do not jump
	medium update_medium(const frame_data &data)
	{
		static const float clear_fog[2] = { 0.00029f, 0.0297f };
		static const float clear_colors[3][4] = { { 3.86f, 5.40f, 6.82f, 0.0f }, { 1.71f, 5.86f, 9.87f, 0.0f }, { 3.72f, 10.18f, 17.40f, 0.0f } };
		bool from_game = s_follow_weather && data.has_g;
		if (from_game)
			for (int r = 39; r <= 50 && from_game; ++r)
				for (int k = 0; k < 4; ++k)
					from_game = from_game && std::isfinite(data.g[r][k]);

		const float game_density = from_game ? data.g[43][0] : clear_fog[0];
		const float game_falloff = from_game ? data.g[43][1] : clear_fog[1];
		medium target;
		// At least half a clear day's: with the game's fog at nothing (Fog Remastered's Density at 0) the air still
		// carries the light
		target.density = std::clamp(std::max(game_density, 0.00015f) * s_density_scale, 0.0f, 0.02f);
		target.height = std::clamp(s_height_scale / std::max(game_falloff, 0.002f), 2.0f, 1000.0f);
		for (int r = 0; r < 3; ++r)
			for (int k = 0; k < 3; ++k)
				target.colors[r][k] = std::clamp(from_game ? data.g[39 + r][k] : clear_colors[r][k], 0.0f, 1000.0f);
		// G[50].x (1.24 or 0.14) is no measure of the sun: 0.14 in rain and also on clear days with clouds (weather
		// mods), where the light was a tenth as strong. The haze's colours follow the weather well enough (a fiftieth
		// in rain): shown, not used.
		target.sunlight = 1.0f;

		std::lock_guard<std::mutex> lock(s_data_mutex);
		medium &m = s_medium;
		const float k = m.height == 0.0f ? 1.0f : 0.05f;
		m.density += (target.density - m.density) * k;
		m.height += (target.height - m.height) * k;
		for (int r = 0; r < 3; ++r)
			for (int c = 0; c < 3; ++c)
				m.colors[r][c] += (target.colors[r][c] - m.colors[r][c]) * k;
		m.sunlight += (target.sunlight - m.sunlight) * k;
		m.game_density = game_density;
		m.from_game = from_game;
		return m;
	}

	// Gives the game back what our compute passes changed: its pipeline (D3D12 has one for graphics and compute); its
	// descriptor heaps and tables (our pushes switched to ReShade's heaps; only slots that hold a table are bound
	// again: a table in another slot is an invalid call, which crashed the driver through state_block::apply); its
	// compute root arguments that are not tables. The graphics root signature is not touched by our passes.
	void restore_game_state(command_list *cmd, const inject_info &info)
	{
		if (info.gfx_pipe != 0)
			cmd->bind_pipeline(pipeline_stage::all, pipeline { info.gfx_pipe });

		// Binding the game's compute tables again gives it back its heaps (and its compute root signature). The
		// graphics tables are left alone: binding them sets their root signature again, while another add-on may have
		// bound its own since (RenoDX-based ones add parameters), and a new root signature clears every root argument
		// (an empty one crashed NVIDIA's driver). Only without compute tables in the list are the graphics ones bound
		// again.
		pipeline_layout cs_tables_layout = { 0 };
		if (const state_tracking *const state = cmd->get_private_data<state_tracking>())
		{
			bool heaps_restored = false;
			for (int pass = 0; pass < 2 && !heaps_restored; ++pass)
			{
				for (const auto &[stages, tables] : state->descriptor_tables)
				{
					const bool compute = (static_cast<uint32_t>(stages) & static_cast<uint32_t>(shader_stage::compute)) != 0;
					if (compute != (pass == 0))
						continue;
					for (uint32_t i = 0; i < static_cast<uint32_t>(tables.second.size()); ++i)
						if (tables.second[i].handle != 0)
						{
							cmd->bind_descriptor_tables(stages, tables.first, i, 1, &tables.second[i]);
							heaps_restored = true;
						}
					if (compute)
						cs_tables_layout = tables.first;
				}
			}
			// The heaps bound now are those of the compute tables. If the list's last compute work was not the game's
			// own (an upscaler's or another add-on's, with a heap of its own), the game's draw would go on with that
			// heap bound while its graphics tables lie in another: garbage on drivers that look a table up in the heap
			// bound at the draw. So the heaps of the graphics tables are bound last. With no stage named ReShade sets
			// the heaps only (no root signature, no table), and nothing at all when they are bound already.
			// D3D12 wants the tables set again after the heaps changed (ours were bound for the light): NVIDIA reads the
			// old ones all the same, other drivers may not (perhaps the blown-out picture on AMD with FSR, which leaves
			// compute tables in the list, so the graphics ones were not set again above). So the tables of the root
			// signature the draw is bound with are set again too: ReShade sets a root signature only when it is not the
			// one bound, so the draw's root arguments stay. Not with an add-on that replays the draw (RenoDX), which may
			// have bound its own root signature since.
			for (const auto &[stages, tables] : state->descriptor_tables)
			{
				if ((static_cast<uint32_t>(stages) & static_cast<uint32_t>(shader_stage::compute)) != 0)
					continue;
				const bool tables_too = info.rebind_graphics && info.gfx_layout.handle != 0 && tables.first.handle == info.gfx_layout.handle;
				for (uint32_t i = 0; i < static_cast<uint32_t>(tables.second.size()); ++i)
					if (tables.second[i].handle != 0)
						cmd->bind_descriptor_tables(tables_too ? stages : static_cast<shader_stage>(0), tables.first, i, 1, &tables.second[i]);
			}
		}

		if (info.cs_layout.handle != 0 && (cs_tables_layout.handle == 0 || cs_tables_layout.handle == info.cs_layout.handle))
		{
			for (const auto &p : info.cs_push)
			{
				descriptor_table_update update = {};
				update.count = 1;
				update.type = p.second.type;
				update.descriptors = p.second.type == descriptor_type::constant_buffer ? static_cast<const void *>(&p.second.cb) : static_cast<const void *>(&p.second.view);
				cmd->push_descriptors(p.second.stages, info.cs_layout, p.first, update);
			}
			for (const auto &p : info.cs_constants)
				cmd->push_constants(shader_stage::all_compute, info.cs_layout, p.first, 0, static_cast<uint32_t>(p.second.second.size()), p.second.second.data());
		}
	}

	// The lights dump: recorded once the lighting pass gave its buffer, written to lights_dump.txt once the GPU is done
	void dump_lights(command_list *cmd, const frame_data &data)
	{
		if (s_lights_dump.load() == 0)
			return;
		buffer_range range;
		{
			std::lock_guard<cpu_timing::counted_mutex> lock(s_lists_mutex);
			range = s_lights_range;
		}
		if (range.buffer.handle != 0)
			volumetric::dump_rows(cmd, range);
		else
			std::snprintf(s_lights_status, sizeof(s_lights_status), "Waiting for the game's lighting pass...");
		static float rows[volumetric::DUMP_ROWS][4];
		if (!volumetric::read_dump(cmd->get_device(), rows))
			return;
		s_lights_dump = 0;
		const std::wstring file = s_shader_path.substr(0, s_shader_path.find_last_of(L"\\/") + 1) + L"lights_dump.txt";
		FILE *f = nullptr;
		if (_wfopen_s(&f, file.c_str(), L"ab") != 0 || f == nullptr)
		{
			std::snprintf(s_lights_status, sizeof(s_lights_status), "Could not open lights_dump.txt");
			return;
		}
		SYSTEMTIME t;
		GetLocalTime(&t);
		std::fprintf(f, "\n######## LIGHTS %04u-%02u-%02u %02u:%02u:%02u  camera %.2f %.2f %.2f  sun %.3f %.3f %.3f\n", t.wYear, t.wMonth, t.wDay,
			t.wHour, t.wMinute, t.wSecond, data.v[36][0], data.v[36][1], data.v[36][2], data.f[9][0], data.f[9][1], data.f[9][2]);
		for (uint32_t r = 0; r < volumetric::DUMP_ROWS; ++r)
		{
			uint32_t u[4];
			std::memcpy(u, rows[r], sizeof(u));
			std::fprintf(f, "L[%4u] %.7g %.7g %.7g %.7g | %08X %08X %08X %08X\n", r, rows[r][0], rows[r][1], rows[r][2], rows[r][3], u[0], u[1], u[2], u[3]);
		}
		std::fclose(f);
		std::snprintf(s_lights_status, sizeof(s_lights_status), "Saved to TrueVolumetricLight\\lights_dump.txt");
	}

	// Renders the light into the game's HDR image in its command list, right before the post-processing draw reads it,
	// then gives the game its state back
	void inject_light(command_list *cmd, const inject_info &info)
	{
		// D3D12 only: tools such as OptiScaler make a D3D11 device too, which ReShade gives the add-on as well
		if (cmd->get_device()->get_api() != device_api::d3d12)
			return;
		if (info.target.handle == 0)
		{
			s_counts.not_usable++;
			return hdr_status("Found the post-processing draw, but not the image it reads");
		}
		device *const dev = cmd->get_device();
		const resource_desc hdr = dev->get_resource_desc(info.target);
		if (hdr.texture.format != format::r16g16b16a16_float && hdr.texture.format != format::r16g16b16a16_typeless)
		{
			s_counts.not_usable++;
			std::snprintf(s_hdr_status, sizeof(s_hdr_status), "The image read is %ux%u format %u, expected RGBA16F",
				hdr.texture.width, hdr.texture.height, static_cast<unsigned>(hdr.texture.format));
			return;
		}
		// The light is written through a UAV: a texture made without UAV use takes a view D3D12 does not refuse but
		// drivers write as they please (perhaps the blown-out image on AMD with FSR)
		if ((static_cast<uint32_t>(hdr.usage) & static_cast<uint32_t>(resource_usage::unordered_access)) == 0)
			return s_counts.not_usable++, hdr_status("The image read cannot be written to (made without unordered access): the light is left out");

		const resource csm = { s_csm.load() };
		frame_data data;
		{
			std::lock_guard<std::mutex> lock(s_data_mutex);
			data = s_data;
		}
		const uint64_t now = s_frame.load();
		resource_view depth_srv = {};
		uint32_t depth_width = 0, depth_height = 0;
		{
			std::lock_guard<std::mutex> lock(s_copy_mutex);
			// A copy a few frames old still does (the game may not copy its depth every frame): edges lag a little
			// instead of the light going out
			// (in the game's frames)
			const uint64_t frame = game_frame();
			if (s_depth_copy.handle == 0 || s_depth_copy_frame == 0 || frame - s_depth_copy_frame > 32)
			{
				s_counts.no_depth++;
				return hdr_status("Waiting for the depth: the game's own depth copy was not seen this frame");
			}
			if (frame - s_depth_copy_frame > 8)
				s_counts.stale_depth++;
			depth_srv = s_depth_srv;
			depth_width = s_depth_desc_used.texture.width;
			depth_height = s_depth_desc_used.texture.height;
		}
		if (data.view_frame == 0 || data.cascade_frame[0] == 0 || csm.handle == 0)
		{
			s_counts.no_data++;
			return hdr_status("Waiting for the game's data: the main view or the shadow map was not seen yet");
		}
		// Scenes of their own without sun shadows (the inventory) go through the same draw, and got grainy fog from the
		// world's last shadow map: no light where the last POSTS_WITHOUT_CASCADE post-processing draws had no near
		// cascade before them. Six, not two: under load (cutscenes) a frame's cascade can be submitted after its
		// post-processing draw, and with two the light went out for a frame now and then (dialogues flickered).
		// The game also skips its near cascade now and then in the world (some views in a forest under a heavy sky: the
		// light went out as the camera turned, and came back), and in photo mode draws none while nothing changes (the
		// world stands still, its shadows with it): so only where the camera is in none of the cascades as last drawn
		// (a scene of its own somewhere else). First only the near one: photo mode's camera, flown away from Geralt,
		// left it, and the light went out, or flickered on and off for a second or two as the camera swung or the sun
		// was moved. Not tried in the inventory yet.
		if (s_posts_without_cascade.load() >= POSTS_WITHOUT_CASCADE && !camera_in_drawn_cascades(data))
		{
			s_counts.no_shadows++;
			return hdr_status("Not in this scene: the game has not drawn the sun's shadows lately (inventory, menus)");
		}

		volumetric::constants c = {};
		c.params[0] = 1.0f;
		c.params[2] = s_bias;
		c.input_size[0] = depth_width;
		c.input_size[1] = depth_height;
		if (!fill_frame_constants(c, data))
			return s_counts.not_usable++, hdr_status("Main view matrix not invertible");
		const medium m = update_medium(data);
		// With the sun high (25 to 42 degrees) the density and extra haze are scaled by Haze kept at midday; not by
		// moonlight
		const float midday_target = s_moonlight ? 1.0f : 1.0f + (s_midday - 1.0f) * smooth_between(data.f[9][2], SUN_LOW, SUN_HIGH);
		s_midday_now += (midday_target - s_midday_now) * 0.05f;
		const float fog[4] = { m.density * s_midday_now, m.height, s_wisps, s_intensity * m.sunlight };
		const float march[4] = { s_max_distance, static_cast<float>(s_steps), s_extinction ? 1.0f : 0.0f,
			s_show_rays ? 4.0f : s_show_atlas ? 3.0f : s_show_cascades ? 2.0f : s_shafts_only ? 1.0f : 0.0f };
		std::memcpy(c.fog, fog, sizeof(fog));
		std::memcpy(c.march, march, sizeof(march));
		// (the shadows' light: the frame's sun direction, F[9], which the cascades are made along)
		c.haze[0] = s_sun_share * m.sunlight * open_air(data.f[9][2]);
		c.fog[3] = (s_intensity_indoors + (s_intensity - s_intensity_indoors) * s_open_air) * m.sunlight * s_midday_now;
		c.haze[1] = s_haze_max;
		// (only with the sun out: under a heavy sky, sunlight 0.15, it only washed the picture out; clear, about 1)
		c.haze[2] = s_sun_glow * smooth_between(m.sunlight, 0.3f, 0.9f);
		c.haze[3] = s_soft_shafts;
		std::memcpy(c.haze_color, m.colors, sizeof(m.colors));
		// The light's own count, which the shaders start their steps by: counted in presents, with frame generation it
		// went up by three or four a frame and the steps filled the rays unevenly (more grain)
		static std::atomic<uint32_t> s_light_number { 0 };
		c.frame[0] = ++s_light_number;
		// The game's lights glow while the lighting pass gave their list lately (32 presents); the same buffer tells
		// where the terrain's shadows lie
		buffer_range lights = {}, game_rows = {};
		{
			std::lock_guard<cpu_timing::counted_mutex> lock(s_lists_mutex);
			if (s_lights_range_frame != 0 && game_frame() - s_lights_range_frame <= 32)
				game_rows = s_lights_range;
			if (s_fire_glow > 0.0f || s_fire_glow_indoors > 0.0f)
				lights = game_rows;
		}
		c.lights[0] = lights.buffer.handle != 0 ? 1.0f : 0.0f;
		// Indoors and out by the same measure as the shadows in the game's haze, with its own line (glow_outdoors)
		c.lights[1] = s_fire_glow_indoors + (s_fire_glow - s_fire_glow_indoors) * glow_outdoors(data.f[10]);
		c.lights[2] = FIRE_TURBULENCE;
		// (the game's clock: still in photo mode; see game_seconds)
		const float game_dt = game_seconds(data);
		c.lights[3] = static_cast<float>(std::fmod(s_game_clock, 3600.0));
		s_rain_flag = data.f[6][0];
		const float rain_target = std::isfinite(s_rain_flag) && s_rain_flag > 0.5f ? 1.0f : 0.0f;
		s_rain_now = rain_target > s_rain_now ? std::min(rain_target, s_rain_now + game_dt / RAIN_EASE) : std::max(rain_target, s_rain_now - game_dt / RAIN_EASE);
		const float open_dust = DUST_OUTDOORS * (s_dust_in_rain ? 1.0f : 1.0f - s_rain_now);
		c.dust[0] = s_dust * ((1.0f - s_open_air) + s_open_air * open_dust);
		c.dust[1] = s_moonlight ? 1.0f : 0.0f;
		// (as far as 8 m; on Low, quarter resolution light, 4 m: half the cells walked)
		c.dust[2] = s_divisor == 4 ? 4.0f : 8.0f;
		update_wind(data, game_dt, c.wind);
		c.dust[3] = s_dust_wind;
		c.veil[0] = s_veil;
		c.veil[1] = s_sun_colour;
		c.veil[2] = static_cast<float>(s_fire_lights);
		c.veil[3] = std::clamp(game_dt / LIGHT_FADE_SECONDS, 0.0f, 1.0f);

		// The lights' shadow atlas and cube shadow maps with their list (seen at the same pass), with their shadows on
		const resource atlas = { lights.buffer.handle != 0 && s_fire_shadows ? s_atlas.load() : 0 };
		const resource cubes = { lights.buffer.handle != 0 && s_fire_shadows ? s_cubes.load() : 0 };
		{
			uint64_t larger = 0, other = 0;
			uint32_t instances = 0;
			bool settling = false;
			next_scene_frame();
			if ((s_fire_shadows && !s_rays_off) || s_show_rays)
				ray_scenes_now(larger, other, instances, settling);
			volumetric::ray_scenes(larger, other);
			c.rays[0] = larger != 0 ? 1.0f : 0.0f;
			s_ray_state = !s_fire_shadows ? 0u : s_rays_off ? 1u : larger != 0 ? 3u : settling ? 4u : 2u;
			s_ray_instances = instances;
			{
				std::lock_guard<std::mutex> lock(s_scene_mutex);
				s_ray_beside_settling = larger != 0 && s_scene_beside_settling;
			}
		}
		uint64_t cb_offset = 0;
		const resource terrain = { game_rows.buffer.handle != 0 ? s_terrain.load() : 0 };
		// For DRED's report: the light's inputs and their states (L, E, A as above), each time they change
		if (dred::enabled())
		{
			const resource_desc d = dev->get_resource_desc(info.target);
			const buffer_range &rows = lights.buffer.handle != 0 ? lights : game_rows;
			char text[288];
			std::snprintf(text, sizeof(text), "light: image %llX %ux%u 0x%X %c, depth %ux%u, shadow map %llX 0x%X %c, atlas %llX 0x%X %c, "
				"cubes %llX 0x%X %c, terrain %llX 0x%X %c, lights %llX, globals %llX",
				info.target.handle, d.texture.width, d.texture.height, static_cast<unsigned>(info.target_state), info.state_from[0], depth_width, depth_height,
				csm.handle, static_cast<unsigned>(info.csm_state), info.state_from[1], atlas.handle, static_cast<unsigned>(info.atlas_state), info.state_from[2],
				cubes.handle, static_cast<unsigned>(info.cubes_state), info.state_from[3], terrain.handle, static_cast<unsigned>(info.terrain_state), info.state_from[4],
				rows.buffer.handle, info.globals.buffer.handle);
			static char s_noted[288] = {};
			if (std::strcmp(text, s_noted) != 0)
			{
				std::memcpy(s_noted, text, sizeof(text));
				dred::note("%s (present %llu)", text, now);
			}
		}
		if (!volumetric::render(cmd, info.target, info.target_state, csm, info.csm_state, depth_srv, depth_width, depth_height, info.globals,
				lights.buffer.handle != 0 ? lights : game_rows, atlas, info.atlas_state, cubes, info.cubes_state, terrain, info.terrain_state,
				static_cast<uint32_t>(s_divisor), c, cb_offset))
			return s_counts.not_usable++, hdr_status("Not rendered (the reason is on the line below)");
		dump_lights(cmd, data);
		restore_game_state(cmd, info);
		{
			list_data &ld = list_of(cmd);
			ld.has_light = true;
			ld.light_cb_offset = cb_offset;
			ld.light_constants = c;
		}

		// The game's global constants copied a few frames ago, now that the GPU is done with them
		float g[G_ROWS][4]; // (not static: two lists may put the light in at once)
		if (volumetric::read_globals(dev, g))
		{
			std::lock_guard<std::mutex> lock(s_data_mutex);
			if (std::memcmp(s_data.g[38], g[38], sizeof(float) * 3) != 0)
				s_counts.fog_sun_changes++;
			std::memcpy(s_data.g, g, sizeof(g));
			s_data.has_g = true;
			s_data.g_frame = now;
		}

		s_hdr_frame = now;
		s_counts.rendered++;
		// (where each state was taken from, as in DRED's report: wrong states are what AMD's cards do not forgive)
		std::snprintf(s_hdr_status, sizeof(s_hdr_status), "In the frame: after DLSS, before bloom and tone mapping (image state 0x%x %c, shadow map state 0x%x %c, "
			"atlas %c, cubes %c, terrain %c; L: this list's barrier, E: an executed one, A: assumed)",
			static_cast<unsigned>(info.target_state), info.state_from[0], static_cast<unsigned>(info.csm_state), info.state_from[1],
			atlas.handle != 0 ? info.state_from[2] : '-', cubes.handle != 0 ? info.state_from[3] : '-', terrain.handle != 0 ? info.state_from[4] : '-');
	}

	bool fill_frame_constants(volumetric::constants &c, const frame_data &data)
	{
		if (!invert(&data.v[45], c.inv_view_proj))
			return false;
		std::memcpy(c.camera_pos, data.v[36], sizeof(c.camera_pos));
		for (int k = 0; k < 4; ++k)
		{
			std::memcpy(c.cascades[k * 4], data.cascade[k], sizeof(data.cascade[k]));
			if (data.cascade_frame[k] == 0)
				c.cascades[k * 4 + 3][3] = 0.0f;
		}
		// The sun's direction from the game's global constants (G[38], the one its fog is coloured by) where they are read
		std::memcpy(c.sun_dir, data.f[9], sizeof(c.sun_dir));
		if (data.has_g && s_follow_weather)
		{
			const float *g = data.g[38];
			const float len = std::sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
			if (std::isfinite(len) && len > 0.9f && len < 1.1f)
				std::memcpy(c.sun_dir, g, sizeof(float) * 3);
		}
		std::memcpy(c.sun_color, data.f[10], sizeof(c.sun_color));

		// The scene's part of the depth: the G-buffer pass's viewport if it fits; the same part of the image when it is
		// the depth's size (no upscaler)
		const float depth_width = static_cast<float>(c.input_size[0]), depth_height = static_cast<float>(c.input_size[1]);
		c.depth_rect[0] = 0.0f;
		c.depth_rect[1] = 0.0f;
		c.depth_rect[2] = depth_width;
		c.depth_rect[3] = depth_height;
		if (data.viewport[2] >= 16.0f && data.viewport[3] >= 16.0f && data.viewport[0] >= 0.0f && data.viewport[1] >= 0.0f &&
			data.viewport[0] + data.viewport[2] <= depth_width + 0.5f && data.viewport[1] + data.viewport[3] <= depth_height + 0.5f)
			std::memcpy(c.depth_rect, data.viewport, sizeof(c.depth_rect));
		if (c.output_size[0] != 0 && c.output_size[0] == c.input_size[0] && c.output_size[1] == c.input_size[1])
			std::memcpy(c.output_rect, c.depth_rect, sizeof(c.output_rect));

		// Last frame's camera, for the reprojection. Its own lock: this runs as the light is recorded and as it is
		// submitted, on different threads, while the game records the next frame.
		static std::mutex prev_mutex;
		static float prev_view_proj[4][4], prev_camera_pos[4];
		static uint64_t prev_view_number = 0;
		std::lock_guard<std::mutex> prev_lock(prev_mutex);
		if (prev_view_number == 0)
		{
			std::memcpy(prev_view_proj, &data.v[45], sizeof(prev_view_proj));
			std::memcpy(prev_camera_pos, data.v[36], sizeof(prev_camera_pos));
		}
		std::memcpy(c.prev_view_proj, prev_view_proj, sizeof(prev_view_proj));
		std::memcpy(c.prev_camera_pos, prev_camera_pos, sizeof(prev_camera_pos));
		// A cut (a new shot, a load, a teleport): last frame's light is of another view and trailed into the new shot.
		// Taken as a cut: the camera 2 m away, turned 30 degrees (the clip w row) or zoomed 10% (the clip x row's
		// length). The history is dropped here too: the cut is first seen at the submission, after the shader was told
		// to blend.
		{
			const auto length3 = [](const float *r) { return std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]); };
			const float *now_pos = data.v[36], *now_w = data.v[48];
			const float dx = now_pos[0] - prev_camera_pos[0], dy = now_pos[1] - prev_camera_pos[1], dz = now_pos[2] - prev_camera_pos[2];
			const float a = length3(now_w), b = length3(prev_view_proj[3]);
			const float turn = a > 0.0f && b > 0.0f ? (now_w[0] * prev_view_proj[3][0] + now_w[1] * prev_view_proj[3][1] + now_w[2] * prev_view_proj[3][2]) / (a * b) : 1.0f;
			const float zoom_now = length3(data.v[45]), zoom_prev = length3(prev_view_proj[0]);
			const bool zoomed = zoom_now > 0.0f && zoom_prev > 0.0f && std::fabs(zoom_now / zoom_prev - 1.0f) > 0.1f;
			c.frame[2] = dx * dx + dy * dy + dz * dz > 2.0f * 2.0f || turn < 0.866f || zoomed ? 1u : 0u;
			// Blended unless this is a cut: worked out again here, as the cut seen while recording is told against a
			// camera that may be two frames old (a fast turn was taken for a cut, and the history dropped for nothing)
			c.frame[1] = c.frame[3] != 0 && c.frame[2] == 0 ? 1u : 0u;
			if (c.frame[2] != 0 && c.output_size[0] != 0) // (counted at the submission only, not again as recorded)
			{
				s_counts.cuts++;
				s_last_cut_time = GetTickCount64();
			}
			else if (c.frame[3] == 0 && c.output_size[0] != 0)
				s_counts.no_history++;
		}
		if (data.view_number != prev_view_number && c.output_size[0] != 0)
		{
			// Only at the submission (output_size is set by the render): the record-time fill leaves last frame's
			// camera in place
			std::memcpy(prev_view_proj, &data.v[45], sizeof(prev_view_proj));
			std::memcpy(prev_camera_pos, data.v[36], sizeof(prev_camera_pos));
			prev_view_number = data.view_number;
		}
		{
			std::lock_guard<std::mutex> lock(s_data_mutex);
			std::memcpy(s_depth_rect_used, c.depth_rect, sizeof(s_depth_rect_used));
			s_depth_size_used[0] = c.input_size[0];
			s_depth_size_used[1] = c.input_size[1];
		}
		return true;
	}

	void on_init_effect_runtime(effect_runtime *runtime)
	{
		s_runtime = runtime;
	}

	void on_destroy_effect_runtime(effect_runtime *runtime)
	{
		if (runtime == s_runtime)
		{
			{
				std::lock_guard<std::mutex> lock(s_copy_mutex);
				free_copies(runtime->get_device());
			}
			volumetric::destroy(runtime->get_device());
			s_runtime = nullptr;
		}
	}

	void apply_technique_state(effect_runtime *runtime)
	{
		const effect_technique debug = runtime->find_technique(EFFECT, "W3VL_ShadowDebug");
		if (debug.handle != 0 && runtime->get_technique_state(debug) != s_debug)
			runtime->set_technique_state(debug, s_debug);
	}

	void on_reloaded_effects(effect_runtime *runtime)
	{
		apply_technique_state(runtime);
	}

	void on_reshade_present(effect_runtime *runtime)
	{
		if (s_toggle_key != 0 && runtime->is_key_pressed(s_keys[s_toggle_key].vk))
		{
			s_volumetric = !s_volumetric;
			save_settings();
		}
	}

	// The button: from now on b12 is looked for and its next upload read; the snapshot is written at present once it came
	void save_snapshot();

	void arm_snapshot()
	{
		// b12 comes from our own copy of it, made every frame while the light runs (volumetric::read_globals)
		if (s_volumetric)
		{
			uint64_t g_frame;
			{
				std::lock_guard<std::mutex> lock(s_data_mutex);
				g_frame = s_data.has_g ? s_data.g_frame : 0;
			}
			if (g_frame != 0 && s_frame.load() - g_frame < 64)
				save_snapshot();
			else
				std::snprintf(s_snapshot_status, sizeof(s_snapshot_status), "No copy of the global constants yet: is the light running?");
			return;
		}
		std::snprintf(s_snapshot_status, sizeof(s_snapshot_status), "Turn on Volumetric sunlight first: the global constants are read through it");
	}

	void save_snapshot()
	{
		frame_data data;
		{
			std::lock_guard<std::mutex> lock(s_data_mutex);
			data = s_data;
		}
		if (data.view_frame == 0 || !data.has_g)
		{
			std::snprintf(s_snapshot_status, sizeof(s_snapshot_status), "No constants yet (b0 %s, b12 %s)", data.view_frame ? "yes" : "no", data.has_g ? "yes" : "no");
			return;
		}
		const std::wstring file = s_shader_path.substr(0, s_shader_path.find_last_of(L"\\/") + 1) + L"weather_snapshots.txt";
		FILE *f = nullptr;
		if (_wfopen_s(&f, file.c_str(), L"ab") != 0 || f == nullptr)
		{
			std::snprintf(s_snapshot_status, sizeof(s_snapshot_status), "Could not open weather_snapshots.txt");
			return;
		}
		SYSTEMTIME t;
		GetLocalTime(&t);
		std::fprintf(f, "\n######## SNAPSHOT \"%s\" %04u-%02u-%02u %02u:%02u:%02u\n", s_snapshot_label, t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond);
		std::fprintf(f, "sun dir %.4f %.4f %.4f  colour %.3f %.3f %.3f  camera %.1f %.1f %.1f\n",
			data.f[9][0], data.f[9][1], data.f[9][2], data.f[10][0], data.f[10][1], data.f[10][2], data.v[36][0], data.v[36][1], data.v[36][2]);
		for (uint32_t r = 0; r < F_ROWS; ++r)
			std::fprintf(f, "F[%3u] %.7g %.7g %.7g %.7g\n", r, data.f[r][0], data.f[r][1], data.f[r][2], data.f[r][3]);
		for (uint32_t r = 0; r < G_ROWS; ++r)
			std::fprintf(f, "G[%3u] %.7g %.7g %.7g %.7g\n", r, data.g[r][0], data.g[r][1], data.g[r][2], data.g[r][3]);
		std::fclose(f);
		std::snprintf(s_snapshot_status, sizeof(s_snapshot_status), "Saved \"%s\" to TrueVolumetricLight\\weather_snapshots.txt", s_snapshot_label);
	}
}

void light::register_events(HMODULE module)
{
	s_shader_path = module_folder(module) + L"TrueVolumetricLight\\TrueVolumetricLight.hlsl";

	load_settings();
	make_list_key(module);

	state_tracking::register_events();
	reshade::register_event<reshade::addon_event::push_descriptors>(TIMED(light_part, on_push_descriptors));
	reshade::register_event<reshade::addon_event::bind_descriptor_tables>(TIMED(light_part, on_bind_descriptor_tables));
	reshade::register_event<reshade::addon_event::bind_pipeline>(TIMED(light_part, on_bind_pipeline));
	reshade::register_event<reshade::addon_event::push_constants>(TIMED(light_part, on_push_constants));
	reshade::register_event<reshade::addon_event::bind_render_targets_and_depth_stencil>(TIMED(light_part, on_bind_render_targets));
	reshade::register_event<reshade::addon_event::begin_render_pass>(TIMED(light_part, on_begin_render_pass));
	reshade::register_event<reshade::addon_event::bind_viewports>(TIMED(light_part, on_bind_viewports));
	reshade::register_event<reshade::addon_event::draw>(TIMED(light_part, on_draw));
	reshade::register_event<reshade::addon_event::draw_indexed>(TIMED(light_part, on_draw_indexed));
	reshade::register_event<reshade::addon_event::dispatch>(TIMED(light_part, on_dispatch));
	reshade::register_event<reshade::addon_event::barrier>(TIMED(light_part, on_barrier));
	reshade::register_event<reshade::addon_event::build_acceleration_structure>(TIMED(light_part, on_build_acceleration_structure));
	reshade::register_event<reshade::addon_event::copy_resource>(TIMED(light_part, on_copy_resource));
	reshade::register_event<reshade::addon_event::copy_texture_region>(TIMED(light_part, on_copy_texture_region));
	reshade::register_event<reshade::addon_event::execute_command_list>(TIMED(light_part, on_execute));
	reshade::register_event<reshade::addon_event::reset_command_list>(TIMED(light_part, on_reset));
	reshade::register_event<reshade::addon_event::destroy_command_list>(TIMED(light_part, on_destroy_command_list));
	reshade::register_event<reshade::addon_event::present>(TIMED(light_part, on_present));
	reshade::register_event<reshade::addon_event::destroy_resource>(TIMED(light_part, on_destroy_resource));
	reshade::register_event<reshade::addon_event::init_effect_runtime>(TIMED(light_part, on_init_effect_runtime));
	reshade::register_event<reshade::addon_event::destroy_effect_runtime>(TIMED(light_part, on_destroy_effect_runtime));
	reshade::register_event<reshade::addon_event::reshade_begin_effects>(TIMED(light_part, on_begin_effects));
	reshade::register_event<reshade::addon_event::reshade_reloaded_effects>(TIMED(light_part, on_reloaded_effects));
	reshade::register_event<reshade::addon_event::reshade_present>(TIMED(light_part, on_reshade_present));
}

void light::unregister_events()
{
}

namespace
{
	// The text of the Details section, gathered as it is drawn, for the bug report
	std::string s_details_report;
	uint64_t s_report_copied = 0;
	const char *s_version_text = "";

	// Fog Remastered 2.x can light its fog too (sun and moon, sun rays, Flame light), and with ours the two add up. Its
	// switches are read from w3fog.ini now and then (read only).
	struct fog_remastered
	{
		bool loaded = false, sun = false, rays = false, flames = false;
	};
	fog_remastered s_fog_remastered;
	uint64_t s_fog_remastered_time = 0;

	const fog_remastered &fog_remastered_now()
	{
		const uint64_t time = GetTickCount64();
		if (s_fog_remastered_time != 0 && time - s_fog_remastered_time < 2000)
			return s_fog_remastered;
		s_fog_remastered_time = time;
		fog_remastered f;
		if (const HMODULE module = GetModuleHandleW(L"w3fog.addon64"))
		{
			if (const std::wstring folder = module_folder(module); !folder.empty())
			{
				const std::wstring ini = folder + L"w3fog.ini";
				const auto on = [&](const wchar_t *key, int fallback) { return GetPrivateProfileIntW(L"fog", key, fallback, ini.c_str()) != 0; };
				f.loaded = true;
				// (its lit fog works with its Volumetric fog on)
				const bool volume = on(L"enabled", 1) && on(L"volumetric", 0);
				f.sun = volume && on(L"lit_sun", 0);
				f.rays = volume && on(L"sun_rays", 0);
				f.flames = volume && on(L"lit_local", 0);
			}
		}
		s_fog_remastered = f;
		return s_fog_remastered;
	}

	void detail(const char *format, ...)
	{
		char text[1024];
		va_list args;
		va_start(args, format);
		std::vsnprintf(text, sizeof(text), format, args);
		va_end(args);
		ImGui::TextWrapped("%s", text);
		s_details_report += text;
		s_details_report += '\n';
	}

	// Everything a bug report needs, in one text (what the pinned comment asks players for)
	std::string build_report(effect_runtime *runtime)
	{
		std::string r;
		char line[512];
		std::snprintf(line, sizeof(line), "True Volumetric Light %s report\n", s_version_text);
		r += line;
		if (runtime != nullptr)
		{
			char gpu[256] = "";
			uint32_t vendor = 0, driver = 0;
			device *const dev = runtime->get_device();
			dev->get_property(device_properties::description, gpu);
			dev->get_property(device_properties::vendor_id, &vendor);
			dev->get_property(device_properties::driver_version, &driver);
			std::snprintf(line, sizeof(line), "GPU: %s (vendor %04X, driver %u)\n", gpu, vendor, driver);
			r += line;
		}
		r += "Lighting mode (raster / RT / PT), upscaler, frame generation: PLEASE FILL IN\n";
		std::snprintf(line, sizeof(line), "GPU time: %.2f ms\n", volumetric::gpu_time_ms());
		r += line;
		r += "Settings:";
		std::snprintf(line, sizeof(line), " Enabled=%d FollowWeather=%d DimBehind=%d FireShadows=%d Steps=%d LightResolution=1/%d",
			s_volumetric ? 1 : 0, s_follow_weather ? 1 : 0, s_extinction ? 1 : 0, s_fire_shadows ? 1 : 0, s_steps, s_divisor);
		r += line;
		for (const float_setting &f : s_float_settings)
		{
			std::snprintf(line, sizeof(line), " %s=%.2f", f.key, *f.value);
			r += line;
		}
		r += "\n\n--- Details\n";
		r += s_details_report.empty() ? "(open the Details section once)\n" : s_details_report;

		r += "\n--- Add-ons and mods loaded\n";
		const std::vector<HMODULE> modules = loaded_modules();
		for (const HMODULE module : modules)
		{
			const std::wstring name = module_name(module);
			const wchar_t *const dot = std::wcsrchr(name.c_str(), L'.');
			if (dot == nullptr || (_wcsicmp(dot, L".addon64") != 0 && _wcsicmp(dot, L".addon") != 0 && _wcsicmp(dot, L".asi") != 0))
				continue;
			char narrow[MAX_PATH];
			WideCharToMultiByte(CP_UTF8, 0, name.c_str(), -1, narrow, sizeof(narrow), nullptr, nullptr);
			r += narrow;
			r += '\n';
		}

		r += "\n--- Problems in ReShade.log (last 20)\n";
		// (opened shared, as ReShade keeps writing it; next to the game, or next to ReShade when it has a base path of
		// its own)
		FILE *f = _wfsopen((module_folder(nullptr) + L"ReShade.log").c_str(), L"rb", _SH_DENYNO);
		for (size_t i = 0; f == nullptr && i < modules.size(); ++i)
			if (GetProcAddress(modules[i], "ReShadeRegisterAddon") != nullptr)
			{
				f = _wfsopen((module_folder(modules[i]) + L"ReShade.log").c_str(), L"rb", _SH_DENYNO);
				break;
			}
		if (f != nullptr)
		{
			std::fseek(f, 0, SEEK_END);
			const long length = std::ftell(f);
			const long from = length > 262144 ? length - 262144 : 0;
			std::fseek(f, from, SEEK_SET);
			std::string text(static_cast<size_t>(length - from), '\0');
			text.resize(std::fread(text.data(), 1, text.size(), f));
			std::fclose(f);
			std::vector<std::string> found;
			size_t pos = 0;
			while (pos < text.size())
			{
				size_t end = text.find('\n', pos);
				if (end == std::string::npos)
					end = text.size();
				const std::string entry = text.substr(pos, end - pos);
				if ((entry.find("| ERROR |") != std::string::npos || entry.find("| WARN  |") != std::string::npos) &&
					entry.find("Ignoring LoadLibrary") == std::string::npos)
					found.push_back(entry);
				pos = end + 1;
			}
			const size_t first = found.size() > 20 ? found.size() - 20 : 0;
			for (size_t i = first; i < found.size(); ++i)
				r += found[i] + '\n';
			if (found.empty())
				r += "(none)\n";
		}
		else
			r += "(ReShade.log not found)\n";
		return r;
	}
}

void light::set_version(const char *text)
{
	s_version_text = text;
}

void light::draw_overlay(effect_runtime *runtime)
{
	bool changed = false;
	changed |= ImGui::Checkbox("Volumetric sunlight", &s_volumetric);
	ImGui::SameLine(0.0f, 24.0f);
	ImGui::SetNextItemWidth(ImGui::GetFontSize() * 7.0f);
	if (ImGui::BeginCombo("Toggle key", s_keys[s_toggle_key].name))
	{
		for (int i = 0; i < static_cast<int>(std::size(s_keys)); ++i)
			if (ImGui::Selectable(s_keys[i].name, i == s_toggle_key))
			{
				s_toggle_key = i;
				changed = true;
			}
		ImGui::EndCombo();
	}
	ImGui::SetItemTooltip("Turns the light on and off while playing.");
	const double gpu_ms = volumetric::gpu_time_ms();
	if (s_volumetric && gpu_ms >= 0.0)
		ImGui::Text("GPU time: %.2f ms per rendered frame", gpu_ms);
	if (s_volumetric && s_hdr_frame != 0 && s_frame.load() - s_hdr_frame > 16)
		ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.3f, 1.0f), "Not running this frame: %s", s_hdr_status);

	// The sliders in groups: the air, the sun's light in it, the fires' light, and what lives in the air on top of that
	const auto group = [](const char *name) { ImGui::Spacing(); ImGui::TextDisabled("%s", name); ImGui::Separator(); };
	group("Air");
	changed |= ImGui::Checkbox("Follow the game's weather", &s_follow_weather);
	ImGui::SetItemTooltip("The air the light goes through is the game's own fog, as its weather and time of day make it.\nOff: a clear day's fog, always.");
	changed |= ImGui::SliderFloat("Density (x the game's fog)", &s_density_scale, 0.25f, 20.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
	ImGui::SetItemTooltip("Multiplies the game's own fog, so it still follows the weather and the time of day.\nDenser air than the game's shows the shafts more. At most 0.02 per metre, whatever the weather.\nFog mods that change the game's fog (Fog Remastered's Density) change it here too.");
	changed |= ImGui::SliderFloat("Height (x the game's fog)", &s_height_scale, 0.25f, 8.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
	ImGui::SetItemTooltip("How high above the camera the air stays dense.");
	changed |= ImGui::SliderFloat("Haze kept at midday", &s_midday, 0.0f, 1.0f, "%.2f");
	ImGui::SetItemTooltip("Density and extra sunlit haze with the sun high, against with it low (1: the same all day).\n"
		"Lower keeps a clear noon clear and its colours vivid, while sunrise and sunset keep their shafts.\n"
		"A share of Density and Extra sunlit haze, not a haze of its own: with Extra sunlit haze at 0 it changes only the shafts.\n"
		"Eased in as the sun climbs from 25 to 42 degrees (evenings and mornings as they were); rain and fog follow the game's weather as before.");
	changed |= ImGui::SliderFloat("Glow through the haze", &s_veil, 0.0f, 1.0f, "%.2f");
	ImGui::SetItemTooltip("Hazy air spreads the light of what is behind it: a bright doorway, a window or the sky over the roofs\n"
		"glows into the air around it, and far things go soft. The more air in front of something, the more.\n"
		"The light is moved, not added: the haze does not go milky, and what is near stays sharp.\n"
		"Follows Density and the weather. 0 turns it off.");
	group("Sunlight in the haze");
	changed |= ImGui::SliderFloat("Shadows in the game's haze", &s_sun_share, 0.0f, 2.0f, "%.2f");
	ImGui::SetItemTooltip("How much of the game's haze is taken out where the air is in shadow (1: all of its sunlit share).\nShafts without the picture getting brighter.");
	changed |= ImGui::SliderFloat("Shadows: most of a pixel", &s_haze_max, 0.0f, 1.0f, "%.2f");
	changed |= ImGui::SliderFloat("Extra sunlit haze", &s_intensity, 0.0f, 2.0f, "%.2f");
	ImGui::SetItemTooltip("Haze in the game's fog colour added where the sun reaches: brighter shafts.");
	changed |= ImGui::SliderFloat("Extra sunlit haze indoors", &s_intensity_indoors, 0.0f, 2.0f, "%.2f");
	ImGui::SetItemTooltip("The same in rooms, cellars and caves (as the mod tells them: Details shows it).\n"
		"Low keeps a little light through windows without hazing the room; 0 takes it out.");
	changed |= ImGui::SliderFloat("Sun's colour in the haze", &s_sun_colour, 0.0f, 1.0f, "%.2f");
	ImGui::SetItemTooltip("Air in a shaft is lit by the sun and takes its colour: warm with the sun low, golden at sunset.\n"
		"The game's haze colour is mostly the sky's light (grey-blue under clouds), so shafts in it look cold.\n"
		"1: the sunlit haze in the sun's colour, 0: in the game's haze colour (as before). As bright either way.\n"
		"The shadows in the haze keep the game's colour. By night, the moon's light.");
	changed |= ImGui::SliderFloat("Glow toward the sun", &s_sun_glow, 0.0f, 2.0f, "%.2f");
	ImGui::SetItemTooltip("Haze lights up most when you look toward the sun (or the moon): near it the sunlit haze is brighter\n"
		"and the shadows in the haze deeper, so shafts between trees in front of a low sun stand out.\n"
		"A share of Extra sunlit haze: it grows and shrinks with it.\n"
		"Only with the sun out (nothing under a heavy sky). 0: the same whichever way you look.");
	changed |= ImGui::SliderFloat("Soft shaft edges", &s_soft_shafts, 0.0f, 1.0f, "%.2f");
	ImGui::SetItemTooltip("The sun is a disc, not a point, so a shadow's edge in the air blurs the more the farther it is\n"
		"from what casts it: crisp right under a roof, soft across a square, wide behind a far tower.\n"
		"Higher: as if the sun were wider (1: twenty times). 0: every edge sharp (as before).");
	const fog_remastered &fog_mod = fog_remastered_now();
	if (s_volumetric && (fog_mod.sun || fog_mod.rays))
		ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.3f, 1.0f), "Fog Remastered lights the haze with the sun too (%s): the two add up.\n"
			"Keep one: turn those off in Fog Remastered, or Volumetric sunlight here.",
			fog_mod.sun && fog_mod.rays ? "Sun and moon light, Sun rays" : fog_mod.sun ? "Sun and moon light" : "Sun rays");
	group("Firelight");
	changed |= ImGui::SliderFloat("Fire glow in the haze", &s_fire_glow, 0.0f, 4.0f, "%.2f");
	ImGui::SetItemTooltip("Fires, torches and lamps light the haze around them, in their own colour.\n0 turns it off.");
	changed |= ImGui::SliderFloat("Fire glow indoors", &s_fire_glow_indoors, 0.0f, 4.0f, "%.2f");
	ImGui::SetItemTooltip("The fire glow where little sunlight or moonlight reaches the air in view: rooms, cellars, caves.\n"
		"The two are blended as you go in and out, the way the shadows in the haze fade indoors.");
	changed |= ImGui::Checkbox("Fire shadows in the haze (experimental)", &s_fire_shadows);
	ImGui::SetItemTooltip("The fires' glow in their own shadows: shafts of firelight through fences and between people.\n"
		"Read from the game's shadow maps of its fires (experimental: a moving torch can leave a short trail),\n"
		"or by rays with ray or path tracing on (see below). From the shadow maps it costs about 0.3 to 0.6 ms more\n"
		"near many fires.");
	{
		bool by_rays = !s_rays_off;
		ImGui::BeginDisabled(!s_fire_shadows);
		ImGui::Indent();
		if (ImGui::Checkbox("By rays (ray or path tracing)", &by_rays))
		{
			s_rays_off = !by_rays;
			changed = true;
		}
		ImGui::SetItemTooltip("With ray tracing or path tracing on, the fire shadows come from rays cast into the game's own scene:\n"
			"every lamp and fire casts them, steady, with soft edges. Costs far more than the shadow maps where many\n"
			"fires are in view (a town at night), most on weaker cards. Off: from the shadow maps, as without ray tracing.\n"
			"Without ray tracing this does nothing.");
		ImGui::Unindent();
		ImGui::EndDisabled();
	}
	if (ImGui::Combo("Ray scene reach", &s_ray_reach, "As the game has it\0Twice as far\0Three times as far\0"))
		ray_reach_save();
	ImGui::SetItemTooltip("With ray or path tracing on: how far the game keeps small things (braziers, lamps, fences) in its scene\n"
		"for rays. As the game has it, a brazier some 20 m off is not in it: the shadows of its fire in the haze change\n"
		"as you come closer and it comes in. Farther costs more (about four times as many small things at twice as far,\n"
		"nine times at three), most in towns. This is the game's own setting: its path tracing's shadows of small things\n"
		"stop popping in too. Written to bin\\config\\platform\\pc\\tvl_rt_distance.ini; the game reads it when it starts.");
	if (s_ray_reach_failed)
		ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.3f, 1.0f), "Could not write bin\\config\\platform\\pc\\tvl_rt_distance.ini.");
	else if (s_ray_reach != s_ray_reach_at_start)
		ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.3f, 1.0f), "Takes effect when the game is started again.");
	if (!s_ray_reach_others.empty())
		ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.3f, 1.0f), "Another of the game's config files sets this too (%s):\n"
			"which one the game takes is not known. Keep one.", s_ray_reach_others.c_str());
	if (s_volumetric && fog_mod.flames && (s_fire_glow > 0.0f || s_fire_glow_indoors > 0.0f))
		ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.3f, 1.0f), "Fog Remastered's Flame light lights the haze around fires too: the glow doubles.\n"
			"Keep one: its Flame light off, or both Fire glow sliders here at 0.");
	group("Life in the air");
	changed |= ImGui::SliderFloat("Wisps in the haze", &s_wisps, 0.0f, 1.0f, "%.2f");
	ImGui::SetItemTooltip("Banks and wisps of denser and thinner air that drift slowly with the wind:\n"
		"shafts brighten and dim along their length and over time instead of being even.\n0: even air.");
	changed |= ImGui::SliderFloat("Dust in the light", &s_dust, 0.0f, 4.0f, "%.2f");
	ImGui::SetItemTooltip("Motes of dust that float near you and catch the sun: in shafts through windows and doorways,\n"
		"in barns and ruins, and in the glow of fires and lamps. Fewer in the open. 0 turns it off.");
	changed |= ImGui::Checkbox("Dust in the rain", &s_dust_in_rain);
	ImGui::SetItemTooltip("Off (default, 0.2.8): rain clears the dust from the open air; it fades out over a few seconds\n"
		"when the rain starts and comes back when it stops. Under a roof it stays. On: the dust stays in the rain too.");
	ImGui::Spacing();
	ImGui::TextDisabled("Quality");
	ImGui::Separator();
	const char *const preset_names = "Low\0Medium\0High\0Ultra\0Custom\0";
	if (ImGui::Combo("Quality", &s_preset, preset_names) && s_preset < CUSTOM)
	{
		s_divisor = s_presets[s_preset].divisor;
		s_steps = s_presets[s_preset].steps;
		s_max_distance = s_presets[s_preset].distance;
		changed = true;
	}
	ImGui::SetItemTooltip("Low: quarter resolution light, 16 steps, 300 m\nMedium: half resolution, 24 steps, 400 m\nHigh: half, 32 steps, 600 m\nUltra: half, 64 steps, 1000 m");
	int resolution = s_divisor == 4 ? 1 : 0;
	if (ImGui::Combo("Light resolution", &resolution, "Half\0Quarter\0"))
	{
		s_divisor = resolution == 1 ? 4 : 2;
		changed = true;
	}
	bool quality_changed = ImGui::SliderFloat("Max distance (m)", &s_max_distance, 20.0f, 1000.0f, "%.0f");
	quality_changed |= ImGui::SliderInt("Steps", &s_steps, 8, 128);
	if (quality_changed || changed)
		s_preset = matching_preset();
	changed |= quality_changed;
	int fire_lights = s_fire_lights > 64 ? 1 : 0;
	if (ImGui::Combo("Fire lights", &fire_lights, "Default (32)\0High (128)\0"))
	{
		s_fire_lights = fire_lights == 1 ? 128 : 32;
		changed = true;
	}
	ImGui::SetItemTooltip("How many fires, torches and lamps glow in the haze at once, the brightest and nearest first.\n"
		"Default: 32. High: 128, for towns at night with fires all around; about 1 ms more there\n"
		"(Novigrad at night, Ultra with fire shadows, RTX 5080), next to nothing where few fires burn.\n"
		"A light joining or leaving them fades over half a second.");
	changed |= ImGui::Checkbox("Dim the scene behind the medium", &s_extinction);
	ImGui::SetItemTooltip("Also dims what is behind the air. The game's own fog does that already (fog mods such as Fog Remastered\neven more), so it is off by default and best left off with them.");
	ImGui::Spacing();
	if (ImGui::Button("Reset to defaults"))
	{
		// The look and the quality as the mod comes; the toggle key and whether the light is on stay
		s_follow_weather = true;
		s_density_scale = 10.0f;
		s_height_scale = 1.5f;
		s_sun_share = 0.8f;
		s_haze_max = 0.6f;
		s_intensity = 0.15f;
		s_intensity_indoors = 0.05f;
		s_fire_glow = 0.5f;
		s_fire_glow_indoors = 0.25f;
		s_dust = 0.5f;
		s_dust_in_rain = false;
		s_wisps = 0.6f;
		s_sun_glow = 0.6f;
		s_veil = 0.4f;
		s_sun_colour = 0.75f;
		s_soft_shafts = 0.45f;
		s_midday = 0.5f;
		s_fire_shadows = false;
		s_rays_off = false;
		s_fire_lights = 32;
		s_extinction = false;
		s_divisor = s_presets[2].divisor;
		s_steps = s_presets[2].steps;
		s_max_distance = s_presets[2].distance;
		s_preset = 2;
		changed = true;
	}
	ImGui::SetItemTooltip("Look and quality back to how the mod comes (High). The toggle key stays.");
	if (changed)
		save_settings();

	ImGui::Spacing();
	if (ImGui::CollapsingHeader("Details"))
	{
		s_details_report.clear();
		ImGui::Checkbox("Show the light alone", &s_shafts_only);
		ImGui::SameLine();
		ImGui::Checkbox("Show the shadow cascades", &s_show_cascades);
		if (ImGui::IsItemHovered())
			ImGui::SetTooltip("Each point in the colour of the sun's shadow map cascade it falls in:\ngreen nearest, then yellow, orange, red; blue in none (counted as sunlit)");
		ImGui::SameLine();
		ImGui::Checkbox("Show the fire shadow atlas", &s_show_atlas);
		if (ImGui::IsItemHovered())
			ImGui::SetTooltip("The game's shadow atlas of its fires and lamps on the left of the screen (nearer is brighter),\nthe places of the lights that glow framed in colour; beside it, the scene tinted where those\nlights leave it in shadow (needs Fire glow above 0 and Fire shadows on)");
		ImGui::SameLine();
		ImGui::Checkbox("Show what the rays hit", &s_show_rays);
		if (ImGui::IsItemHovered())
			ImGui::SetTooltip("The game's scene for its rays as the fires' shadows see it: each thing in a colour of its own,\n"
				"each of its triangles a little lighter or darker (a coarser model far away: larger patches), nearer brighter.\n"
				"Leaves and what else is not opaque are left out, as the shadows leave them. Every eighth line blue where the\n"
				"game's second scene was used. Needs ray tracing or path tracing on.");
		ImGui::SetItemTooltip("The added haze on black, the shadows taken out of the game's haze in red.");
		const uint64_t now = s_frame.load();
		detail("%s%s", s_hdr_status, s_hdr_frame != 0 && now - s_hdr_frame > 16 ? "  [not this frame: the post-processing draw was not seen]" : "");
		detail("%s", volumetric::status());
		detail("%s", s_counts_text);
		{
			const trouble_totals &t = s_trouble;
			char last[48] = "never";
			if (t.last_bad != 0)
				std::snprintf(last, sizeof(last), "the last %llu s ago", static_cast<unsigned long long>((GetTickCount64() - t.last_bad) / 1000));
			detail("Since the game started (%llu min): light left out of frames: waited for the depth %llu, no data %llu, no sun shadows %llu, "
				"image or camera not usable %llu; second post-processing draws %llu, image changes %llu; light without last frame's to blend "
				"(not at a cut; a few after loads) %llu; switched indoors/outdoors %llu; cuts %llu. Seconds with any of these but cuts: %llu, %s",
				static_cast<unsigned long long>(t.seconds / 60), static_cast<unsigned long long>(t.no_depth), static_cast<unsigned long long>(t.no_data),
				static_cast<unsigned long long>(t.no_shadows), static_cast<unsigned long long>(t.not_usable), static_cast<unsigned long long>(t.second_draws), static_cast<unsigned long long>(t.image_changes),
				static_cast<unsigned long long>(t.no_history), static_cast<unsigned long long>(t.indoor_flips), static_cast<unsigned long long>(t.cuts),
				static_cast<unsigned long long>(t.bad_seconds), last);
		}
		detail("%s", s_changes_text);
		const uint64_t post_seen = s_post_seen_frame.load();
		if (post_seen == 0 || s_frame.load() - post_seen > 300)
			detail("Post-processing draw (pixel shader %08X) not seen: candidates go into ReShade.log", s_post_hash);
		else
			detail("Post-processing draw: pixel shader %08X; the light went in before its pipeline %u times last second, at the draw %u%s; the scene's depth switched %u times since the start (not counting loads)",
				s_post_used.load(), s_early_second, s_at_draw_second, s_before_tone_bind ? "" : " (turned off in Developer tools)", s_depth_switches.load());
		{
			std::lock_guard<std::mutex> lock(s_data_mutex);
			detail("Scene in the depth: %.0f x %.0f at %.0f, %.0f of %u x %u", s_depth_rect_used[2], s_depth_rect_used[3],
				s_depth_rect_used[0], s_depth_rect_used[1], s_depth_size_used[0], s_depth_size_used[1]);
		}

		frame_data fog;
		{
			std::lock_guard<std::mutex> lock(s_data_mutex);
			fog.has_g = s_data.has_g;
			fog.g_frame = s_data.g_frame;
			std::memcpy(fog.g[39], s_data.g[39], sizeof(float) * 4 * 12);
		}
		if (fog.has_g)
			detail("Game fog: density %.5f /m, height falloff %.4f /m, sunlight %.2f; colours toward the sun %.2f %.2f %.2f, away %.2f %.2f %.2f (%llu frames ago)",
				fog.g[43][0], fog.g[43][1], fog.g[50][0], fog.g[39][0], fog.g[39][1], fog.g[39][2], fog.g[41][0], fog.g[41][1], fog.g[41][2],
				static_cast<unsigned long long>(s_frame.load() - fog.g_frame));
		else if (s_follow_weather)
			detail("Game fog: not read yet (b12 from %s)", s_globals_source);
		if (fog_mod.loaded)
			detail("Fog Remastered: Sun and moon light %s, Sun rays %s, Flame light %s (its w3fog.ini)", fog_mod.sun ? "on" : "off",
				fog_mod.rays ? "on" : "off", fog_mod.flames ? "on" : "off");
		medium m;
		{
			std::lock_guard<std::mutex> lock(s_data_mutex);
			m = s_medium;
		}
		if (m.height != 0.0f)
			detail("Light's air (%s): %.5f /m, %.0f m high; with the sun at %.0f degrees, density and extra haze at %.0f%% (Haze kept at midday)",
				m.from_game ? "the game's weather" : "a clear day", m.density, m.height,
				std::asin(std::clamp(s_light_height, -1.0f, 1.0f)) * 57.29578f, s_midday_now * 100.0f);
		const float share = volumetric::sunlit_share();
		if (share >= 0.0f)
			detail("Sunlit air in view: %.1f%% (eased %.1f%%), around the camera %.0f%% (eased %.0f%%); shadows in the game's haze at %.0f%%, fire glow %.0f%% outdoors",
				share * 100.0f, s_sunlit_eased * 100.0f, std::max(volumetric::openness(), 0.0f) * 100.0f, s_around_eased * 100.0f,
				s_open_air * 100.0f, s_glow_outdoors * 100.0f);
			if (s_light_height < LIGHT_LOWEST)
				detail("  (the shadows' light is at the horizon or under it: the place is taken as open)");
			if (s_moonlight && s_game_interior < 0)
				detail("  (moonlight: indoors cannot be told by it, the fire glow takes its outdoor strength)");
			const int companion = s_get_companion_state != nullptr ? s_get_companion_state() : 0;
			{
				cpu_timing::set_wanted();
				const cpu_timing::report cpu = cpu_timing::last_second();
				// Measured per present; shown per frame of the game (with frame generation there are 2 to 6 presents to one:
				// per present the figures looked that many times smaller than what the game's threads pay a frame)
				const float per_light = s_presents_per_light.load();
				const double k = per_light >= 1.0f ? per_light : 1.0;
				if (!cpu.valid)
					detail("CPU in the add-on's handlers: measuring (only while Details is open)...");
				else
					detail("CPU in the add-on's handlers: %.2f ms per %s (light %.2f, capture %.2f, other %.2f, bound tables %.2f, descriptors %.2f), %.0f calls; waited for the lists' lock %.2f ms (%.0f times)",
						(cpu.part_ms[0] + cpu.part_ms[1] + cpu.part_ms[2] + cpu.part_ms[3] + cpu.part_ms[4]) * k,
						per_light >= 1.5f ? "frame of the game (frame generation's own frames left out)" : per_light >= 1.0f ? "frame" : "present",
						cpu.part_ms[0] * k, cpu.part_ms[1] * k, cpu.part_ms[2] * k, cpu.part_ms[3] * k, cpu.part_ms[4] * k,
						cpu.calls_per_frame * k, cpu.lock_wait_ms * k, static_cast<double>(cpu.lock_waits) * k);
			}
			uint64_t told_age = 0;
			if (s_get_interior != nullptr)
				s_get_interior(&told_age);
			char kept[96] = "";
			if (s_game_interior >= 0 && !s_covered && told_age >= COMPANION_FRESH_MS && told_age != UINT64_MAX)
				std::snprintf(kept, sizeof(kept), " (as told %.0f s ago: kept while the script is quiet)", told_age / 1000.0);
			detail("Indoors: %s%s", s_covered ? "the game says outdoors, but no light reaches the air around: taken as indoors" :
				s_covered_since != 0 ? "told by the game: outdoors (companion); no light reaches the air around, taken as indoors if that lasts 3 s" :
				s_game_interior >= 0 ? (s_game_interior == 1 ? "told by the game: indoors (companion)" : "told by the game: outdoors (companion)") :
				s_get_interior == nullptr ? "guessed from the shadows (the companion, TrueVolumetricLight.asi, is not installed)" :
				companion == -1 ? "guessed: the companion found no Witcher Native Bridge" :
				companion == -2 ? "guessed: the companion needs a newer Witcher Native Bridge" :
				"guessed: the companion's script has not told lately (its mod folder missing, not in the world yet, or quiet for 30 s)", kept);
			if (s_wind_source == 1)
				detail("Wind: the game's, by Geralt (companion): %.2f %.2f %.2f, strength %.2f; the haze drifts %.1f m/s (the weather's row: %.2f)", s_wind_raw[0], s_wind_raw[1], s_wind_raw[2],
					std::sqrt(s_wind_raw[0] * s_wind_raw[0] + s_wind_raw[1] * s_wind_raw[1] + s_wind_raw[2] * s_wind_raw[2]), s_wind_speed, s_weather_wind_row);
			else if (s_wind_source == 2)
				detail("Wind: how strong from the weather (a guess, %.2f), the way fixed%s; the haze drifts %.1f m/s", s_wind_raw[0],
					s_get_interior != nullptr && s_get_wind == nullptr ? " (the companion is older than 0.2.5: no wind from it)" : "", s_wind_speed);
			else
				detail("Wind: not known%s; the haze drifts %.1f m/s one way", s_wind_row.load() == WIND_ROW_502 ? " (on patch 5.02 only the Companion tells it)" : "", s_wind_speed);
			detail("Rain: %s (the game's flag %.0f); the dust in the open at %.0f%%%s", s_rain_flag > 0.5f ? "yes" : "no", s_rain_flag,
				100.0f * (s_dust_in_rain ? 1.0f : 1.0f - s_rain_now), s_dust_in_rain ? " (Dust in the rain on)" : "");
			detail("The game's clock: %s", !s_game_clock_moves ? "not seen moving yet (the wisps and dust go by the wall clock)" :
				game_paused() ? "paused (photo mode or a menu): the wisps, dust and fire flicker hold still" : "running");
		{
			std::lock_guard<cpu_timing::counted_mutex> lock(s_lists_mutex);
			const bool seen = s_lights_range_frame != 0 && game_frame() - s_lights_range_frame <= 32;
			detail("Point lights: %s", s_fire_glow <= 0.0f && s_fire_glow_indoors <= 0.0f ? "off" : seen ? s_fire_lights > 64 ? "the game's list found, the 128 nearest and brightest glow" : "the game's list found, the 32 nearest and brightest glow" :
				"the game's list not found (its lighting pass not seen)");
			detail("Their shadow atlas: %s; cube shadows: %s", s_atlas.load() != 0 ? s_atlas_text : "not seen",
				s_cubes.load() != 0 ? s_cubes_text : "not seen");
			detail("The terrain's shadows: %s", s_terrain.load() != 0 ? s_terrain_text : "not seen");
			const uint32_t ray_state = s_ray_state.load();
			detail("Fire shadows by rays: shader %s; %s", volumetric::ray_status(),
				ray_state == 0 ? "Fire shadows off" : ray_state == 1 ? "from the atlas (By rays unticked)" :
				ray_state == 2 ? "no ray-traced scene this frame (ray tracing and path tracing off): from the atlas" :
				ray_state == 4 ? "the game's scene is new, waiting for it to settle: from the atlas meanwhile" : "cast into the game's scene");
			if (ray_state == 3)
				detail("  the game's scene: %u instances%s", s_ray_instances.load(),
					s_ray_beside_settling.load() ? " (another address settles meanwhile)" : "");
			if (ray_state >= 2)
				detail("%s", scene_list_text().c_str());
		}
		ImGui::Spacing();
		if (ImGui::Button("Copy report for a bug report"))
		{
			const std::string report = build_report(runtime);
			ImGui::SetClipboardText(report.c_str());
			s_report_copied = GetTickCount64();
		}
		ImGui::SetItemTooltip("Copies the mod's version, your GPU, the settings, these details, the other add-ons\n"
			"and the problems in ReShade.log: paste it into your comment on Nexus.");
		if (s_report_copied != 0 && GetTickCount64() - s_report_copied < 4000)
		{
			ImGui::SameLine();
			ImGui::TextUnformatted("Copied: paste it into your comment (Ctrl+V)");
		}
	}
}

void light::draw_developer(effect_runtime *runtime)
{
	// Weather snapshots: the game's per-frame (b0) and global (b12) constants, to find where it keeps its fog and weather
	ImGui::InputText("Snapshot name (weather, time)", s_snapshot_label, sizeof(s_snapshot_label));
	if (ImGui::Button("Save weather snapshot"))
		arm_snapshot();
	ImGui::SameLine();
	ImGui::TextUnformatted(s_snapshot_status);
	if (ImGui::Button("Dump the game's lights"))
	{
		{
			std::lock_guard<cpu_timing::counted_mutex> lock(s_lists_mutex);
			s_lights_range = {};
		}
		s_lights_dump = 1;
		std::snprintf(s_lights_status, sizeof(s_lights_status), "Armed: close the menu");
	}
	ImGui::SameLine();
	ImGui::TextUnformatted(s_lights_status);
	ImGui::Separator();

	if (ImGui::Checkbox("Put the light in before the tone mapper's pipeline", &s_before_tone_bind))
		save_settings();
	ImGui::SetItemTooltip("On (0.2.7): the light goes in a little before the tone mapper, where it cannot make the\n"
		"whole picture pulse between a brighter and a darker look. Off: at the tone mapper's draw, as up to 0.2.6.");
	ImGui::Separator();

	if (ImGui::Checkbox("Shadow debug view (green: sunlit, red: in shadow)", &s_debug))
		apply_technique_state(runtime);
	ImGui::Combo("Debug colours", &s_debug_mode,
		"Sunlit / shadow\0Cascades (0 blue, 1 green, 2 yellow, 3 magenta)\0Shadow only, no tint\0Depth (white near, magenta = no depth)\0World position (1 m grid)\0");
	ImGui::SliderFloat("Depth bias", &s_bias, 0.0f, 0.005f, "%.5f");
	ImGui::SliderFloat("Tint strength", &s_strength, 0.0f, 1.0f, "%.2f");
	ImGui::TextUnformatted(s_effect_status);
	const effect_technique tech = runtime->find_technique(EFFECT, "W3VL_ShadowDebug");
	if (tech.handle != 0)
		ImGui::Text("Shadow debug view (%s): loaded", EFFECT);
	else
		ImGui::TextDisabled("Shadow debug view: not installed (development only, the light does not need it)");

	frame_data data;
	{
		std::lock_guard<std::mutex> lock(s_data_mutex);
		data = s_data;
	}
	if (data.view_frame != 0)
	{
		ImGui::Text("Sun direction: %.3f %.3f %.3f  colour: %.1f %.1f %.1f", data.f[9][0], data.f[9][1], data.f[9][2], data.f[10][0], data.f[10][1], data.f[10][2]);
		ImGui::Text("Camera: %.1f %.1f %.1f", data.v[36][0], data.v[36][1], data.v[36][2]);
	}
	for (int c = 0; c < 4; ++c)
	{
		const float *r = data.cascade[c][0];
		const float len = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]);
		if (data.cascade_frame[c] != 0 && len > 0.0f)
			ImGui::Text("Cascade %d: %.0f m across", c, 2.0f / len);
		else
			ImGui::Text("Cascade %d: not seen yet", c);
	}
}

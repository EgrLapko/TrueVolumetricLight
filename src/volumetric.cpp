#include "volumetric.hpp"
#include "embedded_shader.hpp"
#include "dxc_compile.hpp"
#include <d3d12.h>
#include <d3dcompiler.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace reshade::api;

namespace
{
	constexpr uint32_t CB_SLOT = 2048;  // bytes per frame's constants (root CBVs need 256 byte alignment)
	constexpr uint32_t CB_SLOTS = 16;   // frames in flight the ring covers
	constexpr uint32_t SRV_COUNT = 9;   // t0..t8 of the shaders, in one table
	static_assert(sizeof(volumetric::constants) <= CB_SLOT, "the constants outgrew their slot of the ring");
	// Replaced pipelines and textures are destroyed this many presents later and no sooner than KEEP_MS, when the GPU
	// is done. Presents alone were too few with frame generation: at x6, 16 of them are under three frames of the game.
	constexpr uint64_t KEEP_FRAMES = 16;
	constexpr uint64_t KEEP_MS = 1000;

	// Readback slots that copies go into in turn (the timer, the haze's sums, the globals, the lights dump), each read
	// once AGE more copies were made since (the GPU is done with it)
	template <uint32_t SLOTS, uint64_t AGE>
	struct readback_ring
	{
		static_assert(AGE < SLOTS, "a slot has to be old enough to read before the ring comes round to it again");
		uint64_t slot_copy[SLOTS] = {}; // the number of the copy in each slot (0: empty)
		uint64_t copies = 0, read = 0;

		// The slot the next copy goes into; once it is recorded, wrote(slot)
		uint32_t next() const { return static_cast<uint32_t>(copies % SLOTS); }
		void wrote(uint32_t slot) { slot_copy[slot] = ++copies; }
		// The newest slot old enough and not read yet (-1: none); once read, consumed(slot)
		int ready() const
		{
			int best = -1;
			for (uint32_t i = 0; i < SLOTS; ++i)
				if (slot_copy[i] > read && copies - slot_copy[i] >= AGE && (best < 0 || slot_copy[i] > slot_copy[best]))
					best = static_cast<int>(i);
			return best;
		}
		void consumed(int slot) { read = slot_copy[slot]; }
	};

	std::mutex s_mutex;
	char s_status[256] = "Shaders not compiled yet.";

	FILETIME s_shader_time = {};
	uint64_t s_file_looked = 0; // GetTickCount64 when the shader file was last looked at
	pipeline_layout s_layout = {};
	pipeline s_scatter = {}, s_composite = {};
	struct retired_pipeline
	{
		uint64_t update, time;
		pipeline pipe;
	};
	std::vector<retired_pipeline> s_retired;
	uint64_t s_updates = 0;

	bool kept_long_enough(uint64_t update, uint64_t time)
	{
		return s_updates - update > KEEP_FRAMES && GetTickCount64() - time > KEEP_MS;
	}

	resource s_cb = {};
	uint32_t s_cb_index = 0;

	// The game's global constants (b12): copied by CSCopyGlobals into s_g_out, then into a slot of s_g_readback, read
	// once the GPU is done
	constexpr uint32_t G_BYTES = 352 * 16;
	constexpr uint64_t GLOBALS_BYTES_LEAST = 256 * 16; // the rows read (fog to G[50], the wind's G[205]) are within it
	constexpr uint32_t G_SLOTS = 8;
	constexpr uint64_t G_SLOT_AGE = 4;  // copies made since, before a slot is read
	pipeline s_copy_globals = {};

	// The game's point lights the glow uses, picked by CSPickLights in the same frame, in u2: up to 128 picked (position
	// and radius, colour: 32 bytes each), 192 tracked from frame to frame, the picked ones' and the tracked ones'
	// places in the shadow atlas (32 bytes each), how far each picked one moved (16 bytes each) and how far each tracked
	// one is shown (4 bytes each; the shader's PICKED_LIGHTS, TRACKED and SHOWN_BASE). s_point_fresh: just made,
	// nothing of it to keep.
	pipeline s_pick_lights = {};
	pipeline s_dust = {};           // the dust's motes, a pass of their own after the composite
	// The mod's own copy of the point lights' shadows (CSCacheShadows, optional like the dust: a shader file from before
	// 0.2.4 has none, and reads the game's atlas as before): six tiles for each light we follow, copied from the game's
	// atlas every frame the game has them there. The game gives, takes and moves those places as the camera moves, and
	// read straight from its atlas the shadows in the glow came and went with the camera's angle.
	pipeline s_cache_shadows = {};
	resource s_shadow_cache = {};
	resource_view s_shadow_cache_srv = {}, s_shadow_cache_uav = {};
	constexpr uint32_t CACHE_WIDTH = 8 * 3 * 128, CACHE_HEIGHT = 8 * 2 * 128; // (the shader's CACHE_ACROSS and CACHE_TILE)

	bool ensure_shadow_cache(device *dev)
	{
		if (s_shadow_cache.handle != 0)
			return s_shadow_cache_srv.handle != 0 && s_shadow_cache_uav.handle != 0;
		return dev->create_resource(resource_desc(CACHE_WIDTH, CACHE_HEIGHT, 1, 1, format::r16_float, 1, memory_heap::default_,
				resource_usage::shader_resource | resource_usage::unordered_access), nullptr, resource_usage::unordered_access, &s_shadow_cache) &&
			dev->create_resource_view(s_shadow_cache, resource_usage::shader_resource, resource_view_desc(format::r16_float), &s_shadow_cache_srv) &&
			dev->create_resource_view(s_shadow_cache, resource_usage::unordered_access, resource_view_desc(format::r16_float), &s_shadow_cache_uav);
	}
	resource s_point_buf = {};
	resource_view s_point_uav = {};
	bool s_point_fresh = false;
	constexpr uint32_t POINT_BUF_BYTES = 128 * 32 + 192 * 32 + 128 * 32 + 192 * 32 + 128 * 16 + 192 * 4;

	bool ensure_point_buf(device *dev)
	{
		if (s_point_buf.handle != 0)
			return true;
		s_point_fresh = true;
		return dev->create_resource(resource_desc(POINT_BUF_BYTES, memory_heap::default_, resource_usage::unordered_access), nullptr, resource_usage::unordered_access, &s_point_buf) &&
			dev->create_resource_view(s_point_buf, resource_usage::unordered_access, resource_view_desc(format::r32_typeless, 0, POINT_BUF_BYTES / 4), &s_point_uav);
	}
	resource s_g_out = {}, s_g_readback = {};
	resource_view s_g_out_uav = {};
	readback_ring<G_SLOTS, G_SLOT_AGE> s_g_ring;

	// The half resolution light, two of them: each frame one is written, blended with the other (last frame's,
	// reprojected)
	resource s_scatter_tex[2] = {};
	resource_view s_scatter_srv[2] = {}, s_scatter_uav[2] = {};
	uint32_t s_scatter_width = 0, s_scatter_height = 0;
	bool s_built_in = false;        // the shaders in use came with the add-on, not from the file
	uint32_t s_current = 0;         // the one written this frame
	uint64_t s_history_frame = 0;   // frame the other one was written in (0: holds nothing usable)
	uint64_t s_history_time = 0;    // GetTickCount64 when it was written

	// The light at the game's resolution, two in the same way: edges, which the coarser, jittered depth gives only
	// roughly, settle over frames
	resource s_accum_tex[2] = {};
	resource_view s_accum_srv[2] = {}, s_accum_uav[2] = {};
	uint32_t s_accum_width = 0, s_accum_height = 0;

	// The fires' glow at the game's resolution, the same way (cut off at the coarser depth, it came out in steps around
	// a character in front of a fire)
	resource s_glow_tex[2] = {};
	resource_view s_glow_srv[2] = {}, s_glow_uav[2] = {};

	// The scene's glow in the haze (0.2.6): the scene's light at a quarter of the image each way and four levels down
	// from it, each half as wide (the shader's VEIL_LEVELS), resting in the unordered access state. Its passes are
	// optional like the dust's: a shader file without them leaves it out.
	constexpr uint32_t VEIL_LEVELS = 5;
	pipeline s_veil_first = {}, s_veil_down = {}, s_veil_up = {}, s_veil_apply = {};
	resource s_veil_tex[VEIL_LEVELS] = {};
	resource_view s_veil_srv[VEIL_LEVELS] = {}, s_veil_uav[VEIL_LEVELS] = {};
	uint32_t s_veil_size[VEIL_LEVELS][2] = {};
	uint32_t s_veil_for[2] = {}; // the image size they were made for

	// Textures replaced while frames may still use them: destroyed KEEP_FRAMES later (at once, the GPU faulted when the
	// image size changed after a load or photo mode)
	struct retired_texture
	{
		uint64_t update, time;
		resource tex;
		resource_view srv, uav;
	};
	std::vector<retired_texture> s_retired_textures;

	void destroy_texture(device *dev, const retired_texture &t)
	{
		if (t.srv.handle) dev->destroy_resource_view(t.srv);
		if (t.uav.handle) dev->destroy_resource_view(t.uav);
		if (t.tex.handle) dev->destroy_resource(t.tex);
	}

	void retire_textures(resource (&tex)[2], resource_view (&srv)[2], resource_view (&uav)[2])
	{
		for (int i = 0; i < 2; ++i)
		{
			if (tex[i].handle != 0 || srv[i].handle != 0 || uav[i].handle != 0)
				s_retired_textures.push_back({ s_updates, GetTickCount64(), tex[i], srv[i], uav[i] });
			srv[i] = uav[i] = {};
			tex[i] = {};
		}
	}

	// Two textures that rest in the unordered access state between frames
	bool create_textures(device *dev, uint32_t w, uint32_t h, format fmt, resource (&tex)[2], resource_view (&srv)[2], resource_view (&uav)[2])
	{
		for (int i = 0; i < 2; ++i)
			if (!dev->create_resource(resource_desc(w, h, 1, 1, fmt, 1, memory_heap::default_,
					resource_usage::shader_resource | resource_usage::unordered_access), nullptr, resource_usage::unordered_access, &tex[i]) ||
				!dev->create_resource_view(tex[i], resource_usage::shader_resource, resource_view_desc(fmt), &srv[i]) ||
				!dev->create_resource_view(tex[i], resource_usage::unordered_access, resource_view_desc(fmt), &uav[i]))
				return false;
		return true;
	}

	bool ensure_veil(device *dev, uint32_t width, uint32_t height)
	{
		if (s_veil_tex[0].handle != 0 && s_veil_for[0] == width && s_veil_for[1] == height)
			return true;
		for (uint32_t i = 0; i < VEIL_LEVELS; ++i)
		{
			if (s_veil_tex[i].handle != 0 || s_veil_srv[i].handle != 0 || s_veil_uav[i].handle != 0)
				s_retired_textures.push_back({ s_updates, GetTickCount64(), s_veil_tex[i], s_veil_srv[i], s_veil_uav[i] });
			s_veil_tex[i] = {};
			s_veil_srv[i] = s_veil_uav[i] = {};
		}
		s_veil_for[0] = s_veil_for[1] = 0;
		uint32_t w = (width + 3) / 4, h = (height + 3) / 4;
		for (uint32_t i = 0; i < VEIL_LEVELS; ++i)
		{
			s_veil_size[i][0] = w;
			s_veil_size[i][1] = h;
			const format fmt = format::r16g16b16a16_float;
			if (!dev->create_resource(resource_desc(w, h, 1, 1, fmt, 1, memory_heap::default_, resource_usage::shader_resource | resource_usage::unordered_access),
					nullptr, resource_usage::unordered_access, &s_veil_tex[i]) ||
				!dev->create_resource_view(s_veil_tex[i], resource_usage::shader_resource, resource_view_desc(fmt), &s_veil_srv[i]) ||
				!dev->create_resource_view(s_veil_tex[i], resource_usage::unordered_access, resource_view_desc(fmt), &s_veil_uav[i]))
				return false;
			w = std::max((w + 1) / 2, 1u);
			h = std::max((h + 1) / 2, 1u);
		}
		s_veil_for[0] = width;
		s_veil_for[1] = height;
		return true;
	}

	// How long our passes take on the GPU: timestamps before and after them, resolved into a readback slot and read a
	// few frames later
	constexpr uint32_t TIMER_SLOTS = 8;
	constexpr uint64_t TIMER_AGE = 4;
	ID3D12QueryHeap *s_timer_heap = nullptr;
	resource s_timer_readback = {};
	readback_ring<TIMER_SLOTS, TIMER_AGE> s_timer_ring;
	uint64_t s_timestamp_frequency = 0;
	double s_gpu_ms = -1.0;  // smoothed

	bool ensure_timer(device *dev)
	{
		if (s_timer_heap == nullptr)
		{
			D3D12_QUERY_HEAP_DESC desc = {};
			desc.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
			desc.Count = TIMER_SLOTS * 2;
			if (FAILED(reinterpret_cast<ID3D12Device *>(dev->get_native())->CreateQueryHeap(&desc, IID_PPV_ARGS(&s_timer_heap))))
				return false;
		}
		return s_timer_readback.handle != 0 ||
			dev->create_resource(resource_desc(TIMER_SLOTS * 16, memory_heap::readback, resource_usage::copy_dest), nullptr, resource_usage::copy_dest, &s_timer_readback);
	}

	// The newest finished measurement into s_gpu_ms
	void read_timer(device *dev)
	{
		const int best = s_timer_ring.ready();
		if (best < 0 || s_timestamp_frequency == 0)
			return;
		void *data = nullptr;
		if (!dev->map_buffer_region(s_timer_readback, static_cast<uint64_t>(best) * 16, 16, map_access::read_only, &data) || data == nullptr)
			return;
		uint64_t ticks[2];
		std::memcpy(ticks, data, sizeof(ticks));
		dev->unmap_buffer_region(s_timer_readback);
		s_timer_ring.consumed(best);
		if (ticks[1] <= ticks[0])
			return;
		const double ms = static_cast<double>(ticks[1] - ticks[0]) * 1000.0 / static_cast<double>(s_timestamp_frequency);
		if (ms > 1000.0)
			return;
		s_gpu_ms = s_gpu_ms < 0.0 ? ms : s_gpu_ms * 0.95 + ms * 0.05;
	}

	// Views of the game's resources, by resource
	std::unordered_map<uint64_t, resource_view> s_target_uavs, s_csm_srvs;

	// The fires' shadows by rays (0.3.0, see CSRayShadows): compiled by DXC from the same file (FXC cannot: Shader
	// Model 6.5), with a root signature of its own: b0 the constants, t0 the depth, u2 the picked lights, t9 t10 the game's
	// two scenes, u4 the result (at the light's resolution, 16 bits per light: see the shader; resting in the unordered
	// access state). The scenes' views are made each frame in a small heap of our own that shaders do not see;
	// push_descriptors copies them from there.
	pipeline_layout s_ray_layout = {};
	pipeline s_ray_shadows = {};
	resource s_ray_tex = {};
	resource_view s_ray_srv = {}, s_ray_uav = {};
	uint32_t s_ray_width = 0, s_ray_height = 0;
	ID3D12DescriptorHeap *s_ray_heap = nullptr;
	UINT s_ray_increment = 0;
	uint64_t s_ray_scene[2] = {};
	char s_ray_status[512] = "not compiled yet";

	bool ensure_ray_layout(device *dev)
	{
		if (s_ray_layout.handle != 0)
			return true;
		descriptor_range cb = {};
		cb.dx_register_index = 0;
		cb.count = 1;
		cb.visibility = shader_stage::compute;
		cb.type = descriptor_type::constant_buffer;
		descriptor_range depth = cb;
		depth.type = descriptor_type::texture_shader_resource_view;
		descriptor_range points = cb;
		points.dx_register_index = 2;
		points.type = descriptor_type::buffer_unordered_access_view;
		descriptor_range scenes = cb;
		scenes.dx_register_index = 9;
		scenes.count = 2;
		scenes.type = descriptor_type::shader_resource_view;
		descriptor_range out = cb;
		out.dx_register_index = 4;
		out.type = descriptor_type::texture_unordered_access_view;
		const pipeline_layout_param params[5] = { pipeline_layout_param(cb), pipeline_layout_param(depth), pipeline_layout_param(points),
			pipeline_layout_param(scenes), pipeline_layout_param(out) };
		return dev->create_pipeline_layout(5, params, &s_ray_layout);
	}

	bool ensure_ray_texture(device *dev, uint32_t w, uint32_t h)
	{
		if (s_ray_tex.handle != 0 && s_ray_width == w && s_ray_height == h)
			return true;
		if (s_ray_tex.handle != 0 || s_ray_srv.handle != 0 || s_ray_uav.handle != 0)
			s_retired_textures.push_back({ s_updates, GetTickCount64(), s_ray_tex, s_ray_srv, s_ray_uav });
		s_ray_tex = {};
		s_ray_srv = s_ray_uav = {};
		s_ray_width = s_ray_height = 0;
		const format fmt = format::r32g32b32a32_uint;
		if (!dev->create_resource(resource_desc(w, h, 1, 1, fmt, 1, memory_heap::default_, resource_usage::shader_resource | resource_usage::unordered_access),
				nullptr, resource_usage::unordered_access, &s_ray_tex) ||
			!dev->create_resource_view(s_ray_tex, resource_usage::shader_resource, resource_view_desc(fmt), &s_ray_srv) ||
			!dev->create_resource_view(s_ray_tex, resource_usage::unordered_access, resource_view_desc(fmt), &s_ray_uav))
			return false;
		s_ray_width = w;
		s_ray_height = h;
		return true;
	}

	// The views of the game's two scenes, at its addresses of this frame
	bool ray_scene_views(ID3D12Device *native, resource_view (&views)[2])
	{
		if (s_ray_heap == nullptr)
		{
			D3D12_DESCRIPTOR_HEAP_DESC hd = {};
			hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
			hd.NumDescriptors = 2;
			if (FAILED(native->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&s_ray_heap))))
				return false;
			s_ray_increment = native->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		}
		for (UINT i = 0; i < 2; ++i)
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC vd = {};
			vd.ViewDimension = D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE;
			vd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
			vd.RaytracingAccelerationStructure.Location = s_ray_scene[i] != 0 ? s_ray_scene[i] : s_ray_scene[0];
			D3D12_CPU_DESCRIPTOR_HANDLE handle = s_ray_heap->GetCPUDescriptorHandleForHeapStart();
			handle.ptr += static_cast<SIZE_T>(i) * s_ray_increment;
			native->CreateShaderResourceView(nullptr, &vd, handle);
			views[i] = { static_cast<uint64_t>(handle.ptr) };
		}
		return true;
	}

	bool compile(const std::string &source, const char *path, const char *entry, std::vector<uint8_t> &code, std::string &errors)
	{
		ID3DBlob *blob = nullptr, *messages = nullptr;
		const HRESULT hr = D3DCompile(source.data(), source.size(), path, nullptr, nullptr, entry, "cs_5_1", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &blob, &messages);
		if (messages != nullptr)
		{
			errors.assign(static_cast<const char *>(messages->GetBufferPointer()), messages->GetBufferSize());
			messages->Release();
		}
		if (FAILED(hr) || blob == nullptr)
			return false;
		code.assign(static_cast<const uint8_t *>(blob->GetBufferPointer()), static_cast<const uint8_t *>(blob->GetBufferPointer()) + blob->GetBufferSize());
		blob->Release();
		return true;
	}

	// The root signature: b0 the constants (root CBV), t0..t7, u0..u1 and u3 (tables filled with push_descriptors), b2
	// the game's b13 for its terrain shadows (root CBV), b1
	// the game's global constants (root CBV) and u2 our copy of them (root UAV)
	bool ensure_layout(device *dev)
	{
		if (s_layout.handle != 0)
			return true;
		descriptor_range cb = {};
		cb.dx_register_index = 0;
		cb.count = 1;
		cb.visibility = shader_stage::compute;
		cb.type = descriptor_type::constant_buffer;
		descriptor_range srvs = cb;
		srvs.count = SRV_COUNT;
		srvs.type = descriptor_type::texture_shader_resource_view;
		descriptor_range uav = cb;
		uav.type = descriptor_type::texture_unordered_access_view;
		uav.count = 2;
		descriptor_range globals = cb;
		globals.dx_register_index = 1;
		descriptor_range globals_out = cb;
		globals_out.dx_register_index = 2;
		globals_out.type = descriptor_type::buffer_unordered_access_view;
		descriptor_range glow_out = uav;
		glow_out.dx_register_index = 3;
		glow_out.count = 1;
		descriptor_range terrain_rows = cb;
		terrain_rows.dx_register_index = 2;
		const pipeline_layout_param params[7] = { pipeline_layout_param(cb), pipeline_layout_param(srvs), pipeline_layout_param(uav),
			pipeline_layout_param(globals), pipeline_layout_param(globals_out), pipeline_layout_param(glow_out), pipeline_layout_param(terrain_rows) };
		return dev->create_pipeline_layout(7, params, &s_layout);
	}

	bool create_compute(device *dev, const std::vector<uint8_t> &code, pipeline &out, pipeline_layout layout = {})
	{
		shader_desc desc = {};
		desc.code = code.data();
		desc.code_size = code.size();
		pipeline_subobject subobject = { pipeline_subobject_type::compute_shader, 1, &desc };
		return dev->create_pipeline(layout.handle != 0 ? layout : s_layout, 1, &subobject, &out);
	}

	bool ensure_resources(device *dev, uint32_t width, uint32_t height, uint32_t divisor)
	{
		if (s_cb.handle == 0 &&
			!dev->create_resource(resource_desc(CB_SLOT * CB_SLOTS, memory_heap::upload, resource_usage::constant_buffer), nullptr, resource_usage::cpu_access, &s_cb))
			return false;
		const uint32_t sw = (width + divisor - 1) / divisor, sh = (height + divisor - 1) / divisor;
		if (s_scatter_tex[0].handle != 0 && s_scatter_width == sw && s_scatter_height == sh &&
			s_accum_tex[0].handle != 0 && s_accum_width == width && s_accum_height == height && s_glow_tex[0].handle != 0)
			return true;
		s_history_frame = 0;
		retire_textures(s_scatter_tex, s_scatter_srv, s_scatter_uav);
		retire_textures(s_accum_tex, s_accum_srv, s_accum_uav);
		retire_textures(s_glow_tex, s_glow_srv, s_glow_uav);
		char text[128];
		std::snprintf(text, sizeof(text), "TrueVolumetricLight: light textures made for a %ux%u image", width, height);
		reshade::log::message(reshade::log::level::info, text);
		s_scatter_width = s_scatter_height = s_accum_width = s_accum_height = 0;
		// 32 bit floats: two layers of the haze, the near one and the distances packed as halves (see PackLayers)
		if (!create_textures(dev, sw, sh, format::r32g32b32a32_float, s_scatter_tex, s_scatter_srv, s_scatter_uav) ||
			!create_textures(dev, width, height, format::r16g16_float, s_accum_tex, s_accum_srv, s_accum_uav) ||
			!create_textures(dev, width, height, format::r11g11b10_float, s_glow_tex, s_glow_srv, s_glow_uav))
			return false;
		s_scatter_width = sw;
		s_scatter_height = sh;
		s_accum_width = width;
		s_accum_height = height;
		return true;
	}

	// The frame's haze summed by the scatter pass (sunlit and all: two uints in s_stats, zeroed from s_stats_zero),
	// read back like the timer
	constexpr uint32_t STATS_SLOTS = 8;
	constexpr uint64_t STATS_AGE = 4;
	resource s_stats = {}, s_stats_zero = {}, s_stats_readback = {};
	resource_view s_stats_uav = {};
	readback_ring<STATS_SLOTS, STATS_AGE> s_stats_ring;
	float s_sunlit_share = -1.0f;
	float s_openness = -1.0f;      // the share of the points around the camera that the sun reaches

	// The dump: CSCopyGlobals once per 352-row chunk of the game's buffer, each into a buffer of its own (bound as a
	// root descriptor, a view's offset into a larger one might not count)
	constexpr uint32_t DUMP_CHUNKS = volumetric::DUMP_ROWS / 352;
	// then into a readback slot, read like the timer
	constexpr uint32_t DUMP_SLOTS = 6;
	constexpr uint64_t DUMP_AGE = 4;
	resource s_dump[DUMP_CHUNKS] = {}, s_dump_readback = {};
	resource_view s_dump_uavs[DUMP_CHUNKS] = {};
	readback_ring<DUMP_SLOTS, DUMP_AGE> s_dump_ring;

	bool ensure_stats(device *dev)
	{
		if (s_stats.handle == 0 &&
			(!dev->create_resource(resource_desc(16, memory_heap::default_, resource_usage::unordered_access | resource_usage::copy_source | resource_usage::copy_dest),
				nullptr, resource_usage::unordered_access, &s_stats) ||
			 !dev->create_resource_view(s_stats, resource_usage::unordered_access, resource_view_desc(format::r32_typeless, 0, 4), &s_stats_uav)))
			return false;
		if (s_stats_zero.handle == 0)
		{
			// Zeroed through a mapping: made with initial data, ReShade recorded a copy into this upload buffer on its
			// immediate list, which failed (E_INVALIDARG in ReShade.log)
			if (!dev->create_resource(resource_desc(16, memory_heap::upload, resource_usage::copy_source), nullptr, resource_usage::cpu_access, &s_stats_zero))
				return false;
			void *mapped = nullptr;
			if (!dev->map_buffer_region(s_stats_zero, 0, 16, map_access::write_only, &mapped) || mapped == nullptr)
			{
				dev->destroy_resource(s_stats_zero);
				s_stats_zero = {};
				return false;
			}
			std::memset(mapped, 0, 16);
			dev->unmap_buffer_region(s_stats_zero);
		}
		return s_stats_readback.handle != 0 ||
			dev->create_resource(resource_desc(STATS_SLOTS * 16, memory_heap::readback, resource_usage::copy_dest), nullptr, resource_usage::copy_dest, &s_stats_readback);
	}

	// The newest finished sums into s_sunlit_share
	void read_stats(device *dev)
	{
		const int best = s_stats_ring.ready();
		if (best < 0)
			return;
		void *data = nullptr;
		if (!dev->map_buffer_region(s_stats_readback, static_cast<uint64_t>(best) * 16, 16, map_access::read_only, &data) || data == nullptr)
			return;
		uint32_t sums[4];
		std::memcpy(sums, data, sizeof(sums));
		dev->unmap_buffer_region(s_stats_readback);
		s_stats_ring.consumed(best);
		s_sunlit_share = sums[1] != 0 ? static_cast<float>(sums[0]) / static_cast<float>(sums[1]) : -1.0f;
		s_openness = sums[3] != 0 ? static_cast<float>(sums[2]) / static_cast<float>(sums[3]) : -1.0f;
	}

	// Only made once the copy of the game's global constants is asked for
	bool ensure_globals_resources(device *dev)
	{
		// A raw view counts 4-byte elements (counted in bytes it reached past the buffer, and the device was removed
		// with DXGI_ERROR_INVALID_CALL)
		if (s_g_out.handle == 0 &&
			(!dev->create_resource(resource_desc(G_BYTES, memory_heap::default_, resource_usage::unordered_access | resource_usage::copy_source),
				nullptr, resource_usage::unordered_access, &s_g_out) ||
			 !dev->create_resource_view(s_g_out, resource_usage::unordered_access, resource_view_desc(format::r32_typeless, 0, G_BYTES / 4), &s_g_out_uav)))
			return false;
		if (s_g_readback.handle == 0 &&
			!dev->create_resource(resource_desc(G_BYTES * G_SLOTS, memory_heap::readback, resource_usage::copy_dest), nullptr, resource_usage::copy_dest, &s_g_readback))
			return false;
		return true;
	}

	// The game's resources we hold views of, and those it destroyed since: a new resource at the same address would
	// leave the view on freed memory (the GPU faulted after loading a save and leaving photo mode). Its own lock: the
	// game destroys resources from inside other calls, ours too.
	std::mutex s_forget_mutex;
	std::unordered_set<uint64_t> s_watched;
	std::vector<uint64_t> s_destroyed;

	// Drops the views of resources the game destroyed (under s_mutex)
	void forget_destroyed(device *dev)
	{
		std::vector<uint64_t> destroyed;
		{
			std::lock_guard<std::mutex> lock(s_forget_mutex);
			destroyed.swap(s_destroyed);
		}
		for (const uint64_t handle : destroyed)
			for (auto *cache : { &s_target_uavs, &s_csm_srvs })
				if (const auto it = cache->find(handle); it != cache->end())
				{
					dev->destroy_resource_view(it->second);
					cache->erase(it);
				}
	}

	resource_view cached_view(device *dev, std::unordered_map<uint64_t, resource_view> &cache, resource res, resource_usage usage, const resource_view_desc &desc)
	{
		const auto it = cache.find(res.handle);
		if (it != cache.end())
			return it->second;
		resource_view view = {};
		if (!dev->create_resource_view(res, usage, desc, &view))
			return {};
		cache.emplace(res.handle, view);
		std::lock_guard<std::mutex> lock(s_forget_mutex);
		s_watched.insert(res.handle);
		return view;
	}
}

void volumetric::update(device *dev, const wchar_t *shader_path, uint64_t timestamp_frequency)
{
	// D3D12 only (the timer and DRED use its native interfaces): OptiScaler and the like make a D3D11 device too, which
	// ReShade gives the add-on as well
	if (dev->get_api() != device_api::d3d12)
		return;
	std::lock_guard<std::mutex> lock(s_mutex);
	s_updates++;
	if (timestamp_frequency != 0)
		s_timestamp_frequency = timestamp_frequency;

	// (the file is looked at twice a second: every present, up to 240 a second, took CPU for nothing)
	const uint64_t now_ms = GetTickCount64();
	const bool look_at_file = s_scatter.handle == 0 || now_ms - s_file_looked >= 500;
	if (look_at_file)
		s_file_looked = now_ms;

	// Pipelines replaced a while ago are no longer used by the GPU
	for (auto it = s_retired_textures.begin(); it != s_retired_textures.end();)
	{
		if (kept_long_enough(it->update, it->time))
		{
			destroy_texture(dev, *it);
			it = s_retired_textures.erase(it);
		}
		else
			++it;
	}
	for (auto it = s_retired.begin(); it != s_retired.end();)
	{
		if (kept_long_enough(it->update, it->time))
		{
			dev->destroy_pipeline(it->pipe);
			it = s_retired.erase(it);
		}
		else
			++it;
	}

	if (!look_at_file)
		return;
	// The shaders: TrueVolumetricLight/TrueVolumetricLight.hlsl next to the add-on (or the file right next to it),
	// compiled again when it changes; without either, the built-in copy
	std::wstring path = shader_path;
	WIN32_FILE_ATTRIBUTE_DATA attributes;
	bool found = GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &attributes) != FALSE;
	if (!found)
	{
		const size_t slash = path.find_last_of(L"\\/");
		const size_t parent = slash != std::wstring::npos && slash > 0 ? path.find_last_of(L"\\/", slash - 1) : std::wstring::npos;
		if (parent != std::wstring::npos)
		{
			path = path.substr(0, parent + 1) + path.substr(slash + 1);
			found = GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &attributes) != FALSE;
		}
	}
	std::string source;
	if (found)
	{
		if (!s_built_in && CompareFileTime(&attributes.ftLastWriteTime, &s_shader_time) == 0)
			return;
		s_shader_time = attributes.ftLastWriteTime;
		std::ifstream file(path, std::ios::binary);
		source.assign((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
	}
	else
	{
		if (s_built_in && s_scatter.handle != 0)
			return;
		s_shader_time = {};
		source = reinterpret_cast<const char *>(EMBEDDED_SHADER);
	}
	std::vector<uint8_t> scatter_code, composite_code, globals_code, pick_code, dust_code;
	std::string errors;
	if (!compile(source, "TrueVolumetricLight.hlsl", "CSScatter", scatter_code, errors) ||
		!compile(source, "TrueVolumetricLight.hlsl", "CSComposite", composite_code, errors) ||
		!compile(source, "TrueVolumetricLight.hlsl", "CSCopyGlobals", globals_code, errors) ||
		!compile(source, "TrueVolumetricLight.hlsl", "CSPickLights", pick_code, errors))
	{
		std::snprintf(s_status, sizeof(s_status), "Shader error: %s", errors.c_str());
		reshade::log::message(reshade::log::level::error, s_status);
		return;
	}

	pipeline scatter = {}, composite = {}, copy_globals = {}, pick_lights = {}, dust = {};
	if (!ensure_layout(dev) || !create_compute(dev, scatter_code, scatter) || !create_compute(dev, composite_code, composite) ||
		!create_compute(dev, globals_code, copy_globals) || !create_compute(dev, pick_code, pick_lights))
	{
		if (scatter.handle) dev->destroy_pipeline(scatter);
		if (composite.handle) dev->destroy_pipeline(composite);
		if (copy_globals.handle) dev->destroy_pipeline(copy_globals);
		if (pick_lights.handle) dev->destroy_pipeline(pick_lights);
		std::snprintf(s_status, sizeof(s_status), "Could not create the compute pipelines");
		return;
	}
	// The dust is optional: a TrueVolumetricLight.hlsl from before 0.2.2 has no CSDust, and the light still goes on
	// (that file's composite draws the dust, slowly)
	std::string dust_errors;
	const bool dust_ok = compile(source, "TrueVolumetricLight.hlsl", "CSDust", dust_code, dust_errors) && create_compute(dev, dust_code, dust);
	if (!dust_ok)
	{
		dust = {};
		reshade::log::message(reshade::log::level::warning, "TrueVolumetricLight: TrueVolumetricLight.hlsl has no dust pass (CSDust): a file from before 0.2.2? Copy the one from the archive");
	}
	// So is the copy of the fires' shadows (CSCacheShadows, from 0.2.4): without it they are read from the game's atlas
	std::vector<uint8_t> cache_code;
	std::string cache_errors;
	pipeline cache_shadows = {};
	if (!compile(source, "TrueVolumetricLight.hlsl", "CSCacheShadows", cache_code, cache_errors) || !create_compute(dev, cache_code, cache_shadows))
		cache_shadows = {};
	// And the scene's glow in the haze (from 0.2.6): all four passes or none
	pipeline veil[4] = {};
	{
		const char *const entries[4] = { "CSVeilFirst", "CSVeilDown", "CSVeilUp", "CSVeilApply" };
		bool veil_ok = true;
		for (int i = 0; i < 4 && veil_ok; ++i)
		{
			std::vector<uint8_t> code;
			std::string veil_errors;
			veil_ok = compile(source, "TrueVolumetricLight.hlsl", entries[i], code, veil_errors) && create_compute(dev, code, veil[i]);
		}
		if (!veil_ok)
		{
			for (pipeline &p : veil)
				if (p.handle)
					dev->destroy_pipeline(p);
			for (pipeline &p : veil)
				p = {};
		}
	}
	// And the fires' shadows by rays, by DXC (only of use with ray or path tracing on, where the game has a scene for rays)
	pipeline ray_shadows = {};
	{
		std::vector<uint8_t> code;
		std::string ray_errors;
		if (source.find("CSRayShadows") == std::string::npos)
			std::snprintf(s_ray_status, sizeof(s_ray_status), "the shader file is older than 0.3.0 (no CSRayShadows)");
		else if (!dxc::compile(L"dxcompiler.dll", source, L"TrueVolumetricLight.hlsl", L"CSRayShadows", L"cs_6_5", code, ray_errors))
			std::snprintf(s_ray_status, sizeof(s_ray_status), "not compiled: %s", ray_errors.c_str());
		else if (!ensure_ray_layout(dev) || !create_compute(dev, code, ray_shadows, s_ray_layout))
		{
			ray_shadows = {};
			std::snprintf(s_ray_status, sizeof(s_ray_status), "compiled, but the GPU or its driver cannot cast rays from a compute shader");
		}
		else
			std::snprintf(s_ray_status, sizeof(s_ray_status), "ready");
		if (ray_shadows.handle == 0)
			reshade::log::message(reshade::log::level::warning, (std::string("TrueVolumetricLight: fires' shadows by rays ") + s_ray_status).c_str());
	}
	for (const pipeline old : { s_scatter, s_composite, s_copy_globals, s_pick_lights, s_dust, s_cache_shadows, s_veil_first, s_veil_down, s_veil_up, s_veil_apply,
			s_ray_shadows })
		if (old.handle)
			s_retired.push_back({ s_updates, GetTickCount64(), old });
	s_ray_shadows = ray_shadows;
	s_veil_first = veil[0];
	s_veil_down = veil[1];
	s_veil_up = veil[2];
	s_veil_apply = veil[3];
	s_cache_shadows = cache_shadows;
	s_scatter = scatter;
	s_composite = composite;
	s_copy_globals = copy_globals;
	s_pick_lights = pick_lights;
	s_dust = dust;
	s_built_in = !found;
	std::snprintf(s_status, sizeof(s_status), "Shaders compiled%s.%s%s%s", found ? "" : " (built into the add-on)",
		dust_ok ? "" : " TrueVolumetricLight.hlsl is from an older version: copy the one from the archive.",
		errors.empty() ? "" : " Warnings: ", errors.c_str());
}

bool volumetric::render(command_list *cmd, resource target, resource_usage target_state, resource csm, resource_usage csm_state,
	resource_view depth_srv, uint32_t depth_width, uint32_t depth_height, const buffer_range &globals, const buffer_range &lights,
	resource atlas, resource_usage atlas_state, resource cubes, resource_usage cubes_state, resource terrain, resource_usage terrain_state,
	uint32_t divisor, constants &c, uint64_t &cb_offset_out)
{
	device *const dev = cmd->get_device();
	if (dev->get_api() != device_api::d3d12)
		return false;
	std::lock_guard<std::mutex> lock(s_mutex);
	forget_destroyed(dev);
	if (s_scatter.handle == 0 || s_composite.handle == 0)
		return false;

	const resource_desc target_desc = dev->get_resource_desc(target), csm_desc = dev->get_resource_desc(csm);
	const uint32_t width = target_desc.texture.width, height = target_desc.texture.height;
	if (!ensure_resources(dev, width, height, divisor == 4 ? 4 : 2))
	{
		std::snprintf(s_status, sizeof(s_status), "Could not create the light texture");
		return false;
	}
	const format csm_format = depth_read_format(csm_desc.texture.format);
	if (csm_format == format::unknown)
	{
		std::snprintf(s_status, sizeof(s_status), "The shadow map has a format not known (%u)", static_cast<unsigned>(csm_desc.texture.format));
		return false;
	}
	const resource_view target_uav = cached_view(dev, s_target_uavs, target, resource_usage::unordered_access, resource_view_desc(format::r16g16b16a16_float));
	const resource_view csm_srv = cached_view(dev, s_csm_srvs, csm, resource_usage::shader_resource,
		resource_view_desc(resource_view_type::texture_2d_array, csm_format, 0, 1, 0, csm_desc.texture.depth_or_layers));
	if (target_uav.handle == 0 || csm_srv.handle == 0)
	{
		std::snprintf(s_status, sizeof(s_status), "Could not create views of the game's image or shadow map");
		return false;
	}
	// The shadow atlas of the game's point lights: one channel of distance (a float format, as the game reads it)
	resource_view atlas_srv = {};
	if (atlas.handle != 0)
	{
		const resource_desc atlas_desc = dev->get_resource_desc(atlas);
		format atlas_format = atlas_desc.texture.format;
		if (atlas_format == format::r16_typeless) atlas_format = format::r16_float;
		if (atlas_format == format::r32_typeless) atlas_format = format::r32_float;
		if (atlas_desc.type == resource_type::texture_2d && atlas_desc.texture.depth_or_layers == 1 &&
			(atlas_format == format::r16_float || atlas_format == format::r32_float))
		{
			atlas_srv = cached_view(dev, s_csm_srvs, atlas, resource_usage::shader_resource,
				resource_view_desc(resource_view_type::texture_2d, atlas_format, 0, 1, 0, 1));
			c.point_shadow[1] = static_cast<float>(atlas_desc.texture.width);
		}
	}
	c.point_shadow[0] = atlas_srv.handle != 0 ? 1.0f : 0.0f;
	const resource_view atlas_or_depth = atlas_srv.handle != 0 ? atlas_srv : depth_srv; // t5 always holds a view
	// Their cube shadow maps, read as the array of the cubes' faces they are
	resource_view cubes_srv = {};
	if (cubes.handle != 0)
	{
		const resource_desc cubes_desc = dev->get_resource_desc(cubes);
		format cubes_format = cubes_desc.texture.format;
		if (cubes_format == format::r16_typeless) cubes_format = format::r16_float;
		if (cubes_format == format::r32_typeless) cubes_format = format::r32_float;
		if (cubes_desc.type == resource_type::texture_2d && cubes_desc.texture.depth_or_layers >= 6 &&
			(cubes_format == format::r16_float || cubes_format == format::r32_float))
		{
			cubes_srv = cached_view(dev, s_csm_srvs, cubes, resource_usage::shader_resource,
				resource_view_desc(resource_view_type::texture_2d_array, cubes_format, 0, 1, 0, cubes_desc.texture.depth_or_layers));
			c.point_shadow[3] = static_cast<float>(cubes_desc.texture.width);
		}
	}
	c.point_shadow[2] = cubes_srv.handle != 0 ? 1.0f : 0.0f;
	const resource_view cubes_or_csm = cubes_srv.handle != 0 ? cubes_srv : csm_srv; // t6 too (an array, as declared)
	// The game's terrain shadows: the height under which the sun is hidden (16-bit unsigned), in levels around the
	// camera; where they lie comes from its b13
	resource_view terrain_srv = {};
	if (terrain.handle != 0 && lights.buffer.handle != 0)
	{
		const resource_desc terrain_desc = dev->get_resource_desc(terrain);
		format terrain_format = terrain_desc.texture.format;
		if (terrain_format == format::r16_typeless) terrain_format = format::r16_unorm;
		if (terrain_desc.type == resource_type::texture_2d && terrain_desc.texture.depth_or_layers >= 1 && terrain_format == format::r16_unorm)
		{
			terrain_srv = cached_view(dev, s_csm_srvs, terrain, resource_usage::shader_resource,
				resource_view_desc(resource_view_type::texture_2d_array, terrain_format, 0, 1, 0, terrain_desc.texture.depth_or_layers));
			c.terrain[1] = static_cast<float>(terrain_desc.texture.width);
		}
	}
	c.terrain[0] = terrain_srv.handle != 0 ? 1.0f : 0.0f;
	const resource_view terrain_or_csm = terrain_srv.handle != 0 ? terrain_srv : csm_srv; // t7 too (an array)

	read_stats(dev);
	// The haze's sums: also u2 of the passes that have no use for the lights' buffer, as every root argument a pass
	// declares is bound to something real (see b2 below)
	if (!ensure_stats(dev))
	{
		std::snprintf(s_status, sizeof(s_status), "Could not create the buffer of the haze's sums");
		return false;
	}
	c.params[3] = 1.0f;
	// The glow of the game's lights only with their list and our buffer for the picked ones (the composite pass reads it)
	const bool glow = c.lights[0] > 0.5f && lights.buffer.handle != 0 && s_pick_lights.handle != 0 && ensure_point_buf(dev);
	c.lights[0] = glow ? 1.0f : 0.0f;
	c.params[1] = glow && s_point_fresh ? 1.0f : 0.0f;
	if (glow)
		s_point_fresh = false;
	// The fires' shadows from the mod's own copy of them (the shaders are told by point_shadow[0] = 2: t5 of the
	// composite is then the copy, not the game's atlas)
	const bool cache = glow && atlas_srv.handle != 0 && s_cache_shadows.handle != 0 && ensure_shadow_cache(dev);
	if (cache)
		c.point_shadow[0] = 2.0f;
	// The fires' shadows by rays, when asked and the game has a scene for them this frame
	resource_view scene_views[2] = {};
	// (and for the view of what they hit, which needs no lights)
	const bool rays = c.rays[0] > 0.5f && (glow || c.march[3] > 3.5f) && s_ray_shadows.handle != 0 && s_ray_scene[0] != 0 &&
		ensure_ray_texture(dev, s_scatter_width, s_scatter_height) && ray_scene_views(reinterpret_cast<ID3D12Device *>(dev->get_native()), scene_views);
	c.rays[0] = rays ? 1.0f : 0.0f;

	// This frame's constants, in the next slot of the ring
	c.output_size[0] = width;
	c.output_size[1] = height;
	c.output_size[2] = s_scatter_width;
	c.output_size[3] = s_scatter_height;
	c.input_size[0] = depth_width;
	c.input_size[1] = depth_height;
	c.input_size[2] = csm_desc.texture.width;
	c.input_size[3] = csm_desc.texture.height;
	// The image is filled as far as the scene goes: all of it after an upscaler, the depth's part without one (dynamic
	// resolution)
	c.output_rect[0] = 0.0f;
	c.output_rect[1] = 0.0f;
	c.output_rect[2] = static_cast<float>(width);
	c.output_rect[3] = static_cast<float>(height);
	if (width == depth_width && height == depth_height)
		std::memcpy(c.output_rect, c.depth_rect, sizeof(c.output_rect));
	// This frame's light goes into the other texture; the last one written is the history if recent enough. Told by
	// time, not presents: frame generation presents its own frames (up to five between the game's), and counted in
	// presents the history was dropped every few frames and the light flickered.
	s_current ^= 1;
	const uint32_t cur = s_current, prev = cur ^ 1;
	const uint64_t time = GetTickCount64();
	// frame[3]: last frame's light is there to blend; frame[1]: and it is blended, which a camera cut (frame[2]) rules
	// out. The caller works frame[1] out again from these when the list is submitted, where the cut is known for sure.
	c.frame[3] = s_history_frame != 0 && time - s_history_time <= 250 ? 1 : 0;
	c.frame[1] = c.frame[3] != 0 && c.frame[2] == 0 ? 1 : 0;
	s_history_frame = c.frame[0] != 0 ? c.frame[0] : 1;
	s_history_time = time;
	const uint64_t cb_offset = static_cast<uint64_t>(s_cb_index++ % CB_SLOTS) * CB_SLOT;
	cb_offset_out = cb_offset;
	void *mapped = nullptr;
	if (!dev->map_buffer_region(s_cb, cb_offset, CB_SLOT, map_access::write_only, &mapped) || mapped == nullptr)
	{
		std::snprintf(s_status, sizeof(s_status), "Could not write the constants");
		return false;
	}
	std::memcpy(mapped, &c, sizeof(c));
	dev->unmap_buffer_region(s_cb);
	const buffer_range cb_range = { s_cb, cb_offset, CB_SLOT };

	descriptor_table_update cb_update = {};
	cb_update.count = 1;
	cb_update.type = descriptor_type::constant_buffer;
	cb_update.descriptors = &cb_range;

	// The shadow map is read by compute: in the shader resource state for every stage while we work
	const resource_usage csm_read = resource_usage::shader_resource;
	if (csm_state != csm_read)
		cmd->barrier(csm, csm_state, csm_read);
	const bool atlas_barrier = atlas_srv.handle != 0 && atlas_state != csm_read;
	if (atlas_barrier)
		cmd->barrier(atlas, atlas_state, csm_read);
	const bool cubes_barrier = cubes_srv.handle != 0 && cubes_state != csm_read;
	if (cubes_barrier)
		cmd->barrier(cubes, cubes_state, csm_read);
	const bool terrain_barrier = terrain_srv.handle != 0 && terrain_state != csm_read;
	if (terrain_barrier)
		cmd->barrier(terrain, terrain_state, csm_read);

	// Markers for DRED and frame captures
	cmd->begin_debug_event("W3VL volumetric light");

	// The timer starts here (our barriers above take next to nothing)
	read_timer(dev);
	const bool timed = ensure_timer(dev);
	const uint32_t timer_slot = s_timer_ring.next();
	ID3D12GraphicsCommandList *const native_list = reinterpret_cast<ID3D12GraphicsCommandList *>(cmd->get_native());
	if (timed)
		native_list->EndQuery(s_timer_heap, D3D12_QUERY_TYPE_TIMESTAMP, timer_slot * 2);

	// Pass 1: the light along the view rays, half resolution, blended with last frame's
	{
		const resource res[3] = { s_scatter_tex[prev], s_accum_tex[prev], s_glow_tex[prev] };
		const resource_usage from[3] = { resource_usage::unordered_access, resource_usage::unordered_access, resource_usage::unordered_access };
		const resource_usage to[3] = { resource_usage::shader_resource, resource_usage::shader_resource, resource_usage::shader_resource };
		cmd->barrier(3, res, from, to);
	}
	{
		cmd->barrier(s_stats, resource_usage::unordered_access, resource_usage::copy_dest);
		cmd->copy_buffer_region(s_stats_zero, 0, s_stats, 0, 16);
		cmd->barrier(s_stats, resource_usage::copy_dest, resource_usage::unordered_access);
	}
	{
		// t3, t4 and u1 are not used in this pass
		const resource_view srvs[SRV_COUNT] = { depth_srv, csm_srv, s_scatter_srv[prev], s_accum_srv[prev], s_glow_srv[prev], atlas_or_depth, cubes_or_csm,
			terrain_or_csm, depth_srv };
		descriptor_table_update srv_update = {};
		srv_update.count = SRV_COUNT;
		srv_update.type = descriptor_type::texture_shader_resource_view;
		srv_update.descriptors = srvs;
		const resource_view uavs[2] = { s_scatter_uav[cur], s_accum_uav[cur] };
		descriptor_table_update uav_update = {};
		uav_update.count = 2;
		uav_update.type = descriptor_type::texture_unordered_access_view;
		uav_update.descriptors = uavs;

		cmd->bind_pipeline(pipeline_stage::all_compute, s_scatter);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 0, cb_update);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 1, srv_update);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 2, uav_update);
		// b2 always gets an address: the shader reads it on every step either way (the compiled shader has no branch
		// around the reads). Unbound, after a load it pointed at memory the game had just freed and the GPU hung in
		// this pass. Without the terrain's shadows: our own constants, never used.
		static_assert(CB_SLOT >= 64 * 16, "b2 of the shader is 64 rows");
		descriptor_table_update rows = {};
		rows.count = 1;
		rows.type = descriptor_type::constant_buffer;
		rows.descriptors = terrain_srv.handle != 0 ? &lights : &cb_range;
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 6, rows);
		descriptor_table_update stats_update = {};
		stats_update.count = 1;
		stats_update.type = descriptor_type::buffer_unordered_access_view;
		stats_update.descriptors = &s_stats_uav;
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 4, stats_update);
		cmd->dispatch((s_scatter_width + 7) / 8, (s_scatter_height + 7) / 8, 1);
	}
	{
		const uint32_t slot = s_stats_ring.next();
		cmd->barrier(s_stats, resource_usage::unordered_access, resource_usage::copy_source);
		cmd->copy_buffer_region(s_stats, 0, s_stats_readback, static_cast<uint64_t>(slot) * 16, 16);
		cmd->barrier(s_stats, resource_usage::copy_source, resource_usage::unordered_access);
		s_stats_ring.wrote(slot);
	}

	// The lights that glow most for the camera, picked into s_point_buf this frame (a carried torch moves with Geralt)
	if (glow)
	{
		descriptor_table_update in = {};
		in.count = 1;
		in.type = descriptor_type::constant_buffer;
		in.descriptors = &lights;
		descriptor_table_update out = {};
		out.count = 1;
		out.type = descriptor_type::buffer_unordered_access_view;
		out.descriptors = &s_point_uav;
		cmd->bind_pipeline(pipeline_stage::all_compute, s_pick_lights);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 0, cb_update);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 3, in);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 4, out);
		cmd->dispatch(1, 1, 1);
		cmd->barrier(s_point_buf, resource_usage::unordered_access, resource_usage::unordered_access);

		// The picked lights' shadows of this frame into the copy (t5 is still the game's atlas from the scatter pass's
		// table, u2 the list just made; u0 the copy)
		if (cache)
		{
			const resource_view uavs[2] = { s_shadow_cache_uav, s_accum_uav[cur] };
			descriptor_table_update uav_update = {};
			uav_update.count = 2;
			uav_update.type = descriptor_type::texture_unordered_access_view;
			uav_update.descriptors = uavs;
			cmd->bind_pipeline(pipeline_stage::all_compute, s_cache_shadows);
			cmd->push_descriptors(shader_stage::all_compute, s_layout, 2, uav_update);
			cmd->dispatch(CACHE_WIDTH / 8, CACHE_HEIGHT / 8, 1);
			cmd->barrier(s_shadow_cache, resource_usage::unordered_access, resource_usage::shader_resource);
		}
	}

	// The fires' shadows by rays, from the picked lights just made (u2), into s_ray_tex for the composite
	if (rays)
	{
		cmd->begin_debug_event("W3VL fires' shadows by rays");
		descriptor_table_update depth_update = {};
		depth_update.count = 1;
		depth_update.type = descriptor_type::texture_shader_resource_view;
		depth_update.descriptors = &depth_srv;
		descriptor_table_update points = {};
		points.count = 1;
		points.type = descriptor_type::buffer_unordered_access_view;
		points.descriptors = glow ? &s_point_uav : &s_stats_uav;
		descriptor_table_update scenes = {};
		scenes.count = 2;
		scenes.type = descriptor_type::shader_resource_view;
		scenes.descriptors = scene_views;
		descriptor_table_update out = {};
		out.count = 1;
		out.type = descriptor_type::texture_unordered_access_view;
		out.descriptors = &s_ray_uav;
		cmd->bind_pipeline(pipeline_stage::all_compute, s_ray_shadows);
		cmd->push_descriptors(shader_stage::all_compute, s_ray_layout, 0, cb_update);
		cmd->push_descriptors(shader_stage::all_compute, s_ray_layout, 1, depth_update);
		cmd->push_descriptors(shader_stage::all_compute, s_ray_layout, 2, points);
		cmd->push_descriptors(shader_stage::all_compute, s_ray_layout, 3, scenes);
		cmd->push_descriptors(shader_stage::all_compute, s_ray_layout, 4, out);
		cmd->dispatch((s_scatter_width + 7) / 8, (s_scatter_height + 7) / 8, 1);
		cmd->barrier(s_ray_tex, resource_usage::unordered_access, resource_usage::shader_resource);
		cmd->end_debug_event();
	}

	{
		const resource res[2] = { s_scatter_tex[cur], target };
		const resource_usage from[2] = { resource_usage::unordered_access, target_state };
		const resource_usage to[2] = { resource_usage::shader_resource, resource_usage::unordered_access };
		cmd->barrier(2, res, from, to);
	}

	// Pass 2: upsampled into the game's image
	const resource_view composite_srvs[SRV_COUNT] = { depth_srv, csm_srv, s_scatter_srv[cur], s_accum_srv[prev], s_glow_srv[prev],
		cache ? s_shadow_cache_srv : atlas_or_depth, cubes_or_csm, terrain_or_csm, rays ? s_ray_srv : depth_srv };
	const resource_view composite_uavs[2] = { target_uav, s_accum_uav[cur] };
	{
		descriptor_table_update srv_update = {};
		srv_update.count = SRV_COUNT;
		srv_update.type = descriptor_type::texture_shader_resource_view;
		srv_update.descriptors = composite_srvs;
		descriptor_table_update uav_update = {};
		uav_update.count = 2;
		uav_update.type = descriptor_type::texture_unordered_access_view;
		uav_update.descriptors = composite_uavs;

		cmd->bind_pipeline(pipeline_stage::all_compute, s_composite);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 0, cb_update);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 1, srv_update);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 2, uav_update);
		if (rays)
		{
			// (the rays' pass had a root signature of its own: what the earlier passes left bound is gone, b1 and b2 too)
			descriptor_table_update in = {};
			in.count = 1;
			in.type = descriptor_type::constant_buffer;
			in.descriptors = lights.buffer.handle != 0 ? &lights : &cb_range;
			cmd->push_descriptors(shader_stage::all_compute, s_layout, 3, in);
			descriptor_table_update rows = {};
			rows.count = 1;
			rows.type = descriptor_type::constant_buffer;
			rows.descriptors = terrain_srv.handle != 0 ? &lights : &cb_range;
			cmd->push_descriptors(shader_stage::all_compute, s_layout, 6, rows);
		}
		descriptor_table_update glow_update = {};
		glow_update.count = 1;
		glow_update.type = descriptor_type::texture_unordered_access_view;
		glow_update.descriptors = &s_glow_uav[cur];
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 5, glow_update);
		// u2: the picked lights, or without them the haze's sums (bound all the same, never read then)
		descriptor_table_update points = {};
		points.count = 1;
		points.type = descriptor_type::buffer_unordered_access_view;
		points.descriptors = glow ? &s_point_uav : &s_stats_uav;
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 4, points);
		cmd->dispatch((width + 7) / 8, (height + 7) / 8, 1);
	}

	// The scene's glow in the haze (see the shader's CSVeilApply): the image read as a texture into the levels, they
	// are added up, and a share of each pixel goes to the light around it. Not with the light shown alone.
	resource_view target_srv = {};
	const bool veil = c.veil[0] > 0.0f && c.march[3] < 0.5f && s_veil_apply.handle != 0 &&
		(static_cast<uint32_t>(target_desc.usage) & static_cast<uint32_t>(resource_usage::shader_resource)) != 0 &&
		(target_srv = cached_view(dev, s_csm_srvs, target, resource_usage::shader_resource, resource_view_desc(format::r16g16b16a16_float))).handle != 0 &&
		ensure_veil(dev, width, height);
	if (veil)
	{
		const auto run = [&](pipeline pass, resource_view in, resource_view out, uint32_t w, uint32_t h)
		{
			resource_view srvs[SRV_COUNT];
			std::memcpy(srvs, composite_srvs, sizeof(srvs));
			srvs[2] = in;
			descriptor_table_update srv_update = {};
			srv_update.count = SRV_COUNT;
			srv_update.type = descriptor_type::texture_shader_resource_view;
			srv_update.descriptors = srvs;
			const resource_view uavs[2] = { out, s_accum_uav[cur] };
			descriptor_table_update uav_update = {};
			uav_update.count = 2;
			uav_update.type = descriptor_type::texture_unordered_access_view;
			uav_update.descriptors = uavs;
			cmd->bind_pipeline(pipeline_stage::all_compute, pass);
			cmd->push_descriptors(shader_stage::all_compute, s_layout, 1, srv_update);
			cmd->push_descriptors(shader_stage::all_compute, s_layout, 2, uav_update);
			cmd->dispatch((w + 7) / 8, (h + 7) / 8, 1);
		};
		cmd->barrier(target, resource_usage::unordered_access, resource_usage::shader_resource);
		run(s_veil_first, target_srv, s_veil_uav[0], s_veil_size[0][0], s_veil_size[0][1]);
		for (uint32_t i = 1; i < VEIL_LEVELS; ++i)
		{
			cmd->barrier(s_veil_tex[i - 1], resource_usage::unordered_access, resource_usage::shader_resource);
			run(s_veil_down, s_veil_srv[i - 1], s_veil_uav[i], s_veil_size[i][0], s_veil_size[i][1]);
		}
		cmd->barrier(s_veil_tex[VEIL_LEVELS - 1], resource_usage::unordered_access, resource_usage::shader_resource);
		for (int i = static_cast<int>(VEIL_LEVELS) - 2; i >= 0; --i)
		{
			cmd->barrier(s_veil_tex[i], resource_usage::shader_resource, resource_usage::unordered_access);
			run(s_veil_up, s_veil_srv[i + 1], s_veil_uav[i], s_veil_size[i][0], s_veil_size[i][1]);
			cmd->barrier(s_veil_tex[i], resource_usage::unordered_access, resource_usage::shader_resource);
		}
		cmd->barrier(target, resource_usage::shader_resource, resource_usage::unordered_access);
		run(s_veil_apply, s_veil_srv[0], target_uav, width, height);
		{
			resource res[VEIL_LEVELS];
			resource_usage from[VEIL_LEVELS], to[VEIL_LEVELS];
			for (uint32_t i = 0; i < VEIL_LEVELS; ++i)
			{
				res[i] = s_veil_tex[i];
				from[i] = resource_usage::shader_resource;
				to[i] = resource_usage::unordered_access;
			}
			cmd->barrier(VEIL_LEVELS, res, from, to);
		}
		// The composite's tables again, for the dust
		descriptor_table_update srv_update = {};
		srv_update.count = SRV_COUNT;
		srv_update.type = descriptor_type::texture_shader_resource_view;
		srv_update.descriptors = composite_srvs;
		descriptor_table_update uav_update = {};
		uav_update.count = 2;
		uav_update.type = descriptor_type::texture_unordered_access_view;
		uav_update.descriptors = composite_uavs;
		cmd->bind_pipeline(pipeline_stage::all_compute, s_composite);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 1, srv_update);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 2, uav_update);
	}

	// Pass 3: the dust's motes over it (the same layout: what was pushed for the composite stays bound)
	if (c.dust[0] > 0.0f && s_dust.handle != 0 && c.march[3] < 1.5f)
	{
		cmd->barrier(target, resource_usage::unordered_access, resource_usage::unordered_access);
		cmd->bind_pipeline(pipeline_stage::all_compute, s_dust);
		cmd->dispatch((width + 7) / 8, (height + 7) / 8, 1);
	}

	{
		const resource res[5] = { s_scatter_tex[cur], s_scatter_tex[prev], s_accum_tex[prev], s_glow_tex[prev], target };
		const resource_usage from[5] = { resource_usage::shader_resource, resource_usage::shader_resource, resource_usage::shader_resource, resource_usage::shader_resource, resource_usage::unordered_access };
		const resource_usage to[5] = { resource_usage::unordered_access, resource_usage::unordered_access, resource_usage::unordered_access, resource_usage::unordered_access, target_state };
		cmd->barrier(5, res, from, to);
	}
	if (cache)
		cmd->barrier(s_shadow_cache, resource_usage::shader_resource, resource_usage::unordered_access);
	if (rays)
		cmd->barrier(s_ray_tex, resource_usage::shader_resource, resource_usage::unordered_access);
	if (csm_state != csm_read)
		cmd->barrier(csm, csm_read, csm_state);
	if (atlas_barrier)
		cmd->barrier(atlas, csm_read, atlas_state);
	if (cubes_barrier)
		cmd->barrier(cubes, csm_read, cubes_state);
	if (terrain_barrier)
		cmd->barrier(terrain, csm_read, terrain_state);

	// The game's global constants into the next readback slot: as much of G_BYTES as the buffer holds past the offset
	// (past its end the GPU would read memory that is not there). Patch 5.02 made the buffer 5376 bytes, 16 rows short
	// of 5.01's: the view is that size, and the rows past it read as 0 (a view's bounds are checked).
	const uint64_t globals_size = globals.buffer.handle != 0 ? dev->get_resource_desc(globals.buffer).buffer.size : 0;
	const uint64_t globals_bytes = globals.offset < globals_size ? std::min<uint64_t>(G_BYTES, (globals_size - globals.offset) / 256 * 256) : 0;
	if (globals.buffer.handle != 0 && s_copy_globals.handle != 0 && globals_bytes >= GLOBALS_BYTES_LEAST && ensure_globals_resources(dev))
	{
		const buffer_range globals_range = { globals.buffer, globals.offset, globals_bytes };
		descriptor_table_update globals_update = {};
		globals_update.count = 1;
		globals_update.type = descriptor_type::constant_buffer;
		globals_update.descriptors = &globals_range;
		descriptor_table_update out_update = {};
		out_update.count = 1;
		out_update.type = descriptor_type::buffer_unordered_access_view;
		out_update.descriptors = &s_g_out_uav;

		cmd->bind_pipeline(pipeline_stage::all_compute, s_copy_globals);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 3, globals_update);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 4, out_update);
		cmd->dispatch((352 + 63) / 64, 1, 1);

		const uint32_t slot = s_g_ring.next();
		cmd->barrier(s_g_out, resource_usage::unordered_access, resource_usage::copy_source);
		cmd->copy_buffer_region(s_g_out, 0, s_g_readback, static_cast<uint64_t>(slot) * G_BYTES, G_BYTES);
		cmd->barrier(s_g_out, resource_usage::copy_source, resource_usage::unordered_access);
		s_g_ring.wrote(slot);
	}

	if (timed)
	{
		native_list->EndQuery(s_timer_heap, D3D12_QUERY_TYPE_TIMESTAMP, timer_slot * 2 + 1);
		native_list->ResolveQueryData(s_timer_heap, D3D12_QUERY_TYPE_TIMESTAMP, timer_slot * 2, 2,
			reinterpret_cast<ID3D12Resource *>(s_timer_readback.handle), static_cast<uint64_t>(timer_slot) * 16);
		s_timer_ring.wrote(timer_slot);
	}

	cmd->end_debug_event();
	std::snprintf(s_status, sizeof(s_status), "Running: %ux%u, light at %ux%u", width, height, s_scatter_width, s_scatter_height);
	return true;
}

void volumetric::destroy(device *dev)
{
	std::lock_guard<std::mutex> lock(s_mutex);
	for (const retired_pipeline &p : s_retired)
		dev->destroy_pipeline(p.pipe);
	s_retired.clear();
	if (s_scatter.handle) dev->destroy_pipeline(s_scatter);
	if (s_composite.handle) dev->destroy_pipeline(s_composite);
	if (s_copy_globals.handle) dev->destroy_pipeline(s_copy_globals);
	s_copy_globals = {};
	if (s_pick_lights.handle) dev->destroy_pipeline(s_pick_lights);
	s_pick_lights = {};
	if (s_dust.handle) dev->destroy_pipeline(s_dust);
	s_dust = {};
	if (s_cache_shadows.handle) dev->destroy_pipeline(s_cache_shadows);
	s_cache_shadows = {};
	if (s_ray_shadows.handle) dev->destroy_pipeline(s_ray_shadows);
	s_ray_shadows = {};
	if (s_ray_layout.handle) dev->destroy_pipeline_layout(s_ray_layout);
	s_ray_layout = {};
	destroy_texture(dev, { 0, 0, s_ray_tex, s_ray_srv, s_ray_uav });
	s_ray_tex = {};
	s_ray_srv = s_ray_uav = {};
	s_ray_width = s_ray_height = 0;
	if (s_ray_heap != nullptr) s_ray_heap->Release();
	s_ray_heap = nullptr;
	s_ray_scene[0] = s_ray_scene[1] = 0;
	for (pipeline *p : { &s_veil_first, &s_veil_down, &s_veil_up, &s_veil_apply })
	{
		if (p->handle) dev->destroy_pipeline(*p);
		*p = {};
	}
	for (uint32_t i = 0; i < VEIL_LEVELS; ++i)
	{
		destroy_texture(dev, { 0, 0, s_veil_tex[i], s_veil_srv[i], s_veil_uav[i] });
		s_veil_tex[i] = {};
		s_veil_srv[i] = s_veil_uav[i] = {};
	}
	s_veil_for[0] = s_veil_for[1] = 0;
	if (s_shadow_cache_srv.handle) dev->destroy_resource_view(s_shadow_cache_srv);
	if (s_shadow_cache_uav.handle) dev->destroy_resource_view(s_shadow_cache_uav);
	if (s_shadow_cache.handle) dev->destroy_resource(s_shadow_cache);
	s_shadow_cache_srv = s_shadow_cache_uav = {};
	s_shadow_cache = {};
	if (s_point_uav.handle) dev->destroy_resource_view(s_point_uav);
	if (s_point_buf.handle) dev->destroy_resource(s_point_buf);
	s_point_uav = {};
	s_point_buf = {};
	if (s_g_out_uav.handle) dev->destroy_resource_view(s_g_out_uav);
	if (s_g_out.handle) dev->destroy_resource(s_g_out);
	if (s_g_readback.handle) dev->destroy_resource(s_g_readback);
	s_g_out_uav = {};
	s_g_out = s_g_readback = {};
	s_g_ring = {};
	if (s_layout.handle) dev->destroy_pipeline_layout(s_layout);
	s_scatter = s_composite = {};
	s_layout = {};
	for (const auto &v : s_target_uavs) dev->destroy_resource_view(v.second);
	for (const auto &v : s_csm_srvs) dev->destroy_resource_view(v.second);
	s_target_uavs.clear();
	s_csm_srvs.clear();
	{
		std::lock_guard<std::mutex> forget_lock(s_forget_mutex);
		s_watched.clear();
		s_destroyed.clear();
	}
	retire_textures(s_scatter_tex, s_scatter_srv, s_scatter_uav);
	retire_textures(s_accum_tex, s_accum_srv, s_accum_uav);
	retire_textures(s_glow_tex, s_glow_srv, s_glow_uav);
	for (const retired_texture &t : s_retired_textures)
		destroy_texture(dev, t);
	s_retired_textures.clear();
	if (s_cb.handle) dev->destroy_resource(s_cb);
	s_cb = {};
	for (uint32_t i = 0; i < DUMP_CHUNKS; ++i)
	{
		if (s_dump_uavs[i].handle) dev->destroy_resource_view(s_dump_uavs[i]);
		if (s_dump[i].handle) dev->destroy_resource(s_dump[i]);
		s_dump_uavs[i] = {};
		s_dump[i] = {};
	}
	if (s_dump_readback.handle) dev->destroy_resource(s_dump_readback);
	s_dump_readback = {};
	s_dump_ring = {};
	if (s_stats_uav.handle) dev->destroy_resource_view(s_stats_uav);
	if (s_stats.handle) dev->destroy_resource(s_stats);
	if (s_stats_zero.handle) dev->destroy_resource(s_stats_zero);
	if (s_stats_readback.handle) dev->destroy_resource(s_stats_readback);
	s_stats_uav = {};
	s_stats = s_stats_zero = s_stats_readback = {};
	s_stats_ring = {};
	s_sunlit_share = -1.0f;
	s_openness = -1.0f;
	if (s_timer_heap != nullptr) s_timer_heap->Release();
	s_timer_heap = nullptr;
	if (s_timer_readback.handle) dev->destroy_resource(s_timer_readback);
	s_timer_readback = {};
	s_timer_ring = {};
	s_gpu_ms = -1.0;
	s_scatter_width = s_scatter_height = s_accum_width = s_accum_height = 0;
	s_history_frame = 0;
	s_shader_time = {};
	s_built_in = false; // compiled again, like the file (ReShade remakes its runtime a few times as the game starts)
}

bool volumetric::dump_rows(command_list *cmd, const buffer_range &source)
{
	std::lock_guard<std::mutex> lock(s_mutex);
	device *const dev = cmd->get_device();
	if (source.buffer.handle == 0 || s_copy_globals.handle == 0 || s_layout.handle == 0)
		return false;
	if (s_dump_readback.handle == 0)
	{
		for (uint32_t i = 0; i < DUMP_CHUNKS; ++i)
			if (!dev->create_resource(resource_desc(G_BYTES, memory_heap::default_, resource_usage::unordered_access | resource_usage::copy_source),
					nullptr, resource_usage::unordered_access, &s_dump[i]) ||
				!dev->create_resource_view(s_dump[i], resource_usage::unordered_access, resource_view_desc(format::r32_typeless, 0, G_BYTES / 4), &s_dump_uavs[i]))
				return false;
		if (!dev->create_resource(resource_desc(DUMP_ROWS * 16 * DUMP_SLOTS, memory_heap::readback, resource_usage::copy_dest), nullptr, resource_usage::copy_dest, &s_dump_readback))
			return false;
	}
	const uint64_t size = dev->get_resource_desc(source.buffer).buffer.size;
	cmd->bind_pipeline(pipeline_stage::all_compute, s_copy_globals);
	for (uint32_t i = 0; i < DUMP_CHUNKS; ++i)
	{
		const uint64_t offset = source.offset + static_cast<uint64_t>(i) * G_BYTES;
		if (offset + G_BYTES > size)
			break; // a root constant buffer has no size: read no further than the buffer goes
		const buffer_range chunk = { source.buffer, offset, G_BYTES };
		descriptor_table_update in = {};
		in.count = 1;
		in.type = descriptor_type::constant_buffer;
		in.descriptors = &chunk;
		descriptor_table_update out = {};
		out.count = 1;
		out.type = descriptor_type::buffer_unordered_access_view;
		out.descriptors = &s_dump_uavs[i];
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 3, in);
		cmd->push_descriptors(shader_stage::all_compute, s_layout, 4, out);
		cmd->dispatch((352 + 63) / 64, 1, 1);
	}
	const uint32_t slot = s_dump_ring.next();
	for (uint32_t i = 0; i < DUMP_CHUNKS; ++i)
	{
		cmd->barrier(s_dump[i], resource_usage::unordered_access, resource_usage::copy_source);
		cmd->copy_buffer_region(s_dump[i], 0, s_dump_readback, static_cast<uint64_t>(slot) * DUMP_ROWS * 16 + static_cast<uint64_t>(i) * G_BYTES, G_BYTES);
		cmd->barrier(s_dump[i], resource_usage::copy_source, resource_usage::unordered_access);
	}
	s_dump_ring.wrote(slot);
	return true;
}

bool volumetric::read_dump(device *dev, float (*out)[4])
{
	std::lock_guard<std::mutex> lock(s_mutex);
	// The newest copy old enough for the GPU to be done with it, and not read yet
	const int best = s_dump_ring.ready();
	if (best < 0 || s_dump_readback.handle == 0)
		return false;
	void *data = nullptr;
	if (!dev->map_buffer_region(s_dump_readback, static_cast<uint64_t>(best) * DUMP_ROWS * 16, DUMP_ROWS * 16, map_access::read_only, &data) || data == nullptr)
		return false;
	std::memcpy(out, data, DUMP_ROWS * 16);
	dev->unmap_buffer_region(s_dump_readback);
	s_dump_ring.consumed(best);
	return true;
}

float volumetric::openness()
{
	std::lock_guard<std::mutex> lock(s_mutex);
	return s_openness;
}

float volumetric::sunlit_share()
{
	std::lock_guard<std::mutex> lock(s_mutex);
	return s_sunlit_share;
}

bool volumetric::read_globals(device *dev, float (*out)[4])
{
	std::lock_guard<std::mutex> lock(s_mutex);
	if (s_g_readback.handle == 0)
		return false;
	// The newest slot old enough for the GPU to be done with it, and not read yet
	const int best = s_g_ring.ready();
	if (best < 0)
		return false;
	void *data = nullptr;
	if (!dev->map_buffer_region(s_g_readback, static_cast<uint64_t>(best) * G_BYTES, G_BYTES, map_access::read_only, &data) || data == nullptr)
		return false;
	std::memcpy(out, data, G_BYTES);
	dev->unmap_buffer_region(s_g_readback);
	s_g_ring.consumed(best);
	return true;
}

void volumetric::resource_destroyed(uint64_t handle)
{
	std::lock_guard<std::mutex> lock(s_forget_mutex);
	if (s_watched.erase(handle) != 0)
		s_destroyed.push_back(handle);
}

void volumetric::write_constants(device *dev, uint64_t cb_offset, const constants &c)
{
	std::lock_guard<std::mutex> lock(s_mutex);
	void *mapped = nullptr;
	if (s_cb.handle == 0 || !dev->map_buffer_region(s_cb, cb_offset, CB_SLOT, map_access::write_only, &mapped) || mapped == nullptr)
		return;
	std::memcpy(mapped, &c, sizeof(c));
	dev->unmap_buffer_region(s_cb);
}

void volumetric::ray_scenes(uint64_t larger, uint64_t other)
{
	std::lock_guard<std::mutex> lock(s_mutex);
	s_ray_scene[0] = larger;
	s_ray_scene[1] = other;
}

const char *volumetric::ray_status()
{
	return s_ray_status;
}

double volumetric::gpu_time_ms()
{
	std::lock_guard<std::mutex> lock(s_mutex);
	return s_gpu_ms;
}

const char *volumetric::status()
{
	return s_status;
}

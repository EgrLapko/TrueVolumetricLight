#pragma once

// The volumetric light as the add-on's own compute shaders (TrueVolumetricLight.hlsl next to the add-on, compiled at run
// time and again whenever the file changes), recorded straight into the game's command list:
//   pass 1 (half resolution): ray march through the sun's shadow map into a light texture of our own
//   pass 2 (full resolution): upsample it, aware of depth, and add it into the game's HDR image in place
// Only compute state is touched; the caller gives the game its compute state and descriptor heaps back afterwards.

#include <reshade.hpp>
#include <cstdint>

namespace volumetric
{
	// The format to read a depth texture with (its depth as a float), and the typeless one for a copy of it; unknown
	// for formats that are not depth. D3D12 does not refuse a view in a format that does not fit: some drivers read it,
	// AMD's hang the GPU, so the format always comes from the texture.
	inline reshade::api::format depth_read_format(reshade::api::format f)
	{
		using reshade::api::format;
		switch (f)
		{
		case format::r32_g8_typeless: case format::d32_float_s8_uint: case format::r32_float_x8_uint: return format::r32_float_x8_uint;
		case format::r32_typeless: case format::d32_float: case format::r32_float: return format::r32_float;
		case format::r24_g8_typeless: case format::d24_unorm_s8_uint: case format::r24_unorm_x8_uint: return format::r24_unorm_x8_uint;
		case format::r16_typeless: case format::d16_unorm: case format::r16_unorm: return format::r16_unorm;
		default: return format::unknown;
		}
	}
	inline reshade::api::format depth_typeless_format(reshade::api::format f)
	{
		using reshade::api::format;
		switch (depth_read_format(f))
		{
		case format::r32_float_x8_uint: return format::r32_g8_typeless;
		case format::r32_float: return format::r32_typeless;
		case format::r24_unorm_x8_uint: return format::r24_g8_typeless;
		case format::r16_unorm: return format::r16_typeless;
		default: return format::unknown;
		}
	}

	// Matches cbuffer Constants in TrueVolumetricLight.hlsl
	struct constants
	{
		float params[4];
		float inv_view_proj[4][4];
		float camera_pos[4];
		float cascades[16][4];
		float sun_dir[4];
		float sun_color[4];
		float fog[4];
		float march[4];
		float haze[4];
		float haze_color[3][4];
		float prev_view_proj[4][4]; // last frame's camera-relative world to clip, rows (relative to prev_camera_pos)
		float prev_camera_pos[4];
		float depth_rect[4];        // the part of the depth texture the scene fills (x, y, width, height in texels)
		float output_rect[4];       // the part of the game's image it fills (filled in by render())
		uint32_t frame[4];          // x: the light's number, y: 1 when last frame's light is blended in, z: 1 at a camera cut, w: 1 when last frame's light is there (y and w filled in by render())
		uint32_t output_size[4]; // filled in by render()
		uint32_t input_size[4];  // filled in by render()
		float lights[4];          // x 1 when the game's lights glow (render() sets it), y strength, z turbulence, w seconds
		float point_shadow[4];    // x 1 when the point lights' shadow atlas is bound (render() sets it), y its width, z 1 with their cubes, w the cubes' width
		float terrain[4];         // x 1 when the game's shadows of its terrain are bound (render() sets it), y their width
		float dust[4];            // x how bright the dust in the sunlit air near the camera (0: none), y 1 by moonlight, z how far (m), w its wind (m/s)
		float wind[4];            // xy how far the wisps have drifted with the wind (world, m), zw the dust
		float veil[4];            // x how much of the scene's light the haze spreads around (0: none), y how much the sunlit haze takes the sun's colour,
		                          // z how many of the game's lights glow at most (32 or 128), w how far a light's glow fades in or out this frame
		float rays[4];            // x 1 to cast the fires' shadows as rays into the game's scene (render() sets it to whether it did)
	};

	// Compiles the shaders when the file changed (call from one thread, e.g. at present); timestamp_frequency: the game
	// queue's GPU timestamp ticks per second
	void update(reshade::api::device *dev, const wchar_t *shader_path, uint64_t timestamp_frequency);

	// Records both passes. target: the game's HDR image, in target_state; csm: the sun's shadow map (texture array of
	// four cascades), in csm_state; depth_srv: a view of the scene depth that compute shaders can read.
	// globals: the game's global constants b12 as bound for the draw; copied for read_globals (skipped when empty).
	// atlas: the shadow atlas of the game's point lights (t9 of its lighting pass), in atlas_state; cubes: their cube
	// shadow maps (t10, a cube array: six layers a cube), in cubes_state; terrain: the game's shadows of its terrain (the
	// height under which the sun is hidden by it, in levels around the camera), in terrain_state, with lights (its b13)
	// for where the levels lie; none: no handle.
	// divisor: the light is worked out at 1/2 or 1/4 of the image's resolution.
	bool render(reshade::api::command_list *cmd, reshade::api::resource target, reshade::api::resource_usage target_state,
		reshade::api::resource csm, reshade::api::resource_usage csm_state, reshade::api::resource_view depth_srv,
		uint32_t depth_width, uint32_t depth_height, const reshade::api::buffer_range &globals, const reshade::api::buffer_range &lights,
		reshade::api::resource atlas, reshade::api::resource_usage atlas_state, reshade::api::resource cubes, reshade::api::resource_usage cubes_state,
		reshade::api::resource terrain, reshade::api::resource_usage terrain_state, uint32_t divisor, constants &c, uint64_t &cb_offset);

	// The game's path-tracing scenes (TLAS GPU addresses: the larger of its last two, then the other; 0: none) for the
	// next render's fires' shadows by rays (with rays[0] of its constants)
	void ray_scenes(uint64_t larger, uint64_t other);

	// Whether the shader that casts those rays is ready, or why not
	const char *ray_status();

	// Writes the constants of a render recorded earlier again (its cb_offset), before its list is submitted
	void write_constants(reshade::api::device *dev, uint64_t cb_offset, const constants &c);

	// How long the light takes on the GPU per rendered frame, smoothed (ms); negative until measured
	double gpu_time_ms();

	// The share of the haze in view that the sun reached a few frames ago (0..1); negative until measured
	float sunlit_share();

	// The share of points around the camera and above it that the sun reached a few frames ago (0..1), whichever way the
	// camera looks; negative until measured
	float openness();

	// Copies DUMP_ROWS float4 rows of a game buffer bound as a constant buffer (in GPU memory, which the CPU cannot read)
	// into the next slot of a readback ring, recorded into cmd (the game's lights, once a frame); read_dump gives the
	// newest copy the GPU is done with, a few frames later, once
	constexpr uint32_t DUMP_ROWS = 3520; // ten chunks of the 352 rows CSCopyGlobals copies
	bool dump_rows(reshade::api::command_list *cmd, const reshade::api::buffer_range &source);
	bool read_dump(reshade::api::device *dev, float (*out)[4]);

	// The newest copy of the game's global constants (352 rows) the GPU is done with, if there is one not read yet
	bool read_globals(reshade::api::device *dev, float (*out)[4]);

	void destroy(reshade::api::device *dev);

	// The game destroyed a resource (any thread): views of it are dropped before the next render
	void resource_destroyed(uint64_t handle);

	const char *status();
}

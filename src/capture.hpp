#pragma once

// The game's pipelines (shader hashes) and root signatures, always followed: the light finds the game's passes and
// descriptors through them. And the developer's frame capture (FrameCapture=1 in ReShade.ini): one frame of the game's
// GPU work, in submission order, into W3VL_frame.txt next to the add-on.

#include <reshade.hpp>

namespace capture
{
	void register_events(HMODULE module);
	void unregister_events();

	// Whether captures can be made (FrameCapture=1 under [TrueVolumetricLight] in ReShade.ini, read at load)
	bool enabled();

	// Starts a capture after the given delay (so the ReShade menu can be closed first)
	void arm(float delay_seconds);

	// Called once per frame from the present event
	void on_frame();

	// Status line for the overlay
	const char *status();

	// For each of a root signature's parameters (the first LAYOUT_PARAMS: D3D12 allows 64): the shader register (b#,
	// t#, ...) of its first descriptor when that is in space 0 and below 16, else -1. Asked once per root signature a
	// list sets: asked at every root descriptor the game set, it took a lock shared by all its recording threads.
	constexpr size_t LAYOUT_PARAMS = 64;
	void layout_param_registers(uint64_t layout, int8_t registers[LAYOUT_PARAMS]);

	// Where shader resource view t<reg> (space 0) sits in a root signature: its descriptor table parameter and its offset
	// in that table
	bool find_srv_in_tables(uint64_t layout, uint32_t reg, uint32_t &param, uint32_t &offset);

	// The same for texture u<reg> (space 0)
	bool find_uav_in_tables(uint64_t layout, uint32_t reg, uint32_t &param, uint32_t &offset);

	// The same for constant buffer b<reg> (space 0)
	bool find_cbv_in_tables(uint64_t layout, uint32_t reg, uint32_t &param, uint32_t &offset);

	// Hash of a pipeline's pixel shader (0 if unknown)
	uint32_t pipeline_ps_hash(uint64_t pipeline);

	// Hash of a pipeline's compute shader (0 if unknown)
	uint32_t pipeline_cs_hash(uint64_t pipeline);
}

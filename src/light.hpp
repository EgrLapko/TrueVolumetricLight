#pragma once

// The game data the volumetric light needs, gathered every frame, and its effect (W3VolumetricLight.fx) driven with it:
//   - per-frame constants (root b0 at the first G-buffer draw): sun direction F[9], sun colour F[10]
//   - the main view (root b1 there): world to clip V[0..3], camera position V[36], camera-relative world to clip V[45..48]
//   - each cascade of the sun's shadow map: its world to clip, root b1 V[0..3] at the first draw into that cascade
//   - the scene depth (the G-buffer pass's depth buffer) and the shadow map, copied for the effect at the end of the frame

#include <reshade.hpp>

namespace light
{
	void register_events(HMODULE module);
	void unregister_events();

	// Overlay controls and readouts
	void draw_overlay(reshade::api::effect_runtime *runtime);

	// The add-on's version, for the bug report
	void set_version(const char *text);
	// The tools used to make the mod: weather snapshots, the shadow debug view, what the light has gathered
	void draw_developer(reshade::api::effect_runtime *runtime);
}

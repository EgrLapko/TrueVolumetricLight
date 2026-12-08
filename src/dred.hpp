#pragma once

// DRED (Device Removed Extended Data), the D3D12 runtime's own record of what the GPU was doing: when ReShade.ini has
// [TrueVolumetricLight] DRED=1, switched on before the game creates its device. W3VL_dred.txt next to the add-on is written
// if the device is ever removed (the reason always; which list, which command it had got to, and the page fault address
// only with DRED on).

#include <reshade.hpp>

namespace dred
{
	void register_events(HMODULE module);

	// Writes the report if the device was removed (called from present and when the device goes away)
	void check(reshade::api::device *dev);

	// With DRED on: what the add-on did last (the light's inputs and their states, the game's resources it uses being
	// destroyed), the last 32 with the time, in the report after the GPU's commands
	bool enabled();
	void note(const char *format, ...);
}

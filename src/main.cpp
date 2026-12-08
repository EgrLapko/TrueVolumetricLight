// True Volumetric Light: ReShade add-on for The Witcher 3 next-gen (DirectX 12). light.cpp follows the game's frame and
// drives the light, volumetric.cpp records its passes, capture.cpp knows the game's shaders and root signatures (and
// makes the developer's frame captures), dred.cpp writes the GPU crash report.

#include <imgui.h>
#include "cpu_timing.hpp"
#include <reshade.hpp>
#include "capture.hpp"
#include "light.hpp"
#include "dred.hpp"
#include <atomic>
#include <cstdio>

using namespace reshade::api;

static constexpr const char *VERSION_TEXT = "0.3.1-beta"; // also in version.rc

static std::atomic<uint32_t> s_draws { 0 };
static std::atomic<uint32_t> s_dispatches { 0 };
static uint32_t s_last_draws = 0;
static uint32_t s_last_dispatches = 0;
static uint64_t s_frames = 0;
static device_api s_api = device_api::d3d9;
static uint32_t s_width = 0, s_height = 0;

static void log_info(const char *text)
{
	reshade::log::message(reshade::log::level::info, text);
}

static void on_init_device(device *device)
{
	s_api = device->get_api();
	char text[128];
	std::snprintf(text, sizeof(text), "TrueVolumetricLight: device created, API 0x%x (0xc000 = D3D12)", static_cast<unsigned>(s_api));
	log_info(text);
}

static void on_init_swapchain(swapchain *swapchain, bool)
{
	// A swap chain put in front of the game's (frame generation, upscaler injectors such as OptiScaler) may have no back
	// buffer to give yet: its description is then not asked for
	const resource back_buffer = swapchain->get_back_buffer_count() != 0 ? swapchain->get_current_back_buffer() : resource {};
	if (back_buffer.handle == 0)
		return;
	const resource_desc desc = swapchain->get_device()->get_resource_desc(back_buffer);
	s_width = desc.texture.width;
	s_height = desc.texture.height;
}

static bool on_draw(command_list *, uint32_t, uint32_t, uint32_t, uint32_t)
{
	s_draws.fetch_add(1, std::memory_order_relaxed);
	return false;
}

static bool on_draw_indexed(command_list *, uint32_t, uint32_t, uint32_t, int32_t, uint32_t)
{
	s_draws.fetch_add(1, std::memory_order_relaxed);
	return false;
}

static bool on_dispatch(command_list *, uint32_t, uint32_t, uint32_t)
{
	s_dispatches.fetch_add(1, std::memory_order_relaxed);
	return false;
}

static void on_present(command_queue *, swapchain *, const rect *, const rect *, uint32_t, const rect *)
{
	cpu_timing::on_present();
	s_last_draws = s_draws.exchange(0, std::memory_order_relaxed);
	s_last_dispatches = s_dispatches.exchange(0, std::memory_order_relaxed);
	s_frames++;
	capture::on_frame();
}

static void draw_overlay(effect_runtime *runtime)
{
	ImGui::TextDisabled("True Volumetric Light %s", VERSION_TEXT);
	light::set_version(VERSION_TEXT);
	light::draw_overlay(runtime);
	if (!ImGui::CollapsingHeader("Developer tools"))
		return;
	light::draw_developer(runtime);
	ImGui::Separator();
	if (capture::enabled())
	{
		if (ImGui::Button("Capture one frame (in 5 s)"))
			capture::arm(5.0f);
		ImGui::TextUnformatted(capture::status());
	}
	else
		ImGui::TextDisabled("Frame capture: FrameCapture=1 under [TrueVolumetricLight] in ReShade.ini, then restart the game");
	ImGui::Separator();
	ImGui::Text("API: %s", s_api == device_api::d3d12 ? "DirectX 12" : "not D3D12 (!)");
	ImGui::Text("Back buffer: %u x %u", s_width, s_height);
	ImGui::Text("Frames: %llu", static_cast<unsigned long long>(s_frames));
	if (capture::enabled())
	{
		ImGui::Text("Draw calls last frame: %u", s_last_draws);
		ImGui::Text("Compute dispatches last frame: %u", s_last_dispatches);
	}
}

extern "C" __declspec(dllexport) const char *NAME = "True Volumetric Light";
extern "C" __declspec(dllexport) const char *DESCRIPTION = "Volumetric sunlight for The Witcher 3 next-gen (DirectX 12): shafts of light and shadow in the game's own fog. Settings in the True Volumetric Light tab.";

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID)
{
	switch (reason)
	{
	case DLL_PROCESS_ATTACH:
		if (!reshade::register_addon(module))
			return FALSE;
		reshade::register_event<reshade::addon_event::init_device>(TIMED(main_part, on_init_device));
		reshade::register_event<reshade::addon_event::init_swapchain>(TIMED(main_part, on_init_swapchain));
		reshade::register_event<reshade::addon_event::present>(TIMED(main_part, on_present));
		// Its own tab, and the same settings under its entry in the Add-ons tab (for when the tab is out of sight: many
		// add-ons' tabs, or a window that was undocked and closed)
		reshade::register_overlay("True Volumetric Light", draw_overlay);
		reshade::register_overlay(nullptr, draw_overlay);
		capture::register_events(module);
		if (capture::enabled()) // (counted with captures only: one counter shared by every thread that draws)
		{
			reshade::register_event<reshade::addon_event::draw>(TIMED(main_part, on_draw));
			reshade::register_event<reshade::addon_event::draw_indexed>(TIMED(main_part, on_draw_indexed));
			reshade::register_event<reshade::addon_event::dispatch>(TIMED(main_part, on_dispatch));
		}
		light::register_events(module);
		dred::register_events(module);
		log_info("TrueVolumetricLight: loaded");
		break;
	case DLL_PROCESS_DETACH:
		capture::unregister_events();
		reshade::unregister_addon(module);
		break;
	}
	return TRUE;
}

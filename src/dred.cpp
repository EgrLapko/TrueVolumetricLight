#include "dred.hpp"
#include "cpu_timing.hpp"
#include "paths.hpp"
#include <d3d12.h>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <string>

using namespace reshade::api;

namespace
{
	std::wstring s_report_path;
	std::atomic<bool> s_written { false };
	bool s_enabled = false;

	constexpr size_t NOTES = 32;
	std::mutex s_notes_mutex;
	char s_notes[NOTES][320] = {};
	size_t s_note_count = 0;

	// Told the moment the device is removed (a fence's wait for the largest value ends then): the report is written
	// right away, from a thread pool thread. At a present it came too late: the game crashed first (a GPU hang on AMD).
	struct removal_watch
	{
		device *dev = nullptr;
		ID3D12Fence *fence = nullptr;
		HANDLE event = nullptr, wait = nullptr;
	};
	removal_watch s_watch;

	void CALLBACK on_removed(void *, BOOLEAN)
	{
		dred::check(s_watch.dev);
	}

	void on_init_device(device *dev)
	{
		if (!s_enabled || dev->get_api() != device_api::d3d12 || s_watch.dev != nullptr)
			return;
		ID3D12Device *const d3d = reinterpret_cast<ID3D12Device *>(dev->get_native());
		s_watch.event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
		if (s_watch.event == nullptr || FAILED(d3d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&s_watch.fence))) ||
			FAILED(s_watch.fence->SetEventOnCompletion(UINT64_MAX, s_watch.event)) ||
			!RegisterWaitForSingleObject(&s_watch.wait, s_watch.event, on_removed, nullptr, INFINITE, WT_EXECUTEONLYONCE))
		{
			reshade::log::message(reshade::log::level::warning, "TrueVolumetricLight: could not watch for the device's removal");
			return;
		}
		s_watch.dev = dev;
	}

	void stop_watch(device *dev)
	{
		if (s_watch.dev != dev || dev == nullptr)
			return;
		if (s_watch.wait != nullptr)
			UnregisterWaitEx(s_watch.wait, INVALID_HANDLE_VALUE); // (waits for a callback under way)
		if (s_watch.fence != nullptr)
			s_watch.fence->Release();
		if (s_watch.event != nullptr)
			CloseHandle(s_watch.event);
		s_watch = removal_watch();
	}

	const char *op_name(D3D12_AUTO_BREADCRUMB_OP op)
	{
		static const char *const names[] = {
			"SetMarker", "BeginEvent", "EndEvent", "DrawInstanced", "DrawIndexedInstanced", "ExecuteIndirect", "Dispatch",
			"CopyBufferRegion", "CopyTextureRegion", "CopyResource", "CopyTiles", "ResolveSubresource", "ClearRenderTargetView",
			"ClearUnorderedAccessView", "ClearDepthStencilView", "ResourceBarrier", "ExecuteBundle", "Present",
			"ResolveQueryData", "BeginSubmission", "EndSubmission", "DecodeFrame", "ProcessFrames", "AtomicCopyBufferUint",
			"AtomicCopyBufferUint64", "ResolveSubresourceRegion", "WriteBufferImmediate", "DecodeFrame1", "SetProtectedResourceSession",
			"DecodeFrame2", "ProcessFrames1", "BuildRaytracingAccelerationStructure", "EmitRaytracingAccelerationStructurePostbuildInfo",
			"CopyRaytracingAccelerationStructure", "DispatchRays", "InitializeMetaCommand", "ExecuteMetaCommand", "EstimateMotion",
			"ResolveMotionVectorHeap", "SetPipelineState1", "InitializeExtensionCommand", "ExecuteExtensionCommand", "DispatchMesh",
			"EncodeFrame", "ResolveEncoderOutputMetadata" };
		return static_cast<size_t>(op) < sizeof(names) / sizeof(*names) ? names[op] : "?";
	}

	// Before the game's device exists: DRED has to be on when the device is created
	bool on_create_device(device_api api, uint32_t &)
	{
		if (api != device_api::d3d12)
			return false;
		// Off unless asked for in ReShade.ini ([TrueVolumetricLight] DRED=1): forced on, it was the only change in the build
		// that began to crash while a save was loading
		bool enable = false;
		reshade::get_config_value(nullptr, "TrueVolumetricLight", "DRED", enable);
		if (!enable)
			return false;
		s_enabled = true;
		HMODULE d3d12 = GetModuleHandleW(L"d3d12.dll");
		const auto get_debug_interface = d3d12 != nullptr ? reinterpret_cast<decltype(&D3D12GetDebugInterface)>(GetProcAddress(d3d12, "D3D12GetDebugInterface")) : nullptr;
		ID3D12DeviceRemovedExtendedDataSettings *settings = nullptr;
		if (get_debug_interface != nullptr && SUCCEEDED(get_debug_interface(IID_PPV_ARGS(&settings))) && settings != nullptr)
		{
			settings->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
			settings->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
			settings->Release();
			reshade::log::message(reshade::log::level::info, "TrueVolumetricLight: DRED switched on");
		}
		else
			reshade::log::message(reshade::log::level::warning, "TrueVolumetricLight: could not switch DRED on");
		return false;
	}

	void on_present(command_queue *queue, swapchain *, const rect *, const rect *, uint32_t, const rect *)
	{
		dred::check(queue->get_device());
	}

	void on_destroy_device(device *dev)
	{
		dred::check(dev);
		stop_watch(dev);
	}
}

void dred::register_events(HMODULE module)
{
	s_report_path = module_folder(module) + L"W3VL_dred.txt";

	reshade::register_event<reshade::addon_event::create_device>(TIMED(main_part, on_create_device));
	reshade::register_event<reshade::addon_event::init_device>(TIMED(main_part, on_init_device));
	reshade::register_event<reshade::addon_event::present>(TIMED(main_part, on_present));
	reshade::register_event<reshade::addon_event::destroy_device>(TIMED(main_part, on_destroy_device));
}

void dred::check(device *dev)
{
	if (s_written.load() || dev == nullptr || dev->get_api() != device_api::d3d12)
		return;
	ID3D12Device *const d3d = reinterpret_cast<ID3D12Device *>(dev->get_native());
	const HRESULT reason = d3d->GetDeviceRemovedReason();
	if (SUCCEEDED(reason) || s_written.exchange(true))
		return;

	// Next to the add-on, or else (that folder not writable, the file held open) in the user's temporary folder; where
	// it went, or that it could not be written, in ReShade.log (without either a report seemed never to have been made,
	// and the crash was taken for one that was not the GPU's)
	std::wstring path = s_report_path;
	FILE *f = nullptr;
	if (_wfopen_s(&f, path.c_str(), L"wb") != 0 || f == nullptr)
	{
		wchar_t temp[MAX_PATH] = {};
		const DWORD length = GetTempPathW(MAX_PATH, temp);
		path = length != 0 && length < MAX_PATH ? std::wstring(temp) + L"W3VL_dred.txt" : std::wstring();
		f = nullptr;
		if (path.empty() || _wfopen_s(&f, path.c_str(), L"wb") != 0 || f == nullptr)
		{
			reshade::log::message(reshade::log::level::error, "TrueVolumetricLight: device removed, but the DRED report could not be written (W3VL_dred.txt)");
			return;
		}
	}
	std::fprintf(f, "Device removed, reason 0x%08lX\n", static_cast<unsigned long>(reason));

	ID3D12DeviceRemovedExtendedData *data = nullptr;
	if (FAILED(d3d->QueryInterface(IID_PPV_ARGS(&data))) || data == nullptr)
	{
		std::fprintf(f, "No DRED data (DRED was not on when the device was created)\n");
		std::fclose(f);
		return;
	}

	D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT breadcrumbs = {};
	if (SUCCEEDED(data->GetAutoBreadcrumbsOutput(&breadcrumbs)))
	{
		// Every command list that had not finished: the commands around the last one the GPU completed
		for (const D3D12_AUTO_BREADCRUMB_NODE *node = breadcrumbs.pHeadAutoBreadcrumbNode; node != nullptr; node = node->pNext)
		{
			const UINT done = node->pLastBreadcrumbValue != nullptr ? *node->pLastBreadcrumbValue : 0;
			if (done >= node->BreadcrumbCount)
				continue;
			std::fprintf(f, "\nList %p (%ls) on queue %p (%ls): %u of %u commands done\n", static_cast<const void *>(node->pCommandList),
				node->pCommandListDebugNameW ? node->pCommandListDebugNameW : L"", static_cast<const void *>(node->pCommandQueue),
				node->pCommandQueueDebugNameW ? node->pCommandQueueDebugNameW : L"", done, node->BreadcrumbCount);
			const UINT first = done > 24 ? done - 24 : 0, last = done + 8 < node->BreadcrumbCount ? done + 8 : node->BreadcrumbCount;
			for (UINT i = first; i < last; ++i)
				std::fprintf(f, "  %s%5u %s\n", i == done ? ">>" : "  ", i, op_name(node->pCommandHistory[i]));
		}
	}

	D3D12_DRED_PAGE_FAULT_OUTPUT page_fault = {};
	if (SUCCEEDED(data->GetPageFaultAllocationOutput(&page_fault)))
	{
		std::fprintf(f, "\nPage fault address: 0x%016llX\n", static_cast<unsigned long long>(page_fault.PageFaultVA));
		for (const D3D12_DRED_ALLOCATION_NODE *node = page_fault.pHeadExistingAllocationNode; node != nullptr; node = node->pNext)
			std::fprintf(f, "  existing allocation there: %ls (type %d)\n", node->ObjectNameW ? node->ObjectNameW : L"", static_cast<int>(node->AllocationType));
		for (const D3D12_DRED_ALLOCATION_NODE *node = page_fault.pHeadRecentFreedAllocationNode; node != nullptr; node = node->pNext)
			std::fprintf(f, "  recently freed there: %ls (type %d)\n", node->ObjectNameW ? node->ObjectNameW : L"", static_cast<int>(node->AllocationType));
	}
	data->Release();

	{
		std::lock_guard<std::mutex> lock(s_notes_mutex);
		std::fprintf(f, "\nWhat the add-on did last (the time as in ReShade.log, the newest last):\n");
		for (size_t i = s_note_count > NOTES ? s_note_count - NOTES : 0; i < s_note_count; ++i)
			std::fprintf(f, "  %s\n", s_notes[i % NOTES]);
	}
	std::fclose(f);
	if (path == s_report_path)
		reshade::log::message(reshade::log::level::error, "TrueVolumetricLight: device removed, DRED report written to W3VL_dred.txt");
	else
	{
		char text[MAX_PATH * 3 + 96] = {};
		const int head = std::snprintf(text, sizeof(text), "TrueVolumetricLight: device removed, DRED report written to ");
		WideCharToMultiByte(CP_UTF8, 0, path.c_str(), -1, text + head, static_cast<int>(sizeof(text)) - head, nullptr, nullptr);
		reshade::log::message(reshade::log::level::error, text);
	}
}

bool dred::enabled()
{
	return s_enabled;
}

void dred::note(const char *format, ...)
{
	if (!s_enabled || s_written.load())
		return;
	SYSTEMTIME t;
	GetLocalTime(&t);
	std::lock_guard<std::mutex> lock(s_notes_mutex);
	char *const text = s_notes[s_note_count++ % NOTES];
	const int head = std::snprintf(text, sizeof(s_notes[0]), "%02u:%02u:%02u:%03u ", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds);
	va_list args;
	va_start(args, format);
	std::vsnprintf(text + head, sizeof(s_notes[0]) - head, format, args);
	va_end(args);
}

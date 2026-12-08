// True Volumetric Light companion (TrueVolumetricLight.asi): the game side of the add-on, optional. The game knows when
// Geralt is indoors (its scripts' IsInInterior), which the add-on can only guess from the shadow map (wrong by moonlight,
// in shady streets). A script of a few lines (mods\modTrueVolumetricLight) hands that to this module through Witcher
// Native Bridge, and the add-on asks this module for it (TVL_GetInterior).
//
// Native Bridge's interface, as Dynamic Fog uses it: WNB_RegisterNative(name, function) makes a script function of the
// name; the function is called with (context, stack frame, result), reads its parameters from the frame
// (WNB_ReadBoolParameter) and ends with WNB_ReturnVoid. Registered at start, from a thread of our own (the bridge may be
// loaded after this module).

#include <windows.h>
#include <psapi.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iterator>

namespace
{
	using register_native_t = int (*)(const char *name, void (*function)(void *context, void *frame, void *result));
	using read_bool_t = bool (*)(void *frame);
	using read_float_t = float (*)(void *frame);
	using return_void_t = void (*)(void *frame);
	using api_version_t = int (*)();

	read_bool_t s_read_bool = nullptr;
	read_float_t s_read_float = nullptr;
	return_void_t s_return_void = nullptr;

	std::atomic<int> s_interior { -1 };        // -1: not told yet, 0 outdoors, 1 indoors
	std::atomic<uint64_t> s_interior_time { 0 }; // GetTickCount64 when told
	std::atomic<float> s_wind[3] = { 0.0f, 0.0f, 0.0f }; // the game's wind by Geralt (world axes, as its scripts give it)
	std::atomic<uint64_t> s_wind_time { 0 };
	std::atomic<int> s_state { 0 };            // 0 waiting for the bridge, 1 registered, -1 no bridge, -2 bridge too old
	HMODULE s_module = nullptr;

	void log(const char *text)
	{
		wchar_t path[MAX_PATH] = {};
		GetModuleFileNameW(s_module, path, MAX_PATH);
		wchar_t *slash = wcsrchr(path, L'\\');
		if (slash == nullptr)
			return;
		wcscpy_s(slash + 1, MAX_PATH - (slash + 1 - path), L"TrueVolumetricLight.asi.log");
		FILE *f = nullptr;
		if (_wfopen_s(&f, path, L"a") == 0 && f != nullptr)
		{
			SYSTEMTIME t;
			GetLocalTime(&t);
			std::fprintf(f, "%02u:%02u:%02u.%03u %s\n", t.wHour, t.wMinute, t.wSecond, t.wMilliseconds, text);
			std::fclose(f);
		}
	}

	// TVL_Interior(inside : bool), called by the script a few times a second
	void tvl_interior(void *, void *frame, void *)
	{
		const bool inside = s_read_bool(frame);
		s_interior = inside ? 1 : 0;
		s_interior_time = GetTickCount64();
		s_return_void(frame);
	}

	// TVL_Wind(x, y, z : float), the same: the game's GetWindAtPointForVisuals at Geralt (what moves its grass and trees,
	// and the hair of Beardmo's mod)
	void tvl_wind(void *, void *frame, void *)
	{
		for (auto &w : s_wind)
		{
			const float v = s_read_float(frame);
			w = std::isfinite(v) ? v : 0.0f;
		}
		s_wind_time = GetTickCount64();
		s_return_void(frame);
	}

	DWORD WINAPI connect(void *)
	{
		// The bridge is another .asi, loaded after this one or before: up to 20 s
		HMODULE bridge = nullptr;
		for (int i = 0; i < 2000 && bridge == nullptr; ++i)
		{
			bridge = GetModuleHandleW(L"WitcherNativeBridge.asi");
			if (bridge == nullptr)
				Sleep(10);
		}
		if (bridge == nullptr)
		{
			s_state = -1;
			log("Witcher Native Bridge not found: the add-on guesses indoors by itself");
			return 0;
		}
		const auto version = reinterpret_cast<api_version_t>(GetProcAddress(bridge, "WNB_GetApiVersion"));
		const auto register_native = reinterpret_cast<register_native_t>(GetProcAddress(bridge, "WNB_RegisterNative"));
		s_read_bool = reinterpret_cast<read_bool_t>(GetProcAddress(bridge, "WNB_ReadBoolParameter"));
		s_read_float = reinterpret_cast<read_float_t>(GetProcAddress(bridge, "WNB_ReadFloatParameter"));
		s_return_void = reinterpret_cast<return_void_t>(GetProcAddress(bridge, "WNB_ReturnVoid"));
		if (version == nullptr || register_native == nullptr || s_read_bool == nullptr || s_read_float == nullptr || s_return_void == nullptr || version() < 2)
		{
			s_state = -2;
			log("Witcher Native Bridge too old (needs its API version 2): the add-on guesses indoors by itself");
			return 0;
		}
		// Both before the scripts are compiled (the script imports both: one missing and they would not compile)
		register_native("TVL_Interior", tvl_interior);
		register_native("TVL_Wind", tvl_wind);
		s_state = 1;
		log("TVL_Interior and TVL_Wind registered with Witcher Native Bridge");
		return 0;
	}
}

namespace
{
	// ReShade unloads all its add-ons once at the game's start and loads them again: it unloads them when the last D3D12
	// device it knows goes away, and the game makes a device to try, lets go of it, then makes the real one. Some leave
	// a hook behind into their own code when unloaded (Dynamic Fog before, now Fog Remastered 2.0.3 and W3 Wetness: the
	// crash is in "<name>_unloaded"), and the game then crashed every other start. Holding those in memory (pinned)
	// kept their code, but their tabs went (Fog Remastered and Dynamic Fog register only as they are loaded, and pinned
	// they are not loaded again; W3 Clouds failed to start again), and RenoDX and add-ons made with it crashed the game.
	// So nothing is unloaded instead: Direct3D 12 has one device per adapter, and a device made here first, on the
	// adapter the game takes (the first by performance), is the one the game is handed both times. While this one is
	// held, the game letting go of its first does not end the device, and ReShade loads the add-ons once, as they are
	// meant to be. Let go of once the game has held the device itself for 10 s (30 s after it was made at the soonest),
	// or after three minutes if the game never takes it (its device on another adapter). CompanionKeepDevice=0 under
	// [TrueVolumetricLight] in ReShade.ini turns this off.
	// Holding add-ons is still there, for one that needs it: CompanionHold= in ReShade.ini, file names separated by
	// commas (none by default).
	wchar_t s_ini[MAX_PATH] = {};
	wchar_t s_hold[1024] = {};

	void read_settings()
	{
		GetModuleFileNameW(nullptr, s_ini, MAX_PATH);
		if (wchar_t *slash = wcsrchr(s_ini, L'\\'))
			wcscpy_s(slash + 1, MAX_PATH - (slash + 1 - s_ini), L"ReShade.ini");
		GetPrivateProfileStringW(L"TrueVolumetricLight", L"CompanionHold", L"", s_hold, static_cast<DWORD>(std::size(s_hold)), s_ini);
	}

	// The module that is ReShade (dxgi.dll, d3d12.dll, ReShade64.dll...): the one that exports ReShadeRegisterAddon
	HMODULE find_reshade()
	{
		HMODULE modules[1024];
		DWORD size = 0;
		if (!K32EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &size))
			return nullptr;
		for (DWORD i = 0; i < size / sizeof(HMODULE) && i < std::size(modules); ++i)
			if (GetProcAddress(modules[i], "ReShadeRegisterAddon") != nullptr)
				return modules[i];
		return nullptr;
	}

	DWORD WINAPI keep_device(void *)
	{
		if (GetPrivateProfileIntW(L"TrueVolumetricLight", L"CompanionKeepDevice", 1, s_ini) == 0)
		{
			log("keeping the device: off (CompanionKeepDevice=0)");
			return 0;
		}
		// ReShade has to be there first (its hooks on d3d12.dll): a device it does not know would not do
		HMODULE reshade = nullptr;
		for (int i = 0; i < 1000 && reshade == nullptr; ++i)
		{
			reshade = find_reshade();
			if (reshade == nullptr)
				Sleep(10);
		}
		const HMODULE dxgi = LoadLibraryW(L"dxgi.dll"), d3d12 = LoadLibraryW(L"d3d12.dll");
		const auto create_factory = dxgi != nullptr ? reinterpret_cast<decltype(&CreateDXGIFactory1)>(GetProcAddress(dxgi, "CreateDXGIFactory1")) : nullptr;
		const auto create_device = d3d12 != nullptr ? reinterpret_cast<PFN_D3D12_CREATE_DEVICE>(GetProcAddress(d3d12, "D3D12CreateDevice")) : nullptr;
		if (reshade == nullptr || create_factory == nullptr || create_device == nullptr)
		{
			log(reshade == nullptr ? "keeping the device: ReShade not found" : "keeping the device: no DXGI or D3D12");
			return 0;
		}

		// The adapter: the first hardware one by performance, as games take it
		IDXGIAdapter1 *adapter = nullptr;
		IDXGIFactory1 *factory = nullptr;
		if (SUCCEEDED(create_factory(IID_PPV_ARGS(&factory))))
		{
			IDXGIFactory6 *factory6 = nullptr;
			if (SUCCEEDED(factory->QueryInterface(IID_PPV_ARGS(&factory6))))
			{
				for (UINT i = 0; adapter == nullptr && SUCCEEDED(factory6->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter))); ++i)
				{
					DXGI_ADAPTER_DESC1 desc = {};
					if (FAILED(adapter->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0)
					{
						adapter->Release();
						adapter = nullptr;
					}
				}
				factory6->Release();
			}
			factory->Release();
		}
		ID3D12Device *device = nullptr;
		const HRESULT hr = create_device(adapter, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device));
		char text[256];
		if (adapter != nullptr)
		{
			DXGI_ADAPTER_DESC1 desc = {};
			adapter->GetDesc1(&desc);
			std::snprintf(text, sizeof(text), "keeping the device: %s on %ls (hr 0x%08lX)", SUCCEEDED(hr) ? "made" : "could not be made",
				desc.Description, static_cast<unsigned long>(hr));
			adapter->Release();
		}
		else
			std::snprintf(text, sizeof(text), "keeping the device: %s on the default adapter (hr 0x%08lX)", SUCCEEDED(hr) ? "made" : "could not be made",
				static_cast<unsigned long>(hr));
		log(text);
		if (FAILED(hr) || device == nullptr)
			return 0;

		// Held until the game has had it for 10 s (its references besides this one: ReShade's count of the device)
		const uint64_t start = GetTickCount64();
		uint64_t game_since = 0;
		bool game_seen = false;
		for (;;)
		{
			Sleep(250);
			device->AddRef();
			const ULONG refs = device->Release();
			const uint64_t now = GetTickCount64();
			if (refs >= 2)
			{
				if (!game_seen)
					log("keeping the device: the game has it too");
				game_seen = true;
				if (game_since == 0)
					game_since = now;
			}
			else
				game_since = 0;
			if (game_since != 0 && now - game_since >= 10000 && now - start >= 30000)
			{
				log("keeping the device: let go (the game holds it)");
				break;
			}
			if (now - start >= 180000)
			{
				log(game_seen ? "keeping the device: let go after three minutes" : "keeping the device: let go, the game never took it (its device on another adapter?)");
				break;
			}
		}
		device->Release();
		return 0;
	}

	bool to_hold(const wchar_t *file)
	{
		const size_t length = wcslen(file);
		for (const wchar_t *name = s_hold; *name != L'\0';)
		{
			while (*name == L' ' || *name == L',')
				++name;
			const wchar_t *end = name;
			while (*end != L'\0' && *end != L',')
				++end;
			const wchar_t *last = end;
			while (last > name && last[-1] == L' ')
				--last;
			if (static_cast<size_t>(last - name) == length && length != 0 && _wcsnicmp(name, file, length) == 0)
				return true;
			name = end;
		}
		return false;
	}

	DWORD WINAPI pin_addons(void *)
	{
		if (s_hold[0] == L'\0')
			return 0;
		HMODULE pinned[128] = {};
		size_t count = 0;
		const uint64_t start = GetTickCount64();
		while (GetTickCount64() - start < 120000 && count < std::size(pinned))
		{
			HMODULE modules[1024];
			DWORD size = 0;
			if (K32EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &size))
			{
				for (DWORD i = 0; i < size / sizeof(HMODULE) && i < std::size(modules); ++i)
				{
					bool known = false;
					for (size_t k = 0; k < count && !known; ++k)
						known = pinned[k] == modules[i];
					if (known)
						continue;
					wchar_t path[MAX_PATH];
					if (GetModuleFileNameW(modules[i], path, MAX_PATH) == 0)
						continue;
					const wchar_t *dot = wcsrchr(path, L'.');
					if (dot == nullptr || (_wcsicmp(dot, L".addon64") != 0 && _wcsicmp(dot, L".addon") != 0))
						continue;
					const wchar_t *const file = wcsrchr(path, L'\\') != nullptr ? wcsrchr(path, L'\\') + 1 : path;
					if (!to_hold(file))
					{
						pinned[count++] = modules[i]; // (not held: only so it is not looked at again)
						char text[MAX_PATH + 32];
						std::snprintf(text, sizeof(text), "left alone: %ls", file);
						log(text);
						continue;
					}
					HMODULE held = nullptr;
					if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_PIN, path, &held))
					{
						pinned[count++] = modules[i];
						char text[MAX_PATH + 32];
						const wchar_t *name = wcsrchr(path, L'\\');
						std::snprintf(text, sizeof(text), "held in memory: %ls", name != nullptr ? name + 1 : path);
						log(text);
					}
				}
			}
			Sleep(2);
		}
		return 0;
	}
}

// For the add-on: 1 indoors, 0 outdoors, -1 not known (the script has not told, or not lately); age_ms: how long ago
extern "C" __declspec(dllexport) int TVL_GetInterior(uint64_t *age_ms)
{
	const int interior = s_interior.load();
	const uint64_t time = s_interior_time.load();
	if (age_ms != nullptr)
		*age_ms = time != 0 ? GetTickCount64() - time : UINT64_MAX;
	return interior;
}

// For the add-on: the game's wind by Geralt into wind[3]; age_ms: how long ago (UINT64_MAX: never told). False if never.
extern "C" __declspec(dllexport) bool TVL_GetWind(float *wind, uint64_t *age_ms)
{
	const uint64_t time = s_wind_time.load();
	if (age_ms != nullptr)
		*age_ms = time != 0 ? GetTickCount64() - time : UINT64_MAX;
	if (time == 0 || wind == nullptr)
		return false;
	for (int i = 0; i < 3; ++i)
		wind[i] = s_wind[i].load();
	return true;
}

// For the add-on's Details: 1 registered, 0 waiting for the bridge, -1 no bridge, -2 bridge too old
extern "C" __declspec(dllexport) int TVL_GetState()
{
	return s_state.load();
}

BOOL APIENTRY DllMain(HMODULE module, DWORD reason, LPVOID)
{
	if (reason == DLL_PROCESS_ATTACH)
	{
		s_module = module;
		DisableThreadLibraryCalls(module);
		// Never unloaded while the game runs (the bridge keeps a pointer to tvl_interior)
		HMODULE pinned = nullptr;
		GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN, reinterpret_cast<LPCWSTR>(&tvl_interior), &pinned);
		if (HANDLE thread = CreateThread(nullptr, 0, connect, nullptr, 0, nullptr))
			CloseHandle(thread);
		read_settings();
		if (HANDLE thread = CreateThread(nullptr, 0, keep_device, nullptr, 0, nullptr))
			CloseHandle(thread);
		if (HANDLE thread = CreateThread(nullptr, 0, pin_addons, nullptr, 0, nullptr))
			CloseHandle(thread);
	}
	return TRUE;
}

#pragma once

#include <windows.h>
#include <psapi.h>
#include <algorithm>
#include <iterator>
#include <string>
#include <vector>

// The folder a module was loaded from (nullptr: the game's executable), with its trailing backslash; empty if unknown
inline std::wstring module_folder(HMODULE module)
{
	wchar_t path[MAX_PATH] = {};
	const DWORD length = GetModuleFileNameW(module, path, MAX_PATH);
	if (length == 0 || length >= MAX_PATH)
		return std::wstring();
	const std::wstring full(path, length);
	return full.substr(0, full.find_last_of(L"\\/") + 1);
}

// A module's file name without its folder; empty if unknown
inline std::wstring module_name(HMODULE module)
{
	wchar_t path[MAX_PATH] = {};
	const DWORD length = GetModuleFileNameW(module, path, MAX_PATH);
	if (length == 0 || length >= MAX_PATH)
		return std::wstring();
	const std::wstring full(path, length);
	return full.substr(full.find_last_of(L"\\/") + 1);
}

// The modules loaded in the game
inline std::vector<HMODULE> loaded_modules()
{
	HMODULE modules[1024];
	DWORD size = 0;
	if (!K32EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &size))
		return {};
	return std::vector<HMODULE>(modules, modules + std::min<size_t>(size / sizeof(HMODULE), std::size(modules)));
}

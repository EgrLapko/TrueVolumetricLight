#pragma once

// Compiles an entry point of an HLSL source with DXC, the compiler that knows Shader Model 6 (inline rays: cs_6_5), from
// the game's own dxcompiler.dll (bin\x64_dx12, next to witcher3.exe, with its dxil.dll, which signs the code as D3D12
// wants it). Used by the add-on for the fires' shadows by rays, and by tools\fxcheck.cpp to check that entry the same way.
// HLSL 2018: the file is also compiled by FXC, and 2021 refuses its vector ?: (select() there).

#include <windows.h>
#include <objbase.h> // (IUnknown, IID_PPV_ARGS and BSTR, which WIN32_LEAN_AND_MEAN leaves out of windows.h)
#include <oleauto.h>
#include <dxcapi.h>
#include <cstdint>
#include <iterator>
#include <string>
#include <vector>

namespace dxc
{
	// dll: the path of dxcompiler.dll, or just its name (found next to the game's executable then). False with errors
	// set when it failed; warnings may be set either way.
	inline bool compile(const wchar_t *dll, const std::string &source, const wchar_t *name, const wchar_t *entry, const wchar_t *target,
		std::vector<uint8_t> &code, std::string &errors)
	{
		static HMODULE s_module = nullptr;
		if (s_module == nullptr)
			s_module = LoadLibraryW(dll);
		if (s_module == nullptr)
		{
			errors = "dxcompiler.dll not found";
			return false;
		}
		const auto create = reinterpret_cast<DxcCreateInstanceProc>(GetProcAddress(s_module, "DxcCreateInstance"));
		if (create == nullptr)
		{
			errors = "dxcompiler.dll has no DxcCreateInstance";
			return false;
		}
		IDxcCompiler3 *compiler = nullptr;
		if (FAILED(create(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler))) || compiler == nullptr)
		{
			errors = "dxcompiler.dll has no IDxcCompiler3 (too old)";
			return false;
		}
		DxcBuffer buffer = {};
		buffer.Ptr = source.data();
		buffer.Size = source.size();
		buffer.Encoding = DXC_CP_UTF8;
		const wchar_t *args[] = { name, L"-E", entry, L"-T", target, L"-O3", L"-HV", L"2018" };
		IDxcResult *result = nullptr;
		const HRESULT hr = compiler->Compile(&buffer, args, static_cast<UINT32>(std::size(args)), nullptr, IID_PPV_ARGS(&result));
		compiler->Release();
		if (FAILED(hr) || result == nullptr)
		{
			errors = "DXC failed to run";
			return false;
		}
		HRESULT status = E_FAIL;
		result->GetStatus(&status);
		IDxcBlobUtf8 *messages = nullptr;
		if (SUCCEEDED(result->GetOutput(DXC_OUT_ERRORS, IID_PPV_ARGS(&messages), nullptr)) && messages != nullptr)
		{
			if (messages->GetStringLength() > 0)
				errors.assign(messages->GetStringPointer(), messages->GetStringLength());
			messages->Release();
		}
		IDxcBlob *object = nullptr;
		bool ok = false;
		if (SUCCEEDED(status) && SUCCEEDED(result->GetOutput(DXC_OUT_OBJECT, IID_PPV_ARGS(&object), nullptr)) && object != nullptr &&
			object->GetBufferSize() > 0)
		{
			const uint8_t *bytes = static_cast<const uint8_t *>(object->GetBufferPointer());
			code.assign(bytes, bytes + object->GetBufferSize());
			ok = true;
		}
		if (object != nullptr)
			object->Release();
		result->Release();
		if (!ok && errors.empty())
			errors = "DXC gave no code";
		return ok;
	}
}

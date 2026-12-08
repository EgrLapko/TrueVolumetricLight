// fxcheck: compiles a ReShade effect the way ReShade does (its own preprocessor, parser and HLSL code generator, then
// D3DCompile for every entry point), so effect errors show up before starting the game.
// Usage: fxcheck <effect.fx> [width height]

#include "effect_parser.hpp"
#include "effect_codegen.hpp"
#include "effect_preprocessor.hpp"
#include "dxc_compile.hpp"
#include <d3dcompiler.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

// The add-on's compute shaders (.hlsl): compiled as the add-on compiles them
static int check_hlsl(const char *path)
{
	std::ifstream file(path, std::ios::binary);
	const std::string source((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
	int failed = 0;
	for (const char *entry : { "CSScatter", "CSComposite", "CSDust", "CSCopyGlobals", "CSPickLights", "CSCacheShadows", "CSVeilFirst", "CSVeilDown", "CSVeilUp", "CSVeilApply" })
	{
		ID3DBlob *code = nullptr, *errors = nullptr;
		const HRESULT hr = D3DCompile(source.data(), source.size(), path, nullptr, nullptr, entry, "cs_5_1", D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &errors);
		if (FAILED(hr))
		{
			std::cout << "entry point " << entry << ":\n" << (errors ? static_cast<const char *>(errors->GetBufferPointer()) : "(no message)") << std::endl;
			failed++;
		}
		else
		{
			std::cout << "ok: " << entry << " (" << code->GetBufferSize() << " bytes)\n";
			if (errors)
				std::cout << static_cast<const char *>(errors->GetBufferPointer());
		}
		if (code) code->Release();
		if (errors) errors->Release();
	}
	// The fires' shadows by rays: by DXC, the game's own (as the add-on compiles it; run from the project folder)
	if (source.find("CSRayShadows") != std::string::npos)
	{
		std::vector<uint8_t> code;
		std::string errors;
		const wchar_t *dll = L"..\\..\\bin\\x64_dx12\\dxcompiler.dll";
		if (GetFileAttributesW(dll) == INVALID_FILE_ATTRIBUTES)
			std::cout << "note: the game's dxcompiler.dll not found, CSRayShadows not checked\n";
		else if (!dxc::compile(dll, source, L"TrueVolumetricLight.hlsl", L"CSRayShadows", L"cs_6_5", code, errors))
		{
			std::cout << "entry point CSRayShadows (DXC):\n" << errors << std::endl;
			failed++;
		}
		else
		{
			std::cout << "ok: CSRayShadows (DXC, " << code.size() << " bytes)\n";
			if (!errors.empty())
				std::cout << errors;
		}
	}
	return failed ? 1 : 0;
}

int main(int argc, char *argv[])
{
	if (argc < 2)
	{
		std::cerr << "usage: fxcheck <effect.fx | shaders.hlsl> [width height]\n";
		return 2;
	}
	if (std::filesystem::path(argv[1]).extension() == ".hlsl")
		return check_hlsl(argv[1]);
	const std::string width = argc > 3 ? argv[2] : "3440", height = argc > 3 ? argv[3] : "1440";

	reshadefx::preprocessor pp;
	pp.add_macro_definition("__RESHADE__", "60800");
	pp.add_macro_definition("__RESHADE_PERFORMANCE_MODE__", "1");
	pp.add_macro_definition("__RENDERER__", "0xc000");
	pp.add_macro_definition("BUFFER_WIDTH", width);
	pp.add_macro_definition("BUFFER_HEIGHT", height);
	pp.add_macro_definition("BUFFER_RCP_WIDTH", "(1.0 / BUFFER_WIDTH)");
	pp.add_macro_definition("BUFFER_RCP_HEIGHT", "(1.0 / BUFFER_HEIGHT)");
	pp.add_macro_definition("BUFFER_COLOR_BIT_DEPTH", "10");
	pp.add_include_path(std::filesystem::path(argv[1]).parent_path());
	if (!pp.append_file(argv[1]))
	{
		std::cout << pp.errors() << std::endl;
		return 1;
	}

	// As in ReShade's performance mode (the setting in use): uniforms with an initializer become compiled-in constants
	std::unique_ptr<reshadefx::codegen> backend(reshadefx::create_codegen_dxbc(50, false, true, 3));
	reshadefx::parser parser;
	if (!parser.parse(pp.output(), backend.get()))
	{
		std::cout << pp.errors() << parser.errors() << std::endl;
		return 1;
	}

	int failed = 0;
	for (const auto &spec : backend->module().spec_constants)
	{
		std::cout << "error: uniform '" << spec.name << "' has an initializer, so performance mode compiles it in as a constant and the add-on cannot set it\n";
		failed++;
	}
	for (const auto &entry_point : backend->module().entry_points)
	{
		std::string cso, assembly, errors;
		if (!backend->assemble_code_for_entry_point(entry_point.first, cso, assembly, errors))
		{
			std::cout << "entry point " << entry_point.first << ":\n" << errors << std::endl;
			failed++;
		}
		else
			std::cout << "ok: " << entry_point.first << " (" << cso.size() << " bytes)\n";
	}
	if (!pp.errors().empty() || !parser.errors().empty())
		std::cout << pp.errors() << parser.errors();
	return failed ? 1 : 0;
}

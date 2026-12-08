// dxildis: disassembles a DXIL shader (a DXBC container with a DXIL part) with a dxcompiler.dll, e.g. the game's own.
// Usage: dxildis <dxcompiler.dll> <shader.bin> <out.txt>

#include <windows.h>
#include <dxcapi.h>
#include <cstdio>
#include <vector>

int wmain(int argc, wchar_t *argv[])
{
	if (argc < 4)
	{
		std::fwprintf(stderr, L"usage: dxildis <dxcompiler.dll> <shader.bin> <out.txt>\n");
		return 2;
	}
	HMODULE dll = LoadLibraryW(argv[1]);
	if (dll == nullptr)
	{
		std::fwprintf(stderr, L"could not load %s\n", argv[1]);
		return 1;
	}
	const auto create = reinterpret_cast<DxcCreateInstanceProc>(GetProcAddress(dll, "DxcCreateInstance"));
	if (create == nullptr)
		return 1;

	FILE *f = nullptr;
	if (_wfopen_s(&f, argv[2], L"rb") != 0 || f == nullptr)
		return 1;
	std::vector<char> code;
	char chunk[65536];
	for (size_t n; (n = std::fread(chunk, 1, sizeof(chunk), f)) > 0;)
		code.insert(code.end(), chunk, chunk + n);
	std::fclose(f);

	IDxcLibrary *library = nullptr;
	IDxcCompiler *compiler = nullptr;
	IDxcBlobEncoding *blob = nullptr;
	IDxcBlobEncoding *text = nullptr;
	if (FAILED(create(CLSID_DxcLibrary, IID_PPV_ARGS(&library))) || FAILED(create(CLSID_DxcCompiler, IID_PPV_ARGS(&compiler))) ||
		FAILED(library->CreateBlobWithEncodingFromPinned(code.data(), static_cast<UINT32>(code.size()), 0, &blob)) ||
		FAILED(compiler->Disassemble(blob, &text)) || text == nullptr)
	{
		std::fwprintf(stderr, L"disassembly failed\n");
		return 1;
	}
	if (_wfopen_s(&f, argv[3], L"wb") != 0 || f == nullptr)
		return 1;
	std::fwrite(text->GetBufferPointer(), 1, text->GetBufferSize(), f);
	std::fclose(f);
	std::printf("ok: %zu bytes of text\n", static_cast<size_t>(text->GetBufferSize()));
	return 0;
}

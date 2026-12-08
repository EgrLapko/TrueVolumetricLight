# True Volumetric Light

Volumetric sunlight, fire glow and fire shadows in the haze for The Witcher 3 next-gen (DirectX 12): a ReShade 6.8 add-on (`TrueVolumetricLight.addon64`) and an optional companion (`TrueVolumetricLight.asi` with a small script mod) that tells it whether Geralt is indoors.

This is the source of **0.3.2 beta**, the release published on Nexus Mods as `TrueVolumetricLight-0.3.2-beta.zip` (SHA-256 `4ded72eb2fa8c8a59c2b22e6b3e7e44a71732be9884a8ff08406ef2ec2dbe93f`). `shaders/TrueVolumetricLight.hlsl` is byte for byte the file in that archive. The source of 0.3.1 is the previous commit.

Copyright (c) 2026 EgrLapko. All rights reserved. The source is published so the release can be reviewed and built; no licence to reuse it is granted. Third-party code it builds with is listed in `release/THIRD_PARTY_NOTICES.txt`.

## What it does on your PC

- It runs inside the game through ReShade's add-on API. It records its own compute passes into the game's DirectX 12 command lists.
- It compiles `TrueVolumetricLight.hlsl` at run time:
  - with `d3dcompiler_47.dll` (FXC);
  - for the ray-traced fire shadows, with the game's own `dxcompiler.dll`. If it can't find the `.hlsl` file, it uses the copy built into the add-on.
- It makes no network connections and downloads nothing.
- It writes only these files:
  - its settings, in `ReShade.ini`, through ReShade;
  - `W3VL_dred.txt` next to the game, written only when the GPU device is lost;
  - debug files, only when you press their buttons in the Developer tools (`W3VL_frame.txt`, `lights_dump.txt`, `weather_snapshots.txt`, `TrueVolumetricLight\shader_*.bin/.txt`);
  - `bin\config\platform\pc\tvl_rt_distance.ini`, only when you change "Ray scene reach" (one line of the game's own `[Rendering/RT]` setting), and it deletes that file again when you set it back to default.
- The companion (`companion/companion.cpp`) is loaded by the game's ASI loader.
  - It registers two native functions with Witcher Native Bridge, which the script in `companion/modTrueVolumetricLight` calls.
  - The add-on reads its answers through three exported functions (`TVL_GetInterior`, `TVL_GetState`, `TVL_GetWind`).
  - It logs only to its own text file.

## Building

You need:
- Windows 10 or 11 (x64);
- Visual Studio 2022 with the "Desktop development with C++" workload, which includes CMake and Ninja;
- Git.

```
git clone <this repository> TrueVolumetricLight
cd TrueVolumetricLight

rem ReShade 6.8.0: the add-on API headers and the descriptor/state tracking utilities from its examples
git clone --branch v6.8.0 https://github.com/crosire/reshade external/reshade
git -C external/reshade apply ../../patches/reshade_utils.patch

rem Dear ImGui, the version ReShade 6.8.0 uses (its deps/imgui submodule, commit 3912b3d9): only the headers are needed
git -C external/reshade submodule update --init deps/imgui
mkdir external\imgui
copy external\reshade\deps\imgui\imgui.h external\imgui\
copy external\reshade\deps\imgui\imconfig.h external\imgui\
copy external\reshade\deps\imgui\LICENSE.txt external\imgui\
```

Then, from an "x64 Native Tools Command Prompt for VS 2022":

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

This builds:
- `build\TrueVolumetricLight.addon64`: the add-on;
- `build\TrueVolumetricLight.asi`: the companion;
- `build\fxcheck.exe`: an offline compile check of the shaders.

`build.bat` does the same, but it expects Visual Studio under `D:\visual_studio`. Edit its two paths for another location.

## Release layout

`tools\package.ps1 -Version 0.3.2-beta -MainOnly` makes the archive from a build. Its files go into the game folder:

- `bin\x64_dx12\TrueVolumetricLight.addon64`
- `bin\x64_dx12\TrueVolumetricLight\TrueVolumetricLight.hlsl`
- `bin\x64_dx12\TrueVolumetricLight\README.txt` and `THIRD_PARTY_NOTICES.txt`

The compiled binary is not byte for byte reproducible. MSVC writes a timestamp and the path of its debug information into the DLL.

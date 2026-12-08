@echo off
rem Builds the add-on (Release).
rem   build.bat deploy  also copies the add-on next to witcher3.exe (the game must be closed for that) and the effect
rem   build.bat fx      only copies the effect (works while the game runs: ReShade's Reload button picks it up)
setlocal
cd /d "%~dp0"
set FX_DIR=..\..\bin\x64_dx12\reshade-shaders\Shaders
set HLSL_DIR=..\..\bin\x64_dx12\TrueVolumetricLight

if /i "%1"=="fx" goto copy_fx

call "D:\visual_studio\main\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1 || (echo vcvars64 failed & exit /b 1)
set PATH=D:\visual_studio\main\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin;D:\visual_studio\main\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%

if not exist build\build.ninja (
	cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 1
)
cmake --build build || exit /b 1

if /i not "%1"=="deploy" exit /b 0
copy /y build\TrueVolumetricLight.addon64 "..\..\bin\x64_dx12\TrueVolumetricLight.addon64" >nul || (echo Copy failed - is the game still running? & exit /b 1)
rem The add-on under its first name: ReShade would load both
if exist "..\..\bin\x64_dx12\W3VolumetricLight.addon64" del "..\..\bin\x64_dx12\W3VolumetricLight.addon64"
echo Deployed to bin\x64_dx12\TrueVolumetricLight.addon64

:copy_fx
if exist build\fxcheck.exe (
	for %%f in (shaders\*.fx) do (
		build\fxcheck.exe %%f || (echo %%f does not compile - not deployed & exit /b 1)
	)
)
if not exist "%FX_DIR%" mkdir "%FX_DIR%"
copy /y shaders\W3VolumetricLight*.fx* "%FX_DIR%\" >nul || (echo Effect copy failed & exit /b 1)
echo Deployed the effects to reshade-shaders\Shaders

rem The add-on's compute shaders: it compiles them itself, again whenever this file changes
if exist build\fxcheck.exe (
	build\fxcheck.exe shaders\TrueVolumetricLight.hlsl || (echo TrueVolumetricLight.hlsl does not compile - not deployed & exit /b 1)
)
if not exist "%HLSL_DIR%" mkdir "%HLSL_DIR%"
copy /y shaders\TrueVolumetricLight.hlsl "%HLSL_DIR%\TrueVolumetricLight.hlsl" >nul || (echo Shader copy failed & exit /b 1)
echo Deployed TrueVolumetricLight\TrueVolumetricLight.hlsl

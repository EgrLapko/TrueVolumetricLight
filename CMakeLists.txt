cmake_minimum_required(VERSION 3.20)
project(W3VolumetricLight LANGUAGES CXX RC)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Static runtime: the add-on does not depend on the VC++ redistributable being installed
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

add_library(W3VolumetricLight SHARED
	src/main.cpp
	src/capture.cpp
	src/light.cpp
	src/volumetric.cpp
	src/dred.cpp
	src/cpu_timing.cpp
	src/version.rc
	external/reshade/examples/utils/descriptor_tracking.cpp
	external/reshade/examples/utils/state_tracking.cpp
)

target_include_directories(W3VolumetricLight PRIVATE
	src
	external/reshade/include
	external/reshade/examples/utils
	external/imgui
)

target_compile_definitions(W3VolumetricLight PRIVATE
	ImTextureID=ImU64
	WIN32_LEAN_AND_MEAN
	NOMINMAX
)

target_compile_options(W3VolumetricLight PRIVATE /W4 /utf-8)

# ReShade looks for *.addon64 next to the game executable
set_target_properties(W3VolumetricLight PROPERTIES
	PREFIX ""
	OUTPUT_NAME "TrueVolumetricLight"
	SUFFIX ".addon64"
)

# fxcheck: offline check of the effect with ReShade's own effect compiler (tools\fxcheck.cpp)
add_executable(fxcheck
	tools/fxcheck.cpp
	external/reshade/source/effect_lexer.cpp
	external/reshade/source/effect_parser_exp.cpp
	external/reshade/source/effect_parser_stmt.cpp
	external/reshade/source/effect_preprocessor.cpp
	external/reshade/source/effect_symbol_table.cpp
	external/reshade/source/effect_expression.cpp
	external/reshade/source/effect_codegen_dxbc.cpp
)
target_include_directories(fxcheck PRIVATE external/reshade/source src)
set_target_properties(fxcheck PROPERTIES CXX_STANDARD 17) # ReShade's sources expect C++17 (u8string)
target_compile_definitions(fxcheck PRIVATE NOMINMAX)
target_compile_options(fxcheck PRIVATE /utf-8 /w)
target_link_libraries(fxcheck PRIVATE d3dcompiler)

# Symbols for crash addresses in ReShade.log (TrueVolumetricLight.addon64+0x....): build\TrueVolumetricLight.pdb and .map
target_compile_options(W3VolumetricLight PRIVATE /Zi)
target_link_options(W3VolumetricLight PRIVATE /DEBUG /OPT:REF /OPT:ICF /MAP)

# The shaders are also built into the add-on, for when TrueVolumetricLight.hlsl is not found next to it (a mod manager
# that puts it elsewhere): generated again whenever the file changes
file(READ shaders/TrueVolumetricLight.hlsl SHADER_HEX HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," SHADER_BYTES "${SHADER_HEX}")
file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/generated/embedded_shader.hpp
	"// Generated from shaders/TrueVolumetricLight.hlsl by CMakeLists.txt\nstatic const unsigned char EMBEDDED_SHADER[] = { ${SHADER_BYTES} 0 };\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS shaders/TrueVolumetricLight.hlsl)
target_include_directories(W3VolumetricLight PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)

# The add-on compiles its compute shaders (TrueVolumetricLight.hlsl) at run time
target_link_libraries(W3VolumetricLight PRIVATE d3dcompiler)

# The companion (optional): TrueVolumetricLight.asi, loaded by the game's ASI loader, tells the add-on whether Geralt is
# indoors as the game's scripts know it (companion\modTrueVolumetricLight), through Witcher Native Bridge
add_library(TrueVolumetricLightCompanion SHARED companion/companion.cpp)
target_compile_definitions(TrueVolumetricLightCompanion PRIVATE WIN32_LEAN_AND_MEAN NOMINMAX)
target_compile_options(TrueVolumetricLightCompanion PRIVATE /W4 /utf-8)
set_target_properties(TrueVolumetricLightCompanion PROPERTIES
	PREFIX ""
	OUTPUT_NAME "TrueVolumetricLight"
	ARCHIVE_OUTPUT_NAME "TrueVolumetricLightCompanion" # (its import library: not over the add-on's)
	SUFFIX ".asi"
)

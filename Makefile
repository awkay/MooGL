#-include config.mk

SHELL := /bin/bash

# Find SDK path via xcode-select, backwards compatible with Xcode vers < 4.5
# on M1 monterey, comment out the following line
SDK_ROOT = $(shell xcrun --sdk macosx --show-sdk-path)

spirv_cross_include_path ?= ./submodules/SPIRV-Cross
spirv_cross_config_include_path ?= ./submodules/SPIRV-Cross
spirv_cross_lib_path ?= ./submodules/SPIRV-Cross/build
spirv_headers_path ?= ./submodules/SPIRV-Headers

spirv_tools_include_path ?= ./submodules/SPIRV-Tools/include
spirv_tools_path ?= ./submodules/SPIRV-Tools/build

glslang_include_path ?= ./submodules/glslang/glslang/Include


#glslang_path ?= glslang
#glslang_include_path ?= $(glslang_path)/build/include/glslang $(glslang_path)/glslang/Include
#glslang_lib_path ?= $(glslang_path)/build/glslang $(glslang_path)/build/OGLCompilersDLL $(glslang_path)/build/glslang/OSDependent/Unix $(glslang_path)/build/StandAlone $(glslang_path)/build/SPIRV

# build dirs
build_dir ?= build
build_core_dir := $(build_dir)/core

CFLAGS += -Wall #-Wunused-parameter #-Wextra
CFLAGS += -gfull
CFLAGS += -O2
#CFLAGS += -00
# Disable AddressSanitizer for production - causes crashes when loaded via dlopen()
#CFLAGS += -fsanitize=address
#LIBS += -fsanitize=address
# The compatibility profile leftovers old games need are on by default.
# make MGL_NO_COMPAT=1 builds a driver that answers only for core.
ifdef MGL_NO_COMPAT
CFLAGS += -DMGL_NO_COMPAT_PROFILE
endif

# OpenGL ES 3.1 contexts are off by default; make OGL_ES=1 builds them in.
es_flags := $(if $(OGL_ES),-DMGL_OGL_ES)
CFLAGS += $(es_flags)

CFLAGS += -arch $(shell uname -m)
LIBS += -arch $(shell uname -m)

LIBS += -F$(SDK_ROOT)/System/Library/Frameworks
LIBS += -framework Metal -framework Foundation

CFLAGS += -I$(spirv_cross_include_path)
CFLAGS += -I$(spirv_cross_config_include_path)
CFLAGS += -I$(spirv_tools_include_path)
CFLAGS += -I$(glslang_include_path)


CFLAGS += -Iinclude

# MooGL's version. Local builds are 0.1.0; a release passes the tag's.
MOOGL_VERSION ?= 0.1.0
moogl_version_number := $(shell echo '$(MOOGL_VERSION)' | sed 's/[^0-9.].*//')
CFLAGS += -I$(build_dir)/include
CFLAGS += -Iinclude/GL # "glcorearb.h"
CFLAGS += -DENABLE_OPT=0 -DSPIRV_CROSS_C_API_MSL=1 -DSPIRV_CROSS_C_API_GLSL=1 -DSPIRV_CROSS_C_API_CPP=1 -DSPIRV_CROSS_C_API_REFLECT=1

# GLFW configuration for shared library build

# macOS specific compile definitions for GLFW
CFLAGS += -D_COCOA -D_GLFW_COCOA
CXXFLAGS += -D_COCOA -D_GLFW_COCOA
CXXFLAGS += -I$(spirv_tools_include_path) -Iinclude -std=c++17
CXXFLAGS += -I./submodules/glslang -Iinclude/GL

# GL_CORE SPECIFIC FLAGS
CFLAGS_GL_CORE := $(CFLAGS) -DMGL_GL_CORE
CXXFLAGS_GL_CORE := $(CXXFLAGS) -DMGL_GL_CORE

# Add CoreFoundation framework headers for GLFW Objective-C compilation
GLFW_FRAMEWORKS = -framework Cocoa -framework CoreFoundation -framework CoreGraphics \
                  -framework IOKit -framework Foundation -framework QuartzCore \
                  -framework Metal

glfw_dir := submodules/glfw

ifneq ($(SDK_ROOT),)
CFLAGS_GL_CORE += -isysroot $(SDK_ROOT)
endif

# SPIRV-Cross and glslang, as tools/build_deps.sh builds them
spirv_cross_libs := c msl glsl hlsl cpp reflect util core
LIBS += $(foreach l,$(spirv_cross_libs),$(spirv_cross_lib_path)/libspirv-cross-$(l).a)
glslang_lib_path := submodules/glslang/build/glslang
LIBS += $(glslang_lib_path)/libglslang.a $(glslang_lib_path)/libMachineIndependent.a \
        $(glslang_lib_path)/libGenericCodeGen.a $(glslang_lib_path)/libglslang-default-resource-limits.a
LIBS += -lc++

# SPIRV-Tools
LIBS += $(spirv_tools_path)/source/lint/libSPIRV-Tools-lint.a
LIBS += $(spirv_tools_path)/source/reduce/libSPIRV-Tools-reduce.a
LIBS += $(spirv_tools_path)/source/diff/libSPIRV-Tools-diff.a
LIBS += $(spirv_tools_path)/source/libSPIRV-Tools.a
LIBS += $(spirv_tools_path)/source/link/libSPIRV-Tools-link.a
LIBS += $(spirv_tools_path)/source/opt/libSPIRV-Tools-opt.a


# --
# no need to tweak after this line, hopefully

default: lib

# --- generated sources ---------------------------------------------------
# These four come out of tools/spec_parser and are not checked in. They are
# listed by hand rather than picked up by the wildcard below, because on a
# clean tree they do not exist yet when make expands it.
gen_src_dir := src
gen_inc_dir := include

generated_srcs := $(gen_src_dir)/gl_core.c $(gen_src_dir)/glm_dispatch.c
generated_hdrs := $(gen_inc_dir)/glm_dispatch.h $(gen_inc_dir)/mgl.h
generated := $(generated_srcs) $(generated_hdrs)

registry_xml := tools/spec_parser/gl.xml
spec_parser := $(build_dir)/spec_parser

# mgl
#mgl_srcs_c := $(wildcard src/*.c)
mgl_srcs_c := $(filter-out $(generated_srcs), $(wildcard src/*.c))
mgl_srcs_c += $(gen_src_dir)/glm_dispatch.c

mgl_srcs_cpp := $(wildcard src/*.cpp)

mgl_srcs_objc := $(wildcard src/*.m)

mgl_core_c := src/gl_core.c

mgl_core_obj := $(mgl_core_c:.c=.o)
mgl_core_obj := $(addprefix $(build_core_dir)/,$(mgl_core_obj))

# core objs
mgl_core_objs := $(mgl_srcs_c:.c=.o) $(mgl_srcs_cpp:.cpp=.o)
mgl_core_objs := $(addprefix $(build_core_dir)/,$(mgl_core_objs))

mgl_core_objs := $(mgl_srcs_c:.c=.o) $(mgl_srcs_cpp:.cpp=.o)
mgl_core_objs := $(addprefix $(build_core_dir)/,$(mgl_core_objs))

mgl_core_arc_objs := $(mgl_srcs_objc:.m=.o)
mgl_core_arc_objs := $(addprefix $(build_core_dir)/arc/,$(mgl_core_arc_objs))


# --- generating them -----------------------------------------------------
# The registry copy lives in the tree so a build needs no network. Refresh it
# from https://github.com/KhronosGroup/OpenGL-Registry when Khronos publishes a new one.
$(spec_parser): tools/spec_parser/spec_parser.c tools/enum_parser/ezxml.c
	@mkdir -p $(dir $@)
	$(CC) -O2 -o $@ $^ -Itools/enum_parser -w

# One run writes all four, so the work hangs off a stamp rather than off each
# file; the per-file rule only re-runs it when a file has gone missing.
gen_stamp := $(build_dir)/.generated

$(gen_stamp): $(spec_parser) $(registry_xml)
	@mkdir -p $(dir $@)
	$(spec_parser) $(registry_xml) $(gen_src_dir) $(gen_inc_dir)
	@touch $@

$(generated): $(gen_stamp)
	@test -f $@ || $(spec_parser) $(registry_xml) $(gen_src_dir) $(gen_inc_dir)

generate: $(generated)

# these must match the object lists actually built, or header edits
# silently leave stale objects with mismatched struct layouts
deps += $(mgl_core_objs:.o=.d)
deps += $(mgl_core_arc_objs:.o=.d)
deps += $(mgl_core_obj:.o=.d)


mgl_lib := $(build_dir)/libmoogl.dylib

# a rebuilt SPIRV-Cross has to relink the driver, or it keeps the old one
spirv_cross_archives := $(wildcard submodules/SPIRV-Cross/build/libspirv-cross-*.a)

mgl_toolchain_obj := $(build_dir)/src/mgl_toolchain.o
mgl_toolchain_lib := $(build_dir)/libmoogl_toolchain.a

# rewritten only when the version changes, so get.c rebuilds only then
version_h := $(build_dir)/include/moogl_version.h

$(version_h): FORCE
	@mkdir -p $(dir $@)
	@echo '#define MOOGL_VERSION "$(MOOGL_VERSION)"' > $@.tmp
	@cmp -s $@.tmp $@ && rm $@.tmp || mv $@.tmp $@

$(build_core_dir)/src/get.o $(build_core_dir)/src/es_context.o: $(version_h)

# OGL_ES and MGL_NO_COMPAT change the context's layout, so a change to either
# rebuilds everything that reads it
flags_stamp := $(build_dir)/.flags

$(flags_stamp): FORCE
	@mkdir -p $(dir $@)
	@echo '$(es_flags) $(MGL_NO_COMPAT)' > $@.tmp
	@cmp -s $@.tmp $@ && rm $@.tmp || mv $@.tmp $@

$(mgl_core_objs) $(mgl_core_arc_objs) $(mgl_core_obj): $(flags_stamp)

FORCE:

$(mgl_lib): $(mgl_core_objs) $(mgl_core_arc_objs) $(mgl_core_obj) $(spirv_cross_archives) tools/libmoogl_hidden_symbols.txt
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS_GL_CORE) -dynamiclib -o $@ $(filter %.o,$^) $(LIBS) \
		-install_name @rpath/libmoogl.dylib -current_version $(moogl_version_number) \
		-Wl,-unexported_symbols_list,tools/libmoogl_hidden_symbols.txt
	# loading dynamic library requires this
	ln -fs $(mgl_lib) .


$(mgl_toolchain_lib): $(mgl_toolchain_obj)
	@mkdir -p $(dir $@)
	ar rcs $@ $^

# GLFW's own build, made by tools/build_deps.sh; rebuilt when its sources change
$(glfw_dir)/build/src/libglfw3.a: $(wildcard $(glfw_dir)/src/*.c $(glfw_dir)/src/*.m $(glfw_dir)/src/*.h)
	env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL cmake --build $(glfw_dir)/build

# Build GLFW shared library from pre-built static library
$(build_dir)/libglfw.dylib: $(glfw_dir)/build/src/libglfw3.a $(mgl_lib)
	@echo "Creating GLFW shared library from static library..."
	@mkdir -p $(dir $@)
	$(CC) -shared -fPIC -dynamiclib \
		-Wl,-force_load,$(word 1,$^) \
		-L$(build_dir) -lmoogl \
		-o $@ \
		$(GLFW_FRAMEWORKS) \
		-Wl,-rpath,@loader_path \
		-install_name @rpath/libglfw.dylib
	@echo "✅ GLFW shared library built: $@"
	@echo "This enables compatibility with Minecraft mods and Prism Launcher"


# FSR 2's API on MetalFX: all 14 functions, AMD's core and GL ones, in one library
fsr2_api_dir := submodules/FidelityFX-FSR2-OpenGL/src/ffx-fsr2-api
fsr2_lib := $(build_dir)/libffx_fsr2_api.dylib

$(fsr2_lib): src/fsr2/ffx_fsr2_metalfx.mm include/MGLContext.h $(mgl_lib)
	$(CXX) -std=c++17 -O2 -fobjc-arc -DFFX_GCC -Iinclude -I$(fsr2_api_dir) \
		-I$(fsr2_api_dir)/gl/external/glad/include -dynamiclib -o $@ $< \
		-L$(build_dir) -lmoogl -framework Metal -framework MetalFX -framework Foundation \
		-Wl,-rpath,@loader_path -install_name @rpath/libffx_fsr2_api.dylib -current_version $(moogl_version_number)

fsr2: $(fsr2_lib)

# SDL2 with a MooGL backend in place of NSOpenGL (submodules/SDL2, branch mgl),
# GLUT: freeglut's Cocoa backend, with MooGL in place of NSOpenGL
glut_dir := submodules/freeglut
glut_lib := $(build_dir)/libglut.3.dylib

$(glut_lib): $(mgl_lib) $(wildcard $(glut_dir)/src/cocoa/*.m) $(glut_dir)/CMakeLists.txt
	cmake -S $(glut_dir) -B $(build_dir)/freeglut -Wno-dev -DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_C_FLAGS=-w -DCMAKE_OBJC_FLAGS=-w \
		-DFREEGLUT_COCOA=ON -DFREEGLUT_BUILD_STATIC_LIBS=OFF -DFREEGLUT_BUILD_DEMOS=OFF -DCMAKE_SKIP_BUILD_RPATH=ON \
		-DCMAKE_SHARED_LINKER_FLAGS=-Wl,-rpath,@loader_path -DMOOGL_LIBRARY=$(abspath $(mgl_lib))
	env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL cmake --build $(build_dir)/freeglut -j8
	cp -L $(build_dir)/freeglut/lib/libglut.3.dylib $@
	ln -sf libglut.3.dylib $(build_dir)/libglut.dylib

# GLU: Mesa's, linked to libmoogl in place of OpenGL.framework
glu_dir := submodules/glu
glu_lib := $(build_dir)/libGLU.1.dylib
glu_srcs := $(filter-out %/priorityq-heap.c, $(wildcard $(glu_dir)/src/libutil/*.c $(glu_dir)/src/libtess/*.c)) \
	$(wildcard $(glu_dir)/src/libnurbs/*/*.cc)
glu_objs := $(patsubst $(glu_dir)/src/%, $(build_dir)/glu/%.o, $(glu_srcs)) $(build_dir)/glu/apple.c.o
glu_flags := -O2 -arch arm64 -w -fvisibility=hidden -DLIBRARYBUILD -DNDEBUG \
	'-DGLAPI=__attribute__((visibility("default"))) extern' -Itools/sdk -Iinclude -I$(glu_dir)/include \
	-I$(glu_dir)/src/include -I$(glu_dir)/src/libnurbs/internals -I$(glu_dir)/src/libnurbs/interface \
	-I$(glu_dir)/src/libnurbs/nurbtess

$(build_dir)/glu/%.c.o: $(glu_dir)/src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(glu_flags) -c $< -o $@

# the calls only Apple's libGLU has
$(build_dir)/glu/apple.c.o: src/glu/apple.c
	@mkdir -p $(dir $@)
	$(CC) $(glu_flags) -c $< -o $@

$(build_dir)/glu/%.cc.o: $(glu_dir)/src/%.cc
	@mkdir -p $(dir $@)
	$(CXX) $(glu_flags) -c $< -o $@

$(glu_lib): $(glu_objs) $(mgl_lib)
	$(CXX) -dynamiclib -arch arm64 -o $@ $(glu_objs) -install_name @rpath/libGLU.1.dylib \
		-compatibility_version 5.0.0 -current_version 5.1.0 -L$(build_dir) -lmoogl -Wl,-rpath,@loader_path
	ln -sf libGLU.1.dylib $(build_dir)/libGLU.dylib

# MooGL.framework: drops in for OpenGL.framework in an existing app
# (tools/moogl-dropin). Its binary re-exports libmoogl and libGLU and
# interposes every call into Apple's framework, AppKit's included.
fw_dir := $(build_dir)/MooGL.framework
fw_ver := $(fw_dir)/Versions/A
fw_bin := $(fw_ver)/MooGL
fw_interpose := $(build_dir)/framework/interpose.s

$(fw_interpose): tools/framework/gen_interpose.sh tools/framework/opengl_exports.txt
	@mkdir -p $(dir $@)
	sh tools/framework/gen_interpose.sh tools/framework/opengl_exports.txt > $@

$(fw_bin): tools/framework/framework.c tools/framework/Info.plist $(fw_interpose) $(mgl_lib) $(glu_lib)
	rm -rf $(fw_dir)
	mkdir -p $(fw_ver)/Libraries $(fw_ver)/Resources
	cp $(mgl_lib) $(fw_ver)/Libraries/libmoogl.dylib
	cp $(glu_lib) $(fw_ver)/Libraries/libGLU.1.dylib
	install_name_tool -id @loader_path/Libraries/libmoogl.dylib $(fw_ver)/Libraries/libmoogl.dylib
	install_name_tool -id @loader_path/Libraries/libGLU.1.dylib -change @rpath/libmoogl.dylib \
		@loader_path/libmoogl.dylib $(fw_ver)/Libraries/libGLU.1.dylib
	sed 's/@VERSION@/$(MOOGL_VERSION)/' tools/framework/Info.plist > $(fw_ver)/Resources/Info.plist
	$(CC) -dynamiclib -arch arm64 -O2 -o $@ tools/framework/framework.c $(fw_interpose) \
		-install_name @rpath/MooGL.framework/Versions/A/MooGL -current_version $(moogl_version_number) -compatibility_version 1.0.0 \
		-framework OpenGL -Wl,-reexport_library,$(fw_ver)/Libraries/libmoogl.dylib \
		-Wl,-reexport_library,$(fw_ver)/Libraries/libGLU.1.dylib
	# every name Apple's framework exports, or an app bound to the missing one will not launch
	nm -gU $(fw_ver)/Libraries/libmoogl.dylib $(fw_ver)/Libraries/libGLU.1.dylib | awk '/ [TSD] _/ { print substr($$3, 2) }' | \
		sort -u | comm -23 <(sort -u tools/framework/opengl_exports.txt) - > $(build_dir)/framework/missing.txt
	@test ! -s $(build_dir)/framework/missing.txt || { echo "MooGL lacks these OpenGL.framework exports:"; \
		cat $(build_dir)/framework/missing.txt; rm -rf $(fw_dir); exit 1; }
	ln -s A $(fw_dir)/Versions/Current
	ln -s Versions/Current/MooGL $(fw_dir)/MooGL
	ln -s Versions/Current/Resources $(fw_dir)/Resources
	codesign -f -s - $(fw_ver)/Libraries/libmoogl.dylib $(fw_ver)/Libraries/libGLU.1.dylib
	codesign -f -s - $(fw_dir)

framework: $(fw_bin)

# installed into build/sdl2/install for its headers and CMake package
sdl2_dir := submodules/SDL2
sdl2_install := $(build_dir)/sdl2/install
sdl2_lib := $(build_dir)/libSDL2-2.0.0.dylib

$(sdl2_lib): $(mgl_lib) $(wildcard $(sdl2_dir)/src/video/cocoa/*.m) $(sdl2_dir)/CMakeLists.txt
	cmake -S $(sdl2_dir) -B $(build_dir)/sdl2 -Wno-dev -Wno-deprecated -DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_C_FLAGS=-w -DCMAKE_OBJC_FLAGS=-w \
		-DSDL_STATIC=OFF -DSDL_TEST=OFF -DCMAKE_SKIP_BUILD_RPATH=ON \
		-DMOOGL_LIBRARY=$(abspath $(mgl_lib)) -DCMAKE_INSTALL_PREFIX=$(abspath $(sdl2_install))
	# its own job count: CMake's make can't share this make's
	env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL cmake --build $(build_dir)/sdl2 --target install -j8
	cp $(sdl2_install)/lib/libSDL2-2.0.0.dylib $@

sdl2: $(sdl2_lib)

# SDL3, the same MooGL backend (submodules/SDL3, branch mgl3)
sdl3_dir := submodules/SDL3
sdl3_install := $(build_dir)/sdl3/install
sdl3_lib := $(build_dir)/libSDL3.0.dylib

$(sdl3_lib): $(mgl_lib) $(wildcard $(sdl3_dir)/src/video/cocoa/*.m) $(sdl3_dir)/CMakeLists.txt
	cmake -S $(sdl3_dir) -B $(build_dir)/sdl3 -Wno-dev -Wno-deprecated -DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_C_FLAGS=-w -DCMAKE_OBJC_FLAGS=-w \
		-DSDL_STATIC=OFF -DSDL_TEST_LIBRARY=OFF -DSDL_TESTS=OFF -DSDL_EXAMPLES=OFF -DCMAKE_SKIP_BUILD_RPATH=ON \
		-DMOOGL_LIBRARY=$(abspath $(mgl_lib)) -DCMAKE_INSTALL_PREFIX=$(abspath $(sdl3_install))
	env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL cmake --build $(build_dir)/sdl3 --target install -j8
	cp $(sdl3_install)/lib/libSDL3.0.dylib $@

sdl3: $(sdl3_lib)

# SFML 3 and 2.6 with a MooGL context in place of NSOpenGL (submodules/SFML
# and SFML2, branch mgl): system, window and graphics
sfml3_dir := submodules/SFML
sfml3_install := $(build_dir)/sfml3/install
sfml3_lib := $(sfml3_install)/lib/libsfml-graphics.3.1.dylib
sfml2_dir := submodules/SFML2
sfml2_install := $(build_dir)/sfml2/install
sfml2_lib := $(sfml2_install)/lib/libsfml-graphics.2.6.dylib
sfml_target := $(or $(MACOSX_DEPLOYMENT_TARGET),$(shell sw_vers -productVersion | cut -d. -f1).0)
sfml_flags := -Wno-dev -Wno-deprecated -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
	-DCMAKE_OSX_DEPLOYMENT_TARGET=$(sfml_target) -DCMAKE_C_FLAGS=-w -DCMAKE_CXX_FLAGS=-w -DCMAKE_OBJCXX_FLAGS=-w \
	-DBUILD_SHARED_LIBS=ON -DSFML_BUILD_AUDIO=OFF -DSFML_BUILD_NETWORK=OFF -DCMAKE_SKIP_BUILD_RPATH=ON \
	-DMOOGL_LIBRARY=$(abspath $(mgl_lib))

$(sfml3_lib): $(mgl_lib) $(wildcard $(sfml3_dir)/src/SFML/Window/macOS/*) $(sfml3_dir)/src/SFML/Window/CMakeLists.txt
	cmake -S $(sfml3_dir) -B $(build_dir)/sfml3 $(sfml_flags) -DSFML_USE_SYSTEM_DEPS=OFF \
		-DCMAKE_INSTALL_PREFIX=$(abspath $(sfml3_install))
	env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL cmake --build $(build_dir)/sfml3 --target install -j8

# its graphics library looks for freetype one folder up from lib; it sits in lib
$(sfml2_lib): $(mgl_lib) $(wildcard $(sfml2_dir)/src/SFML/Window/OSX/*) $(sfml2_dir)/src/SFML/Window/CMakeLists.txt
	cmake -S $(sfml2_dir) -B $(build_dir)/sfml2 $(sfml_flags) -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
		-DCMAKE_INSTALL_PREFIX=$(abspath $(sfml2_install))
	env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL cmake --build $(build_dir)/sfml2 --target install -j8
	install_name_tool -change @rpath/../Frameworks/freetype.framework/Versions/A/freetype \
		@rpath/freetype.framework/Versions/A/freetype $(sfml2_install)/lib/libsfml-graphics.2.6.2.dylib 2>/dev/null
	codesign -f -s - $(sfml2_install)/lib/libsfml-graphics.2.6.2.dylib 2>/dev/null

sfml: $(sfml3_lib) $(sfml2_lib)

# raylib, stock, built against MooGL's GLFW and libmoogl in place of Apple's OpenGL
raylib_dir := submodules/raylib
raylib_install := $(build_dir)/raylib/install
raylib_lib := $(raylib_install)/lib/libraylib.620.dylib
glfw_pkg := $(build_dir)/glfw-pkg

$(raylib_lib): $(mgl_lib) $(build_dir)/libglfw.dylib tools/sdk/glfw3/glfw3Config.cmake
	@mkdir -p $(glfw_pkg)/lib/cmake/glfw3
	cp tools/sdk/glfw3/*.cmake $(glfw_pkg)/lib/cmake/glfw3/
	ln -sf $(abspath $(build_dir))/libglfw.dylib $(glfw_pkg)/lib/libglfw.dylib
	ln -sfn $(abspath $(glfw_dir))/include $(glfw_pkg)/include
	cmake -S $(raylib_dir) -B $(build_dir)/raylib -Wno-dev -Wno-deprecated -DCMAKE_BUILD_TYPE=Release \
		-DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_C_FLAGS=-w -DBUILD_SHARED_LIBS=ON -DBUILD_EXAMPLES=OFF \
		-DUSE_EXTERNAL_GLFW=ON -Dglfw3_DIR=$(abspath $(glfw_pkg))/lib/cmake/glfw3 \
		-DOPENGL_LIBRARY=$(abspath $(mgl_lib)) -DCMAKE_SKIP_BUILD_RPATH=ON \
		-DCMAKE_INSTALL_PREFIX=$(abspath $(raylib_install))
	env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL cmake --build $(build_dir)/raylib --target install -j8

raylib: $(raylib_lib)

# specific rules

# Dear ImGui with its GLFW, SDL2 and OpenGL 3 backends, the last one on MooGL
imgui_dir := submodules/imgui
imgui_lib := $(build_dir)/libimgui.a
imgui_srcs := $(addprefix $(imgui_dir)/,imgui.cpp imgui_demo.cpp imgui_draw.cpp imgui_tables.cpp imgui_widgets.cpp \
  backends/imgui_impl_glfw.cpp backends/imgui_impl_sdl2.cpp) tools/sdk/imgui/imgui_impl_opengl3_moogl.cpp
imgui_cflags := -Iinclude -I$(imgui_dir) -I$(imgui_dir)/backends -I$(glfw_dir)/include -I$(sdl2_install)/include/SDL2

$(imgui_lib): $(imgui_srcs) $(sdl2_lib)
	@mkdir -p $(build_dir)/imgui
	for src in $(imgui_srcs); do \
		$(CXX) -std=c++17 -O2 -arch $(shell uname -m) $(imgui_cflags) -c $$src -o $(build_dir)/imgui/$$(basename $$src .cpp).o || exit 1; \
	done
	libtool -static -o $@ $(build_dir)/imgui/*.o

lib: $(mgl_lib) $(fw_bin) $(build_dir)/libglfw.dylib $(fsr2_lib) $(sdl2_lib) $(sdl3_lib) $(sfml3_lib) $(sfml2_lib) $(raylib_lib) $(imgui_lib) $(glut_lib) $(glu_lib)

toolchain: $(mgl_toolchain_lib)

# --- automated test suite ---
test_dir := tests
gears_dir := $(test_dir)/gears
test_build_dir := $(build_dir)/tests
test_srcs := $(wildcard $(test_dir)/*.c) $(wildcard $(test_dir)/unit/*.c) $(wildcard $(test_dir)/gpu/*.c)
# gears_common is shared with the suite; the two demos have their own main()
test_srcs += $(gears_dir)/gears_common.c
test_objs := $(patsubst $(test_dir)/%.c,$(test_build_dir)/%.o,$(test_srcs))
test_exe  := $(build_dir)/mgl_tests
deps += $(test_objs:.o=.d)
$(test_objs): $(flags_stamp)

TEST_CFLAGS := -Wall -g -O1 -arch $(shell uname -m) -std=c11 \
  -Iinclude -Iinclude/GL -I$(test_dir) -I$(gears_dir) -DMGL_GL_CORE $(if $(MGL_NO_COMPAT),-DMGL_NO_COMPAT_PROFILE) $(es_flags) \
  -I$(glslang_include_path) -I./submodules/SPIRV-Cross
ifneq ($(SDK_ROOT),)
TEST_CFLAGS += -isysroot $(SDK_ROOT)
endif

# Order-only on the generated files: test, bench and probe sources include
# glm_context.h, which includes the generated glm_dispatch.h. Without it a
# parallel build from a clean tree compiled them before generation ran.
$(test_build_dir)/%.o: $(test_dir)/%.c | $(generated)
	@mkdir -p $(dir $@)
	$(CC) -MMD $(TEST_CFLAGS) -c $< -o $@

$(test_build_dir)/gpu/test_fsr2.o: TEST_CFLAGS += -DFFX_GCC -I$(fsr2_api_dir)

# The bundle id gives the suite a Metal shader cache of its own. Without one it
# shares the cache of every program that has none, which grows past a gigabyte
# and takes most of a minute to open.
$(test_exe): $(test_objs) $(mgl_lib) $(fsr2_lib) $(test_dir)/Info.plist
	@mkdir -p $(dir $@)
	$(CC) -arch $(shell uname -m) -o $@ $(test_objs) -Wl,-sectcreate,__TEXT,__info_plist,$(test_dir)/Info.plist \
	  -L$(build_dir) -lmoogl -lffx_fsr2_api -Wl,-rpath,@executable_path -Wl,-rpath,$(CURDIR)/$(build_dir) \
	  -framework Foundation -framework Metal -framework Cocoa -framework QuartzCore

# --- headless frame benchmark (tests/bench) ---
# A separate binary: the scenarios time game-shaped frames; see tests/bench/mgl_bench.c.
# Built -O2 so the harness costs little next to the driver it measures.
bench_srcs := $(wildcard $(test_dir)/bench/*.c)
bench_objs := $(patsubst $(test_dir)/%.c,$(test_build_dir)/%.o,$(bench_srcs))
bench_exe  := $(build_dir)/mgl_bench
deps += $(bench_objs:.o=.d)
$(bench_objs): $(flags_stamp)
$(bench_objs): TEST_CFLAGS += -O2 -I$(test_dir)/gpu -I$(glfw_dir)/include

# present_vsync draws into a window through MooGL's GLFW
$(bench_exe): $(bench_objs) $(test_build_dir)/harness.o $(mgl_lib) $(build_dir)/libglfw.dylib $(test_dir)/bench/Info.plist
	@mkdir -p $(dir $@)
	$(CC) -arch $(shell uname -m) -o $@ $(bench_objs) $(test_build_dir)/harness.o \
	  -Wl,-sectcreate,__TEXT,__info_plist,$(test_dir)/bench/Info.plist \
	  -L$(build_dir) -lmoogl -lglfw -Wl,-rpath,@executable_path -Wl,-rpath,$(CURDIR)/$(build_dir) \
	  -framework Foundation -framework Metal -framework Cocoa -framework QuartzCore

bench: $(bench_exe)

# A smoke run of the benchmark's own output (needs a GPU): a few frames of two
# scenarios, which must pass; instr_k for the first scenario a process runs and
# not for the second; under --isolate, instr_k for both.
bench-check: $(bench_exe)
	@out=$$($(bench_exe) --filter draws_same_state,redundant_state --frames 3 --warmup 1 2>/dev/null) || { echo "bench-check: a scenario failed"; exit 1; }; \
	echo "$$out" | grep -q '^BENCH draws_same_state instr_k ' || { echo "bench-check: no instr_k for the first scenario"; exit 1; }; \
	! echo "$$out" | grep -q '^BENCH redundant_state instr_k ' || { echo "bench-check: instr_k for a scenario after the first"; exit 1; }; \
	out=$$($(bench_exe) --isolate --filter draws_same_state,redundant_state --frames 3 --warmup 1 2>/dev/null) || { echo "bench-check: --isolate failed"; exit 1; }; \
	for s in draws_same_state redundant_state; do \
	  echo "$$out" | grep -q "^BENCH $$s instr_k " || { echo "bench-check: --isolate gave no instr_k for $$s"; exit 1; }; \
	  echo "$$out" | grep -q "^BENCH $$s ok 1" || { echo "bench-check: --isolate: $$s did not pass"; exit 1; }; \
	done; \
	echo "bench-check: ok"

# --- gears demos: two ports of the classic gears, both runnable as tests ---
gears_build_dir := $(build_dir)/gears
gears_common_obj := $(gears_build_dir)/gears_common.o
gears_compat_exe := $(build_dir)/gears_compat
gears_gl46_exe   := $(build_dir)/gears_gl46
deps += $(gears_common_obj:.o=.d)

GEARS_CFLAGS := $(TEST_CFLAGS) -I$(gears_dir) -I./$(glfw_dir)/include
# Link GLFW statically. As a dylib it is resolved by leaf name, so a
# DYLD_LIBRARY_PATH or a Homebrew libglfw silently replaces the MGL-aware
# build with a stock one that has no MGL backend.
glfw_static := $(glfw_dir)/build/src/libglfw3.a
GEARS_LIBS := $(glfw_static) -L$(build_dir) -lmoogl -Wl,-rpath,@executable_path -Wl,-rpath,$(CURDIR)/$(build_dir) \
  -framework Cocoa -framework Foundation -framework Metal -framework QuartzCore -framework IOKit

$(gears_build_dir)/%.o: $(gears_dir)/%.c | $(generated)
	@mkdir -p $(dir $@)
	$(CC) -MMD $(GEARS_CFLAGS) -c $< -o $@

$(gears_compat_exe): $(gears_build_dir)/gears_compat.o $(mgl_lib) $(build_dir)/libglfw.dylib
	$(CC) -arch $(shell uname -m) -o $@ $< $(GEARS_LIBS)

$(gears_gl46_exe): $(gears_build_dir)/gears_gl46.o $(gears_common_obj) $(mgl_lib) $(build_dir)/libglfw.dylib
	$(CC) -arch $(shell uname -m) -o $@ $(gears_build_dir)/gears_gl46.o $(gears_common_obj) $(GEARS_LIBS)

gears: $(gears_compat_exe) $(gears_gl46_exe)

# Needs a logged-in session: these open real windows, which the suite does not
window_libs := -L$(build_dir) -lmoogl -Wl,-rpath,$(CURDIR)/$(build_dir)

$(build_dir)/test_window: tests/window/test_window.c $(mgl_lib) $(build_dir)/libglfw.dylib
	$(CC) -o $@ $< $(es_flags) -Iinclude -I$(glfw_dir)/include -L$(build_dir) -lglfw -lobjc $(window_libs)

$(build_dir)/triangle: examples/triangle/main.c $(mgl_lib) $(build_dir)/libglfw.dylib
	$(CC) -o $@ $< -Iinclude -I$(glfw_dir)/include -L$(build_dir) -lglfw $(window_libs)

$(build_dir)/sdl2_triangle: examples/sdl2_triangle/main.c $(mgl_lib) $(sdl2_lib)
	$(CC) -o $@ $< -Iinclude -I$(sdl2_install)/include -L$(build_dir) -lSDL2-2.0.0 $(window_libs)

$(build_dir)/test_sdl_share: tests/window/test_sdl_share.c $(mgl_lib) $(sdl2_lib)
	$(CC) -o $@ $< -Iinclude -I$(sdl2_install)/include -L$(build_dir) -lSDL2-2.0.0 $(window_libs)

$(build_dir)/test_sdl3: tests/window/test_sdl3.c $(mgl_lib) $(sdl3_lib)
	$(CC) -o $@ $< $(es_flags) -Iinclude -I$(sdl3_install)/include -L$(build_dir) -lSDL3.0 $(window_libs)

$(build_dir)/test_sfml3: tests/window/test_sfml.cpp $(mgl_lib) $(sfml3_lib)
	$(CXX) -std=c++17 -o $@ $< -I$(sfml3_install)/include -L$(sfml3_install)/lib -lsfml-graphics -lsfml-window \
		-lsfml-system -Wl,-rpath,$(CURDIR)/$(sfml3_install)/lib $(window_libs)

# SFML 2.6's headers warn under a current libc++
$(build_dir)/test_sfml2: tests/window/test_sfml.cpp $(mgl_lib) $(sfml2_lib)
	$(CXX) -std=c++17 -o $@ $< -isystem $(sfml2_install)/include -L$(sfml2_install)/lib -lsfml-graphics \
		-lsfml-window -lsfml-system -Wl,-rpath,$(CURDIR)/$(sfml2_install)/lib $(window_libs)

$(build_dir)/test_raylib: tests/window/test_raylib.c $(mgl_lib) $(raylib_lib)
	$(CC) -o $@ $< -I$(raylib_install)/include -L$(raylib_install)/lib -lraylib \
		-Wl,-rpath,$(CURDIR)/$(raylib_install)/lib $(window_libs)

$(build_dir)/sdl3_triangle: examples/sdl3_triangle/main.c $(mgl_lib) $(sdl3_lib)
	$(CC) -o $@ $< -Iinclude -I$(sdl3_install)/include -L$(build_dir) -lSDL3.0 $(window_libs)

$(build_dir)/sfml_shapes: examples/sfml_shapes/main.cpp $(mgl_lib) $(sfml3_lib)
	$(CXX) -std=c++17 -o $@ $< -I$(sfml3_install)/include -L$(sfml3_install)/lib -lsfml-graphics -lsfml-window \
		-lsfml-system -Wl,-rpath,$(CURDIR)/$(sfml3_install)/lib $(window_libs)

$(build_dir)/raylib_shapes: examples/raylib_shapes/main.c $(mgl_lib) $(raylib_lib)
	$(CC) -o $@ $< -I$(raylib_install)/include -L$(raylib_install)/lib -lraylib \
		-Wl,-rpath,$(CURDIR)/$(raylib_install)/lib $(window_libs)

$(build_dir)/test_cgl: tests/window/test_cgl.c $(mgl_lib)
	$(CC) -o $@ $< -Iinclude $(window_libs)

$(build_dir)/test_glut: tests/window/test_glut.c $(mgl_lib) $(glut_lib)
	$(CC) -o $@ $< -I$(glut_dir)/include -L$(build_dir) -lglut $(window_libs)

$(build_dir)/test_glu: tests/window/test_glu.c $(mgl_lib) $(glu_lib)
	$(CC) -o $@ $< -L$(build_dir) -lGLU $(window_libs)

$(build_dir)/test_sdl_renderer: tests/window/test_sdl_renderer.c $(mgl_lib) $(sdl2_lib)
	$(CC) -o $@ $< -Iinclude -I$(sdl2_install)/include -L$(build_dir) -lSDL2-2.0.0 $(window_libs)

$(build_dir)/test_imgui_viewports: tests/window/test_imgui_viewports.cpp $(imgui_lib) $(mgl_lib) $(build_dir)/libglfw.dylib
	$(CXX) -std=c++17 -o $@ $< $(imgui_cflags) -L$(build_dir) -limgui -lglfw $(window_libs)

$(build_dir)/test_imgui_viewports_sdl2: tests/window/test_imgui_viewports.cpp $(imgui_lib) $(mgl_lib) $(sdl2_lib)
	$(CXX) -std=c++17 -DMGL_TEST_SDL2 -o $@ $< $(imgui_cflags) -L$(build_dir) -limgui -lSDL2-2.0.0 $(window_libs)

# built against Apple's OpenGL, then given MooGL.framework
$(build_dir)/dropin/test_dropin: tests/window/test_dropin.m $(fw_bin) tools/moogl-dropin
	@mkdir -p $(dir $@)
	$(CC) -arch arm64 -fobjc-arc -o $@.apple $< -framework AppKit -framework OpenGL
	rm -f $@
	tools/moogl-dropin --framework $(fw_dir) $@.apple -o $@

window-test: $(build_dir)/dropin/test_dropin $(build_dir)/test_window $(build_dir)/test_sdl_share $(build_dir)/test_sdl3 $(build_dir)/test_sfml3 $(build_dir)/test_sfml2 $(build_dir)/test_raylib $(build_dir)/test_sdl_renderer $(build_dir)/test_glut $(build_dir)/test_glu $(build_dir)/test_cgl $(build_dir)/test_imgui_viewports $(build_dir)/test_imgui_viewports_sdl2 $(build_dir)/triangle $(build_dir)/sdl2_triangle $(build_dir)/sdl3_triangle $(build_dir)/sfml_shapes $(build_dir)/raylib_shapes
	$(build_dir)/test_window
	$(build_dir)/test_sdl_share
	$(build_dir)/test_sdl_renderer
	$(if $(OGL_ES),$(build_dir)/test_sdl_renderer opengles2)
	$(build_dir)/test_sdl3
	$(build_dir)/test_sfml3
	$(build_dir)/test_sfml2
	$(build_dir)/test_raylib
	$(build_dir)/test_glut
	$(build_dir)/test_glu
	$(build_dir)/test_cgl
	$(build_dir)/dropin/test_dropin
	$(build_dir)/test_imgui_viewports
	$(build_dir)/test_imgui_viewports_sdl2
	$(build_dir)/triangle --frames 60
	$(build_dir)/sdl2_triangle --frames 60
	$(build_dir)/sdl3_triangle --frames 60
	$(build_dir)/sfml_shapes --frames 60
	$(build_dir)/raylib_shapes --frames 60

# The OpenGLESDemo samples, ported to macOS, each run for a few frames on an
# ES context; needs a library built with OGL_ES=1
glesdemo_dir := submodules/OpenGLESDemo
glesdemo_exe := $(build_dir)/glesdemo/OpenGLESDemo

# CMake knows which sample sources changed, so it always gets asked
$(glesdemo_exe): $(mgl_lib) $(build_dir)/libglfw.dylib FORCE
	env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL cmake -S $(glesdemo_dir)/macos -B $(build_dir)/glesdemo \
		-DMOOGL_BUILD_DIR=$(abspath $(build_dir)) -DMOOGL_GLFW_INCLUDE=$(abspath $(glfw_dir))/include
	env -u MAKEFLAGS -u MFLAGS -u MAKELEVEL cmake --build $(build_dir)/glesdemo -j

gles-demo: $(glesdemo_exe)
	$(glesdemo_exe) --all --frames 30

gears-test: gears
	@echo "== straight port (fixed function) =="
	@$(gears_compat_exe) --check
	@echo ""
	@echo "== OpenGL 4.6 port =="
	@$(gears_gl46_exe) --check --frames 4 --size 256 256 --out $(build_dir)/gears_gl46.tga

probe_srcs := $(wildcard $(test_dir)/probes/*.c)
probe_exes := $(patsubst $(test_dir)/probes/%.c,$(build_dir)/%,$(probe_srcs))

$(build_dir)/%: $(test_dir)/probes/%.c $(mgl_lib) | $(generated)
	$(CC) $(CFLAGS) -o $@ $< -L$(build_dir) -lmoogl -Wl,-rpath,$(abspath $(build_dir))

# Roadmap finish criteria you can run. A phase is done when its gates are clear.
probe: $(probe_exes)
	@for p in $(probe_exes); do echo; $$p || true; done

tests: $(test_exe)

test: $(test_exe)
	$(test_exe)

# --- conformance ---------------------------------------------------------
# glcts drops TestResults.qpa in whatever directory it is run from, so the
# log path is passed explicitly to keep it out of the repo root.
# Override the case filter: make cts CTS_CASE='KHR-GL46.clear_tex_image.*'
#
# The surface size is not optional. Leave it off and deqp sizes the FBO to
# GL_MAX_RENDERBUFFER_SIZE squared -- a 16384x16384, one gigabyte target that
# no conformance run uses. Tests that allocate a few surfaces that big then
# die of bad_alloc and take the rest of their group with them. 64x64 is what
# the Khronos runner uses for GL 4.6, so it is what we measure against.
cts_dir := tests/results
cts_bin := submodules/VK-GL-CTS/build/external/openglcts/modules/glcts
CTS_CASE ?= KHR-GL46.*
CTS_W ?= 64
CTS_H ?= 64
# The framebuffer the suite draws into. Khronos's must-pass list runs an FBO
# surface only with this config; with none, the suite's FBO gets a
# DEPTH32F_STENCIL8 buffer, which its own framebuffer_blit cases (written for
# DEPTH24_STENCIL8) may not blit depth or stencil to or from (GL 4.6 18.3.1).
CTS_CONFIG ?= rgba8888d24s8

# glcts reads its data files (shaders, reference images, SPIR-V) relative to
# the directory it runs in, so it is run from its own.
cts: $(mgl_lib)
	@mkdir -p $(cts_dir)
	cd $(dir $(cts_bin)) && MGL_LIBRARY_PATH=$(abspath $(mgl_lib)) caffeinate -dimsu ./$(notdir $(cts_bin)) \
	  --deqp-case='$(CTS_CASE)' \
	  --deqp-log-filename=$(abspath $(cts_dir))/TestResults.qpa \
	  --deqp-surface-type=fbo \
	  $(if $(CTS_CONFIG),--deqp-gl-config-name=$(CTS_CONFIG)) \
	  --deqp-surface-width=$(CTS_W) --deqp-surface-height=$(CTS_H) \
	  --deqp-watchdog=disable

dbg: $(test_exe)
	lldb -o run $(test_exe)


# generic rules

#
# core build
#
$(build_core_dir)/%.o: %.c | $(generated)
	@mkdir -p $(dir $@)
	$(CC) -MMD $(CFLAGS_GL_CORE) -c $< -o $@

#-std=gnu17 
$(build_core_dir)/%.o: %.cpp | $(generated)
	@mkdir -p $(dir $@)
	$(CXX) -MMD $(CXXFLAGS_GL_CORE) -c $< -o $@

#-std=c++14
$(build_core_dir)/arc/%.o: %.m | $(generated)
	@mkdir -p $(dir $@)
	clang -fobjc-arc -fmodules -MMD $(CFLAGS_GL_CORE) \
		-c $< -o $@

$(build_core_dir)/%.o: %.m | $(generated)
	@mkdir -p $(dir $@)
	clang -fmodules -MMD $(CFLAGS_GL_CORE) -c $< -o $@





# everything in the build folder except the CTS results kept in cts-work
clean:
	if [ -d $(build_dir) ]; then find $(build_dir) -mindepth 1 -maxdepth 1 ! -name cts-work -exec rm -rf {} +; fi
	rm -f $(generated)
	rm -f libmoogl.dylib
	rm -f libglfw.dylib

.PHONY: default test tests bench bench-check cts gears gears-test window-test gles-demo dbg lib framework fsr2 sdl2 sdl3 sfml raylib clean generate FORCE

-include $(deps)

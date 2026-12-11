<p align="center">
  <img src="docs/images/moogl-logo.webp" alt="MooGL" width="300">
</p>

<h3 align="center">OpenGL 4.6 on Apple silicon, running on Metal</h3>

<p align="center">
  <img alt="Apple silicon" src="https://img.shields.io/badge/macOS-Apple%20silicon-5b6f80">
  <a href="LICENSE"><img alt="Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-8aa4b8"></a>
</p>

Apple's OpenGL stops at 4.1 and is deprecated. MooGL is an OpenGL 4.6 Core implementation, with most of the compatibility profile, written on top of Metal. You link it like any other library, and open a window with the GLFW, SDL2, SDL3, SFML or raylib builds it ships, so compute shaders, direct state access, SPIR-V, bindless textures and mesh shaders work on a Mac.

It is for developers writing or porting OpenGL 4.x code to macOS, and for people running OpenGL programs, such as LWJGL games, that need more than Apple's 4.1.

**Status.** This repository, [awkay/MooGL](https://github.com/awkay/MooGL), is an independently maintained line of MooGL on its `main` branch. It continues [BryanHaley/MooGL](https://github.com/BryanHaley/MooGL) from v0.7.0. Source only: no binary releases yet. Tested on one machine, an Apple M1 Pro on macOS 27.

**Lineage.** [MGL](https://github.com/openglonmetal/MGL), by Michael Larson, mapped OpenGL state onto Metal and built the driver's foundations. [MooGL](https://github.com/BryanHaley/MooGL), by Bryan Haley and contributors, developed it into the 4.6 implementation this README describes, with the compatibility profile, the windowing-library ports, the SDK, FSR 2 on MetalFX, `moogl-dropin` and local runs of the Khronos conformance tests. This repository, by Tony Kay, adds the work listed under [What this fork adds](#what-this-fork-adds). The licence is unchanged: Apache 2.0. See [Credits and licence](#credits-and-licence).

Project Zomboid players: the build-and-install scripts are in [awkay/project-zomboid-viewpoint-macos](https://github.com/awkay/project-zomboid-viewpoint-macos).

## What this fork adds

Everything below is on top of upstream MooGL v0.7.0 (commit `aea0e4d`). [CHANGELOG.md](CHANGELOG.md) has the summary; the history on `main` is two commits on top of upstream. Two pull requests offered upstream from the first part of this work, [#3 (fixes)](https://github.com/BryanHaley/MooGL/pull/3) and [#4 (speed-ups)](https://github.com/BryanHaley/MooGL/pull/4), are still open.

1. **Project Zomboid (build 42) and its Viewpoint first-person mod run through LWJGL.** Compatibility contexts no longer report the forward-compatible flag; `glClear` accepts the accumulation-buffer bit; old-style GLSL (`texture2D`, `gl_FragColor`) is accepted in more versions and across several compilation units of one stage; a shader's own functions may use built-in names; 192 texture units; a program bound mid-pass gets its own uniform buffers; blending is left off for integer colour targets. Two of these needed patched [dependency forks](#forked-dependencies).
2. **Lower CPU cost per frame and fewer render passes.** Dirty bits and an orphan pool for streamed buffers; state setters that return early when nothing changes; a per-program uniform location table; per-buffer tracking of the byte ranges pending GPU work can touch, so `glBufferSubData` writes directly when nothing reads those bytes; a commit budget at framebuffer switches, with fences riding on the command buffer; clears drawn into the open pass; per-slot shadows of buffer, texture and sampler bindings; pipeline reuse; a present path that hands the back buffer over without a copy; CPU readers that wait for pending GPU writes to the bytes they read; `glCopyBufferSubData` as a GPU blit; in-place partial uploads to compressed and depth-stencil textures.
3. **Correctness fixes, each with tests,** found by reviewing everything the performance work touched: encoder ordering (no Metal "encoder already encoding" aborts); default-framebuffer semantics (a swap shows BACK, FRONT is the frame shown, `GL_FRONT_AND_BACK` draws into both, one depth/stencil buffer per window); stand-ins instead of dropped draws when a block, sampler or image has nothing bound; failed-relink rules (GL 4.6 §7.3); cull distances drawn through the geometry path (restart, instancing, `gl_DrawID`, transform feedback); primitive restart in lists and indirect draws; RGB32 buffer textures following their buffer; depth mipmaps; share-group races; and more.
4. **Test and measurement tooling.** The GPU test suite (`build/mgl_tests`) has 1,926 tests, up from upstream v0.7.0's 1,516, and all of them also pass under Metal API validation (`MTL_DEBUG_LAYER=1`). Tests that need to observe a Metal abort run in a child process. `build/test_window` checks the window path. `build/mgl_bench` is a headless frame benchmark with per-frame driver counters (`MGLget(NULL, MGL_STAT_*, &v)`, declared in `MGLContext.h`).
5. **Conformance** is unchanged by the performance and correctness work: no case of the KHR-GL46 list differs from before it. See [Conformance](#conformance).

### Benchmark

`build/mgl_bench`, Apple M1 Pro. Each scenario runs in a fresh headless compatibility context: 30 warm-up frames, then 200 timed frames. CPU ms is wall time from a frame's first GL call until `glFlush` returns. Passes is render passes per frame. Before is this library at the start of the performance work (item 2); the two libraries ran in 5 interleaved rounds. The numbers are medians of those rounds, measured at commit `bba61f7` with every later correctness fix in.

<!-- bench:begin -->
| Scenario | One frame | CPU ms before | CPU ms after | Passes before | Passes after |
| --- | --- | ---: | ---: | ---: | ---: |
| `game_frame_ranged` | `game_frame`, with the stream read through `glTexBufferRange` at each write, as Viewpoint does | 14.65 | 6.40 | 239 | 42 |
| `game_frame` | 42 framebuffer switches, 40 programs, 1,500 draws with 4 textures and uniforms each, streamed writes, client arrays, a multi-draw-indirect of 300, readbacks, uploads, copies, a dispatch | 14.15 | 9.29 | 239 | 237 |
| `stream_submit` | 100 × (4 `glBufferSubData` into an 8 MB ring, then a multi-draw-indirect of 4), as Viewpoint submits | 2.67 | 0.46 | 100 | 1 |
| `sprite_batch_ring` | 360 × (orphan with `glBufferData(NULL)`, map unsynchronized, fill, draw) over 128 buffer pairs | 6.34 | 0.73 | 1 | 1 |
| `redundant_state` | 1,500 identical draws plus 14 calls per draw that set what is already set | 8.22 | 0.82 | 1 | 1 |
| `draws_uniform_table` | 1,500 draws, one of 17 float uniforms changed per draw | 11.49 | 1.09 | 1 | 1 |
| `draws_uniforms` | 1,500 draws, each after 4 `glUniform*` calls | 1.77 | 1.44 | 1 | 1 |
| `stream_buffer_unaligned` | 200 × (a 61-byte `glBufferSubData` at an odd offset, then a draw reading it through `glTexBuffer`) | 55.85 | 3.26 | 200 | 200 |
| `tex_sub_image` | 50 × (a 64×64 `glTexSubImage2D`, then 2 draws) | 1.80 | 1.00 | 51 | 50 |
| `clear_mid_pass` | scissored, masked and depth clears in the middle of a pass | 0.25 | 0.16 | 9 | 2 |
| `program_switch_every` | 1,500 draws, switching among 40 programs on every draw | 6.50 | 6.37 | 1 | 1 |
<!-- bench:end -->

[docs/optimizations.md](docs/optimizations.md) describes each change, how the problems were found, all 27 scenarios, and how far the gains are likely to carry to other programs.

To reproduce: `make bench`, run `build/mgl_bench --save before.txt` with `DYLD_LIBRARY_PATH` set to a folder holding the older `libmoogl.dylib`, then `build/mgl_bench --compare before.txt` with this one. The full run has 27 scenarios; `build/mgl_bench --list` names them.

In Project Zomboid with Viewpoint on the same M1 Pro, the game runs at about 40 fps with its resolution scaling and 20–23 fps at full resolution, where the GPU is the limit. That is an observation on one machine, not a benchmark.

### Conformance

Khronos VK-GL-CTS, run locally with `make cts` (64×64 FBO surface, GL config `rgba8888d24s8`, the one Khronos's must-pass list runs an FBO surface with). MooGL has not been submitted to Khronos and is not an officially conformant product.

<!-- cts:begin -->
| List | Cases | Passed | Failed | Not supported | Warnings |
| --- | ---: | ---: | ---: | ---: | ---: |
| KHR-GL46 | 19,716 | 17,987 | 0 | 1,728 | 1 (compatibility) |
<!-- cts:end -->

- Measured at commit `bba61f7`; the per-case results are in `tests/conformance/khr-gl46-baseline.tsv`. The `texture_cube_map_array` group (27 cases) is run on its own, because in one long run it exhausts GPU memory.
- Run with the CTS's default config instead (`make cts CTS_CONFIG=`), two `framebuffer_blit` cases fail and nothing else changes: the CTS surface then gets a `DEPTH32F_STENCIL8` buffer, and blitting depth/stencil between that and the `DEPTH24_STENCIL8` buffer those cases create is `GL_INVALID_OPERATION` (GL 4.6 §18.3.1). `tests/gpu/test_cts_findings.c` reproduces both sequences. In that setup no case differs from this library as it was before the performance work (commit `ac0d4da`).
- The cube group is not stable on a busy machine. Two of its cases (`image_op_vertex_sh`, `image_op_tessellation_evaluation_sh`) copy whole images texel by texel inside one vertex invocation; under load macOS sometimes kills that command buffer as a GPU hang and restarts the GPU, and the work is lost. A plain Metal program running the same shader is killed the same way. The group passes on a quiet machine. Run it alone and with nothing else using the GPU: a GPU restart also discards other processes' work.
- Upstream's v0.7.0 README reports the same totals for KHR-GL46: 17,987 passed and 0 failed. It also reports KHR-Single (8,836 passed, 0 failed) and `texture_swizzle` (505 passed, 0 failed). This fork has not re-run those two.
- The not-supported cases are ones the suite lets a driver decline, mostly optional extensions.

## Quick start

You need an Apple silicon Mac, Xcode 26 or later, CMake and git.

```bash
git clone https://github.com/awkay/MooGL.git
cd MooGL
tools/build_deps.sh            # fetches and builds the submodules the library needs
make -j                        # build/libmoogl.dylib and the windowing, GLU, ImGui and FSR 2 libraries
make test                      # builds and runs build/mgl_tests (needs a GPU and a logged-in session)
make bench && build/mgl_bench  # the headless frame benchmark
```

- Clone without `--recursive`. `tools/build_deps.sh` runs `git submodule update --init` on only the 14 submodules the libraries need, at the commits this repository records. `--recursive` also fetches the conformance suites, IDKEngine and the demo programs, which are large.
- `build/mgl_tests --list` lists the tests; `--filter PAT[,PAT...]` runs some of them; `--verbose` reports passes as well as failures.
- `MTL_DEBUG_LAYER=1 build/mgl_tests` runs the suite under Metal API validation.
- `make window-test` builds and runs the windowed tests, `build/test_window` first.
- A plain `make` builds for the macOS version it runs on. Set `MACOSX_DEPLOYMENT_TARGET` to build for an older one.

[Build from source](#build-from-source) has the other targets.

## Binary SDK

This fork publishes no binaries yet. Upstream publishes SDK tarballs on the [BryanHaley/MooGL releases page](https://github.com/BryanHaley/MooGL/releases); they do not contain this fork's changes.

`tools/make_sdk.sh [version]` builds the same SDK from this tree, as `dist/MooGL-SDK-<version>-macos-arm64.tar.gz` (version `0.1.0` unless given). It runs `tools/build_deps.sh` (skip with `--no-deps`), builds with OpenGL ES contexts for macOS 13.0 unless `MACOSX_DEPLOYMENT_TARGET` says otherwise, and builds the examples against the result. It signs and notarizes only when `MOOGL_SIGN_IDENTITY` and notary credentials are set (see the top of the script); otherwise macOS quarantines the libraries when someone downloads them. With `dotnet` installed it adds the C# FSR 2 package.

*Upstream built and shipped this SDK at v0.7.0. This fork has not re-run `tools/make_sdk.sh` or re-tested the SDK.*

```
MooGL-SDK/
  bin/        moogl-dropin
  lib/        libmoogl.dylib (OpenGL)  MooGL.framework (stands in for OpenGL.framework)
              libglfw.dylib  libSDL2-2.0.0.dylib  libSDL3.0.dylib  libglut.3.dylib
              libsfml-*.dylib  libraylib*.dylib (GLFW, SDL, GLUT, SFML 3 and raylib for MooGL)
              libGLU.1.dylib (GLU)
              libimgui.a (Dear ImGui, drawing with MooGL)
              libffx_fsr2_api.dylib (FSR 2 on MetalFX)
              cmake/MooGL/  cmake/SDL2/  cmake/SDL3/  cmake/SFML/  cmake/raylib/  cmake/glfw3/
  include/    GL/glcorearb.h  GL/gl.h  GL/glext.h  GL/glu.h  GL/freeglut.h  GLUT/glut.h  AGL/agl.h
              GLES2/  GLES3/  KHR/khrplatform.h
              GLFW/  SDL2/  SDL3/  SFML/  raylib.h  raymath.h  rlgl.h  rcamera.h  imgui/  MGLContext.h  ffx-fsr2/
  sfml2/      SFML 2.6, with its own include/, lib/ and CMake package
  examples/   triangle/ (GLFW)  sdl2_triangle/ sdl3_triangle/ (SDL)  glut_teapot/ (GLUT)
              sfml_shapes/ (SFML 3)  raylib_shapes/ (raylib)  imgui/ imgui_sdl2/ (Dear ImGui)
  nuget/      FFX_FSR2 for C# on macOS (only when dotnet was installed)
  licenses/
```

The rest of this README uses `/opt/MooGL-SDK` as the SDK's location.

### Build your first program

The SDK's `examples/triangle` draws a spinning triangle. With CMake:

```bash
cd /opt/MooGL-SDK/examples/triangle
cmake -B build -DCMAKE_PREFIX_PATH="$PWD/../.."
cmake --build build
./build/triangle
```

Or with clang alone:

```bash
SDK=/opt/MooGL-SDK
clang main.c -o triangle -I"$SDK/include" -L"$SDK/lib" -lglfw -lmoogl -Wl,-rpath,"$SDK/lib"
```

In your own CMake project:

```cmake
find_package(MooGL REQUIRED)                        # with -DCMAKE_PREFIX_PATH=/opt/MooGL-SDK
target_link_libraries(my_app PRIVATE MooGL::glfw)   # GLFW and OpenGL
```

`MooGL::GL` is the GL library alone, `MooGL::FSR2` is FSR 2, and `MooGL_LIBRARY_DIR` is the folder with the dylibs. `MooGL::imgui` is [Dear ImGui](https://github.com/ocornut/imgui) (docking branch) with its GLFW, SDL2 and OpenGL 3 backends, drawing with MooGL instead of Apple's OpenGL; link it with `MooGL::glfw` or `SDL2::SDL2`.

## Writing OpenGL 4.6 on a Mac

Everything below is ordinary OpenGL. These are the places where a Mac or MooGL needs something specific.

### 1. Open a window with GLFW, SDL, SFML or raylib

Use the GLFW, SDL, SFML or raylib built here, not Homebrew's: GLFW 3.4, SDL 2.32 and 3.4, SFML 3.1 and 2.6, and raylib 6.2, built to make MooGL contexts instead of Apple's. Any version request up to 4.6 gets 4.6, so code that asks for 3.3 or 4.1 core works unchanged. Asking for the core profile gets a core context. Asking for the compatibility profile, or for no profile as old code does, gets a compatibility context, which also has `glBegin`, the matrix stacks, fixed-function lighting and texturing, display lists and the rest (see [Known limits](#known-limits)). With GLFW:

```c
#include <GL/glcorearb.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

glfwInit();
glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
GLFWwindow *window = glfwCreateWindow(1280, 720, "My app", NULL, NULL);
glfwMakeContextCurrent(window);
```

`GLFW_OPENGL_DEBUG_CONTEXT` and `GLFW_CONTEXT_NO_ERROR` work as usual. With SDL2:

```c
#include <GL/glcorearb.h>
#include <SDL2/SDL.h>

SDL_Init(SDL_INIT_VIDEO);
SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
SDL_Window *window = SDL_CreateWindow("My app", SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
                                      1280, 720, SDL_WINDOW_OPENGL | SDL_WINDOW_ALLOW_HIGHDPI);
SDL_GLContext context = SDL_GL_CreateContext(window);
```

Link it with `find_package(SDL2)` and `SDL2::SDL2` plus `MooGL::GL`, or `-lSDL2 -lmoogl`. SDL2's debug and no-error flags work too. SDL3 is the same, with `find_package(SDL3)` and `SDL3::SDL3`.

SFML 3 needs nothing extra: `find_package(SFML 3 COMPONENTS Graphics)` and `SFML::Graphics`. For SFML 2.6, add the SDK's `sfml2` folder to `CMAKE_PREFIX_PATH` and both `lib` and `sfml2/lib` to the program's rpath. raylib is stock raylib built on MooGL's GLFW: `find_package(raylib)` and link `raylib`. `find_package(glfw3)` finds MooGL's GLFW for anything else built against it.

Differences from Apple's driver:

- Contexts can share objects: `SDL_GL_SHARE_WITH_CURRENT_CONTEXT` in SDL2, or a share window in GLFW (`glfwCreateWindow(..., share)`). Shared contexts have buffers, textures, renderbuffers, samplers, shaders, programs and syncs in common; each keeps its own vertex arrays, framebuffers, transform feedback objects, program pipelines and queries. They can be current on different threads at once. Order work between them with a fence: `glFenceSync` and `glFlush` in one, `glWaitSync` or `glClientWaitSync` in the other.
- `SDL_Renderer` uses Metal by default, as on any Mac. Its `opengl` backend works through a compatibility context: set `SDL_HINT_RENDER_DRIVER` to `"opengl"`.
- OpenGL ES 3.1 contexts come from the same library in a build made with `make OGL_ES=1` (the SDK is built that way). Ask GLFW for `GLFW_OPENGL_ES_API` or SDL for `SDL_GL_CONTEXT_PROFILE_ES`: any request from ES 2.0 to 3.1 gets 3.1, with the ES strings, formats, errors and GLSL ES 1.00, 3.00 and 3.10. SDL's `opengles2` renderer works on one. ES 3.2 is not offered.

### 2. Call GL functions

Either:

- Call them directly. `libmoogl` exports every GL 4.6 function, and MooGL's `GL/glcorearb.h` declares them all. Link `-lmoogl`.
- Use a loader such as glad, GLEW or epoxy, passing it `glfwGetProcAddress`. Functions MooGL lacks come back as `NULL`, as on any driver.

**Do not include `<OpenGL/gl3.h>` or link `-framework OpenGL`. That is Apple's 4.1 driver, and GL calls bound to it never reach MooGL.**

### 3. Shaders

Write `#version 460 core` GLSL, or pass SPIR-V with `glShaderBinary` and `glSpecializeShader` (`ARB_gl_spirv`). MooGL compiles GLSL to SPIR-V with glslang, then SPIR-V to Metal Shading Language with SPIRV-Cross, so compile and link errors read like glslang's. The first link of each program costs a Metal compile, so link programs at load time, not mid-frame.

MooGL keeps what it made from each shader in `~/Library/Caches/MooGL/<program>`, so a second launch skips most of the work. Each program's folder is kept under 256 MB, and a new build of MooGL starts it over. See [Environment variables](#environment-variables) to move, cap, verify or turn off the cache.

### 4. Draw at the right size

On a Retina screen the framebuffer has more pixels than the window has points. Size viewports and render targets from `glfwGetFramebufferSize` or `SDL_GL_GetDrawableSize`, not the window size. GLFW draws at Retina resolution unless `GLFW_COCOA_RETINA_FRAMEBUFFER` is off; SDL2 only does with `SDL_WINDOW_ALLOW_HIGHDPI`. A new context's viewport already covers the whole framebuffer.

### 5. Present

`glfwSwapBuffers` or `SDL_GL_SwapWindow` shows the frame drawn into BACK; afterwards FRONT is the frame on screen. A swap interval of 1 paces frames to the display; 0 runs as fast as the GPU goes.

### 6. Debug

- `KHR_debug` works: `glDebugMessageCallback`, object labels and debug groups. Debug groups and labels show up in Xcode's Metal GPU capture, the best way to look inside a frame.
- The [environment variables](#environment-variables) below turn on MooGL's logging and traces.

### 7. Ship it in an app bundle

Copy the dylibs into your app and point the executable at them:

```
MyApp.app/Contents/MacOS/MyApp
MyApp.app/Contents/Frameworks/libmoogl.dylib
MyApp.app/Contents/Frameworks/libglfw.dylib        (or libSDL2-2.0.0.dylib)
```

```bash
clang ... -Wl,-rpath,@executable_path/../Frameworks
codesign --force --timestamp --options runtime --sign "Developer ID Application: ..." \
    MyApp.app/Contents/Frameworks/*.dylib MyApp.app
```

Sign the copied dylibs with your own identity: an app with the hardened runtime loads only libraries signed by its own team. Every library is arm64 only. MooGL's libraries refer to each other through `@rpath`, so they need only sit in the same folder.

### Other languages and engines

Most bindings load GLFW or SDL2 as a dylib and get GL functions through it: OpenTK and SDL2-CS in C#, LWJGL in Java, pyGLFW and PySDL2 in Python, and others. Put MooGL's `libglfw.dylib` (as `libglfw.3.dylib`) or `libSDL2-2.0.0.dylib`, plus `libmoogl.dylib`, where the binding looks for them. Use one copy of `libmoogl.dylib` per process. Bindings for SDL3, SFML and raylib work the same way with `libSDL3.0.dylib`, `libsfml-*` or `libraylib*.dylib`.

LWJGL takes the paths as JVM options, for example:

```
-Dorg.lwjgl.opengl.libname=/path/to/libmoogl.dylib -Dorg.lwjgl.glfw.libname=/path/to/libglfw.dylib
```

## Environment variables

Set these when starting a program. Variables starting `MTL_` are Apple's Metal settings, not MooGL's.

| Variable | Effect |
| --- | --- |
| `MTL_HUD_ENABLED=1` | Apple's Metal performance overlay: frame rate and GPU time. |
| `MTL_DEBUG_LAYER=1` | Apple's Metal API validation. The test suite passes under it. |
| `MGL_LOG_LEVEL=n` | What MooGL prints to stderr: `0` nothing, `1` errors (default), `2` information, `3` debug. |
| `MGL_DEBUG_MSL=1` | Prints the Metal shader each GL shader became. Needs `MGL_LOG_LEVEL=2` or more. |
| `MGL_DEBUG_RESOURCES=1` | Prints each shader resource's SPIR-V binding and Metal index. Needs `MGL_LOG_LEVEL=2` or more. |
| `MGL_DEBUG_COMPUTE=1` | Traces command-buffer and compute-encoder handling. Needs `MGL_LOG_LEVEL=2` or more. |
| `MGL_DEBUG_CONTEXT=1` | Read by MooGL's GLFW: prints context creation and every function a loader asked for that MooGL lacks. |
| `MGL_RENDER_SCALE=f` | Draws a GLFW or raylib window's default framebuffer at `f` (0.5 to 1) of its size and upscales each frame into the window. See [Render scale](#render-scale). |
| `MGL_RENDER_SCALE_FILTER=linear` | Upscales with bilinear filtering instead of MetalFX's spatial scaler. |
| `MGL_BUILD_TIMES=1` | Prints at exit how long shader compiles, links, translation, Metal compiles and pipelines took. |
| `MGL_DEBUG_FRAMES=n` | Prints every n seconds one frame's clears, draws and blits with their state. |
| `MGL_SWAP_UNDEFINED=1` | The window's back buffer is undefined after a swap, as GL allows: MooGL no longer copies the frame shown back into it. It helps a program that redraws the whole window every frame without clearing it first (about 0.12 ms of GPU time per swap at 2560x1600). It breaks a program that relies on the back buffer surviving a swap, for example one that redraws only part of the window. Only the back buffer's colour is affected; a CGL context whose pixel format asks for `kCGLPFABackingStore` keeps it anyway. |
| `MGL_FRAME_LATENCY=n` | How many frames a swap lets the GPU hold before the next swap waits for the oldest to finish (default 2, as drivers do). With vsync off nothing else stops the program running frames ahead of the GPU, and a program that streams vertices through buffers mapped with `GL_MAP_UNSYNCHRONIZED_BIT` sizes its buffers for the few frames a driver queues: past that it overwrites data a frame not yet drawn still needs (a sprite flickering wrongly lit). `0` removes the limit, for a measurement that wants the old behaviour. Values above 16 count as 16; a value that is not a number, or is negative, means the default 2. |
| `MGL_SHADER_CACHE=0` | Turns the shader cache off. |
| `MGL_SHADER_CACHE_DIR=path` | Keeps the cache in `path` instead of `~/Library/Caches/MooGL/<program>`. |
| `MGL_SHADER_CACHE_MAX_MB=n` | The cache folder's size cap (default 256). |
| `MGL_SHADER_CACHE_VERIFY=1` | Does the work even on a cache hit and reports anything that differs. |
| `MGL_DEBUG_TEXTURE_FILL=1` | A debugging aid that fills some textures; it corrupts render targets. Do not leave it on. |

## Render scale

For programs limited by fill rate, `MGL_RENDER_SCALE=0.67` (any factor from 0.5 to 1) makes MooGL draw the window's default framebuffer at that fraction of the window's size in pixels. Each frame is upscaled into the window with MetalFX's spatial scaler. The program is told the smaller size (`glfwGetFramebufferSize` and the framebuffer-size callback), so programs that size their own render targets from the window shrink the whole frame. At 0.67 that is 0.44 times the pixels.

It works only for programs that size their drawing from that reported size, `glfwGetFramebufferSize` or the framebuffer-size callback. A program that takes its size from the window, the content scale, its own resolution setting or the display mode sets a viewport larger than the framebuffer. Only the lower-left part of each frame then reaches the window, so its picture and menus come out enlarged, misplaced and partly off screen. Project Zomboid is one such program: do not set `MGL_RENDER_SCALE` for it.

`MGL_RENDER_SCALE_FILTER=linear` upscales with bilinear filtering instead. It is cheaper and softer, and it is also used where MetalFX is missing.

Limits:
- **Supported windowing layers.** Only programs that open their window through MooGL's GLFW (and raylib) can use it. SDL, SFML, GLUT, CGL and the drop-in framework ignore the variable.
- **Text and UI.** These are drawn small and upscaled with everything else, so they are softer than at full resolution.
- **Reading the window.** `glReadPixels`, `glBlitFramebuffer` and `glCopyTexImage` from the window see the smaller framebuffer.
- **Coordinates.** Window coordinates (cursor position, window size, content scale) stay in points, so they no longer match the framebuffer. A program that converts the cursor to framebuffer pixels with the content scale rather than the framebuffer-to-window ratio picks the wrong pixel.
- **Cost.** The scaler costs about 0.8 ms of GPU a frame at 2560x1600 on an M1 Pro. A program whose GPU frame at full size is short gains little or loses.
- **Exactness and transparency.** MetalFX writes alpha 1 and can shift a saturated colour by 1/255. A window that asked for a transparent surface is upscaled with bilinear filtering instead, which keeps its alpha.
- **Factor format.** Write the factor with a decimal point whatever the locale (`0.67`, never `0,67`). A value that is refused is reported on stderr, and the window is not scaled.
- **Games that already scale.** A game with its own resolution scaling or upscaler gains nothing from it.

With the variable unset (or 1), nothing changes.

## Legacy OpenGL

<p align="center">
  <img src="docs/images/half-life.webp" alt="Half-Life's resonance cascade drawn by MooGL" width="900">
</p>

A program that asks for the compatibility profile, or for no profile as old code does, gets a 4.6 context with most compatibility features. The screenshot is upstream's: [Xash3D FWGS](https://github.com/FWGS/xash3d-fwgs), whose renderer is written for OpenGL 1.x, on an M1 Max. It uses `glBegin`/`glEnd` and client-side vertex arrays, the matrix stacks and `glTexEnv`, the alpha test and blending. *Verified by upstream at v0.7.0; not re-tested on this fork.*

See [Known limits](#known-limits) for what the compatibility profile covers. Old Mac code works too:

- GLUT, as `libglut`: freeglut with a MooGL backend, from `<GLUT/glut.h>` or `<GL/freeglut.h>`.
- GLU, as `libGLU`: Mesa's GLU, NURBS and tessellator included. Mac code keeps including `<OpenGL/glu.h>` and links `libGLU` instead of `OpenGL.framework`.
- `<GL/gl.h>` and `<GL/glext.h>` for code from other systems: Apple's `gl.h` up to GL 2.1, and Khronos's `glext.h` for the rest, with `GL_GLEXT_PROTOTYPES` declaring the calls as on Linux.
- CGL and AGL: `CGLChoosePixelFormat`, `CGLCreateContext`, `aglCreateContext` and the rest make MooGL contexts in a program linked to `libmoogl` instead of `OpenGL.framework`. AGL left the SDK in macOS 10.14, so MooGL ships its own `<AGL/agl.h>`.
- Apple's extensions: `GL_APPLE_client_storage`, `GL_APPLE_texture_range`, `GL_APPLE_ycbcr_422`, `GL_APPLE_packed_pixels` and `GL_EXT_texture_rectangle`.
- `SDL_Renderer`'s `opengl` backend, and any texture border colour, exact even with linear filtering.
- SFML 3 and 2.6: the graphics module, `sf::Shader` and text included, draws through a compatibility context.

## Existing apps, without rebuilding them

`moogl-dropin` (`tools/moogl-dropin` here, `bin/` in the SDK) gives an app built for Apple's OpenGL `MooGL.framework` in place of `OpenGL.framework`. Nothing is recompiled: the app gets a copy of the framework, its links to Apple's OpenGL point at MooGL's, and it is signed again, ad hoc.

```bash
bin/moogl-dropin /Applications/Blender.app -o ~/Blender-MooGL.app
```

Without `-o` it changes the app in place. It works on `NSOpenGLView` and `NSOpenGLContext`, CGL, GLUT, SDL and GLFW apps. An app from the internet is refused by Gatekeeper once it is signed ad hoc; `moogl-dropin` prints the command that clears it, for an app you trust. See [Known limits](#known-limits) for what it will not do.

*Upstream tried Blender 3.0, TrenchBroom, PrusaSlicer, OrcaSlicer, Mini vMac and SuperTuxKart this way at v0.7.0 (SuperTuxKart: 283 fps against 262 on Apple's OpenGL in its benchmark). Not re-tested on this fork; `make window-test` runs the drop-in test.*

## Applications

Project Zomboid is the application this fork is developed and tested against. The others were shown by upstream; each is marked as such.

### Project Zomboid with the Viewpoint mod

*Tested on this fork: Project Zomboid 42.22.2 with Viewpoint and ZombieBuddy, on an Apple M1 Pro.*

Viewpoint, a first-person mod for Project Zomboid build 42, needs OpenGL 4.3 or newer, so it cannot run on Apple's OpenGL 4.1. The game is written in Java and reaches OpenGL through LWJGL, which can be told with two JVM options to load MooGL and MooGL's GLFW in place of the system libraries:

```
-Dorg.lwjgl.opengl.libname=/path/to/libmoogl.dylib
-Dorg.lwjgl.glfw.libname=/path/to/libglfw.dylib
```

The install instructions are in [awkay/project-zomboid-viewpoint-macos](https://github.com/awkay/project-zomboid-viewpoint-macos). Its `install.sh` builds this library, installs the two dylibs, adds those options to the game's `Info.plist` (keeping a backup) and sets up ZombieBuddy; `run.sh` starts the game the way the mod needs; `uninstall.sh` reverses it.

On the M1 Pro the game runs at about 40 fps with its resolution scaling and 20–23 fps at full resolution, where it is limited by the GPU.

### IDKEngine

<p align="center">
  <img src="docs/images/idkengine.webp" alt="IDKEngine rendering the Sponza atrium on MooGL" width="900">
</p>

*Verified by upstream at v0.7.0; not re-tested on this fork.*

[IDKEngine](https://github.com/BoyBaykiller/IDKEngine) has an OpenGL 4.6 renderer written for NVIDIA hardware on Windows. Upstream ran it on an M1 Max MacBook Pro at 1600×900 and about 50 fps. The frame shows Sponza, Lucy and the damaged helmet (about 290,000 triangles) in one multi-draw-indirect call; bindless textures; point-light shadows rendered in one pass per cube map through `gl_Layer` from the vertex shader; SSAO, volumetric light and bloom in compute shaders; FSR 2 upscaling from half resolution through MooGL's FSR 2 on MetalFX; and the engine's ImGui interface. MooGL's build of the engine also turns on its subgroup, SPIR-V, debug-output and mesh-shader paths, which stock macOS cannot run; its path tracer works too.

### Minecraft with Iris shaderpacks (26.3)

<p align="center">
  <img src="docs/images/minecraft-bettervoxels.webp" alt="Minecraft 26.3 with the BetterVoxels shaderpack on MooGL" width="900">
</p>

*Verified by upstream at v0.7.0 with upstream's SDK; not re-tested on this fork.*

Some shaderpacks need OpenGL above 4.1, or turn features off on macOS. Minecraft 26.3 with Fabric, Sodium and Iris runs the BetterVoxels shaderpack (upstream suggests an M3 Max or better for a usable frame rate with it). Some shaderpacks check for macOS by name and refuse to run or turn features off (Solas turns off voxel support); MooGL cannot work around that.

1. Unpack the SDK, for example to `/opt/MooGL-SDK`.
2. Install Iris with its installer. It adds an Iris profile to the launcher.
3. Put the shaderpack in `~/Library/Application Support/minecraft/shaderpacks`.
4. In the launcher, open **Installations**, edit the Iris profile, open **More options**, and add to the end of **JVM arguments**:

   ```
   -Dorg.lwjgl.sdl.libname=/opt/MooGL-SDK/lib/libSDL3.0.dylib -Dorg.lwjgl.opengl.libname=/opt/MooGL-SDK/lib/libmoogl.dylib
   ```

5. Start the game and choose the shaderpack under **Options > Video Settings > Shader Packs**. The game log says `using drivers: 4.6.0 MooGL`.

### Minecraft 1.19 and later

*Verified by upstream at v0.7.0 with upstream's SDK; not re-tested on this fork.*

Without shaderpacks, upstream measured about 380 fps on Apple's OpenGL and about 1,400 fps on MooGL on an M1 Max in a scene like the screenshot, and 10–20 fps more in complex scenes. Add the same JVM arguments to the installation you play. Minecraft 26.3 opens its window with SDL3; versions from 1.19 use GLFW, so point `-Dorg.lwjgl.glfw.libname` at `libglfw.dylib` instead:

```
-Dorg.lwjgl.glfw.libname=/opt/MooGL-SDK/lib/libglfw.dylib -Dorg.lwjgl.opengl.libname=/opt/MooGL-SDK/lib/libmoogl.dylib
```

`libglfw.dylib` or `libSDL3.0.dylib` and `libmoogl.dylib` must be in the same folder. The log says `using drivers: 4.6.0 MooGL`, and the F3 screen shows MooGL as the renderer.

### Minecraft 1.18 and earlier, including DawnCraft

<p align="center">
  <img src="docs/images/dawncraft.webp" alt="DawnCraft on Minecraft 1.18.2 with Forge on MooGL" width="900">
</p>

*Verified by upstream at v0.7.0 with upstream's SDK; not re-tested on this fork.*

DawnCraft closes on Apple's OpenGL with "Requested OpenGL version 4.3, got version 4.1." Minecraft 1.18.2 opens its window with GLFW, and its stock libraries lack Apple silicon builds of LWJGL and java-objc-bridge; Prism Launcher fixes both, so use it rather than the Mojang launcher.

1. Install Prism Launcher and sign in with your Microsoft account.
2. For DawnCraft: Add Instance → CurseForge, search "DawnCraft", pick the latest version (2.0.16_hf when upstream wrote this). Prism installs Forge 40.2.17 and the mods.
3. In the instance's Settings: **Java**: Java 17 for Apple silicon, maximum memory 8 GB. **Java arguments**: add

   ```
   -Dorg.lwjgl.glfw.libname=/opt/MooGL-SDK/lib/libglfw.dylib -Dorg.lwjgl.opengl.libname=/opt/MooGL-SDK/lib/libmoogl.dylib
   ```

4. Launch. The log line `GPU: MGL (Supports OpenGL 4.6.0 MooGL ...)` confirms MooGL is in use.

Upstream saw about 250 fps in simple scenes and 120 fps in complex ones on an M1 Max.

## FSR 2 on MetalFX

`libffx_fsr2_api.dylib` implements all 14 functions of AMD's FSR 2 OpenGL API, using [AMD's headers](https://github.com/JuanDiegoMontoya/FidelityFX-FSR2-OpenGL) unchanged, so a game that uses FSR 2 on Windows or Linux can be ported without touching its FSR 2 code. Apple's `MTLFXTemporalScaler` does the upscaling; FSR 2's RCAS sharpening, the reactive-mask generator and folding the transparency mask into the reactive one are ported to Metal. The image is MetalFX's, not AMD's shaders', and the debug log says so when a context is created. Upstream measured 0.75–1.0 ms of GPU time a frame on IDKEngine at 1022×781 (not re-measured here). The test suite exercises the API (`tests/gpu/test_fsr2.c`).

Each frame:

1. Ask FSR 2 for this frame's jitter, a sub-pixel offset in pixels, and shift the scene by it. In the vertex shader: `gl_Position.xy += 2.0 * jitter / renderSize * gl_Position.w`.
2. Draw the scene at the render size into a colour texture, a depth texture and a motion texture: for each pixel, where it was last frame minus where it is now, in UV units.
3. Hand the three textures, the jitter and an output texture at the display size to FSR 2. Show or post-process the output.

The three examples below make the same `Upscaler`, in Quality mode (1.5× per side), for a GL 4.6 context that is already current.

<details>
<summary><b>C</b></summary>

Link `MooGL::FSR2`, or `-lffx_fsr2_api -lmoogl` where Windows links AMD's `ffx_fsr2_api_x64` and `ffx_fsr2_api_gl_x64`. Add `include/ffx-fsr2` to the include path and define `FFX_GCC`. AMD's `gl/ffx_fsr2_gl.h` is C++ only, since it uses default arguments, so a C file declares its three functions itself:

```c
#include <stdbool.h>
#include <stdlib.h>
#include <wchar.h>
#include <GL/glcorearb.h>
#include "ffx_fsr2.h"

size_t ffxFsr2GetScratchMemorySizeGL(void);
FfxErrorCode ffxFsr2GetInterfaceGL(FfxFsr2Interface *out, void *scratch, size_t size, void *getProcAddress);
FfxResource ffxGetTextureResourceGL(GLuint texture, uint32_t width, uint32_t height, GLenum format, const wchar_t *name);

static FfxFsr2Context fsr2;
static void *scratch;
static uint32_t renderW, renderH, displayW, displayH;

void upscalerCreate(uint32_t displayWidth, uint32_t displayHeight)
{
    displayW = displayWidth;
    displayH = displayHeight;
    ffxFsr2GetRenderResolutionFromQualityMode(&renderW, &renderH, displayW, displayH,
                                              FFX_FSR2_QUALITY_MODE_QUALITY);

    FfxFsr2ContextDescription desc = {0};
    desc.flags = FFX_FSR2_ENABLE_HIGH_DYNAMIC_RANGE | FFX_FSR2_ENABLE_AUTO_EXPOSURE;
    desc.maxRenderSize = (FfxDimensions2D){ renderW, renderH };
    desc.displaySize = (FfxDimensions2D){ displayW, displayH };

    scratch = malloc(ffxFsr2GetScratchMemorySizeGL());
    ffxFsr2GetInterfaceGL(&desc.callbacks, scratch, ffxFsr2GetScratchMemorySizeGL(), NULL);
    ffxFsr2ContextCreate(&fsr2, &desc);
}

// before drawing frame n
void upscalerJitter(int n, float jitter[2])
{
    int32_t phases = ffxFsr2GetJitterPhaseCount(renderW, displayW);
    ffxFsr2GetJitterOffset(&jitter[0], &jitter[1], n % phases, phases);
}

// after drawing the scene at renderW x renderH
void upscalerRun(GLuint color, GLuint depth, GLuint motion, GLuint output,
                 const float jitter[2], float deltaMs, float fovY)
{
    FfxFsr2DispatchDescription d = {0};
    d.color = ffxGetTextureResourceGL(color, renderW, renderH, GL_RGBA16F, NULL);
    d.depth = ffxGetTextureResourceGL(depth, renderW, renderH, GL_DEPTH_COMPONENT32F, NULL);
    d.motionVectors = ffxGetTextureResourceGL(motion, renderW, renderH, GL_RG16F, NULL);
    d.output = ffxGetTextureResourceGL(output, displayW, displayH, GL_RGBA16F, NULL);
    d.jitterOffset = (FfxFloatCoords2D){ jitter[0], jitter[1] };
    d.motionVectorScale = (FfxFloatCoords2D){ (float)renderW, (float)renderH };   // UV to pixels
    d.renderSize = (FfxDimensions2D){ renderW, renderH };
    d.enableSharpening = true;
    d.sharpness = 0.5f;
    d.frameTimeDelta = deltaMs;
    d.preExposure = 1.0f;
    d.cameraNear = 0.1f;
    d.cameraFar = 1000.0f;
    d.cameraFovAngleVertical = fovY;
    ffxFsr2ContextDispatch(&fsr2, &d);
}

void upscalerDestroy(void)
{
    ffxFsr2ContextDestroy(&fsr2);
    free(scratch);
}
```

</details>

<details>
<summary><b>C++</b></summary>

Link and include as for C, plus `include/ffx-fsr2/glad`; `MooGL::FSR2` sets all of it. `gl/ffx_fsr2_gl.h` includes glad's header, which renames every GL function to glad's function pointers. So either keep FSR 2 in a file of its own, as here, with the rest of the program on `<GL/glcorearb.h>`, or use glad as your loader throughout.

```cpp
// Upscaler.cpp: no GL calls of its own, so glad's renaming does no harm
#include <vector>
#include "ffx_fsr2.h"
#include "gl/ffx_fsr2_gl.h"

class Upscaler
{
public:
    Upscaler(uint32_t displayW, uint32_t displayH) : displayW(displayW), displayH(displayH)
    {
        ffxFsr2GetRenderResolutionFromQualityMode(&renderW, &renderH, displayW, displayH,
                                                  FFX_FSR2_QUALITY_MODE_QUALITY);

        FfxFsr2ContextDescription desc = {};
        desc.flags = FFX_FSR2_ENABLE_HIGH_DYNAMIC_RANGE | FFX_FSR2_ENABLE_AUTO_EXPOSURE;
        desc.maxRenderSize = { renderW, renderH };
        desc.displaySize = { displayW, displayH };

        scratch.resize(ffxFsr2GetScratchMemorySizeGL());
        ffxFsr2GetInterfaceGL(&desc.callbacks, scratch.data(), scratch.size(), nullptr);
        ffxFsr2ContextCreate(&context, &desc);
    }

    ~Upscaler() { ffxFsr2ContextDestroy(&context); }

    FfxFloatCoords2D jitter(int frame) const
    {
        int32_t phases = ffxFsr2GetJitterPhaseCount(renderW, displayW);
        FfxFloatCoords2D j;
        ffxFsr2GetJitterOffset(&j.x, &j.y, frame % phases, phases);
        return j;
    }

    void run(GLuint color, GLuint depth, GLuint motion, GLuint output,
             FfxFloatCoords2D jitter, float deltaMs, float fovY)
    {
        FfxFsr2DispatchDescription d = {};
        d.color = ffxGetTextureResourceGL(color, renderW, renderH, GL_RGBA16F);
        d.depth = ffxGetTextureResourceGL(depth, renderW, renderH, GL_DEPTH_COMPONENT32F);
        d.motionVectors = ffxGetTextureResourceGL(motion, renderW, renderH, GL_RG16F);
        d.output = ffxGetTextureResourceGL(output, displayW, displayH, GL_RGBA16F);
        d.jitterOffset = jitter;
        d.motionVectorScale = { float(renderW), float(renderH) };   // UV to pixels
        d.renderSize = { renderW, renderH };
        d.enableSharpening = true;
        d.sharpness = 0.5f;
        d.frameTimeDelta = deltaMs;
        d.preExposure = 1.0f;
        d.cameraNear = 0.1f;
        d.cameraFar = 1000.0f;
        d.cameraFovAngleVertical = fovY;
        ffxFsr2ContextDispatch(&context, &d);
    }

    uint32_t renderW, renderH, displayW, displayH;

private:
    FfxFsr2Context context;
    std::vector<unsigned char> scratch;
};
```

</details>

<details>
<summary><b>C#</b></summary>

The SDK's `nuget/` folder holds `FFX_FSR2` version `1.0.3-macos`, a macOS build of [BoyBaykiller's bindings](https://github.com/BoyBaykiller/FidelityFX-FSR2-CSharpBindings) with `libffx_fsr2_api` and `libmoogl` inside (`tools/fsr2_csharp` builds it). Add it and allow unsafe code:

```bash
dotnet add package FFX_FSR2 --version 1.0.3-macos --source /opt/MooGL-SDK/nuget
```

```xml
<AllowUnsafeBlocks>true</AllowUnsafeBlocks>
```

The window still has to come from MooGL's GLFW or SDL2; see [Other languages and engines](#other-languages-and-engines).

```csharp
using System;
using System.Runtime.InteropServices;
using FFX_FSR2;

unsafe class Upscaler : IDisposable
{
    public readonly uint RenderW, RenderH, DisplayW, DisplayH;

    private FSR2.Context context;
    private readonly void* scratch;

    public Upscaler(uint displayW, uint displayH)
    {
        DisplayW = displayW;
        DisplayH = displayH;
        FSR2.GetRenderResolutionFromQualityMode(out RenderW, out RenderH, displayW, displayH,
                                                FSR2.QualityMode.Quality);

        var desc = new FSR2.ContextDescription
        {
            Flags = FSR2.InitializationFlagBits.EnableHighDynamicRange | FSR2.InitializationFlagBits.EnableAutoExposure,
            MaxRenderSize = new FSR2Types.Dimensions2D { Width = RenderW, Height = RenderH },
            DisplaySize = new FSR2Types.Dimensions2D { Width = displayW, Height = displayH },
        };

        // native memory: FSR 2 keeps the pointer, and the GC would move a managed array
        nuint size = FSR2.GL.GetScratchMemorySize();
        scratch = NativeMemory.Alloc(size);
        FSR2.GL.GetInterface(out desc.Callbacks, scratch, size, null);
        FSR2.ContextCreate(out context, desc);
    }

    public FSR2Types.FloatCoords2D Jitter(int frame)
    {
        int phases = FSR2.GetJitterPhaseCount((int)RenderW, (int)DisplayW);
        FSR2.GetJitterOffset(out float x, out float y, frame % phases, phases);
        return new FSR2Types.FloatCoords2D { X = x, Y = y };
    }

    public void Run(uint color, uint depth, uint motion, uint output,
                    FSR2Types.FloatCoords2D jitter, float deltaMs, float fovY)
    {
        const uint GL_RGBA16F = 0x881A, GL_RG16F = 0x822F, GL_DEPTH_COMPONENT32F = 0x8CAC;

        var d = new FSR2.DispatchDescription
        {
            Color = FSR2.GL.GetTextureResource(color, RenderW, RenderH, GL_RGBA16F),
            Depth = FSR2.GL.GetTextureResource(depth, RenderW, RenderH, GL_DEPTH_COMPONENT32F),
            MotionVectors = FSR2.GL.GetTextureResource(motion, RenderW, RenderH, GL_RG16F),
            Output = FSR2.GL.GetTextureResource(output, DisplayW, DisplayH, GL_RGBA16F),
            JitterOffset = jitter,
            MotionVectorScale = new FSR2Types.FloatCoords2D { X = RenderW, Y = RenderH },   // UV to pixels
            RenderSize = new FSR2Types.Dimensions2D { Width = RenderW, Height = RenderH },
            EnableSharpening = true,
            Sharpness = 0.5f,
            FrameTimeDelta = deltaMs,
            PreExposure = 1.0f,
            CameraNear = 0.1f,
            CameraFar = 1000.0f,
            CameraFovAngleVertical = fovY,
        };
        FSR2.ContextDispatch(ref context, d);
    }

    public void Dispose()
    {
        FSR2.ContextDestroy(ref context);
        NativeMemory.Free(scratch);
    }
}
```

</details>

## Emulated 4.6 functionality

Metal lacks some of what OpenGL has. MooGL fills those gaps, at a cost:

| Feature | How MooGL does it | What it costs |
| --- | --- | --- |
| Geometry shaders | Rewritten into a compute pass that runs before the draw | An extra pass and buffer per draw |
| Tessellation | Metal's tessellator, or MooGL's own on the CPU when the output feeds a geometry shader or transform feedback, and for isolines | CPU time for those cases |
| Doubles (`ARB_gpu_shader_fp64`) | Each `double` is emulated with three floats | Slow arithmetic, and long Metal compiles for shaders that use them |
| Cull distance | Drawn through the geometry-shader path, with a generated pass-through geometry stage | The geometry path's extra pass per draw |
| 8× multisampling | Each draw is encoded twice | About double the draw cost |
| Multisample images | Kept as one 2D array slice per sample, copied around each draw | Copies before and after |
| Sparse textures | Metal sparse heaps, with residency checked in the shader | A check on every image access |

Mesh shaders (`EXT_mesh_shader` and `NV_mesh_shader`) run on Metal's mesh stage. Metal caps a mesh's output at 16 KB, half of what `EXT_mesh_shader` normally promises, and MooGL reports the real limit.

<details>
<summary><b>Every extension MooGL offers</b></summary>

All of OpenGL 4.6 core, plus:

- `ARB_bindless_texture`
- `ARB_fragment_shader_interlock`
- `ARB_shader_viewport_layer_array`
- `ARB_sparse_buffer`
- `ARB_sparse_texture`
- `ARB_sparse_texture2`
- `ARB_sparse_texture_clamp`
- `EXT_mesh_shader`
- `NV_mesh_shader`
- `EXT_shader_image_load_formatted`
- `EXT_texture_compression_s3tc`
- `KHR_no_error`
- `KHR_parallel_shader_compile`
- `KHR_shader_subgroup`
- `KHR_texture_compression_astc_ldr`
- The ARB extensions folded into 4.6 core.
</details>

## Known limits

- Core contexts take a flat-shaded value from the first vertex of a primitive, Metal's convention; GL's default is the last, and `glProvokingVertex` does not change it. Compatibility-profile fixed-function flat shading follows GL.
- `glCopyTexImage*` and `glCopyTexSubImage*` with read buffer `GL_NONE` are an error only for colour copies, as in Mesa. The letter of GL 4.6 §8.6 rejects every format.
- A shader that uses an extension's names without its `#extension` directive generally compiles with a warning, a relaxed policy inherited from upstream. The three `ARB_shader_draw_parameters` names (`gl_DrawIDARB`, `gl_BaseVertexARB`, `gl_BaseInstanceARB`) are refused.
- A geometry shader that sizes an input `gl_ClipDistance` array its vertex shader never writes fails to link; the link log names it.
- Compatibility-profile shaders that redeclare `gl_PerVertex` are not rewritten.
- A float depth clear above 1.0 into a multisampled buffer clamps.
- In a core context, `glPointSize` with `GL_PROGRAM_POINT_SIZE` disabled has no effect: points are 1 pixel. A shader that writes `gl_PointSize` with `GL_PROGRAM_POINT_SIZE` enabled sizes its points as GL says.
- `glTexImage*` of a mip level in a different internal format from the texture's other levels raises `GL_INVALID_OPERATION`; GL would keep it and call the texture incomplete. A level of a different size is kept.
- `glCopyImageSubData` between a level kept only on the CPU (one whose size the mip chain lacks) and a level on the GPU copies nothing for depth-stencil formats, 1D arrays, and compressed-to-uncompressed pairs.
- The compatibility profile covers what old programs mostly use: `glBegin` and `glEnd`, client-side vertex arrays, quads and polygons, the matrix stacks, fixed-function lighting, `glTexEnv` (including `GL_COMBINE`), texture coordinate generation, fog, point sprites, `glPushAttrib`, front and back polygon modes, display lists, evaluators (`glMap`, `glEvalMesh`), selection with `glRenderMode(GL_SELECT)`, `glRasterPos`, `glDrawPixels`, `glBitmap`, `glCopyPixels`, the luminance and alpha texture formats, and old GLSL (1.10 to 1.30) that reads `gl_ModelViewMatrix` and the other built-ins. Missing: feedback mode (it returns nothing), the accumulation buffer, colour-index mode, and depth or stencil through `glDrawPixels` and `glCopyPixels`. Line and polygon stipple are accepted but not drawn. Edge flags hide wireframe edges, except in an array draw recorded into a display list. `GL_APPLE_client_storage` copies the texture rather than reading the application's memory, which the extension allows.
- Wide lines, up to 16 pixels as Apple's legacy contexts drew them, work in compatibility contexts only. A core context draws every line 1 pixel wide, as Apple's core contexts did. Lines from a geometry shader or isolines are drawn wide too; a wireframe (`glPolygonMode(GL_LINE)`) of triangles from a geometry or tessellation stage stays 1 pixel wide.
- A CGL or AGL context made directly draws offscreen, into framebuffer objects, until `NSOpenGLContext` puts it in a window. AGL's Carbon windows no longer exist. A CGL pbuffer is kept and described, but a context does not draw into it. Code built with `CGLMacro.h`, which calls into Apple's context structure directly, does not work.
- `moogl-dropin` changes the app, never the system: Apple's `OpenGL.framework` is sealed. It runs arm64 apps only, and makes a universal app arm64 only. An app signed again ad hoc loses its hardened runtime, and entitlements that need a team, such as iCloud or a keychain group, stop working.
- Upstream observed that IDKEngine's mesh-shader point shadows, which write `gl_Layer` per primitive, drop a few triangles, differently from run to run, while seven smaller tests of the same pattern pass; it looks like a Metal driver issue. The vertex-shader path is not affected. Not re-tested on this fork.
- Some Minecraft shaderpacks check for macOS by name and refuse to run; only the shaderpack can change that.
- Tested on one machine: Apple M1 Pro, macOS 27. A locally built library targets the build machine's macOS version unless `MACOSX_DEPLOYMENT_TARGET` is set.

## Build from source

```bash
git clone https://github.com/awkay/MooGL.git
cd MooGL
tools/build_deps.sh      # SPIRV-Tools, SPIRV-Cross, glslang and GLFW, built once; fetches the other library submodules
make -j                  # build/libmoogl.dylib, MooGL.framework, GLFW, SDL2, SDL3, SFML, raylib, GLUT, GLU, ImGui, FSR 2
make -j OGL_ES=1         # the same, with OpenGL ES contexts
make test                # build/mgl_tests (needs a GPU and a logged-in session)
make bench               # build/mgl_bench
make window-test         # GLFW, SDL, SFML, raylib, GLUT, CGL, ImGui and the drop-in in real windows
make OGL_ES=1 gles-demo  # the OpenGLESDemo samples on ES contexts
make cts                 # KHR-GL46 with a glcts already built in submodules/VK-GL-CTS/build
tools/make_sdk.sh        # the SDK, as dist/MooGL-SDK-<version>-macos-arm64.tar.gz
```

You need Xcode 26 or later, CMake and git. `tools/build_deps.sh` builds its dependencies for macOS 13.0 unless `MACOSX_DEPLOYMENT_TARGET` says otherwise.

`make gles-demo` and `make cts` need submodules that `tools/build_deps.sh` does not fetch (`submodules/OpenGLESDemo`, `submodules/VK-GL-CTS`); fetch them with `git submodule update --init <path>`. Building `glcts` is not covered here. `make cts` takes `CTS_CASE='KHR-GL46.some_group.*'` to run part of the list and `CTS_CONFIG=<name>` to pick the GL config (default `rgba8888d24s8`; empty for the CTS's own default).

## Forked dependencies

Three dependencies carry patches this library needs. All are submodules, tracked on each fork's `main` branch; `tools/build_deps.sh` fetches them.

| Fork | Forked from | Patches | Licence |
| --- | --- | --- | --- |
| [awkay/glslang](https://github.com/awkay/glslang) | BryanHaley/glslang, itself a fork of [KhronosGroup/glslang](https://github.com/KhronosGroup/glslang) | A stage made of several compilation units can be linked more than once. The `ARB_shader_draw_parameters` built-ins are declared from GLSL 1.40, as the extension allows. | Several, listed in its `LICENSE.txt`: BSD-3-Clause for the core; the file also carries BSD-2-Clause, MIT and Apache-2.0 texts, extra NVIDIA terms for the preprocessor, and a GPL-3.0-with-Bison-exception text, though it notes Bison was removed long ago. |
| [awkay/SPIRV-Cross](https://github.com/awkay/SPIRV-Cross) | BryanHaley/SPIRV-Cross, itself a fork of [KhronosGroup/SPIRV-Cross](https://github.com/KhronosGroup/SPIRV-Cross) | Each element of a texture array gets its own `spvTexParam` record in the Metal output, through helper functions too. | Apache-2.0 (its `LICENSE`); its source files are marked `Apache-2.0 OR MIT`. |
| [awkay/glfw](https://github.com/awkay/glfw) | BryanHaley/glfw, itself a fork of [glfw/glfw](https://github.com/glfw/glfw) with a MooGL context in place of NSOpenGL | A MooGL window's framebuffer size is asked of MooGL, so `MGL_RENDER_SCALE` can report a smaller one, and it is right with the Retina-framebuffer hint off (it was reported at twice the size drawn). The two MooGL functions this needs are looked up at run time, so this GLFW still loads beside an older MooGL. | zlib (its `LICENSE.md`) |

The other forked submodules (SDL2, SDL3, SFML, freeglut, IDKEngine, VK-GL-CTS and the demo programs) are still upstream MooGL's forks under BryanHaley, unchanged.

## Credits and licence

- [MGL](https://github.com/openglonmetal/MGL), by Michael Larson: mapped OpenGL state onto Metal and built the driver's foundations.
- [MooGL](https://github.com/BryanHaley/MooGL), by Bryan Haley and contributors: developed MGL into the OpenGL 4.6 implementation, compatibility profile, windowing-library ports, SDK, FSR 2 on MetalFX and drop-in described here, up to v0.7.0.
- [awkay/MooGL](https://github.com/awkay/MooGL), by Tony Kay: this line, from v0.7.0 on.

MooGL stands on [SPIRV-Cross](https://github.com/KhronosGroup/SPIRV-Cross), [glslang](https://github.com/KhronosGroup/glslang), [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools) and the [Khronos conformance tests](https://github.com/KhronosGroup/VK-GL-CTS), with fixes to several of them kept in forks, and on [GLFW](https://www.glfw.org). [FidelityFX FSR 2](https://github.com/JuanDiegoMontoya/FidelityFX-FSR2-OpenGL) is AMD's, and [IDKEngine](https://github.com/BoyBaykiller/IDKEngine) is BoyBaykiller's.

MooGL is licensed under the [Apache License 2.0](LICENSE), as the prior work was; the licence is unchanged, and prior authors keep their credit and copyright. Dependencies keep their own licences. `tools/make_sdk.sh` copies into the SDK's `licenses/` folder the licences of MooGL, GLFW, SPIRV-Cross, SPIRV-Headers, SPIRV-Tools, glslang, FidelityFX FSR 2, SDL2, SDL3, Dear ImGui, freeglut, SFML 3, SFML 2.6, raylib, FreeType, HarfBuzz, SheenBidi and GLU. OpenGL is a registered trademark of Hewlett Packard Enterprise, used under license by Khronos.

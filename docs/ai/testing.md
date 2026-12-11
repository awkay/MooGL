# Tests

The suite is one binary, `build/mgl_tests`, built from `tests/*.c`, `tests/unit/*.c`, `tests/gpu/*.c` and `tests/gears/gears_common.c` (about 1,900 tests; `build/mgl_tests --list | wc -l`). Real-window tests are separate programs under `tests/window/`. All need an Apple silicon Mac with a logged-in session; GPU tests get one headless context for the whole run.

## Running

```bash
make -j build/libmoogl.dylib build/libglfw.dylib tests     # builds build/mgl_tests
build/mgl_tests                                           # everything
build/mgl_tests --filter cull_distance                    # substring of "suite.name"
build/mgl_tests --filter 'ssbo.,buffer_uniform.a_block'   # several substrings, comma-separated: any match runs
build/mgl_tests --list                                    # names; GPU tests are tagged [gpu]
build/mgl_tests --shuffle 7                               # random order from a seed: finds tests that depend on order
build/mgl_tests --verbose --json results.json             # every test's line and time; JSON written as it goes
MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=assert build/mgl_tests   # under Metal API validation
```

Exit status is 1 if any test failed. Failures print `FAIL file:line: ...` on stderr.

**Before anything is pushed, the whole suite passes twice: plainly, and under `MTL_DEBUG_LAYER=1`.** For a survey of validation messages without stopping at the first, use `MTL_DEBUG_LAYER_ERROR_MODE=nslog` with `--verbose`: each message prints before the line of the test that caused it.

`make test` builds and runs the suite plainly. `make dbg` runs it under `lldb`.

## Where a test goes

- **A test for a change goes in the EXISTING file for the code that changed**: `tests/gpu/test_<area>.c` (for example `src/buffers.c` changes go in `test_buffer_*.c`, `test_ssbo.c` or whichever file already covers that behaviour; `grep -l` for the function or GL call). Reuse that file's static helpers.
- Never create a new test file for code that already has one. A new file is only for a new source area.
- CTS shapes that the suite lacked go next to the code's other tests, or in `tests/gpu/test_cts_findings.c` when they cross areas.
- `tests/unit/` holds CPU-only tests (`TEST`), for pure functions such as format tables and shader rewrites.

## Writing a test

A test registers itself; adding it to a file in the build is all it takes.

```c
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"     // MGLget, MGLset, MGL_STAT_*

// What GL requires, with the section, and what went wrong before the fix.
GPU_TEST(framebuffer, a_scissored_clear_after_a_draw_keeps_the_draw)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    unsigned char *px, got[4];
    char log[1024];

    prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        return;

    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);                 // green everywhere
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 2, 2);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);                     // blue lower-left 2x2
    glDisable(GL_SCISSOR_TEST);

    px = mgl_read_rgba8(&t);
    mgl_pixel_at(px, &t, 0, 0, got);
    CHECK_EQ_UINT(got[2], 255);
    mgl_pixel_at(px, &t, 5, 5, got);
    CHECK_EQ_UINT(got[1], 255);
    free(px);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}
```

(An illustration of the helpers, not a test in the suite.)

- `TEST(suite, name)` runs on the CPU only; `GPU_TEST(suite, name)` needs the context. The suite is the file's area; the name is a sentence saying what must hold.
- The harness resets GL state between GPU tests (`mgl_harness_reset`), but delete what you create: later tests share the context, and leaks change object names and memory.
- Comment each test with what GL requires (and the section) and what was wrong before the fix.

### Framework (`tests/mgl_test.h`)

| Macro or function | Use |
| --- | --- |
| `CHECK(cond)`, `CHECK_MSG(cond, fmt, ...)` | Boolean check, with a message saying what was wrong |
| `CHECK_EQ_INT(a, b)`, `CHECK_EQ_UINT(a, b)` | Integer equality; prints both values (hex too for unsigned) |
| `CHECK_NEAR(a, b, tol)` | Floating-point within a tolerance |
| `CHECK_STR_EQ(a, b)` | String equality, NULL-safe |
| `SKIP(reason)` | Mark skipped and return (for example, a feature the machine lacks) |
| `mgl_run_in_child(name, env)` | Runs this test again in a child process with extra environment; see below |
| `mgl_open_work_child(name)` | Runs this test once per kind of work left open; see below |
| `mgl_metal_validation_env` | `MTL_DEBUG_LAYER=1`, `MTL_DEBUG_LAYER_ERROR_MODE=assert`, for `mgl_run_in_child` |

### Harness (`tests/harness.h`)

| Function | Use |
| --- | --- |
| `mgl_target_create(&t, w, h, internalformat, want_depth_stencil)`, `mgl_target_bind`, `mgl_target_destroy` | An offscreen framebuffer to draw into |
| `mgl_read_rgba8(&t)`, `mgl_pixel_at(px, &t, x, y, rgba)` | Read the target back (bottom-up, GL coordinates); caller frees |
| `mgl_build_program(vs, fs, log, size)`, `mgl_build_compute_program(cs, log, size)` | Compile and link; 0 and a log on failure |
| `mgl_drain_errors()` | Returns the first GL error and clears the rest; check it is `GL_NO_ERROR` after the calls under test, and call it before them to start clean |
| `mgl_fullscreen_quad(&vbo)` | A VAO with a vec2 at location 0 covering the viewport as two triangles |
| `mgl_draw_three_ways(prog, want, why, size)` | Draws `prog` with `glDrawArrays`, `glDrawElements` and `glMultiDrawElementsIndirect` into three columns; returns the number of wrong columns |
| `mgl_leave_open(kind)`, `mgl_open_work_pixel`, `mgl_open_work_check` | Leave a compute dispatch, a draw, a masked clear or a fence open on the command buffer, then check what it left |

### Counters and test-only switches

```c
GLuint before = 0, after = 0;
MGLget(NULL, MGL_STAT_GPU_WAITS, &before);
/* the calls under test */
MGLget(NULL, MGL_STAT_GPU_WAITS, &after);
CHECK_MSG(after - before <= 1, "%u GPU waits", after - before);
```

The `MGL_STAT_*` list is in `include/MGLContext.h`; `tests/gpu/test_perf.c` has a `stat()` helper and many examples. Assert counters that do not depend on GPU timing (passes, commits, binds, lookups), or at-most bounds; see "Flakiness" below.

`MGLset(NULL, MGL_TEST_POISON_TEX_PARAMS, 1)` fills the bytes past the texture parameters a stage is sent with `0xFF`, so a shader reading past them (a stand-in above the last real sampler) reads a border on every axis instead of whatever Metal left there. Set it back to 0 before the test ends. Example: `tex_sampler_params.a_stand_in_above_the_last_real_sampler_reads_black`.

## Tests that must survive an abort or a memory error

Metal aborts the process on some misuse (a second encoder, a validation error in assert mode), and a use-after-free may only fault under Guard Malloc. Such a test runs its body in a child process; the parent survives and reports.

```c
GPU_TEST(texture_compressed, a_level_of_a_size_the_chain_lacks_is_kept_and_reads_back_under_validation)
{
    if (!mgl_run_in_child("texture_compressed.a_level_of_a_size_the_chain_lacks_is_kept_and_reads_back_under_validation",
                          mgl_metal_validation_env))
        return;          // in the parent: the child ran the body, and its result was checked
    /* the body, run in the child with validation set to abort */
}
```

- The name passed is used as `--filter` in the child, and the parent requires the child's output to say `1 passed, 0 failed`. It must match exactly one test: pass the full `suite.name`, and make sure no other test's name contains it.
- Guard Malloc instead of validation: `static const char *const guard[] = { "DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib", NULL };` and pass `guard`. Guard Malloc unmaps freed memory, so a read of it faults every time; `MallocScribble` does not, because the block is reused first. Examples in `tests/gpu/test_shared_contexts.c` and `tests/gpu/test_mesh_shader.c`.
- Work left open: `int how = mgl_open_work_child("suite.name"); if (how < 0) return;` then `mgl_leave_open((MGLOpenWork)how)` before the call under test. The parent runs the child once per `MGLOpenWork` kind (compute, draw, clear, fence) and names the kind that failed. Examples: `compute.dispatch_after_work_left_open` and the other `*_after_work_left_open` tests.
- Never let a test abort in the main process: it ends the run and hides every later result.

## Every test is seen failing first

A test that passes without its fix proves nothing. For each new test:

1. Write the test and the fix.
2. Revert the fix only, rebuild, run the test, and see it fail for the reason it was written for:
   ```bash
   git diff -- src include > <scratch>/fix.patch  # any directory outside the repo
   git apply -R <scratch>/fix.patch
   touch src/*.c src/*.m && make -j build/libmoogl.dylib tests
   build/mgl_tests --filter suite.the_new_test   # must FAIL
   git apply <scratch>/fix.patch
   touch src/*.c src/*.m && make -j build/libmoogl.dylib tests
   build/mgl_tests --filter suite.the_new_test   # must pass
   ```
3. Run the whole suite, plainly and under validation.

Running the new test binary against an older library with `DYLD_LIBRARY_PATH` does not work in general: `build/mgl_tests` links symbols that an older `libmoogl.dylib` may lack, and dyld aborts at load.

**Guards.** If a test cannot be made to fail (the bug needs a race, a fault, or hardware state the suite cannot produce), keep it as a guard and say so in its comment: what it protects and why it cannot fail today. Reviews found several tests that passed with their fix reverted, one of them because of an unrelated dirty bit; a guard that says it is a guard does not mislead.

## Flakiness

- Do not assert exact counts that depend on when the GPU finishes: "exactly N GPU waits" or "exactly N commits" can change with timing. Assert bytes, pixels, a counter that does not depend on completion, or an at-most bound.
- Do not assert absolute object names or bounds on them. A test that asserted a new name was below a fixed bound passed alone and failed in the full suite.
- Do not depend on test order. `--shuffle SEED` finds dependencies; the seed is printed, so a failure can be reproduced.
- Run the full suite, not only the new test.

## Real-window tests

These open real windows, so they need a logged-in session with a display, and they are not part of `build/mgl_tests`.

```bash
make build/test_window && build/test_window    # GLFW: context versions, default viewport, framebuffer size and stencil, state across frames
make build/test_cgl && build/test_cgl          # contexts made through CGL and AGL before any GL call
make window-test                               # builds and runs all of them, then five example programs
```

- `make window-test` runs `test_window`, `test_sdl_share`, `test_sdl_renderer`, `test_sdl3`, `test_sfml3`, `test_sfml2`, `test_raylib`, `test_glut`, `test_glu`, `test_cgl`, `dropin/test_dropin`, `test_imgui_viewports`, `test_imgui_viewports_sdl2`, then `triangle`, `sdl2_triangle`, `sdl3_triangle`, `sfml_shapes` and `raylib_shapes` with `--frames 60`.
- The three triangle programs check one pixel at the centre and fail if the triangle did not draw. `sfml_shapes` and `raylib_shapes` check nothing: watch them.
- `test_dropin` is built against Apple's `OpenGL.framework`, given `MooGL.framework` by `tools/moogl-dropin`, and checks what reached the screen by capturing its window with `screencapture`. That needs Screen Recording permission for the terminal running it; without it the capture comes back black and the test fails.
- A stale `build/test_window` once reported two failures that were not real. After a checkout, cherry-pick or merge, `touch src/*.c src/*.m` and rebuild before believing a window-test failure.

## A working copy per agent

Agents working in parallel each need their own tree. Make one with:

```bash
tools/new-worktree.sh <name>           # prints the new tree's path: <this-directory>-wt-<name>, branch wt/<name>
cd <printed path>
tools/perf/machine-lock.py shared -- make -j8 build/libmoogl.dylib build/libglfw.dylib tests bench
tools/perf/machine-lock.py shared -- build/mgl_tests
```

- Each submodule directory in the new tree is a link to the main tree's checkout, so the dependency libraries are built once and shared. The links are marked skip-worktree, so `git status` stays clean. A change made inside a submodule is seen by every tree: never edit a submodule from a linked tree.
- The generated sources (`src/gl_core.c`, `src/glm_dispatch.c`, `include/glm_dispatch.h`, `include/mgl.h`) are copied in; if the main tree lacks them the script says to run `make generate`.
- The tree has its own `build/`.
- Every tree of the clone shares one machine lock (`tools/perf/machine-lock.py`; its header has the details). Builds, tests and CTS runs take it `shared`; benchmarks take it `exclusive`. `tools/perf/machine-lock.py status` shows who holds it and who waits.
- Stage paths by name; never `git add -A`, `git add submodules` or `git commit -a` in a linked tree. A tree made by hand with a symlinked `submodules` (not by the script) shows every submodule as deleted in `git status`.
- Remove a tree with `git worktree remove --force <path>` and `git branch -D wt/<name>`.
- Integrate by trial merge: merge into a scratch worktree, `touch src/*.c src/*.m`, build, run the suite plainly and under validation, then fast-forward the real branch.

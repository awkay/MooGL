# MooGL: operating manual for agents

MooGL is an OpenGL 4.6 (core and compatibility) implementation on Apple's Metal, shipped as `libmoogl.dylib` plus GLFW, SDL, SFML, raylib, GLUT, GLU and a drop-in `OpenGL.framework`. It descends from MGL and from upstream MooGL v0.7.0; this repository is the maintained line from v0.7.0 on (credits in `README.md`).

Read this file first. The rules below were each paid for by a crash, a false result or a regression; the detail is in `docs/ai/`.

## Layout

| What | Where |
| --- | --- |
| GL entry points and GL state | `src/*.c` by area: `buffers.c`, `textures.c`, `framebuffers.c`, `program.c`, `uniforms.c`, `draw_buffers.c`, `state.c`, `query.c`, `fence.c`, `transform_feedback.c`, `cull_distance.c`, `compat_*.c` (compatibility profile) |
| Context struct, object structs, the backend function table | `include/glm_context.h` |
| Public context API (`MGLget`, `MGLset`, `MGL_STAT_*`) | `include/MGLContext.h` (the enum is duplicated in `include/glm_context.h`) |
| The Metal backend: command buffers, encoders, passes, binding, present | `src/MGLRenderer.m` (about 22,000 lines; find code by function name, never by line number) |
| Blits and copies, MGL's own kernels | `src/MGLBlit.m`, `src/MGLKernels.m`, `src/MGLScratchBuffer.m` |
| Shader translation (GLSL to SPIR-V to MSL) | `src/shaders.c`, `src/program.c`, `src/mgl_reflect.cpp`, `src/geometry_shaders.c`, `src/tessellator.c` |
| Generated sources (not checked in) | `src/gl_core.c`, `src/glm_dispatch.c`, `include/glm_dispatch.h`, `include/mgl.h`, made by `tools/spec_parser` from `tools/spec_parser/gl.xml` (`make generate`) |
| Test suite | `tests/gpu/test_<area>.c`, `tests/unit/`, framework `tests/mgl_test.[ch]`, harness `tests/harness.[ch]` |
| Real-window tests | `tests/window/` (`test_window.c`, `test_cgl.c`, `test_dropin.m`, ...) |
| Benchmark | `tests/bench/` (binary `build/mgl_bench`) |
| Agent docs, design specs, helper scripts | `docs/ai/`, `docs/ai/design/`, `tools/perf/`, `tools/cts/`, `tools/fetch_specs.sh` |
| Working in several trees at once | `tools/new-worktree.sh <name>` (a linked tree sharing the built submodules), `tools/perf/machine-lock.py` (one lock for every tree of the clone: builds, tests and CTS take it `shared`, benchmarks `exclusive`) |
| Conformance baseline | `tests/conformance/khr-gl46-baseline.tsv` |

## Build and test

```bash
tools/build_deps.sh                                   # once per clone: builds SPIRV-Tools, SPIRV-Cross, glslang, GLFW
make -j build/libmoogl.dylib build/libglfw.dylib tests # library, GLFW, build/mgl_tests
build/mgl_tests                                       # whole suite (needs a GPU and a logged-in session)
build/mgl_tests --filter cull_distance,program_uniform # substrings of suite.name, comma-separated
MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=assert build/mgl_tests   # the same under Metal API validation
make bench && build/mgl_bench --list                  # benchmark scenarios
make build/test_window build/test_cgl                 # real-window tests; make window-test runs them all
tools/cts/run-list.sh build/libmoogl.dylib <caselist> <out-dir>       # Khronos CTS, see docs/ai/conformance.md
```

`make` with no target builds everything, including SDL, SFML, raylib, GLUT, ImGui and the framework.

When more than one agent or tree is active on this machine, make a tree of your own with `tools/new-worktree.sh <name>` and run every build, test and CTS run through the shared lock, every measurement through the exclusive one:

```bash
tools/perf/machine-lock.py shared -- make -j8 build/libmoogl.dylib build/libglfw.dylib tests bench
tools/perf/machine-lock.py shared -- build/mgl_tests
tools/perf/machine-lock.py pausable -- tools/cts/run-list.sh build/libmoogl.dylib <caselist> <out-dir>   # frozen while a benchmark runs
tools/perf/machine-lock.py exclusive -- tools/perf/bench-ab.sh <before-dir> <after-dir> <out-dir>
tools/perf/machine-lock.py status                     # who holds it, who waits
```

## Hard rules

1. **Create every Metal encoder on the live command buffer through the wrappers in `src/MGLRenderer.m`**: `newRenderEncoder`, `newPassEncoder:`, `newBlitEncoder`, `newBlitEncoderLeavingClears`, `newComputeEncoderLeavingClears`, `liveComputeEncoder`, or `[self idleCommandBuffer]` for anything else (events, resource-state encoders). They end the open encoder first. Metal aborts the process when a second encoder is created while one is encoding ("A command encoder is already encoding to this command buffer"); a raw encoder crashed the game once the driver started committing less often.
2. **New `MGL_STAT_*` counters go at the END of the stats block, identically in `include/MGLContext.h` and `include/glm_context.h`**, before the test-only switches (`MGL_TEST_*`). The enum is duplicated and the two copies must stay identical. Also add the `stats` field, the `MGLget` case in `src/glm_context.c`, and the `kStats` entry plus `NSTATS` in `tests/bench/mgl_bench.c`.
3. **After `git checkout <rev> -- src`, a cherry-pick, a merge, or a change to a submodule library, run `touch src/*.c src/*.m` before rebuilding.** The Makefile's dependency tracking has produced stale binaries, and `build/libmoogl.dylib` does not depend on glslang's static libraries, so it does not relink when they change. A stale `build/test_window` once reported two failures that were not real.
4. **A test for a change goes in the EXISTING test file for the code that changed** (`tests/gpu/test_<area>.c`). Never a new file for existing code. Every test must be seen FAILING without its fix; if it cannot be made to fail, its comment says it is a guard and why.
5. **Tests that must observe a Metal abort, a validation assertion or a use-after-free run in a child process** (`mgl_run_in_child`, `mgl_open_work_child`, `mgl_metal_validation_env` in `tests/mgl_test.h`), never in the main test process, which would die and take the run with it.
6. **The whole suite must pass both plainly and with `MTL_DEBUG_LAYER=1` before anything is pushed.** Validation catches short buffer arguments and texture-type mismatches that plain runs draw through silently.
7. **Never run the conformance suite, the test suite or a build while timing a benchmark, and never benchmark at background priority** (`taskpolicy -b` confines work to the efficiency cores). Both make the numbers meaningless. When more than one agent or tree is active, run every measurement through `tools/perf/machine-lock.py exclusive -- ...`, every build and test through `tools/perf/machine-lock.py shared -- ...`, and long jobs that can be frozen (a CTS run) through `tools/perf/machine-lock.py pausable -- ...`, so they cannot overlap a measurement.
8. **Do not relax or special-case a GL error to make a test pass; find what the spec says.** Where the library deliberately departs from the letter of the spec, the check carries a comment citing the section and the reason, and the README's "Known limits" has an entry.
9. **Objects the driver makes for itself** (twins of a program for culling or wide lines, merged pipeline programs, stand-in resources) are never reachable through application-visible names, are built from what was LINKED (captured, preprocessed sources and link-time state), hold no application objects, and are safe when two contexts of a share group use the same object. Each of these was a crash or wrong output once.
10. **Nothing new on the per-draw path of an ordinary program** (no geometry shader, no cull distances, correctly sized blocks) without a benchmark showing its cost. Correctness fixes have twice added a CPU scan or a GPU wait to every draw.
11. **Commit messages:** one-sentence summary line, blank line, concise bullet list; no AI attribution lines. Squash work in progress so each unit of work is one commit. Never stage anything under `submodules/` unless deliberately moving a submodule pointer; stage paths explicitly, not with `git add -A` or `git commit -a`. Make extra trees with `tools/new-worktree.sh`, which links the built submodules and marks them skip-worktree so `git status` stays clean; in a tree made by hand with symlinked submodules, `git status` shows every submodule as deleted.
12. **Do not install a build into the directory a running application loads the library from.** Replacing a mapped library can kill the running process, and you lose track of which build it ran.

## How to work

- **Count, do not guess.** Read the `MGL_STAT_*` counters (`MGLget(NULL, MGL_STAT_RENDER_PASSES, &v)`: passes, commits, GPU waits, binds, pipeline lookups) and write one benchmark scenario per suspicion. Do not depend on `sample`; it has hung in this environment.
- **Spec first** for a non-trivial change (form: `docs/ai/design/`), implement from it, then have it reviewed by someone who did not write it.
- **Independent review after EVERY round of fixes.** Three review rounds each found regressions introduced by the previous round's fixes (14 of 17 findings in the last one). Tell reviewers to reproduce by a probe, to separate regressions from long-standing gaps, and to check per-draw cost.
- **Run the area's CTS group after touching an area** (minutes), before a full run, and copy the CTS shape into the unit suite. The CTS caught what 1,887 unit tests and two reviews missed.
- **Run the full suite, not just the new test.** One test passed alone only because it asserted an absolute object-name bound.
- **Answer GL questions from the spec text, never from memory**: `tools/fetch_specs.sh`, then grep. Cite sections in comments, tests and commit messages.
- **Prefer a design that removes a mechanism** to one that adds a second, but any new shared mechanism falls under rule 9.
- **Briefs to other agents restate these hard rules**; a fresh agent has none of this context.

## Read more

| When you are | Read |
| --- | --- |
| Starting any change | `docs/ai/lessons-learned.md` |
| Touching `src/MGLRenderer.m`, passes, commits, present | `docs/ai/metal-notes.md` |
| Deciding what GL requires | `docs/ai/opengl-spec.md` |
| Writing or running tests | `docs/ai/testing.md` |
| Running the Khronos CTS | `docs/ai/conformance.md` |
| Measuring performance | `docs/ai/benchmarking.md`, results in `docs/optimizations.md` |
| Changing code a design spec covered | `docs/ai/design/README.md` |

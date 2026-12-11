# Lessons learned

The long form of the rules in `CLAUDE.md`. Each lesson has the rule, the reason, and the incident that taught it. The incidents come from a performance pass (cutting per-frame CPU cost and render passes, driven by one game) and the rounds of correctness fixes and independent review that followed it. Commit `d1c2f82` and its successors hold the code; `docs/optimizations.md` holds the results.

## 1. Metal encoders and command buffers

**Every encoder on the live command buffer comes from a wrapper in `src/MGLRenderer.m`.** Use `newRenderEncoder` (the GL draw pass), `newPassEncoder:` (a render pass of MGL's own), `newBlitEncoder` or `newBlitEncoderLeavingClears`, `newComputeEncoderLeavingClears` (a compute encoder the caller ends), `liveComputeEncoder` (the one kept open for dispatches), and `[self idleCommandBuffer]` for anything else encoded on the live buffer (events, resource-state encoders). All of them go through `idleCommandBuffer`, which ends the open compute and render encoders before returning `liveCommandBuffer`.
- Why: Metal allows one encoder at a time per command buffer and aborts the process on a second ("A command encoder is already encoding to this command buffer").
- Incident: code paths that made encoders directly on `_currentCommandBuffer` were harmless while the driver committed after almost every pass, because the buffer they used was usually fresh. When the commit budget made command buffers live longer, those paths met an open encoder and the game crashed.

**An encoder ended by any path must also forget what was bound on it.** The per-slot binding shadows (`MGLSlotShadow`, `MGLTexShadow`) describe the open encoder only; `forgetEndedEncoder` and `forgetBufferShadow` reset them.
- Incident: `newCommandBuffer` ended the render encoder without `forgetEndedEncoder`, and tessellation bound buffer slots directly on the render encoder without updating the slot shadow. Both left the shadow claiming bindings the encoder did not have, so later draws skipped binds they needed.

**Waiting clears must be applied, or deliberately left, by everything that touches their images.** A whole-target `glClear` is deferred and becomes the next pass's load action. Every blit, copy, dispatch and pass of MGL's own decides whether it reads or writes an image a clear is waiting for (`pendingClearTouches:`), and applies the clear first if so.
- Incidents: a whole `glClear` deferred while a compute encoder was open ran after the next dispatch; a clear after `glDrawBuffer` went into the old draw buffer's open pass; an attachment re-specified while its framebuffer's pass was open was cleared in its old storage; `glCopyImageSubData` ignored a deferred clear on a renderbuffer.

## 2. Build hygiene

**After `git checkout <rev> -- src`, a cherry-pick, a merge or a submodule library change, `touch src/*.c src/*.m` before rebuilding.**
- Why: the Makefile's dependency tracking has produced stale binaries after such operations (the exact cause was not pinned down), and `build/libmoogl.dylib` lists SPIRV-Cross archives as prerequisites but not glslang's (`submodules/glslang/build/glslang/*.a`), so a rebuilt glslang is not linked in.
- Incident: a stale `build/test_window` reported two failures that were not real; time went into chasing them.

**Generated sources are not checked in.** `src/gl_core.c`, `src/glm_dispatch.c`, `include/glm_dispatch.h` and `include/mgl.h` come from `tools/spec_parser` (`make generate`, which every build runs on demand). A fresh worktree needs them generated or copied.

## 3. Tests

**A test goes in the existing test file for the code that changed.** `tests/gpu/test_<area>.c`; never a new file for existing code. New files are for new source areas only.

**Every test is seen failing without its fix.** Build once with the fix reverted and watch the test fail; `docs/ai/testing.md` has the procedure. If a test cannot be made to fail, its comment says it is a guard and why.
- Incident: a review found that two block-binding tests passed for an incidental reason (the buffer at the new binding point still carried a dirty bit from its first `glBufferSubData`), so the bug they were written for was still open. Another review found three lifecycle tests and a window test that passed with their fix reverted.

**Run the full suite, not only the new test.**
- Incident: one test passed alone and failed in the suite, because it asserted that a new object's name was below an absolute bound, which holds only in a fresh process.

**Assert what the fix guarantees, not what the timing happened to give.** "Exactly N GPU waits" depends on whether the GPU finished first. Assert bytes, a counter that does not depend on completion timing, or an at-most bound.
- Incident: a GPU-timing assertion was flaky and was removed (commit `68d2172`).

**Aborts and memory errors are observed in a child process.** `mgl_run_in_child`, `mgl_open_work_child`, `mgl_metal_validation_env` (`tests/mgl_test.h`). A test that lets Metal abort in the main process ends the run.

**The suite passes plainly and under `MTL_DEBUG_LAYER=1`.** Validation reports buffer arguments shorter than the shader's struct, texture-type mismatches and missing bindings, which a plain run draws through. A sweep once found 15 such messages of 8 kinds while every test passed.

## 4. Review

**Have every non-trivial change reviewed by someone who did not write it, and review again after every round of fixes.**
- Incident: three successive review rounds each found regressions introduced by the previous round's fixes; in the last round, 14 of 17 findings were regressions.

**Tell reviewers how to work.** Reproduce each finding with a probe program (a small C file linked against `build/libmoogl.dylib` and the suite's `harness.o`) rather than by reading alone; label each finding as a regression or a long-standing gap; check what the change costs per draw; give the tree and commit range reviewed. A finding confirmed only by reading stays a claim; a probe turns it into a reproduction and, usually, the failing test the fix needs.

## 5. The conformance suite

**The Khronos CTS catches what unit tests and reviews miss.**
- Incident: a rework of cull-distance drawing passed 1,887 unit tests and two reviews and broke 74 `KHR-GL46.cull_distance` cases. The CTS shaders choose their outputs with macros, and the generated geometry stage was built from unpreprocessed source.
- Incident: keeping mip levels of a size the chain lacks removed an error that `glTexStorage*` relied on (too many levels for the size, GL 4.6 §8.19); the oversized storage call then reached Metal and aborted the process. `KHR-GL46.direct_state_access.textures_storage_errors` found it (commit `bba61f7`).

**After touching an area, run that area's CTS group** (`tools/cts/run-list.sh` with a few lines of the case list, or `make cts CTS_CASE='KHR-GL46.<group>.*'`; minutes), before a full run (about 45 minutes). Then copy the CTS shape that failed into the unit suite, as `tests/gpu/test_cts_findings.c` and the cull-distance tests do.

## 6. The specification

**Do not relax or special-case a GL error to make a test pass.** Read the error list of the command in the spec. Where the library deliberately departs from the letter of the spec, the check carries a comment citing the section and the reason, and the README's "Known limits" has an entry. `docs/ai/opengl-spec.md` has the method and the worked examples.
- Incident: `glUseProgram` accepted a program whose last link had failed, and a fix came to rely on it; tests had relied on `glGetUniformLocation` working after a failed link too. Both had to be refused as GL 4.6 §7.3 and §7.3.1 say.

## 7. Objects the driver makes for itself

Twins of a program (with a generated geometry stage for cull distances, or for wide lines), the merged program of a pipeline object, the copy a relink of an in-use program links on, and stand-in resources are internal objects.

**They are never reachable through application-visible names.**
- Incident: a cull twin took an ordinary program name. An application's `glDeleteProgram` of a stale, reused name freed it under the original, and the next culled draw segfaulted.

**They are built from what was LINKED**: the sources captured at link time, preprocessed, and the link-time state (transform-feedback varyings and mode, locations, block bindings).
- Incidents: a twin was built from the shader objects' current source and the pending transform-feedback varyings, so a shader recompiled after the link drew new code; a culling program whose outputs were chosen by `#if` drew nothing; after a failed relink, twins and merged programs lost the kept executable's block bindings.

**They hold no application objects.**
- Incident: a twin kept the application's deleted shader objects alive, so `glIsShader` stayed TRUE after delete and detach.

**They are safe when two contexts of a share group use the same object.** Make them per context, or under the share-group lock.
- Incident: cull twins were built, dropped and written per draw on a shared program with no lock.

## 8. Recurring bug classes

**A fact about a shared object stored per context.** Buffers, textures, programs, samplers and syncs are shared across a share group; a flag or gate about them that lives on one context is wrong for the others.
- Incident: the gate that lets draws skip CPU-read synchronisation was per context, but "a shader may write this buffer" is a fact about the buffer, so a second context skipped a needed wait. The fix keeps `cpu_lag_epoch` at `UINT64_MAX` in every context of a group of two or more (`include/glm_context.h`). Other instances: a relink, a block-binding change or a buffer-texture re-specification in one context not reaching another context that had the program or texture bound.

**"Same value" is not "nothing changed".** A no-op setter may skip the call only when neither the binding nor the bound object's contents changed.
- Incident: after no-op setters stopped dirtying state, re-binding the same buffer texture no longer refreshed it after its buffer was re-specified.

**A cache keyed on a buffer's contents needs a content serial bumped by every writer.** List the writers when adding one: direct and staged `glBufferSubData`, map/unmap/flush, `glCopyBufferSubData` done as a blit, GPU writes through SSBO, transform feedback and images, clears, and pack-buffer reads (`glReadPixels` and `glGetTexImage` into a buffer). `Buffer.data.version` (`include/glm_context.h`) is the existing serial; the restart-index scan cache in `src/primitive_expand.c` and the geometry path's index-list cache in `src/MGLRenderer.m` key on it.

**A conditional wait must enumerate every way the condition can become true again.**
- Incident: the texel-fetch barrier wait for RGB32 buffer textures (whose texture is a copy of the buffer) was made conditional, and was then skipped after `glBufferData` on a copied, writable buffer, when a stale binding named a recycled buffer name, and for writes through a resident bindless image handle.

**Stand-ins: a missing or short binding still draws.** An unbound sampler, image or block, or a block bound to a range shorter than it, gets a stand-in so the draw happens. GL leaves the results undefined (§6.4, §7.6.3); dropping the draw or letting Metal read out of bounds is worse. Anything the shader reads for that slot must be sent for stand-ins too.
- Incident: the per-slot texture-parameter block was sent only up to the last real sampler, so stand-ins above it read whatever Metal left there and showed random border colours. `MGL_TEST_POISON_TEX_PARAMS` exists to make that read deterministic in tests.
- Incident: a short storage block's stand-in was filled by a CPU copy at encode time and copied back at encoder end, losing writes across dispatches; it is now filled and copied back on the GPU in command order.

**Failed relink.** A program in use that fails to relink keeps its executable and state until it is unbound (§7.3); its link status is FALSE; it may not be made current again until a link succeeds. Queries differ per command: `glGetProgramResourceLocation` (so `glGetUniformLocation`) raises `GL_INVALID_OPERATION` on it, `glGetProgramResourceIndex` (so `glGetSubroutineIndex`) does not (§7.3.1, §7.10); a fix once got the second one wrong. State set for the next link, such as transform-feedback varyings, has no effect until that link (§11.1.2.1), so queries and draws use the last successful link's. Uniform values must not be reset before the link is known to succeed.
- Incident: a relink reset uniforms before the link succeeded, so a later failure lost the values; a program attached to an unbound pipeline lost its executable on a late link failure.

**Lifetimes across the GPU.** Completion handlers run after the context may be gone; a lock held across a GPU wait stalls every other thread of the share group; a resource that should be recycled per frame must actually go back to its pool.
- Incidents: a handler count that never dropped stalled context teardown for 2 seconds and let a recovery block reach a freed context; the share-group lock was held across a read-back wait; with vsync off, each frame that wrote FRONT leaked a window-sized texture until the process ran out of memory.

**Correctness fixes that land on the per-draw path.** Check every fix for per-draw cost.
- Incidents: once any RGB32 buffer texture had existed, every texel-fetch barrier waited for the GPU; indexed draws through the geometry path rebuilt a unique-vertex list on the CPU every draw (5.6 ms per million indices, now cached); indirect draws with primitive restart rescanned the whole element buffer every draw (7.7 ms on 32 MB, now cached per CPU write).

## 9. Design

**Write a spec before a non-trivial change**, implement from it, then review. `docs/ai/design/` has the specs of the performance pass; their form (goal, current code quoted by function, changes per function, what must still hold, tests in existing files, benchmark, conformance risks, order of work and stop conditions) worked.

**Prefer a design that removes a mechanism to one that adds a second.**
- Incident: cull distances had their own capture pass. Routing them through the existing geometry-shader path removed the pass and about 170 lines and fixed five findings at once. The shared mechanism then needed every rule of section 7.

**Nothing new on the per-draw path of an ordinary program** (no geometry shader, no cull distances, correctly sized blocks) without a benchmark showing its cost.

## 10. Measuring performance

**Count before guessing.** `MGLget(NULL, MGL_STAT_*, &v)` counts render passes, commits, GPU waits, buffer and texture binds, pipeline lookups and reuses, uniform uploads, direct and staged buffer writes. The first count of the game-shaped frame showed 239 render passes for 42 framebuffer switches, which no profile would have shown as one hot function. Add a counter when a suspicion has none (rule 2 of `CLAUDE.md`), and a benchmark scenario per suspicion.

**`sample` hangs in some environments.** Do not build a workflow on it.

**Quiet machine, interleaved rounds, medians.** Timings taken while a conformance run used the GPU were thrown away.

**Verify the A/B compares two libraries.** macOS removes `DYLD_*` variables from the environment of a script started through `/bin/bash`, so a variable set by the caller never reaches the benchmark.
- Incident: an early A/B compared a library with itself. The redo found that a change believed to be a gain was 8% slower per draw. `tools/perf/bench-ab.sh` sets the variable on the command line and checks which library loaded.

**Tune thresholds by measuring a range.**
- Incident: the commit budget (`MGL_COMMIT_WORK_BUDGET`) was first set to 512 draws; frame time rose about 31%. Measuring a range put it at 64.

## 11. Working with several agents

- **One working copy per agent.** `tools/new-worktree.sh <name>` makes a linked tree beside the main one on branch `wt/<name>`. Its submodule directories are links to the main tree's (the submodules are large and built once), marked skip-worktree so `git status` stays clean, and it gets copies of the generated sources. Never edit a submodule from a linked tree: every tree sees the change.
- **One machine lock for all trees.** Several trees building and testing at once spoil any timing taken meanwhile. `tools/perf/machine-lock.py` keeps one lock in the clone's common git directory: builds, tests and CTS runs take it `shared` (any number at once), a benchmark takes it `exclusive` (it waits for every shared holder, and blocks new ones while it waits). The kernel drops the lock when a holder dies.
- **Integrate by trial merge.** Merge into a scratch worktree, build and run the suite there (plain and under validation), then fast-forward the real branch.
- **Give each agent a disjoint set of files or functions** and name the ones that belong to someone else. `src/MGLRenderer.m` is one file but many owners; split it by function.
- **Cherry-pick commits one at a time.** Never a range mixed with single commits in one command: `git cherry-pick A..B C` means every commit reachable from `B` or `C` but not from `A`, which can pull in all of `C`'s history.
- **Briefs restate the hard rules.** A fresh agent has none of this context; it will otherwise create a new test file, skip validation, or benchmark under load.

## 12. Commits and installs

- One-sentence summary line, blank line, concise bullet list; no AI attribution lines; work in progress squashed so each unit of work is one commit. `git log` shows the house style.
- Never stage anything under `submodules/` unless deliberately moving a submodule pointer. Stage paths by name.
- Do not install a build into the directory a running application loads the library from: replacing a mapped library can kill the process, and you no longer know which build it ran.

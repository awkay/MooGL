# Design specs of the performance pass

These are the specs the performance work was implemented from, kept as examples of the form and as a record of the reasoning. Each was written before its implementation, against the tree of the time: line numbers, quoted code and some names are stale. **The code and its tests are the authority.** Find code by the function names a spec gives, not by its line numbers.

The form that worked: goal and why; what depends on what; the files it touches (and which belong to someone else); the current code quoted by function; the change per function; what must still hold; tests, in existing test files only; counters and benchmark scenarios; GL conformance risks; order of work and stop conditions. Write a new spec in the same form before a non-trivial change.

## Index

| Spec | Covers |
| --- | --- |
| `s0-stuck-buffer-dirty-bit.md` | Buffer dirty bits that were never cleared, so buffers were re-sent; a pool for storage orphaned by `glBufferData(NULL)`; `MGL_STAT_BUFFERS_MADE` |
| `s1-noop-state-setters.md` | State setters that set the value already held return early and mark nothing dirty; `glBlendColor` reaches Metal |
| `s2-uniform-lookup-outline.md` | An outline, not a verified spec: a per-program location table instead of searching uniforms on every `glUniform*`, and caching per-draw driver uniforms |
| `s3-pass-and-commit-lifecycle.md` | Counters and a single commit path; the commit budget at framebuffer switches; fences that ride on the command buffer; clears drawn into the open pass; pooled upload staging |
| `s4-ranged-direct-buffer-writes.md` | Per-buffer busy ranges, so `glBufferSubData` into bytes no pending GPU work touches is written directly instead of staged |
| `s5a-incremental-buffer-binding.md` | Per-slot buffer binding shadow: send only the vertex and fragment buffer slots that changed; uniform arena chunks |
| `s5b-incremental-texture-binding.md` | Per-slot texture and sampler shadow; realise each texture once per bind pass; skip units the program does not read |
| `s5c-cheap-pass-restart-and-pipeline-lookup.md` | Cheap pass restart: encoder-state shadow, reuse of the last pipeline when its inputs match, no full re-map after a pass ends |
| `s6-present-path.md` | Commit the frame before `nextDrawable`; `DontCare` load for a present blit that covers the whole drawable |
| `s7-stale-cpu-readers.md` | CPU readers (index scans, attribute conversion, pixel-unpack sources) that could read a buffer's CPU copy before pending GPU writes landed |
| `s8-cpu-writers-bypassing-the-write-guard.md` | CPU writers into buffer storage (queries into buffers, `glGetTexImage` into pack buffers, `glReadPixels`, uniform writes, unsynchronized maps) that bypassed the write guard |
| `s9-copy-buffer-sub-data-on-the-gpu.md` | `glCopyBufferSubData` recorded as a GPU blit in command order instead of waiting for the GPU |
| `b9-front-and-back-draws.md` | Draws under `GL_FRONT_AND_BACK` / `GL_LEFT` write both window buffers (GL 4.6 §17.4.1) |
| `w1-window-buffers.md` | What the window costs the GPU each frame: the back buffer after a swap (`MGL_SWAP_UNDEFINED`, invalidation and whole-window blits skip the copy of the frame shown), layer opacity, and why the present copy stays |
| `g1-store-actions.md` | Store actions decided at pass end: built, measured, removed (DontCare contents are undefined; no gain on M1 Pro); fixes to `glInvalidateFramebuffer`'s next-pass DontCare load (draw buffers vs attachments, the binding vs the open pass, MGL's own passes, new attachments; the window and the sub forms); image stores into attachments (pre-existing, unfixed) |
| `g3-keep-the-gbuffer-pass-open.md` | Killed, not built: keeping a G-buffer pass open across small unrelated passes (a second command buffer committed ahead). The game's frame, the `gbuffer_reentry*` measurements, why commits cost no GPU time, and the hazards that made it unsafe |
| `g4-image-atomics-ordering.md` | Written after the code: Metal misses image atomics in work only its hazard tracking orders (blits, and shader reads after fragment atomics); an event orders it. The stamp, the readers and copies that order, `glMemoryBarrier`, and lost signals through the renderer's promise list |
| `texture-wrapper-only-where-needed.md` | SPIRV-Cross's texture-parameter wrapper compiled only into stages whose sampled slots need it (a LOD bias, a border colour Metal cannot hold, a non-seamless cube map), as a selected macro of the function-variant table: the fence, the selection and its dirty bits, the tests, and the measured trade on tiny draws (`tools/perf/tiny-draw-probe/`) |
| `p1-relink-across-contexts.md` | A program relinked in one context while another draws with it: the twin becomes the program and the old struct lives until the contexts drawing with it bind again, flush or swap; every `Program` field marked @program, @link or @struct; locked reference counts; attach, detach and block bindings no longer rebuild Metal functions; what the variant lanes must do |

## What later changes superseded

Checked against the code at the time these docs were written; read the code before relying on any spec.

- **S3, commit budget.** The spec sets `MGL_COMMIT_WORK_BUDGET` to 512. Measured afterwards, 512 raised frame time about 31%; the code has 64 (`include/glm_context.h`).
- **S3, the encoder rule.** Not in any spec: every encoder on the live command buffer is now created through `idleCommandBuffer` and the wrappers built on it (`newBlitEncoder`, `newBlitEncoderLeavingClears`, `newPassEncoder:`, `newComputeEncoderLeavingClears`, `liveComputeEncoder`, `newRenderEncoder`), after raw encoders crashed the game once command buffers lived longer.
- **S0, the orphan pool.** The pool's shape differs from the spec (there is a byte cap, `MGL_BUFFER_POOL_BYTES`, but no `MGL_BUFFER_POOL_DEPTH`); read `src/MGLRenderer.m`.
- **S6, framebuffer-only.** The spec left `framebufferOnly` open ("LEAVE NO"); the code now sets `_layer.framebufferOnly = YES`, with a comment saying why it is safe.
- **S6, the present path.** Reworked after the spec: a swap turns BACK into FRONT and takes a spare texture for the next BACK (`turnBackToFront:queued:`) instead of copying; a vsync swap paces the next frame with a GPU event wait (`_shownEvent`) instead of a CPU wait; with vsync off, frames go to a present queue that shows the newest. See `docs/ai/metal-notes.md`, "Presentation".
- **S7, the CPU-read gate.** The spec's gate is per context. Review found that "a shader may write this buffer" is a fact about a shared object, so the gate (`cpu_lag_epoch`) stays at `UINT64_MAX` in every context of a share group of two or more (`include/glm_context.h`).
- **S2** is an outline; what was built is the location table and cached driver uniforms described in `docs/optimizations.md`.

## Not covered by any spec here

These came after, from review findings and conformance runs; their record is the commit messages (`git log d1c2f82^..`), `docs/ai/lessons-learned.md`, and the tests.

- Cull distances drawn through the geometry-shader path with a generated pass-through geometry stage (`src/cull_distance.c`), including restart, instancing, `gl_DrawID` and transform feedback, and the rules for MGL's internal programs (no application names, built from what was linked, per context or under the share-group lock).
- Stand-ins for unbound or short blocks, samplers and images, and sending texture parameters for stand-in slots.
- The failed-relink rules of GL 4.6 §7.3 for programs, pipeline merges and twins.
- Texture levels of a size the mip chain lacks, and the `glTexStorage*` level-count error (§8.19) that depends on it.
- RGB32 buffer textures following their buffer, and when the texel-fetch barrier waits.
- Primitive restart in list and indirect draws; the restart-scan and geometry index-list caches keyed on `Buffer.data.version`.
- In-place sub-uploads into compressed and packed depth-stencil textures.

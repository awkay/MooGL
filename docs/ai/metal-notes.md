# Metal practices in this backend

What the Metal backend (`src/MGLRenderer.m`, with `src/MGLBlit.m`, `src/MGLScratchBuffer.m`) does, where, and why. Find code by the function names given; line numbers drift. The design specs in `docs/ai/design/` (S3, S5a to S5c, S6) explain the reasoning in more depth, but the code is the authority.

Apple's "Metal Best Practices Guide" (https://developer.apple.com/library/archive/documentation/3DDrawing/Conceptual/MTLBestPracticesGuide/) covers several of these topics: persistent objects, command buffers per frame, render-pass count, load and store actions, holding drawables briefly, frame pacing, and validation. It is an archived document; treat it as background, and this code and its measurements as the authority here.

## Command buffers

**Few command buffers per frame, committed early enough that the GPU is not idle.**
- Where: `mglBindFramebuffer` in `src/framebuffers.c` commits through `mtlCommitWork` at a framebuffer switch once `ctx->work_since_commit` reaches `MGL_COMMIT_WORK_BUDGET` (64, `include/glm_context.h`). Every commit of the current buffer goes through `commitCurrentCommandBuffer` / `commitCommandBufferWithAGXRecovery:`, which seal fences, recycle scratch memory and count `MGL_STAT_COMMITS`.
- Why: one commit per pass cost CPU per commit and left the GPU gaps; committing only at the end of the frame delays the GPU's start. 512 draws raised frame time about 31%; a measured range put the budget at 64. Re-measure before changing it (`docs/ai/benchmarking.md`).
- Related: `glFenceSync` neither ends the pass nor commits (the fence rides on the command buffer and is signalled when it is committed); polling a fence with `glClientWaitSync(s, 0, 0)` flushes at most once per fence; a flush with nothing recorded commits nothing.

**The live command buffer is replaced, never reused, once committed.** `liveCommandBuffer` returns `_currentCommandBuffer`, or a fresh one from the queue when the current one is committed. A committed buffer takes no more encoders; Metal asserts.

## Encoders

**One encoder at a time per command buffer, created only through the wrappers.**
- Where: `idleCommandBuffer` ends the open compute and render encoders and returns `liveCommandBuffer`. `newBlitEncoder` (applies waiting clears first), `newBlitEncoderLeavingClears`, `newPassEncoder:` (a render pass of MGL's own), `newComputeEncoderLeavingClears`, `liveComputeEncoder` (the compute encoder kept open across dispatches) and `newRenderEncoder` (the GL draw pass) all go through it. Anything else encoded on the live buffer, such as `encodeSignalEvent:` or a resource-state encoder, is made on `[self idleCommandBuffer]`.
- Why: Metal aborts the process when a second encoder is made while one is encoding. Raw encoders crashed the game once command buffers lived longer.

**When an encoder ends, what was bound on it is forgotten.** `endRenderEncoding` calls `forgetEndedEncoder`; the binding shadows (below) describe only the open encoder. Any path that ends an encoder, or binds on it directly, must keep the shadows true.

## Render passes and load/store actions

**Load actions say what the pass needs, nothing more.**
- `MTLLoadActionClear` for a whole-attachment clear that was deferred: `glClear` of a whole target records the clear, and the next pass on that framebuffer opens with it (`newRenderEncoder`). No separate clear pass.
- `MTLLoadActionDontCare` when the attachment's contents are not needed: after `glInvalidateFramebuffer` (`_invalidFbo`, `_invalidMask` in `newRenderEncoder`), for a present or blit pass that overwrites the whole destination (`shaderBlitFrom:...`, `whole ? MTLLoadActionDontCare : MTLLoadActionLoad`), and for a scratch depth attachment.
- `MTLLoadActionLoad` otherwise.
- Store actions are `MTLStoreActionStore`, or a multisample resolve; the scratch depth attachment stores `DontCare`.
- Why: loading or storing a tile memory attachment costs bandwidth on Apple GPUs. A wrong `DontCare` is a correctness bug (garbage pixels), so use it only where every pixel is overwritten or GL says the contents are undefined.

**Clears are drawn into the open pass rather than given passes of their own.** A scissored, masked or mid-pass clear is drawn into the current pass (`drawScissoredClear:`, `applyPendingClearsKeepingPass:`); a clear pass stays open for the draws after it. Blits that touch no image a clear is waiting for go ahead of the clear (`newBlitEncoderLeavingClears`, `pendingClearTouches:`).
- Why: each pass is a load and store of every attachment. The game-shaped benchmark frame went from 239 render passes to 42.
- Count: `MGL_STAT_RENDER_PASSES`, `MGL_STAT_CLEAR_PASSES`.

## Waiting for the GPU

**Avoid `waitUntilCompleted` on the GL thread, and count every wait.** Every site in `src/MGLRenderer.m` that waits on the GL thread increments `ctx->stats.gpu_waits` first, so `MGL_STAT_GPU_WAITS` shows a new wait in a benchmark at once.
- Why: a wait stalls the application's thread until the GPU drains, which serialises CPU and GPU.
- Use instead: events (`encodeSignalEvent:` / `encodeWaitForEvent:`) to order work across command buffers and queues; busy ranges so CPU writes go directly into bytes no pending GPU work touches (`src/buffers.c`, `MGL_STAT_DIRECT_BUFFER_WRITES`); and a GPU blit in command order when the bytes are in use (`MGL_STAT_STAGED_BUFFER_WRITES`, `glCopyBufferSubData` as a blit).
- A conditional wait must list every way its condition can become true again (see `docs/ai/lessons-learned.md`, section 8).

## Sending state and bindings

**Set encoder state only when it changes.** `updateCurrentRenderEncoder` keeps a render-state shadow (`MGLRenderStateShadow`, `_rs`) and sends depth-stencil state, viewports, scissors, cull mode and the rest only when they differ from what this encoder was last sent. `forgetRenderStateShadow` resets it. Count: `MGL_STAT_ENCODER_STATE_SETS`.

**Reuse the pipeline when its inputs match.** `reuseLastPipeline:layout:` compares the program and its link serial, the attachment formats, blend state and vertex layout with the last lookup's, and keeps the pipeline without building a descriptor. Count: `MGL_STAT_PIPELINE_REUSES` against `MGL_STAT_PIPELINE_LOOKUPS`.

**Bind only what changed, per slot.** `sendBuffer:offset:stage:index:`, `sendTexture:stage:index:`, `sendSampler:stage:index:` and `sendTexParams:length:stage:` compare against per-slot shadows (`MGLSlotShadow`, `MGLTexShadow`) and skip identical sends. The shadows hold raw object pointers; they are valid only because they are reset whenever a new render encoder is made, and because samplers sent on an encoder are kept alive for it (`_encoderSamplers`). Counts: `MGL_STAT_BUFFER_SETS`, `MGL_STAT_BUFFER_OFFSET_SETS`, `MGL_STAT_TEXTURE_SETS`.

**Past 16 sampled textures a stage reads them through one argument buffer, a slot per sampler it reads.** Metal binds 16 samplers to a stage, so `spirvToMetal` puts a stage that samples more into a table (`tex_table`, `MGL_TEX_TABLE_SET`, buffer slot 0, ids from `MGL_TEX_TABLE_FIRST_ID`), in the order SPIRV-Cross lists the samplers `main` reaches, and `bindTexturesForStage:` fills it with `gpuResourceID`s. A sampler the stage declares but never reads (or reads only in a function `main` never calls) has no slot: its `msl_index` is -1 (`table_var`). It used to take the slot of its SPIR-V binding, usually 0, so binding its unit overwrote the texture of the table's first sampler. Viewpoint's far shell declares eleven such samplers and drew its atlas page 0 from another texture (`program_uniform.a_sampler_no_called_function_reads_takes_no_texture_table_slot`).

**Small data goes inline or into arena scratch tied to the live command buffer.** Uniform tables, texture parameters and other small per-draw data go through `setVertexBytes:` / `setFragmentBytes:`, or into `arenaTake:buffer:offset:`, which carves 16-byte-aligned pieces out of a chunk from `_scratchPool` (`bufferOfLength:forCommandBuffer:`). The chunk returns to the pool when the command buffer it was taken for completes, so it must be taken for the live, uncommitted buffer; `arenaTake` asks `liveCommandBuffer` for one when the current buffer is already committed. Count: `MGL_STAT_UNIFORM_CHUNKS`.

**Persistent objects are made once and cached.** Pipelines, depth-stencil states and samplers are looked up by key and reused; buffers orphaned by `glBufferData(NULL)` come from a pool. Counts: `MGL_STAT_PIPELINES_BUILT`, `MGL_STAT_SAMPLERS_BUILT`, `MGL_STAT_BUFFERS_MADE`.

## Presentation

All in `mtlSwapBuffers:` and the functions it calls.

- **Commit before `nextDrawable`.** On a vsync swap, the frame's command buffer is committed (`flushCommandBuffer: false`) before the swap asks the layer for a drawable, which can block. The present blit and `presentDrawable:` follow on a command buffer of their own on the same queue, so they still run after the frame. Why: if the frame is still uncommitted while `nextDrawable` blocks, the GPU has nothing to do.
- **Hold the drawable briefly.** The drawable is taken at the swap, used for one blit and the present, and dropped (`_drawable = nil`).
- **`framebufferOnly = YES`** on the `CAMetalLayer` (layer setup). The drawable is only ever the colour attachment of a render pass (the swap's shader blit and the present queue's draw); nothing samples, reads, copies or views it. Before changing what touches the drawable, check this still holds.
- **Swap by exchanging textures, not copying.** On a swap, BACK's texture becomes FRONT and a spare texture becomes the next BACK (`swapFrame:`, `turnBackToFront:queued:`). The new BACK copies the shown frame back only if the application reads or partly draws over it before clearing it, which GL allows (count: `MGL_STAT_BACK_BUFFER_RESTORES`).
- **Pace a vsync'd swap with an event, not a CPU wait.** After presenting, the swap encodes `encodeSignalEvent: _shownEvent` behind the present, and the next frame's command buffer begins with `encodeWaitForEvent: _shownEvent`. The GPU waits; the CPU does not. Why: a GPU-bound next frame overlapping the copy to the drawable made it miss the vsync.
- **Vsync off: newest frame wins.** With swap interval 0, `queueFrame:turnBack:` commits the frame with an event signal and hands it to a serial present queue (`handFrameToPresent:flip:`, `presentPending`), which waits for the event on the GPU and shows the newest frame; frames the screen had no time for go back to the pool. Waiting for a drawable on the GL thread would pace the application to the display even with vsync off.
- **Resources recycled per frame must return to their pool.** With vsync off, a frame that wrote FRONT once leaked a window-sized texture per frame until the process ran out of memory.

## Lifetimes

**Completion handlers must not touch a destroyed context.** `commitCommandBufferWithAGXRecovery:` increments `_handlersInFlight` before adding a completed handler and releases it exactly once, in the handler or on a failed commit. The handler reads the context through an atomic load of `blockSelf->ctx` and skips when it is NULL. `contextGone` waits up to two seconds for the count to reach zero, then sets `ctx` to NULL under `@synchronized (self)`. Keep this shape for any new handler: no captured `GLMContext`, no lock held across a GPU wait.

**Retained references keep encoded resources alive.** Command buffers come from `[_commandQueue commandBuffer]`, which retains every resource encoded on them until completion; the binding shadows rely on this. Do not switch to `commandBufferWithUnretainedReferences` without revisiting them.

## Validation

**Run the suite under Metal API validation:** `MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=assert build/mgl_tests`. With `MTL_DEBUG_LAYER_ERROR_MODE=nslog` the run continues and prints each message before the line of the test that caused it, which suits a survey; under `lldb`, `br set -n MTLReportFailure` stops at the first one.

It catches what plain runs draw through silently, for example:
- a buffer argument shorter than the shader's struct ("has space for 12 bytes, but argument has a length(16)": a trailing `vec3` is 16 bytes in MSL);
- a texture of the wrong type or pixel format for the shader's argument;
- a missing buffer binding the function declares;
- texture views made from a texture without `MTLTextureUsagePixelFormatView`;
- `generateMipmapsForTexture:` on a depth format;
- render-target misuse such as writing `render_target_array_index` with a `renderTargetArrayLength` of 0, or a clear depth outside [0, 1].

A second encoder while one is open, or an encoder on a committed buffer, aborts with or without validation.

Tests that need validation on run their body in a child with `mgl_run_in_child(name, mgl_metal_validation_env)` (`tests/mgl_test.h`).

## Memory in long runs

A long conformance run accumulates GPU memory. The `KHR-GL46.texture_cube_map_array` group exhausts it when run at the end of the full list, so it is run as a separate list (`docs/ai/conformance.md`). If a long run dies partway with allocation failures, rerun the remaining cases in a fresh process before suspecting the driver.

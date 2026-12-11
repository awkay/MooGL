> Design note written before implementation, during the performance pass that ended at commit `bba61f7`. Line numbers and quoted code are those of the tree at the time.
> The code and its tests are the authority now; `README.md` in this directory says what later changes superseded.

# S6 — Present path (vsync swap ordering + present-blit load action)

STATUS: PARTIAL. Sections 1 and 2 are anchored against the current code (re-read 2026-12-09).
Section 3 (framebufferOnly), the test file and the bench scenario are NOT yet traced — see "Open".
Repo is read-only for the spec author; implementer edits only src/MGLRenderer.m.

## 1. Commit the frame before nextDrawable (vsync path)

Current flow, `-mtlSwapBuffers:` in src/MGLRenderer.m (~14808-14953):
- 14810 `applyPendingClears`; 14824 `processGLState: false`; 14826 `endRenderEncoding`.
- 14829-14831: vsync-off path (`swap_interval == 0 && !present_on_flush && _lastDefaultTarget && _layer`) calls `queueFrameForPresent` (14606), which commits the frame via `handFrameToPresent:` (14703-14708, `commitCommandBufferWithAGXRecovery`) BEFORE any drawable is taken. Leave it unchanged.
- vsync path: 14838-14842 `if (_drawable == NULL) { [self syncLayerSize]; _drawable = [_layer nextDrawable]; }`. The frame's command buffer is still uncommitted at this point, so if nextDrawable blocks, the GPU has nothing to do.
- 14908-14917: flip blit `shaderBlitFrom:_lastDefaultTarget … to:_drawable.texture` with `_blitFlipY = true`. 14921 `presentDrawable:`. 14942 `commitCommandBufferWithAGXRecovery:`. 14950-14952: `_drawable = nil; [self syncLayerSize]; [self newCommandBuffer];`.

Change: immediately after `endRenderEncoding` (14826) and the vsync-off early return, before `dispatch_sync(_presentQueue…)` / nextDrawable, submit the frame's work:
```objc
// the frame's work goes to the GPU before waiting for a drawable
if (_currentCommandBuffer && _currentCommandBuffer.status < MTLCommandBufferStatusCommitted)
    [self flushCommandBuffer: false];   // 13928: ends encoders, recycles scratch, commits via commitCommandBufferWithAGXRecovery
```
Reuse `flushCommandBuffer:` (13928). Do not call `[_currentCommandBuffer commit]` directly: flushCommandBuffer also does `flushGeometryBatch`, `_scratchPool recycleWhenComplete:` and the AGX completion handler (`mglNoteIdleEpoch`).
After that, the existing code at 14873-14882 (`status >= Committed → [self newCommandBuffer]`) already opens a fresh buffer for the blit+present. That second buffer carries only the flip blit (`shaderBlitFrom` calls `liveCommandBuffer`, 8328) and `presentDrawable:`. Same queue, so it runs after the frame; no event or fence is needed. This mirrors the vsync-off path, which uses `encodeSignalEvent` only because it presents from another queue.
Check: `flushCommandBuffer:false` must not wait (it does not; `finish` is false) and must not drop `_lastDefaultTarget`.

## 2. DontCare load for a present blit that covers the whole drawable

`shaderBlitFrom:rect:to:origin:size:linear:` (8263), render pass at 8333-8337:
```objc
pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
```
Change to:
```objc
bool whole = dstOrigin.x == 0 && dstOrigin.y == 0 &&
             dstSize.width >= dst.width && dstSize.height >= dst.height;
pass.colorAttachments[0].loadAction = whole ? MTLLoadActionDontCare : MTLLoadActionLoad;
```
This is valid because the pass sets no scissor and draws one full-viewport triangle (8346-8380), so every pixel of the destination is written. The swap call (14913-14916) and `queueFrameForPresent` (14686-14689) pass origin 0 and the full destination size. Every other shaderBlit caller (glBlitFramebuffer, format copies) gets the same benefit whenever it covers the whole destination.
Risk: if a blend or write mask were ever set on `_blitPipelines` this would be wrong. Verify the blit pipeline descriptor (~8300-8313) has blending off and writeMask = All.

## 3. framebufferOnly — OPEN, not traced
`MGLRenderer.m:17983` `_layer.framebufferOnly = NO;`. Before changing it, trace every reader and writer of `_drawable.texture` / `d.texture`: readSourceTexture for GL_FRONT/GL_BACK, glCopyTex*, glBlitFramebuffer from FB 0, screenshot/FSR paths (src/fsr2), and presentPending (14784, render-target write only). Until that trace is done: LEAVE NO.

## Behaviour that must not change
Front and back contents after a swap; glReadPixels of GL_FRONT and GL_BACK after a swap; a resize during a frame (`syncLayerSize` before nextDrawable); a swap with no draws (the commit of an empty buffer is harmless); single-buffered (`swap_interval==0` path, untouched); headless/offscreen (`isHeadless` early return at 14813, untouched); present_on_flush.

## Open (not done)
- The existing test file for the swap/present code: identify it under tests/ (one existing file only, never a new one). Tests to add there: (a) after the swap, the frame's command buffer is committed before the drawable request (hook or counter); (b) GL_FRONT readback equals the frame drawn; (c) a whole-target blit uses DontCare and a partial one uses Load.
- Bench: read tests/bench/mgl_bench.c for a scenario with swap interval 1. If there is none, add one that presents N frames at interval 1 and reports frame time and GPU idle (gpuStartTime - previous gpuEndTime).

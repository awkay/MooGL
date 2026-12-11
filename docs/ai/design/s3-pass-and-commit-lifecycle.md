> Design note written before implementation, during the performance pass that ended at commit `bba61f7`. Line numbers and quoted code are those of the tree at the time.
> The code and its tests are the authority now; `README.md` in this directory says what later changes superseded.

# S3 — Render-pass and command-buffer lifecycle: commits, fences, clears, upload staging

Depends on: nothing. S0, S1, S5 and S6 may land first; where they touch the same function, apply this on top and follow the stop conditions at the end.
Touches: `src/MGLRenderer.m`, `src/framebuffers.c` (`mglBindFramebuffer`), `src/fence.c` (`mglClientWaitSync`, `mglGetSynciv`), `include/glm_context.h`, `include/MGLContext.h`, `src/glm_context.c` (`MGLget`), `tests/bench/mgl_bench.c`, `tests/bench/bench_passes.c`, and the test files named in each step.
Line numbers drift because other people are editing. Find code by function name and the quoted text, never by line number.

Implement in the order of the steps. Each step builds, passes its tests, and is committed on its own.

| Step | What | Win for the game frame |
|---|---|---|
| 1 | Counters, and one helper that every commit of the current command buffer goes through | Measurement only |
| 2 | Commit at a framebuffer switch only after 512 draws/dispatches, not after 16 "epochs" | ~30–40 commits/frame → ~3–6 |
| 3 | `glFenceSync` neither ends the pass nor commits; `glClientWaitSync(s,0,0)` flushes at most once per fence | −1 commit and −1 empty pass per fence; polls cost nothing |
| 4 | Clears: a clear is drawn into the open pass, a clear pass stays open for the draws after it, and buffer or unrelated-texture blits no longer force a waiting clear into a pass of its own | −1 to −2 passes per mid-pass clear, −1 pass per "clear, then upload or stream write, then draw" |
| 5 | `uploadTexRegion` staging comes from the scratch pool, not `newBufferWithLength` | CPU: one MTLBuffer alloc+free fewer per glTexSubImage |

Dropped from the brief, and why:
- **Occlusion-query reads (item 4 of the brief).** Only occlusion targets flush and wait (`src/query.c`, the two `mtlFlush(ctx, true)` calls guarded by `isOcclusionTarget(q->target)`). The game uses only timer/timestamp queries (recipe §6), which take the CPU clock. Not the game's case; out of scope. The pre-existing correctness bug stays recorded: `GL_QUERY_RESULT_AVAILABLE` reports true from `mglEndQueryIndexed` on, before the GPU is done.
- **Readback staging in `beginReadPixels` (half of item 5).** The staging buffer must outlive its command buffer: `endReadPixels` reads it on the CPU, often a frame later, and `mtlReadPixelsEnd` with `pixelBytes == NULL` drops it while the GPU may still write it. The scratch pool returns a buffer when its command buffer completes, which would hand it out again before the CPU has read it. A correct pool needs a two-owner release (GPU done *and* MGLReadback released). That is 4 allocations of ≤74 KB per frame, so not worth the risk.
- **Upload between draws without ending the pass (item 6).** Correct only with per-texture "used in the current command buffer" stamps at every binding site: ~18 texture-bind sites, 9 attachment sites, image units, compute, blit sources and destinations, texture views sharing storage, and buffer textures. Missing one breaks GL's rule that draws issued before the upload see the old texels. In the game, uploads happen right after a bind+clear with no pass open (recipe step 0; `game_frame`'s `upload_pass`), so no pass is split there. Step 4 removes the clear pass that used to follow. The pass restart that `tex_sub_image` measures belongs to S5 (cheap pass restart).

---

## Step 1 — counters and a single commit path (no behaviour change)

### 1a. New counters

- `include/MGLContext.h`: append two entries at the end of the stat enum, after whatever is last now (today `MGL_STAT_BUFFERS_MADE`), and add the missing comma:
  ```c
      MGL_STAT_COMMITS,               // command buffers committed from the GL thread
      MGL_STAT_CLEAR_PASSES           // render passes opened to carry out a clear
  ```
- `include/glm_context.h`, the `stats` struct: add `GLuint commits;` and `GLuint clear_passes;` at the end.
- `src/glm_context.c`, the `MGLget` switch: add `case MGL_STAT_COMMITS: *data = ctx->stats.commits; break;` and `case MGL_STAT_CLEAR_PASSES: *data = ctx->stats.clear_passes; break;`.
- `tests/bench/mgl_bench.c`: add `{ MGL_STAT_COMMITS, "commits" }` and `{ MGL_STAT_CLEAR_PASSES, "clear_passes" }` to `kStats`, and raise `#define NSTATS` by 2.

### 1b. `src/MGLRenderer.m`: ivars

In the `@implementation MGLRenderer` ivar block, next to `id<MTLSharedEvent> _currentEvent;`:
```objc
    uint64_t _pendingSignalValue;   // highest fence value to signal when the current command buffer is committed
    uint64_t _sealCount;            // how many current command buffers have been sealed (committed)
```

### 1c. `src/MGLRenderer.m`: two helpers

Insert them immediately before `- (void)commitCommandBufferWithAGXRecovery:(id<MTLCommandBuffer>)commandBuffer`:

```objc
// What has to ride on the current command buffer before it goes to the GPU:
// the fences recorded on it. Runs once per command buffer, just before its
// commit. Metal takes no signal while an encoder is open.
- (void) sealCurrentCommandBuffer
{
    id<MTLCommandBuffer> cb = _currentCommandBuffer;

    if (cb == nil || cb.status != MTLCommandBufferStatusNotEnqueued)
        return;

    [self endComputeEncoding];
    [self endRenderEncoding];

    if (_pendingSignalValue && _currentEvent)
        [cb encodeSignalEvent: _currentEvent value: _pendingSignalValue];

    _pendingSignalValue = 0;
    _sealCount++;
}

// Every commit of the current command buffer outside flushCommandBuffer goes
// through here: fences sealed, scratch tied to it, counted, AGX handler added.
- (void) commitCurrentCommandBuffer
{
    id<MTLCommandBuffer> cb = _currentCommandBuffer;

    if (cb == nil || cb.status != MTLCommandBufferStatusNotEnqueued)
        return;

    [_scratchPool recycleWhenComplete: cb];
    [self commitCommandBufferWithAGXRecovery: cb];
}
```

`recycleWhenComplete:` is idempotent: a second call finds `_inFlight` empty and returns.

### 1d. `commitCommandBufferWithAGXRecovery:`

- Right after the opening `if (!commandBuffer) { ... return; }`, add:
  ```objc
  // a fence recorded on the current command buffer rides on it
  if (commandBuffer == _currentCommandBuffer)
      [self sealCurrentCommandBuffer];
  ```
- Immediately before `[commandBuffer commit];` (inside the `@try`), add `ctx->stats.commits++;`.

### 1e. Raw commits of the current command buffer

Each raw `[_currentCommandBuffer commit]` becomes `[self commitCurrentCommandBuffer]`. These are the call sites, by function:
- `- (bool) newCommandBuffer`: the outgoing-commit block that begins `if (_currentCommandBuffer && _currentCommandBuffer.status == MTLCommandBufferStatusNotEnqueued && _currentCommandBuffer.error == nil)`. Replace both `[_scratchPool recycleWhenComplete: _currentCommandBuffer];` and the `@try { [_currentCommandBuffer commit]; } @catch ...` with `[self commitCurrentCommandBuffer];`. Keep the `mglDebugCompute()` log.
- `-(void) mtlSwapBuffers:`: the three error-path `[_currentCommandBuffer commit];` calls ("Failed to obtain any drawable", "Metal layer is NULL", and the one in the `@catch` of the presentation failure).
- `- (bool) readDepthStencil:...`, `- (void) readCompressed:...`, `-(void) mtlGetTexImage:...`: each has `[_currentCommandBuffer commit]; [_currentCommandBuffer waitUntilCompleted];`. Make them:
  ```objc
  [self commitCurrentCommandBuffer];
  if (_currentCommandBuffer.status < MTLCommandBufferStatusCompleted)
      ctx->stats.gpu_waits++;
  [_currentCommandBuffer waitUntilCompleted];
  ```
- `- (void)cleanupCommandBuffer` is an error path, so keep its raw commit. Insert `[self sealCurrentCommandBuffer]; ctx->stats.commits++;` immediately before `[_currentCommandBuffer commit];`.

Check: afterwards `grep -n "_currentCommandBuffer commit\]" src/MGLRenderer.m` lists only `cleanupCommandBuffer`.

### 1f. Count the other commits and the uncounted GPU waits

- Commits of a command buffer of their own: add `ctx->stats.commits++;` before the `commit` in `createMTLTextureFromGLTexture:` (the `emergencyCommandBuffer`), `remake:atomic:formatViews:`, `zeroNewTexture:`, `uploadDepthStencil:...`, and `commitUpload:`. Do **not** count `presentPending`: it runs on the present queue's thread.
- Waits: put `if (X.status < MTLCommandBufferStatusCompleted) ctx->stats.gpu_waits++;` before each uncounted `[X waitUntilCompleted]`. These are in `createMTLTextureFromGLTexture:` (emergency), `remake:atomic:formatViews:`, `uploadDepthStencil:...`, `tessellateOnCPU:` (`_tessGenInFlight`), and `cleanupCommandBufferWaiting:` (`spent`). `readDepthStencil`, `readCompressed` and `mtlGetTexImage` are covered in 1e.
- `static void waitForOtherUploads(id<MTLCommandQueue> queue)` cannot see `ctx`. Change it to return `NSUInteger`, the number of command buffers in `wait` whose status was `< MTLCommandBufferStatusCompleted` before the wait, and return 0 on the early return. At its only caller, write `ctx->stats.gpu_waits += (GLuint)waitForOtherUploads(_commandQueue);`.

### Step 1 tests (`tests/gpu/test_perf.c`; model on `GPU_TEST(perf, clears_join_the_next_draws_pass)`, helpers `stat()`, `pixel()`, `mgl_fullscreen_quad`, `mgl_build_program`)

1. `GPU_TEST(perf, a_flush_after_drawing_commits_once)`
   - `glFinish()`. Read `c0 = stat(MGL_STAT_COMMITS)`.
   - 5 draws on one target, `glFlush()`. Assert `stat(MGL_STAT_COMMITS) - c0 == 1`.
   - A second `glFlush()` with nothing recorded. Assert the count rose by 0 more.

Run: the whole `perf`, `sync`, `framebuffer`, `shared_contexts`, `texture`, `readback` and `frame` suites. No existing result may change.

---

## Step 2 — commit at a framebuffer switch only after real work

### Policy and why

Today `mglBindFramebuffer` calls `mtlFlush(ctx, false)` when `ctx->gpu_epoch - ctx->switch_flush_epoch >= 16`. `gpu_epoch` goes up on every draw, every `liveCommandBuffer` call (once per new encoder, blit or staged write) and every dispatch, so nearly every one of the ~42 switches commits. `mtlFlush` also runs `flushCommandBuffer:`'s `processGLState: false`, which can open an empty pass on the framebuffer being left.

New policy:
- The current command buffer is committed at glFlush, glFinish, swap, the waits that already commit (readbacks, CPU reads of GPU-written buffers), the first poll of an unsent fence (step 3), and **at a framebuffer switch once ≥ `MGL_COMMIT_WORK_BUDGET` = 512 draws and dispatches have been recorded since the last commit**.
- The switch commit is lean: it ends the encoders and commits. It applies no clear, runs no `processGLState`, and opens no pass.

Justification:
- Apple's Metal guidance is to submit as few command buffers per frame as keeps the GPU busy, typically one or two. Each commit costs CPU time (a completion handler, a new command buffer, re-acquiring resources) and leaves a GPU gap between buffers.
- With 1,100–1,800 draws a frame, a 512 budget gives 2–3 commits at switches, plus the one at swap or flush. The first one goes out about a third of the way into the frame, so CPU and GPU still overlap within the frame and across frames.
- **Offscreen apps that never swap:** the commit points are the same as today except "after 16 epochs". An app that switches framebuffers, flushes, finishes, reads back or polls a fence still commits at least every 512 draws. Command-buffer size and the scratch memory tied to it (`bufferOfLength:forCommandBuffer:` returns on completion) are bounded by ~512 draws' worth. Today's code has the same gap: an app drawing to one framebuffer forever without any of these never commits. That is not a regression, and it is listed as a residual risk.
- Peak scratch memory in flight rises by at most one command buffer's worth (≤512 draws), because buffers come back per command buffer rather than per pass.

### 2a. `include/glm_context.h`

Replace
```c
    // gpu_epoch when leaving a framebuffer last sent the work to the GPU
    uint64_t    switch_flush_epoch;
```
with
```c
    // draws and dispatches recorded since the current command buffer was last
    // committed; a framebuffer switch commits once this reaches MGL_COMMIT_WORK_BUDGET
    uint32_t    work_since_commit;
```
Above `typedef struct GLMContextRec` (or next to the other `#define`s before it), add:
```c
// Work recorded before a framebuffer switch sends it to the GPU: a few command
// buffers a frame, not one per pass
#define MGL_COMMIT_WORK_BUDGET 512
```
In the `mtl_funcs` struct, after `void (*mtlApplyPendingClears)(GLMContext glm_ctx);`, add:
```c
    void (*mtlCommitWork)(GLMContext glm_ctx);
```
Then `grep -rn switch_flush_epoch src include`. The only other user is `framebuffers.c` (2b). Remove any other you find.

### 2b. `src/framebuffers.c`, `mglBindFramebuffer`

Current:
```c
        mglApplyClearsFor(ctx, ctx->state.framebuffer);

        // A framebuffer left after real drawing goes to the GPU now, as a
        // glFlush would, so the GPU works on it while the next is built.
        // Otherwise a frame of many passes only starts at the swap.
        if (ctx->gpu_epoch - ctx->switch_flush_epoch >= 16 && ctx->mtl_funcs.mtlFlush)
        {
            ctx->mtl_funcs.mtlFlush(ctx, false);
            ctx->switch_flush_epoch = ctx->gpu_epoch;
        }
```
New:
```c
        mglApplyClearsFor(ctx, ctx->state.framebuffer);

        // Enough recorded work goes to the GPU at a framebuffer boundary, so it
        // starts on the frame early. Fewer, larger command buffers: one per
        // switch cost a commit each and left the GPU gaps between them.
        if (ctx->work_since_commit >= MGL_COMMIT_WORK_BUDGET && ctx->mtl_funcs.mtlCommitWork)
            ctx->mtl_funcs.mtlCommitWork(ctx);
```

### 2c. `src/MGLRenderer.m`

- Count the work. In `- (bool) processGLState: (bool) draw_command`, inside the opening `if (draw_command) { ... ctx->gpu_epoch++; ... }`, add `ctx->work_since_commit++;` after `ctx->gpu_epoch++;`. Do the same next to `ctx->gpu_epoch++;` in `-(void)mtlDispatchCompute:groupsX:...` and in the indirect dispatch method, which starts `Buffer *buf = glm_ctx->state.buffers[_DISPATCH_INDIRECT_BUFFER];`. Do **not** add it in `liveCommandBuffer`.
- Reset it. In `sealCurrentCommandBuffer` (1c), add `ctx->work_since_commit = 0;` after `_sealCount++;`.
- The lean commit. Add next to `mtlFlush:finish:`:
  ```objc
  // The work recorded so far to the GPU at a framebuffer switch. GL state is
  // left alone: no clear is applied and no pass is opened.
  - (void) commitWork
  {
      // a recorded geometry batch belongs to the pass it was drawn in, and
      // multi-draws flush it before returning; never split one
      if (_gsBatch.count)
          return;

      [self endComputeEncoding];
      [self endRenderEncoding];
      [self commitCurrentCommandBuffer];
  }

  void mtlCommitWork(GLMContext glm_ctx)
  {
      @autoreleasepool {
          [(__bridge id) glm_ctx->mtl_funcs.mtlObj commitWork];
      }
  }
  ```
  Register it in `bindObjFuncsToGLMContext:` after `glm_ctx->mtl_funcs.mtlApplyPendingClears = mtlApplyPendingClears;` with `glm_ctx->mtl_funcs.mtlCommitWork = mtlCommitWork;`.

`liveCommandBuffer` already replaces a committed buffer at the next encoder, so nothing else is needed.

### 2d. Amendment (after measurement): commit early when a staged buffer write is pending

Measured: the plain 512 budget made `game_frame` cpu_ms +33%, with gpu_waits unchanged at 2/frame. Both waits are `glCopyBufferSubData` out of the stream buffer. `prepareCPUReadRange` runs `mtlFlush(ctx, true)` because staged writes are pending, and with up to 511 draws not yet sent, the CPU waits while the GPU starts on all of them. Mid-frame CPU waits on GPU-written buffers need the GPU to have been fed early. The rule:

- `include/glm_context.h`, next to `work_since_commit`, add `bool staged_since_commit;  // a staged (GPU-side) buffer write is in the current command buffer`.
- `src/buffers.c`, in the staged branch that does `ptr->data.gpu_written = true; ctx->stats.staged_buffer_writes++;`, add `ctx->staged_since_commit = true;`. Do the same at any other place that encodes a staged buffer write, e.g. if S4 has added one.
- `sealCurrentCommandBuffer`: add `ctx->staged_since_commit = false;` next to `ctx->work_since_commit = 0;`.
- `mglBindFramebuffer`: the condition becomes
  ```c
  if (ctx->mtl_funcs.mtlCommitWork &&
      (ctx->work_since_commit >= MGL_COMMIT_WORK_BUDGET ||
       (ctx->staged_since_commit && ctx->work_since_commit >= 16)))
      ctx->mtl_funcs.mtlCommitWork(ctx);
  ```
  Explain it in the comment: a CPU read of a buffer the GPU writes waits for everything sent so far, so with such writes pending the GPU is kept fed as before.

Acceptance:
- `game_frame` cpu_ms within +3% of the pre-S3 baseline.
- `pass_switch` commits stay at 1 per frame. It has no staged writes.
- All step-2 tests pass. They have no staged writes.

If `game_frame` is still over +3%, fall back to the old rule: commit at a switch when `work_since_commit >= 16`, still through `mtlCommitWork`. Record the numbers.

The real fix belongs to S4: do `glCopyBufferSubData` as a GPU blit when either side has GPU work pending, rather than as a CPU memcpy after a flush and wait. Once that has landed, delete the `staged_since_commit` clause and measure again.

### Step 2 tests (`tests/gpu/test_perf.c`)

1. **Rewrite** the existing `GPU_TEST(perf, leaving_a_framebuffer_sends_its_work)`. It asserts that leaving after 20 draws commits, which this step deliberately removes.
   - Keep the name and the structure.
   - Lower `FS_SLOW`'s loop so that 600 full-target draws on the 256×256 target take ≥ 20 ms of GPU (start at 150 iterations; `SKIP` if the measured `gpu` is < 5 ms).
   - Replace each `for (int i = 0; i < 20; i++)` with 600 draws (> `MGL_COMMIT_WORK_BUDGET`, which is 512 in `glm_context.h`; tests cannot include it).
   - Update the comment to say that a framebuffer left after ≥ 512 draws sends its work.
   - The assertion `wait < gpu / 2` stays.
2. `GPU_TEST(perf, leaving_a_framebuffer_after_a_few_draws_does_not_commit)`
   - `glFinish()`, `c0 = stat(MGL_STAT_COMMITS)`.
   - 40 × { bind target `i & 1 ? b : a`; 10 draws } (400 draws total).
   - Assert commits − c0 == 0.
   - Then `glFlush()`. Assert commits − c0 == 1.
   - Pixel-check the last draw on both targets.
3. `GPU_TEST(perf, a_frame_of_many_draws_commits_a_few_times)`
   - Two 32×32 targets. `glFinish()`, `c0`.
   - 30 × { bind `i & 1 ? b : a`; 100 draws }.
   - Assert `3 <= commits − c0 <= 6`, read *before* any flush. With a budget of 512 it is 4: the binds before passes 7, 13, 19 and 25.
   - `glFinish()`, then pixel-check both targets.
4. `GPU_TEST(perf, binding_away_and_back_without_drawing_keeps_the_pass)`
   - Bind A; 5 draws; bind B; bind A; 5 draws.
   - Assert the `MGL_STAT_RENDER_PASSES` delta == 1 and the `MGL_STAT_COMMITS` delta == 0.

Also update the comment on `GPU_TEST(perf, many_passes_queue_without_waiting)`: "Each framebuffer left after real drawing is a command buffer of its own" becomes "a frame of many passes queues several command buffers". Its assertions stay. It must still pass: it has 90 × 16 = 1,440 draws, so 2 boundary commits.

---

## Step 3 — fences ride on the command buffer; polling flushes at most once

### What GL 4.6 requires (§4.1.1–4.1.2, checked in `glspec46.core.txt`)

- "A fence sync object enters the signaled state only once the corresponding fence command has completed", which means after every command issued before `FenceSync`.
- `ClientWaitSync` with timeout 0 "does not block, but simply tests the current state". It returns `TIMEOUT_EXPIRED` if the fence is unsignaled.
- Only when `SYNC_FLUSH_COMMANDS_BIT` is set, the sync is unsignaled, and the fence and the wait come from the same context, "the GL will behave as if the equivalent of Flush were inserted immediately after the creation of sync". Without the bit, "ClientWaitSync may hang forever" on an unflushed fence. Flushing more often than required is allowed.
- Footnote 3: for a fence from another context, the *application* must make sure that context has flushed.

### Design

- `glFenceSync` records the fence's value as pending on the current command buffer and returns. No pass ends and nothing is committed.
- `sealCurrentCommandBuffer` (1c) encodes one `encodeSignalEvent: _currentEvent value: max` just before that command buffer is committed. That is after all work recorded before the fence, and earlier command buffers on the same queue finish first, so the GL rule holds. The fence only signals later than before, never earlier.
- A fence is *unsent* while `sync->submit_serial > _sealCount`.
- An unsent fence of this context is flushed by the first `glClientWaitSync` on it (any flags, any timeout) and by the first `glGetSynciv(GL_SYNC_STATUS)` on it. After that it is sent, and polls only read `signaledValue`. So a zero-timeout poll loop without glFlush always ends, and it flushes at most once per fence. The game polls a frame later, after its fences have gone out with the swap, so it never flushes.
- **Shared contexts.** When the share group has more than one context, `glFenceSync` still flushes at once, as today. Another context may `glWaitSync`/`glClientWaitSync` on it without this one flushing: GL puts that on the app, but MooGL has always allowed it. `shared_contexts` tests depend on it. The bookkeeping is the same, so values stay monotonic when the number of contexts changes.

### 3a. `include/glm_context.h`

- In `typedef struct __GLsync`, after `uint64_t value;`, add:
  ```c
      // the renderer's seal count once the command buffer carrying the signal has
      // been committed; 0 for a fence sent when it was made
      uint64_t submit_serial;
  ```
- In `mtl_funcs`, next to `mtlGetSync`, add `bool (*mtlSyncUnsent)(GLMContext glm_ctx, Sync *sync);`.

### 3b. `src/MGLRenderer.m`, `-(void) mtlGetSync:(GLMContext) glm_ctx sync: (Sync *)sync`

New body (keep the existing `_currentEvent` creation block and the `_currentCommandBufferSyncList` append/grow block exactly as they are):
```objc
-(void) mtlGetSync:(GLMContext) glm_ctx sync: (Sync *)sync
{
    if (!_device || !_commandQueue) {
        MGL_NSERR(@"MGL ERROR: Metal device or queue is NULL in mtlGetSync");
        return;
    }

    // a glClear still waiting is part of what the fence covers; nothing
    // happens when none is
    [self applyPendingClears];

    /* existing: if (_currentEvent == NULL) { @try { _currentEvent = [_device newSharedEvent]; ... } } */

    // the command buffer the signal will ride on
    if ([self liveCommandBuffer] == nil)
        return;

    _currentSyncName = sync->name;

    sync->mtl_event = (void *)CFBridgingRetain(_currentEvent);
    sync->shared_event = (void *)CFBridgingRetain(_currentEvent);
    sync->value = (uint64_t)sync->name;
    sync->submit_serial = _sealCount + 1;

    // GL: the fence goes off once everything issued before it has completed.
    // The signal is encoded when this command buffer is committed
    // (sealCurrentCommandBuffer), after all of that, so the open render pass
    // is not ended for it. One signal of the highest value covers every fence
    // on the command buffer: sync names only go up.
    if (sync->value > _pendingSignalValue)
        _pendingSignalValue = sync->value;

    /* existing: the _currentCommandBufferSyncList append and grow block */

    // Another context may wait on it before this one flushes. GL leaves that
    // to the application, but it has always worked here, so with more than one
    // context in the share group the fence goes to the GPU now.
    if (ctx->state.share && ctx->state.share->context_count > 1)
        [self flushCommandBuffer: false];
}
```
Removed: the `processGLState: false` call (with a pass ended it could open an empty pass, e.g. right after glReadPixels), the `endComputeEncoding`/`endRenderEncoding`/`encodeSignalEvent` block, and the unconditional `[self flushCommandBuffer: false]`.

Add, next to `mtlSyncSignaled`:
```objc
// True while the command buffer carrying this context's fence is still being recorded
- (bool) syncUnsent: (Sync *) sync
{
    return sync->submit_serial > _sealCount;
}

bool mtlSyncUnsent(GLMContext glm_ctx, Sync *sync)
{
    return [(__bridge id) glm_ctx->mtl_funcs.mtlObj syncUnsent: sync];
}
```
Register it in `bindObjFuncsToGLMContext:` next to `glm_ctx->mtl_funcs.mtlGetSync = mtlGetSync;` with `glm_ctx->mtl_funcs.mtlSyncUnsent = mtlSyncUnsent;`.

### 3c. A dropped command buffer must not strand a signal

In `- (bool) newCommandBuffer`, an outgoing buffer with `.error != nil` is not committed. Immediately before `_currentEvent = NULL;` near the end of the method, add:
```objc
    // fences recorded on a command buffer that was dropped still go off, after
    // everything already on the queue
    if (_pendingSignalValue && _currentEvent)
    {
        id<MTLCommandBuffer> s = [_commandQueue commandBuffer];

        [s encodeSignalEvent: _currentEvent value: _pendingSignalValue];
        ctx->stats.commits++;
        [s commit];
        _pendingSignalValue = 0;
    }
```
(`cleanupCommandBuffer` seals since 1e. `resetMetalState` calls `cleanupCommandBuffer` / `cleanupCommandBufferWaiting:` before it drops `_currentEvent`.)

### 3d. `src/fence.c`

`mglClientWaitSync`. Current:
```c
    if (mtlSyncSignaled(sync))
        return GL_ALREADY_SIGNALED;

    // the flush bit means "behave as if glFlush came first"; a fence this
    // context made needs its own work sent to go off at all
    if ((flags & GL_SYNC_FLUSH_COMMANDS_BIT) || sync->owner == ctx)
        ctx->mtl_funcs.mtlFlush(ctx, false);
```
New:
```c
    if (mtlSyncSignaled(sync))
        return GL_ALREADY_SIGNALED;

    // A fence of this context whose command buffer is still being recorded is
    // sent now, whatever the flags, so a poll loop with no glFlush ends. Once
    // sent, polling never flushes again and never ends a render pass. GL asks
    // for the flush only with SYNC_FLUSH_COMMANDS_BIT (4.1.2); more is allowed.
    if (sync->owner == ctx)
    {
        if (ctx->mtl_funcs.mtlSyncUnsent == NULL || ctx->mtl_funcs.mtlSyncUnsent(ctx, sync))
            ctx->mtl_funcs.mtlFlush(ctx, false);
    }
    else if (flags & GL_SYNC_FLUSH_COMMANDS_BIT)
        ctx->mtl_funcs.mtlFlush(ctx, false);
```

`mglGetSynciv`, `case GL_SYNC_STATUS:`. Current `v = mtlSyncSignaled(sync) ? GL_SIGNALED : GL_UNSIGNALED;`. New:
```c
        case GL_SYNC_STATUS:
            // as a zero-timeout wait: this context's unsent fence is sent, once
            if (!mtlSyncSignaled(sync) && sync->owner == ctx && ctx->mtl_funcs.mtlSyncUnsent &&
                ctx->mtl_funcs.mtlSyncUnsent(ctx, sync))
                ctx->mtl_funcs.mtlFlush(ctx, false);
            v = mtlSyncSignaled(sync) ? GL_SIGNALED : GL_UNSIGNALED;
            break;
```
This keeps the existing `GPU_TEST(sync, fence_goes_off_without_a_flush)` passing. It polls only `glGetSynciv`.

### Step 3 tests

`tests/gpu/test_sync.c`. Add a local slow fragment shader as `test_shared_contexts.c`'s `FS_SLOW_GREEN` does, plus a target via `mgl_target_create`.

1. `GPU_TEST(sync, a_fence_goes_off_only_after_the_work_before_it)` (adversarial: the signal must not come before its work).
   - Measure: N full-target draws of the slow shader on 256×256, then `glFinish`. Call that time G; choose N so G ≥ 40 ms, and `SKIP` if G < 10 ms.
   - Then the same N draws, `s = glFenceSync(...)`, and **no flush**.
   - Loop `glClientWaitSync(s, 0, 0)` with `usleep(500)` until it is signalled (limit 5 s). Record the time T from the fence to the signal.
   - Immediately time a `glFinish()` as F.
   - Assert the status is ALREADY_SIGNALED/CONDITION_SATISFIED. Assert T ≥ G/2 (it did not go off before its work). Assert F < G/4 (nothing that came before the fence was still running when it went off).
2. `GPU_TEST(sync, polling_without_a_flush_ends)`
   - One draw, then a fence.
   - Up to 4,000 iterations of `glClientWaitSync(s, 0, 0)` + `usleep(500)`, with no glFlush.
   - Assert it reaches ALREADY_SIGNALED or CONDITION_SATISFIED.
3. `GPU_TEST(sync, a_fence_between_draws_keeps_both_draws)`
   - On a 32×32 target: draw the left half red, `glFenceSync`, draw the right half green.
   - Poll until signalled, then read pixels.
   - Assert left red and right green.
   - Then `glFinish()` and assert that `glGetSynciv(GL_SYNC_STATUS)` == GL_SIGNALED.
4. `GPU_TEST(sync, finish_signals_every_fence_made_mid_pass)`
   - Draw, fence A, draw, fence B, draw, `glFinish()`.
   - Assert both statuses are GL_SIGNALED without any `glClientWaitSync` (glFinish must imply the signals).

`tests/gpu/test_perf.c`:
1. `GPU_TEST(perf, a_fence_keeps_the_render_pass)`
   - `glFinish()`; read passes and commits.
   - 5 draws, `glFenceSync`, 5 draws.
   - Assert passes +1 and commits +0.
   - `glFlush()`. Assert commits +1 in total.
2. `GPU_TEST(perf, polling_a_fence_flushes_at_most_once)`
   - `glFinish()`, c0. Draw, fence, then poll `glClientWaitSync(s, 0, 0)` in a loop (with `usleep(200)`) until signalled.
   - Assert commits − c0 == 1.
3. `GPU_TEST(perf, polling_a_sent_fence_leaves_the_pass_alone)`
   - Draw, fence, `glFlush()`, then 3 draws.
   - Read passes and commits, then 10 × `glClientWaitSync(s, 0, 0)` interleaved with 10 draws.
   - Assert passes +0 and commits +0.

`tests/gpu/test_shared_contexts.c`: no new test. `a_fence_orders_rendering_between_contexts` and `a_client_wait_on_a_fence_not_yet_reached_times_out` must still pass. They cover the shared-group path.

---

## Step 4 — clears

### What is wrong today (verified)

- `mtlClearBuffer:type:mask:` defers only a whole glClear (`type == 1 && !scissor_test && !clearIsMasked`), as a load action for the next pass. Every other case calls `applyPendingClears`. That ends the open pass, opens a pass, draws or load-clears, and ends it again; the next draw then opens a third pass that loads everything back. This applies to:
  - every glClearBuffer* (`clearNow` passes type 0, mask 0);
  - every glClear with the scissor test on, even when the box covers the target;
  - every masked glClear.
- A whole glClear issued while a pass is open on the same framebuffer ends that pass (`[self endRenderEncoding]` in the whole path). The game's FBO 7 does this twice a frame (`clear 500` mid-run).
- `newBlitEncoder` runs `applyPendingClears` unconditionally. So `glClear` → `glBufferSubData` (a staged write) or `glTexSubImage2D` of an *unrelated* texture → draw turns the deferred clear into a pass of its own. `game_frame`'s `upload_pass` does this, and so does the game's "clear, stream write, MDI" pattern.
- Pre-existing GL bugs fixed on the way:
  - (i) A masked glClearBuffer* ignores the write masks. `newRenderEncoder`'s test is `(attachment_clear == 0 && [self clearIsMasked: ...])`. GL 4.6 §17.4.3.1: ClearBuffer* applies "the same per-fragment and masking operations defined for Clear".
  - (ii) `scissorClipsTarget` at clear time reads `_renderPassDescriptor`'s size, which belongs to whatever pass ran *last*, possibly another framebuffer. A box that covers a smaller earlier target counts as "whole", and the clear wipes outside the box.
  - (iii) "glClear deferred, then a masked or scissored glClearBuffer*" turns the new glClearBuffer bit into a load action of the snap pass, ignoring its scissor and mask.
  - (iv) The scissored-clear draw in `newRenderEncoder` runs after `beginOcclusionCountingOnEncoder`, so the clear's samples are counted.

### Design

Invariant after this step: **no clear bit is left pending except a deferred whole glClear** (`_snapMask` with `ctx->state.clear_bitmask`). Every glClearBuffer* and every non-whole clear is carried out inside `mtlClearBuffer`, in one of three ways:
1. **Whole glClear, no pass open on the bound framebuffer:** deferred, as today. The next pass on it loads with `MTLLoadActionClear`.
2. **Any clear (whole or not, glClear or glClearBuffer*) with a pass open on the bound framebuffer that a draw would keep using:** drawn into that pass with the existing `drawScissoredClear:`. Then the next draw rebinds everything, as on a new encoder. No pass ends.
3. **Otherwise:** `applyPendingClearsKeepingPass: true` opens the pass, using load actions when the clear is whole or a draw when it is scissored or masked, and **leaves it open**. Draws that follow on the same framebuffer continue in it. A switch, blit or compute ends it as it ends any pass.

Choosing between a load action and a draw uses the state at the time of the call, in `mtlClearBuffer`. The decision is handed to `newRenderEncoder` in a new ivar, `_clearIsDraw`. The target size is only trusted when a pass on the target is open. With the scissor test on and no pass open, the clear is drawn: correct in every case.

Blits: `newBlitEncoder` keeps applying pending clears. Buffer-only blits and uploads to textures that are not images of the framebuffer with the pending clear use a variant that leaves the clear pending.

### 4a. Ivar

Next to `bool _clearOnly;`, add `bool _clearIsDraw;   // the clear being opened now is drawn, decided when it was issued`.

### 4b. `endRenderEncoding`: factor out the invalidation

Add:
```objc
// Everything bound on the encoder is to be bound again by the next draw: after
// the encoder ends, or after a clear drawn into it replaced the pipeline,
// depth-stencil state, viewports and vertex and fragment buffer 0.
- (void) invalidateEncoderBindings
{
    if (ctx)
        ctx->state.dirty_bits = DIRTY_ALL;

    // the draw fast path in processGLState drops DIRTY_VAO and DIRTY_PROGRAM
    // when the encoder is the one it last saw
    _seenEncoder = nil;
}
```
In `endRenderEncoding`, replace
```objc
            if (ctx)
                ctx->state.dirty_bits = DIRTY_ALL;
```
with `[self invalidateEncoderBindings];`.

**If S5 has landed** and added per-encoder binding caches (anything skipped because "already bound on this encoder"), they must be reset in `invalidateEncoderBindings`, not only when the encoder object changes. Grep for caches keyed on `_currentRenderEncoder`/`_seenEncoder`. If one cannot be reset there, stop and report.

### 4c. `applyPendingClears` keeps its pass on request

Rename the method body to `- (void) applyPendingClearsKeepingPass: (bool) keep`, and add:
```objc
- (void) applyPendingClears
{
    [self applyPendingClearsKeepingPass: false];
}
```
Every existing caller keeps calling `applyPendingClears`. Inside the renamed body:
- The DSA recursion (`if (_snapMask && ctx->state.clear_bitmask && !_applyingClears && ctx->state.clear_framebuffer != ctx->state.framebuffer)`) calls `[self applyPendingClearsKeepingPass: false]`.
- Replace the tail, from `_applyingClears = true;` to the end, with:
```objc
    _applyingClears = true;
    [self endRenderEncoding];

    if (_currentCommandBuffer == nil && [self newCommandBuffer] == false)
    {
        _applyingClears = false;
        return;
    }

    _clearOnly = true;
    bool opened = [self newRenderEncoder];
    _clearOnly = false;
    _applyingClears = false;

    if (opened)
    {
        ctx->stats.clear_passes++;

        // left open, the draws that follow on this framebuffer go on in it
        if (!keep)
            [self endRenderEncoding];
    }

    // the next draw binds everything afresh, on this encoder or a new one
    [self invalidateEncoderBindings];
```
(The old early return left `_applyingClears` stuck at true. This fixes that.)

### 4d. `newRenderEncoder`: use the decision; extract the value fill; order occlusion counting

1. Replace
   ```objc
    bool scissored_clear = wanted_clear && !snapped &&
        ([self scissorClipsTarget] || (attachment_clear == 0 && [self clearIsMasked: wanted_clear]));
   ```
   with
   ```objc
    // mtlClearBuffer decided, with the state at the time of the clear, whether
    // a clear it opens this pass for has to be drawn; a deferred glClear never does
    bool scissored_clear = wanted_clear && !snapped &&
        (_clearIsDraw || [self scissorClipsTarget] || (attachment_clear == 0 && [self clearIsMasked: wanted_clear]));
   ```
2. Move the body of the `if (scissored_clear) { ... }` block, from `bool all_color = ...` through the loop that zeroes `clear_fbo`'s attachment bits, into a new method. The block becomes `if (scissored_clear) [self takeClearForDraw: clear_fbo];`. The method:
   ```objc
   // Takes the clears waiting on clear_fbo for drawScissoredClear: the colour of
   // each draw buffer of the open pass, the depth and the stencil value, as they
   // are now. The waiting bits are spent. Returns the buffers to clear.
   - (GLbitfield) takeClearForDraw: (Framebuffer *) clear_fbo
   {
       GLbitfield state_bits = ctx->state.clear_framebuffer == clear_fbo ? ctx->state.clear_bitmask : 0;
       GLbitfield wanted = state_bits;
       bool all_color = (state_bits & GL_COLOR_BUFFER_BIT) != 0;

       if (clear_fbo)
       {
           for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
               wanted |= clear_fbo->color_attachments[i].clear_bitmask;
           wanted |= clear_fbo->depth.clear_bitmask | clear_fbo->stencil.clear_bitmask;
       }

       // glClearBuffer* names one draw buffer and its own value;
       // glClear means every one of them, in the glClearColor colour
       _scissorClearColorMask = 0;

       for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
       {
           FBOAttachment *a = (clear_fbo && i < STATE(max_color_attachments)) ? drawSlot(clear_fbo, i) : NULL;

           if (_renderPassDescriptor.colorAttachments[i].texture == nil)
               continue;

           if (a && (a->clear_bitmask & GL_COLOR_BUFFER_BIT))
               memcpy(_scissorClearColors[i], a->clear_color, sizeof(_scissorClearColors[i]));
           else if (all_color)
               for (int c = 0; c < 4; c++)
                   _scissorClearColors[i][c] = STATE(color_clear_value[c]);
           else
               continue;

           _scissorClearColorMask |= 1u << i;

           if (hidesAlpha(ctx, i))
               _scissorClearColors[i][3] = 1.0f;
       }

       _scissorClearDepth = (state_bits & GL_DEPTH_BUFFER_BIT) || !clear_fbo
                          ? STATE_VAR(depth_clear_value) : clear_fbo->depth.clear_color[0];
       _scissorClearStencil = (state_bits & GL_STENCIL_BUFFER_BIT) || !clear_fbo
                            ? (uint32_t)STATE_VAR(stencil_clear_value) : (uint32_t)clear_fbo->stencil.clear_color[0];

       ctx->state.clear_bitmask = 0;

       // the draw stands in for these, so they are spent either way
       if (clear_fbo)
       {
           for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
               clear_fbo->color_attachments[i].clear_bitmask = 0;
           clear_fbo->depth.clear_bitmask = 0;
           clear_fbo->stencil.clear_bitmask = 0;
       }

       return wanted;
   }
   ```
   The old block's `_renderPassDescriptor.colorAttachments[i].loadAction = MTLLoadActionLoad;` is dropped. The enclosing `else` branch already sets Load for every attachment.
3. Further down, change the order. Current:
   ```objc
    [self beginOcclusionCountingOnEncoder];
    ...
    [self updateCurrentRenderEncoder];

    if (_pendingScissorClear)
    {
        [self drawScissoredClear: _pendingScissorClear];
        _pendingScissorClear = 0;
    }
   ```
   Move `[self beginOcclusionCountingOnEncoder];` to just after the `_pendingScissorClear` block, so a clear adds no samples to an occlusion query.

### 4e. `drawScissoredClear:`

Replace `[_currentRenderEncoder setDepthStencilState: [_device newDepthStencilStateWithDescriptor: dsd]];` with `[_currentRenderEncoder setDepthStencilState: [self depthStencilStateFor: dsd]];`. The cache key covers compare, write, stencil ops and masks. Clears are now drawn mid-pass more often, so this matters.

### 4f. New helpers (place next to `clearIsMasked:`)

```objc
// The clear bits glClearBuffer* left on fb's attachments
- (GLbitfield) attachmentClearBits: (Framebuffer *) fb
{
    GLbitfield bits = 0;

    for (int i = 0; fb && i < MAX_COLOR_ATTACHMENTS; i++)
        bits |= fb->color_attachments[i].clear_bitmask;

    return fb ? bits | fb->depth.clear_bitmask | fb->stencil.clear_bitmask : 0;
}

// glClearBuffer* writes through the same masks as glClear, per draw buffer
- (bool) attachmentClearIsMasked: (Framebuffer *) fb
{
    for (int i = 0; i < STATE(max_color_attachments); i++)
    {
        FBOAttachment *a = drawSlot(fb, i);

        if (a && (a->clear_bitmask & GL_COLOR_BUFFER_BIT) && ctx->state.caps.use_color_mask[i] &&
            !(ctx->state.var.color_writemask[i][0] && ctx->state.var.color_writemask[i][1] &&
              ctx->state.var.color_writemask[i][2] && ctx->state.var.color_writemask[i][3]))
            return true;
    }

    if ((fb->depth.clear_bitmask & GL_DEPTH_BUFFER_BIT) && !ctx->state.var.depth_writemask)
        return true;

    if ((fb->stencil.clear_bitmask & GL_STENCIL_BUFFER_BIT) && (ctx->state.var.stencil_writemask & 0xFF) != 0xFF)
        return true;

    return false;
}

// True when the pass open now is the one a draw issued now would go on using,
// and it has every buffer the clear writes: the clear is then drawn into it.
// Mirrors the cases where processGLState ends the encoder.
- (bool) passTakesClearFor: (Framebuffer *) fb clearing: (GLbitfield) req
{
    if (_currentRenderEncoder == nil || _encoderFramebuffer != fb || _applyingClears)
        return false;

    // new attachments, draw buffers or sRGB mode: the next draw starts a new pass
    if (fb && (fb->dirty_bits & DIRTY_FBO_BINDING))
        return false;

    // the window's pass may have been opened without depth or stencil
    if (!fb && (((req & GL_DEPTH_BUFFER_BIT) && _encoderDepthFormat == MTLPixelFormatInvalid) ||
                ((req & GL_STENCIL_BUFFER_BIT) && _encoderStencilFormat == MTLPixelFormatInvalid)))
        return false;

    return true;
}

// Whether a clear has to be drawn rather than be a load action: a scissor box
// short of the target, or a write mask. The target's size is only known with
// its pass open; without one a scissored clear is drawn, which is always right.
- (bool) clearNeedsDrawFor: (Framebuffer *) fb type: (GLuint) type mask: (GLbitfield) req passOpen: (bool) open
{
    if (ctx->state.caps.scissor_test && (!open || [self scissorClipsTarget]))
        return true;

    if (type == 0 && fb)
        return [self attachmentClearIsMasked: fb];

    return [self clearIsMasked: req];
}

// A clear drawn into the pass already open on the bound framebuffer: what was
// drawn before stays under it, and nothing is stored and loaded again.
- (void) clearInOpenPass
{
    GLbitfield wanted = [self takeClearForDraw: ctx->state.framebuffer];

    if (wanted == 0)
        return;

    // the encoder's scissor box (and the rest) as they are now
    [self updateCurrentRenderEncoder];

    // a clear adds no samples to an occlusion query
    [_currentRenderEncoder setVisibilityResultMode: MTLVisibilityResultModeDisabled offset: 0];
    [self drawScissoredClear: wanted];
    [self beginOcclusionCountingOnEncoder];

    [self invalidateEncoderBindings];
}

static void holdAttachmentClears(Framebuffer *fb, GLbitfield held[MAX_COLOR_ATTACHMENTS + 2])
{
    memset(held, 0, sizeof(GLbitfield) * (MAX_COLOR_ATTACHMENTS + 2));
    if (!fb)
        return;
    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        held[i] = fb->color_attachments[i].clear_bitmask;
        fb->color_attachments[i].clear_bitmask = 0;
    }
    held[MAX_COLOR_ATTACHMENTS] = fb->depth.clear_bitmask;
    held[MAX_COLOR_ATTACHMENTS + 1] = fb->stencil.clear_bitmask;
    fb->depth.clear_bitmask = fb->stencil.clear_bitmask = 0;
}

static void restoreAttachmentClears(Framebuffer *fb, const GLbitfield held[MAX_COLOR_ATTACHMENTS + 2])
{
    if (!fb)
        return;
    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
        fb->color_attachments[i].clear_bitmask = held[i];
    fb->depth.clear_bitmask = held[MAX_COLOR_ATTACHMENTS];
    fb->stencil.clear_bitmask = held[MAX_COLOR_ATTACHMENTS + 1];
}
```

### 4g. `mtlClearBuffer:type:mask:`: replace the whole body

```objc
-(void) mtlClearBuffer:(GLMContext) glm_ctx type:(GLuint) type mask:(GLbitfield) mask
{
    Framebuffer *fb = ctx->state.framebuffer;

    // glClear's mask; for glClearBuffer* on a framebuffer object, the bits it
    // has just set on the attachments (no attachment bit is left pending
    // between calls, so all of them are this call's)
    GLbitfield req = (type == 0 && fb) ? [self attachmentClearBits: fb] : mask;

    if (req == 0)
        return;

    bool open = [self passTakesClearFor: fb clearing: req];
    bool draw = [self clearNeedsDrawFor: fb type: type mask: req passOpen: open];

    // A whole glClear with no pass open on this framebuffer waits, and the next
    // pass on it loads with it
    if (type == 1 && !draw && !open)
    {
        // what was drawn before the clear stays in an earlier pass
        [self endRenderEncoding];

        if (mask & GL_COLOR_BUFFER_BIT)
            memcpy(_snapColor, STATE(color_clear_value), sizeof _snapColor);
        if (mask & GL_DEPTH_BUFFER_BIT)
            _snapDepth = STATE_VAR(depth_clear_value);
        if (mask & GL_STENCIL_BUFFER_BIT)
            _snapStencil = STATE_VAR(stencil_clear_value);

        _snapMask |= mask;
        return;
    }

    // A glClear still waiting goes first, with its own values, and without the
    // bits this call set. On this framebuffer it opens the pass the new clear
    // is then drawn into.
    if (_snapMask)
    {
        GLbitfield held[MAX_COLOR_ATTACHMENTS + 2];

        holdAttachmentClears(type == 0 ? fb : NULL, held);
        ctx->state.clear_bitmask = _snapMask;
        [self applyPendingClearsKeepingPass: ctx->state.clear_framebuffer == fb];
        restoreAttachmentClears(type == 0 ? fb : NULL, held);
        ctx->state.clear_bitmask = (type == 0 && fb) ? 0 : mask;
        ctx->state.clear_framebuffer = fb;

        open = [self passTakesClearFor: fb clearing: req];
    }

    if (open)
    {
        [self clearInOpenPass];
        return;
    }

    // No pass on this framebuffer: open one for the clear (a load action where
    // that is enough, a draw where not) and leave it open for what follows
    _clearIsDraw = draw;
    [self applyPendingClearsKeepingPass: true];
    _clearIsDraw = false;
}
```
Note: on the default framebuffer, `clearDefaultFramebuffer` in `rendering.c` passes `type 0` with the mask and sets `ctx->state.clear_bitmask = mask`. `req` is then `mask`, and the glClear paths (`clearIsMasked`, live state values) apply. That is correct.

### 4h. Blits that leave a waiting clear alone

Replace `newBlitEncoder` with:
```objc
- (id<MTLBlitCommandEncoder>) newBlitEncoder
{
    [self applyPendingClears];
    return [self newBlitEncoderLeavingClears];
}

// For a blit that touches no image a waiting clear is for: it can go ahead of
// the clear, which still loads with the next pass on its framebuffer
- (id<MTLBlitCommandEncoder>) newBlitEncoderLeavingClears
{
    _invalidFbo = NULL;
    [self endComputeEncoding];
    [self endRenderEncoding];

    return [[self liveCommandBuffer] blitCommandEncoder];
}

static Texture *storageOf(Texture *t)
{
    while (t && t->view_of)
        t = t->view_of;
    return t;
}

static bool attachmentShares(FBOAttachment *a, Texture *root)
{
    return a->textarget != GL_RENDERBUFFER && a->buf.tex && storageOf(a->buf.tex) == root;
}

// True when tex shares storage with an image a clear is waiting for, so a
// copy into or out of it has to come after that clear
- (bool) pendingClearTouches: (Texture *) tex
{
    Texture *root = storageOf(tex);
    Framebuffer *fbs[2] = { ctx->state.clear_bitmask ? ctx->state.clear_framebuffer : NULL,
                            [self attachmentClearBits: ctx->state.framebuffer] ? ctx->state.framebuffer : NULL };

    if (root == NULL)
        return true;

    for (int f = 0; f < 2; f++)
    {
        Framebuffer *fb = fbs[f];

        if (fb == NULL)
            continue;
        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
            if (attachmentShares(&fb->color_attachments[i], root))
                return true;
        if (attachmentShares(&fb->depth, root) || attachmentShares(&fb->stencil, root))
            return true;
    }

    return false;
}
```
(The window's framebuffer has no GL textures, so a clear waiting on it never touches `tex`.)

Callers to switch. All other `newBlitEncoder` callers stay as they are.
- `- (bool) stageBufferWrite: ...`: `[self newBlitEncoder]` → `[self newBlitEncoderLeavingClears]`. Buffer-to-buffer only. *If S4 has replaced this function*, apply the same rule to whatever blit encoder S4's buffer copy uses: buffer-only blits never apply pending clears.
- `-(bool) uploadTexRegion:...`: `[self newBlitEncoder]` → `([self pendingClearTouches: tex] ? [self newBlitEncoder] : [self newBlitEncoderLeavingClears])`.
- `-(void)mtlTexSubImage:...` (the pixel-unpack-buffer path): the same expression with its `tex`.

### 4i. `mtlGetSync` (step 3)

Change `[self applyPendingClears];` to `[self applyPendingClearsKeepingPass: true];`. A waiting clear then becomes the start of the pass the following draws use.

### Step 4 tests

All new behaviour tests go in `tests/gpu/test_framebuffer.c` (it already holds `scissored_clears_keep_the_earlier_clear`; reuse its `colorFbo`), apart from the occlusion test. Each uses a 64×64 target and a uniform-colour program (`uniform vec4 c; out vec4 o; o = c;`) drawing `mgl_fullscreen_quad` with `glViewport` choosing the area. The pixel checks are what make them adversarial: a clear misplaced in the order, sent to a load action, or ignoring a mask changes a named pixel.

1. `GPU_TEST(framebuffer, a_masked_scissored_clear_between_draws_lands_between_them)`
   - Steps:
     - `glClearColor(0,0,0,1); glClear(COLOR)`.
     - Draw green over the whole target.
     - `glEnable(GL_SCISSOR_TEST); glScissor(0,0,32,64); glColorMask(1,0,1,1); glClearColor(1,0,1,1); glClear(COLOR)`.
     - `glDisable(GL_SCISSOR_TEST); glColorMask(1,1,1,1)`.
     - Draw blue over the bottom half (viewport 0,0,64,32).
   - Assert:
     - top-left (16,48) = white (green kept by the mask, red+blue cleared);
     - top-right (48,48) = green;
     - bottom-left (16,16) = blue;
     - bottom-right (48,16) = blue.
   - Wrong outcomes: cleared before the green draw → top-left green; after the blue draw → bottom-left white; as a load action → top-right magenta.
2. `GPU_TEST(framebuffer, clear_buffer_between_draws_clears_one_of_two_draw_buffers)`
   - Setup: FBO with two RGBA8 colour attachments and `glDrawBuffers({ATT0, ATT1})`. The FS writes red to location 0 and green to location 1.
   - Steps:
     - Full draw.
     - Scissor to the right half; `glClearBufferfv(GL_COLOR, 1, blue)`; scissor off.
     - Draw the bottom half again.
   - Read back with `glReadBuffer(ATT0)` and then `ATT1`.
   - Assert:
     - ATT0 is red everywhere;
     - ATT1: top-left green, top-right blue, bottom green.
3. `GPU_TEST(framebuffer, a_masked_clear_buffer_keeps_the_masked_channels)`
   - On a pass that is *not* open (bind, no draw first): `glColorMask(0,1,1,1); glClearBufferfv(GL_COLOR, 0, {1,1,1,1})` over red content drawn in an earlier pass (draw red, bind away, bind back).
   - Assert red channel 255 (kept), G and B 255.
   - Guards pre-existing bug (i) on the load-action path.
4. `GPU_TEST(framebuffer, an_integer_attachment_clears_between_draws)`
   - Setup: RGBA32UI attachment; FS writes `uvec4(7)`.
   - Steps: draw; scissor left half; `glClearBufferuiv(GL_COLOR, 0, {1,2,3,4})`; scissor off.
   - Read with `GL_RGBA_INTEGER, GL_UNSIGNED_INT`.
   - Assert left = 1,2,3,4 and right = 7.
5. `GPU_TEST(framebuffer, a_depth_and_stencil_clear_between_draws)`
   - Setup: colour + `GL_DEPTH24_STENCIL8` FBO. `glClearDepth(1); glClear(DEPTH)`; depth test `GL_LESS`, depth writes on.
   - Steps:
     - Draw green at NDC z = 0 (window depth 0.5).
     - `glClearDepth(1.0); glClearStencil(3)`; scissor to the left half; `glClear(DEPTH|STENCIL)`; scissor off.
     - Enable the stencil test `EQUAL 3`. Draw red at NDC z = 0.5 (window depth 0.75).
   - Assert left = red (depth and stencil cleared between the draws) and right = green (depth 0.5 kept; stencil ≠ 3).
   - Wrong outcome: the clear came before the green draw or was dropped → left green.
6. `GPU_TEST(framebuffer, a_depth_clear_with_depth_writes_off_keeps_the_depth)`
   - Mid-pass: `glDepthMask(GL_FALSE); glClear(DEPTH)`, then `glDepthMask(GL_TRUE)`.
   - Draw red at depth 0.75 with `GL_LESS` over an earlier draw at 0.5.
   - Assert the earlier colour is kept (depth was not cleared).
7. `GPU_TEST(framebuffer, srgb_clears_match_in_and_out_of_a_pass)`
   - Two `GL_SRGB8_ALPHA8` FBOs, with `GL_FRAMEBUFFER_SRGB` enabled.
     - FBO X: `glClear` to (0.5,0.5,0.5,1) with nothing drawn (load action).
     - FBO Y: a draw, then a scissored `glClear` of the same colour over the whole box (drawn in the pass).
   - Read both. Assert they are equal ±1 (≈188).
   - Repeat with `GL_FRAMEBUFFER_SRGB` disabled. Assert equal ±1 (≈128).
8. `GPU_TEST(framebuffer, a_clear_after_binding_away_and_back_lands_in_order)`
   - Bind A, draw green; bind B (no draw); bind A; scissored red clear of the left half; draw blue over the bottom half.
   - Assert: top-left red, top-right green, bottom blue.
9. `GPU_TEST(framebuffer, a_clear_with_no_draw_after_it_on_a_framebuffer_left)`
   - Bind A; draw green; scissored red clear of the left half; bind B; draw anything on B.
   - Read A: left red, right green.
   - The pass on A was open; the in-pass clear must reach memory when the pass ends at the switch.

`tests/gpu/test_occlusion_query.c`:
10. `GPU_TEST(occlusion_query, a_clear_inside_a_query_adds_no_samples)`
    - Steps: `glBeginQuery(GL_SAMPLES_PASSED)`; draw a quad covering exactly 16 pixels (viewport 4×4); scissored `glClear` of a 32×32 box; masked `glClearBufferfv`; `glEndQuery`.
    - Assert the result == 16.

`tests/gpu/test_texture_storage.c` (texture uploads):
11. `GPU_TEST(texture_storage, an_upload_into_an_attachment_comes_after_a_waiting_clear)`
    - Setup: texture T (16×16 RGBA8) attached to FBO A.
    - Steps: bind A; `glClearColor(1,0,0,1); glClear(COLOR)` (deferred); `glTexSubImage2D(T, 0, 0,0, 8,8, blue)`; no draw. `glReadPixels` on A.
    - Assert (4,4) blue and (12,12) red.
    - Wrong outcome: the blit-exemption misses an attachment → the later load-action clear wipes the upload → (4,4) red.
12. `GPU_TEST(texture_storage, an_upload_between_two_draws_sampling_the_texture)`
    - Setup: texture S, 2×2 red; a 64×64 target with no clear.
    - Steps: draw the left half sampling S; `glTexSubImage2D(S, all, green)`; draw the right half sampling S; no glFinish.
    - Assert left red, right green.
    - Then: 32 iterations, each uploading a distinct colour into S and drawing tile k (8×8 tiles of the target). Read all tiles and assert each has its own colour. This guards step 5's staging reuse and GL's rule that earlier draws see the old texels.

`tests/gpu/test_perf.c` (counter guards; each also pixel-checks the result):
13. `GPU_TEST(perf, a_scissored_clear_between_draws_keeps_the_pass)`
    - Bind; whole clear; 5 draws; scissored clear; masked clear; `glClearBufferfv`; whole `glClear(DEPTH)`; 5 draws.
    - Assert passes +1 and `MGL_STAT_CLEAR_PASSES` +0.
14. `GPU_TEST(perf, a_clear_on_a_framebuffer_with_no_pass_starts_the_draws_pass)`
    - Bind (no pass open); scissored clear; 5 draws.
    - Assert passes +1 and clear passes +1. The draws continue in the clear's pass.
15. `GPU_TEST(perf, a_clear_before_a_buffer_upload_joins_the_next_pass)`
    - Setup: a buffer of 64 KiB used as a buffer texture by the program, so the write goes the staged route.
    - Steps: bind; whole `glClear`; draw once to get the buffer onto the GPU; `glFinish`; bind away and back; whole `glClear`; `glBufferSubData(4 KiB, 256-aligned)`; draw.
    - Assert passes +1 and clear passes +0 after the second clear.
16. `GPU_TEST(perf, a_clear_before_an_unrelated_texture_upload_joins_the_next_pass)`
    - Steps: bind; whole `glClear`; `glTexSubImage2D` into a texture that is not attached; draw.
    - Assert passes +1 and clear passes +0.

Existing test changed on purpose: `perf.clears_join_the_next_draws_pass`. Its second frame clears while the first frame's pass is still open on the same FBO, so the clears are now drawn into that pass.
- Assert render-pass delta == 1 for frame 0 and == 0 for frame 1.
- Assert `MGL_STAT_CLEAR_PASSES` delta == 0 for both frames.
- Keep the pixel checks.
- Update the comment: a clear on a framebuffer whose pass is open is drawn into it; otherwise it becomes the load action of the next draw's pass.

Existing tests that must keep passing unchanged:
- `perf.a_clear_with_no_draw_after_it_still_happens`
- `framebuffer.scissored_clears_keep_the_earlier_clear`
- `frame.a_pending_clear_does_not_wipe_the_next_framebuffer`
- `draw.clear_respects_write_masks`
- `clear.scissor_limits_the_clear`
- `clear.scissored_clear_ignores_polygon_mode`
- the whole `framebuffer_dsa`, `pipeline_statistics`, `occlusion_query` and `multisample` suites.

---

## Step 5 — texture-upload staging from the scratch pool

In `-(bool) uploadTexRegion:...`:
- Move the blit-encoder line (now the `pendingClearTouches:` expression from 4h) up so it runs **before** the staging allocation, just after `if (px == 0 || lvl->pitch != px * lvl->width) return false;`. Keep `if (blit == nil) return false;`.
- In the non-`clearSource` branch, replace
  ```objc
        staging = [_device newBufferWithLength: aligned * rows * depth * layers
                                       options: MTLResourceStorageModeShared];

        if (staging == nil)
            return false;
  ```
  with
  ```objc
        // back to the pool when the command buffer the blit is in completes
        staging = [_scratchPool bufferOfLength: aligned * rows * depth * layers
                              forCommandBuffer: _currentCommandBuffer];
  ```
- Change the later `if (staging == nil) return false;` to `if (staging == nil) { [blit endEncoding]; return false; }`.

Invariant: the staging buffer is tied to `_currentCommandBuffer` *after* the blit encoder exists on it. `newBlitEncoder*` call `liveCommandBuffer`, so this is the command buffer the copy is encoded into, never "whichever closes next" (see the comment above `bufferOfLength:forCommandBuffer:` in `src/MGLScratchBuffer.m`).

Tests: `texture_storage.an_upload_between_two_draws_sampling_the_texture` (step 4, test 12) covers reuse. Also run the whole `texture*`, `packed_formats`, `pixel_unpack_buffer` and `perf.texture_uploads_do_not_wait_for_the_gpu` suites.

---

## Benchmark

Run `make bench`, then `build/mgl_bench --filter pass_switch,pbo_readback_fence,tex_sub_image,game_frame,clear_mid_pass --save before.txt` before step 1, and `--compare before.txt` after each step. The per-frame stats include the bench loop's own `glFlush` (one commit).

The "today" figures below come from reading the code. Record the measured baseline first; a different baseline is fine, but a change in the wrong direction is a stop condition.

| Scenario | What it measures | Today (expected) | After |
|---|---|---|---|
| `pass_switch` (42 switches over 36 FBOs, 420 draws) | step 2 | commits ≈ 20+/frame | commits = 1 (only glFlush: 420 < 512); render_passes 42 unchanged; thr_ms down |
| `pbo_readback_fence` (200 draws, 2 readbacks + fences issued per frame, 2 polls) | step 3 | commits ≈ 3; render_passes ≈ 5 (1 + 2 restarts after the readback blits + 2 empty passes from `processGLState` in `mtlGetSync`) | commits = 1; render_passes = 3; still verifies |
| `tex_sub_image` (50 uploads between draws) | steps 4h, 5 | render_passes 51; clear_passes 1 | render_passes 50; clear_passes 0; thr_ms down (no MTLBuffer allocation per upload). The other 49 restarts are S5's |
| `game_frame` (1,500 draws, 42 switches, 200 stream writes, 5 uploads, 4 readers, 2 buffer copies) | all | commits ≈ 30–40; clear_passes ≥ 1 | commits ≤ 8 (≈3 budget + 2 copy waits + 1 flush); clear_passes 0; render_passes down by at least (old clear_passes + fences issued) |
| `clear_mid_pass` (new, below) | step 4 | render_passes 9; clear_passes 4 | render_passes 2; clear_passes 1 |

Also watch `gpu_waits` in `game_frame`. It must not rise: fewer commits make the existing flush-and-wait paths in buffer writes wait on larger command buffers. If it rises, stop and report.

### New scenario `clear_mid_pass` in `tests/bench/bench_passes.c`

Register it in `kScenarios` in `tests/bench/mgl_bench.c` (with an `extern` line), before `&bench_game_frame`. Model it on `pass_switch`: `bench_target`, `bench_grid`, `BENCH_VS`/`BENCH_FS_TEX_COL`, and a white texture.
- Setup:
  - target A 1920×1200 colour+depth; target B 512×512 colour+depth;
  - depth test `GL_LEQUAL`;
  - a grid; the program; the white texture on unit 0.
- Frame:
  ```
  bind A; glClear(COLOR|DEPTH)                         // deferred: load action
  50 draws (tiles 0..49)
  glEnable(SCISSOR); glScissor(0,0,960,600); glClearColor(0.2,0,0,1); glClear(COLOR); glDisable(SCISSOR)
  50 draws (tiles 50..99)
  glColorMask(1,1,1,0); glClear(COLOR); glColorMask(1,1,1,1)
  50 draws (tiles 100..149)
  glClearBufferfv(GL_COLOR, 0, (0,0.2,0,1))
  50 draws (tiles 150..199)
  glClear(DEPTH)                                       // whole, mid-pass (the game's FBO 7 "clear 500")
  50 draws (tiles 200..249)
  bind B; glEnable(SCISSOR); glScissor(0,0,256,256); glClear(COLOR|DEPTH); glDisable(SCISSOR)   // the game's FBO 2: scissored clear, no draws
  ```
  The tiles move with `frame` as in `ps_frame`, so stale content is caught.
- Verify:
  - tile 249 on A has its colour;
  - a pixel of A at (1900,1180), outside the tiles drawn after the `glClearBufferfv`, is (0, 51, 0);
  - B at (100,100) is the clear colour (0,51,0) or the glClearColor in force at that point;
  - B at (400,400) is unchanged from setup (black).
- Description: `"mid-pass scissored, masked, glClearBuffer and depth clears on a 1920x1200 target, then a scissored clear with no draws"`.

---

## GL conformance risks and how each is avoided

| Rule (GL 4.6) | Risk | How it holds |
|---|---|---|
| §4.1.2: a fence signals only once all commands before it have completed | the deferred signal lands before some of that work | The signal is encoded in `sealCurrentCommandBuffer`, just before commit, after everything recorded in that command buffer; earlier command buffers on the queue complete first. A waiting clear is applied at fence time (`applyPendingClearsKeepingPass`). Test `sync.a_fence_goes_off_only_after_the_work_before_it` |
| §4.1.2: SYNC_FLUSH_COMMANDS_BIT behaves as Flush after FenceSync | the flag ignored | An unsent own fence is flushed on the first wait whatever the flags; a sent one needs no flush |
| ClientWaitSync with timeout 0 must not block | the flush waits | `mtlFlush(ctx, false)` commits without waiting |
| §2.3 Flush: commands complete in finite time; glFinish: all done | the fence is still pending after glFinish | glFlush, glFinish and swap all commit through the sealing path. Test `sync.finish_signals_every_fence_made_mid_pass` and the existing `sync.finish_and_flush_are_observable` |
| A fence never goes from signalled back to unsignalled | event values going backwards | One event per command-buffer run; the value is the max sync name, which only increases. The shared-context path uses the same bookkeeping, then flushes |
| Footnote 3 and §5.2: waits from another context | a cross-context waiter hangs because the owner never flushed | A share group with more than one context keeps the immediate flush. The `shared_contexts` suite |
| A dropped (error) command buffer | its fences never signal | 3c re-encodes the pending signal on a fresh command buffer; `cleanupCommandBuffer` seals |
| §17.4.3: Clear and ClearBuffer* apply the pixel-ownership and scissor tests (box 0), sRGB conversion and the colour/depth/stencil write masks per draw buffer; nothing else (no blend, depth or stencil test, polygon mode or offset, sample mask, viewport) | the in-pass draw inherits draw state | `drawScissoredClear` sets its own pipeline (no blend; write mask from the GL masks), depth compare Always, stencil Replace with the stencil write mask, fill mode, cull none, depth bias 0, whole-target viewports. The scissor comes from `updateCurrentRenderEncoder` at call time. sRGB: the same attachment view as the pass, so conversion matches the load action (test 7) |
| Clears are not rendering for occlusion queries | in-pass clear samples counted | Visibility is disabled around the draw (4f); `newRenderEncoder` begins counting after its clear draw (4d.3). Test 10 |
| Draws before a clear are unaffected; draws after see it | wrong order inside the pass | Metal keeps API order per pixel within one encoder. Clears are taken at call time (never deferred unless whole with no pass open). Tests 1, 5, 8 |
| Clear values and masks are those in force at the call | later state leaks into a deferred clear | Only whole glClears are deferred, and their values are snapshotted (`_snap*`) as today. The load-or-draw decision is made at call time (`_clearIsDraw`) |
| ClearBuffer* on integer attachments; layered attachments clear every layer | the in-pass path is wrong on those | It uses the same `clearPipelineWithMasks:layers:` as today's scissored path (typed outputs, an instance per layer). Test 4 |
| Images a clear is waiting for, read or written by a copy or upload, see the clear | the blit exemption skips a clear that touches the image | `pendingClearTouches:` compares storage roots (`view_of` chains) of every colour/depth/stencil attachment of the framebuffer with the waiting clear; `newBlitEncoder`'s default stays "apply". Test 11 |
| §8.6 TexSubImage: earlier draws see the old texels, later ones the new | staging reused before the copy ran | The staging is tied to the command buffer the copy is in (step 5). Test 12 |
| No GL rule requires an implicit commit | — | The commit policy changes only performance; glFlush, glFinish, swap and fences keep their own commits |

---

## Order of work and stop conditions

1. **Step 1.** Build. Run `make tests && build/mgl_tests --filter perf,sync,framebuffer,shared_contexts,texture,readback,frame,clear,draw`. Add the step-1 test. Commit.
2. **Step 2.** Rewrite `leaving_a_framebuffer_sends_its_work` and add the step-2 tests. Run the same suites, then the bench `pass_switch` and `game_frame`. Commit.
3. **Step 3.** Add its tests. Run the suites plus `pbo_readback_fence`. Commit.
4. **Step 4.** Add its tests. Run the full GPU suite (`build/mgl_tests`): clears touch every rendering path. Add `clear_mid_pass` and run it with `tex_sub_image` and `game_frame`. Commit.
5. **Step 5.** Run the texture suites and `tex_sub_image`. Commit.

Stop and report, instead of improvising, if any of these happens:
- An existing test changes result, other than the one rewrite in step 2.
- A `[_currentCommandBuffer commit]` exists that cannot be routed through `commitCurrentCommandBuffer`/`sealCurrentCommandBuffer`.
- S5 added per-encoder binding caches that cannot be reset in `invalidateEncoderBindings`.
- S4 replaced `stageBufferWrite` in a way that leaves no single blit-encoder call to switch.
- `game_frame`'s `gpu_waits` per frame rises, or any of its pixel checks fails.
- `processGLState`'s encoder-ending conditions (framebuffer change, `DIRTY_FBO_BINDING`, depth/stencil gain) have changed, so `passTakesClearFor:clearing:` no longer mirrors them.

## Residual risks (not fixed here)

- An app that draws to one framebuffer forever without a switch, flush, finish, readback, fence poll or swap never commits. That is the same as today.
- `clearDefaultFramebuffer` (`rendering.c`) overwrites the glClearColor/glClearDepth/glClearStencil state when glClearBuffer* targets framebuffer 0. That is a pre-existing GL violation and out of scope.
- Error paths: a command buffer dropped with `.error` set still loses its *draws*, as today. Only its fences are rescued (3c).
- For a scissored glClear on a framebuffer with no pass open, the box covering the target cannot be detected, so the clear is drawn instead of being a load action. The pass count is the same; only a load replaces a clear. Computing the target size from the attachments would recover this if it ever shows in a profile.

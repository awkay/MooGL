# A GPU hang must not become GL_OUT_OF_MEMORY

## Goal and why

`KHR-GL46.texture_cube_map_array` failed now and then on a loaded machine: `image_op_vertex_sh` or
`image_op_tessellation_evaluation_sh` read wrong values at `[32,32,6]`, or `glTexStorage3D`
answered `GL_OUT_OF_MEMORY` and the CTS aborted the rest of the run. The library before the
performance work (`ac0d4da`) fails the same way.

## What happens

1. Those two cases copy three 32x32x6 RGBA32 cube-map-array images texel by texel in a loop run by
   ONE vertex invocation (one point; for the evaluation case, the post-tessellation vertex
   function). On a quiet machine MooGL's translation of it takes 6.0 ms of GPU time (the first
   draw 9-16 ms); under load the same draws took 8-15 ms.
2. The system sometimes kills such a command buffer as a hang (`MTLCommandBufferErrorDomain` 2,
   `kIOGPUCommandBufferCallbackErrorHang`; the system log shows a GPU restart) and ignores the
   next few submissions (code 4, `...SubmissionsIgnored`). Their work is lost: wrong values.
   Plain Metal does the same without MooGL. On a quiet machine a vertex function is killed once it
   has run about 14 ms, whatever the loop size (64x64x12 up to 256x256x12); a fragment function
   is allowed about 100 ms. Load stretches the draw's GPU time past that limit. Device memory in
   use was about 7 MB; nothing failed to allocate.
3. The completion handler counted each failed buffer (`recordGPUError`). From three in a row,
   `shouldSkipGPUOperations` put the renderer in a "recovery mode" for 15 seconds:
   - `createMTLTextureFromGLTexture` returned nil, so `glTexStorage*` / `glTexImage*` raised
     `GL_OUT_OF_MEMORY`: the CTS abort;
   - on entering the mode it called `clearProblematicGPUState`, which commits the current
     command buffer; from `newRenderEncoder` that left no command buffer, and the draw was
     dropped;
   - an ignored submission (code 4) also sent `resetMetalState` to the main queue, where it
     would run against the renderer while the GL thread uses it.
   After one hang the same queue takes work again at once. **After two or three hangs close
   together it does not:** Metal answers every later command buffer on that queue with code 4,
   "Ignored (for causing prior/excessive GPU errors)", for as long as the queue lives (still
   ignored after 15 s in a plain-Metal probe), while a new queue takes work at once. What ended
   that state was a new queue:
   - in a GUI application, the main-queue `resetMetalState`, within about 0.2 s;
   - in a headless process (glcts) the main queue is never drained, so it was
     `flushCommandBuffer`'s check right after commit, which slept 1 s on the GL thread and then
     recreated the queue. It ran in 28 of 30 of the CTS runs here; when it lost the race the
     ignored window lasted 65 s in the reviewer's probe.

The throttle came in with the QEMU integration (`676bfde`, January 2026), commented as keeping a
virtualised AGX command queue out of an error state by letting it rest. Nothing in the tree
tests or documents that behaviour, and on real hardware the queue needs no rest. Whether a
paravirtualised GPU does was not checked here.

## Change (`src/MGLRenderer.m`)

- Remove `shouldSkipGPUOperations`, `clearProblematicGPUState`, `enableMinimalFunctionalityMode`,
  `_gpuErrorRecoveryMode` and `_lastGPUErrorTime`, and their calls in
  `createMTLTextureFromGLTexture` and `newRenderEncoder`.
- `commitCommandBufferWithAGXRecovery:`: a failed buffer is counted and nothing is reset or
  refused. The loss is told on stderr at the default log level, once when a run of failed
  buffers starts (with Metal's reason, e.g. "Discarded (victim of GPU error/recovery)") and once
  with the count when a buffer completes again. GL 4.6 core section 2.3.2: under the default
  `NO_RESET_NOTIFICATION` nothing is reported, and footnote 7 recommends that context state is
  not lost whatever happens.
- `zeroNewTexture`: a nil zero buffer leaves the new texture unzeroed (GL leaves storage without
  data undefined) instead of blitting from nil.
- Test-only switch `MGL_TEST_FAIL_COMPLETIONS` (`MGLset`): the next n command buffers committed
  through `commitCommandBufferWithAGXRecovery:` are reported complete with an error.

## Change, second part: one recovery for an ignored queue, and no lost signals

The first change removed the main-queue reset and left only the racy post-commit check, with its
1 s sleep. Replaced by one mechanism, on the GL thread:

- **Detect.** A completion handler, or the post-commit check, that sees
  `MTLCommandBufferErrorAccessRevoked` (4) records which queue was ignored (`_ignoredQueue`, the
  buffer's `commandQueue`). Nothing else happens there. The handler notes it before it raises the
  buffer's signals, so a thread woken by one of them finds the queue already marked.
- **Replace.** Every command buffer the GL thread makes, live or side, is made from
  `[self workQueue]`. It takes the recorded queue (an atomic exchange with NULL) and replaces the
  queue (`replaceCommandQueue`) only if the recorded one is still the current one. A late report
  from a queue already replaced is passed over, so one ignored queue gives exactly one
  replacement. No sleep, no dispatch to another thread. Counted in `MGL_STAT_QUEUE_RESETS`.
  `resetMetalState` replaces the queue the same way. Exceptions: the present thread (below) and
  the drain buffer, which is made on the old queue on purpose.
- **Lost work is counted.** `MGL_STAT_IGNORED_QUEUE_COMMITS` counts command buffers committed to
  a queue that has been replaced or reported ignored. Every commit site goes through
  `commitSide:` or, for the live buffer, `noteCommitQueue:` (the present thread aside). That
  number is what the tests watch: the test switch leaves the queue working, so pixels cannot show
  that work went to an ignored queue.
- **What hangs on the old queue:**
  - committed command buffers and their completion handlers keep the old queue alive and
    complete on it. `replaceCommandQueue` commits an empty buffer to the old queue and waits for
    it, so no work on the new queue overtakes them (two queues are not ordered against each
    other). On an ignored queue that wait is over at once;
  - fences and frame events those buffers were to signal: raised from the CPU (below);
  - scratch memory tied to them: recycled by their handlers, as before;
  - uploads in flight (`noteUpload`): keyed by the queue each went to (now `cmd.commandQueue`),
    and complete before that wait returns;
  - the present thread: makes its command buffer from `_commandQueue` and commits it while
    holding `_queueLock`. The swap takes the same lock, so a frame goes either to the old queue
    ahead of the drain or to the new queue, never to the old queue after it. The present thread
    never calls `workQueue` (the replacement drains on the GL thread);
  - side buffers (uploads, zero fills, remakes, stand-in clears, re-sent signals): made through
    `workQueue`, so none made after the report goes to the old queue;
  - an upload batch or live buffer already open on the old queue when it is replaced: lost with
    it, as everything sent to an ignored queue is, and counted. It is not cut short at the swap,
    because a caller may be encoding into it or hold scratch tied to its completion;
  - the GPU-time accounting of the measure branch (`MGL_STAT_GPU_*`, `addGPUTimeOf:` at
    `78d6b4d`), when merged: it adds each buffer's `GPUStartTime`/`GPUEndTime` in its handler,
    so it is per buffer, not per queue, and it skips the zeros an ignored buffer reports. Its
    union of intervals assumes buffers complete in the order they started. That holds across the
    swap, because the drain wait keeps old-queue and new-queue buffers from overlapping. The drain
    buffer itself is empty and carries no time.
- **Lost signals.** A signal encoded in an ignored command buffer never comes. A fence on it made
  `glClientWaitSync` run to its full timeout (forever with the largest), and a GPU-side wait on it
  (`glWaitSync`, the next frame's wait on `_shownEvent`, the present queue's wait on
  `_presentEvent`) held its queue 5 s until the system killed it as a GPU timeout. One mechanism
  covers every such signal: `signal:value:` encodes the signal on the live command buffer and
  records the (event, value) pair with it. The fence seal, the shown event and the present event
  all go through it. When the buffer completes with any error, or its commit throws, each pair is
  raised from the CPU (`raiseLostSignal`, only ever upwards). If the buffer is dropped instead
  (`newCommandBuffer`), its pairs and its pending fence are signalled again on an extra buffer,
  whose handler raises them if that one fails too. `_shownEvent` is now a shared event so that it
  can be raised.
- **Adding a kind of signal** (for example an atomics event): make it an `MTLSharedEvent`, and
  encode its signal with `[self signal: event value: v]` on the live command buffer, never with
  `encodeSignalEvent:` directly. Nothing else is needed: the dropped, failed and unsent cases all
  come from that one call. A signal encoded on a side buffer is not covered.
- **What a fence on lost work reports: signalled.** It is the only answer that cannot deadlock an
  application. It is also what GL asks of a lost context, by analogy only, since the context
  here is not lost: GL 4.6 section 2.3.2 says commands that might block a polling application
  "may not block indefinitely", and `GetSynciv(SYNC_STATUS)` returns `SIGNALED`.
- **Removed:**
  - `validateMetalObjects`' static throttle (a third, divergent throttle);
  - the commit-exception reset sent to the main queue (unreachable, and racy);
  - the post-commit sleep and reset in `flushCommandBuffer`;
  - the dead "queue has no class" recreation in `newCommandBuffer`;
  - `commitUpload`'s per-buffer "texture upload failed" line. Upload buffers now go through the
    same bounded report and set the same flag.
- **`cleanupCommandBuffer`** commits through `commitCurrentCommandBuffer`, so those buffers get the
  handler too.
- **Test switch `MGL_TEST_FAIL_COMPLETION_CODE`:** the error the failed buffers report. With 4
  they report "ignored", and `signal:value:` leaves out every signal they carry (fence, shown and
  present events), as Metal never runs them.
- **`GL_RESET_NOTIFICATION_STRATEGY`** answers `NO_RESET_NOTIFICATION` (table 23.74). It raised
  `INVALID_ENUM`, although `GL_KHR_robustness` is advertised and the query is core since 4.5.
  This agrees with `GetGraphicsResetStatus` always returning `NO_ERROR` and with `CONTEXT_FLAGS`,
  which has no robust-access bit.
- **`GL_CONTEXT_ROBUST_ACCESS` (0x90F3)** answers `FALSE`, from the same `CONTEXT_FLAGS` bit. It
  raised `INVALID_ENUM`. It is not ES-only: KHR_robustness lists it under "New Tokens" as
  accepted by `GetBooleanv`, `GetIntegerv` and `GetFloatv`, with no suffix in GL (the suffix
  rule is the only GL/ES difference); issue 7 names it as the way to ask; issue 5d defines the
  query "for both GL and ES" and aliases it with the flag bit. GL 4.6 core itself has only the
  flag bit.

## What must still hold

- The lost work of a killed command buffer stays lost; this does not make those two cases pass
  when the system kills their draw. It stops one lost draw from failing every texture
  allocation and draw for the next 15 seconds and from aborting the run.
- Nothing on the per-draw path. Per command buffer committed: the switch is one branch, one
  queue comparison for the lost-work count, and each promised event is one array entry. Per
  command buffer made: one atomic load in `workQueue`.

## Not done

- **Lost staged writes:** a buffer's CPU copy and its GPU copy can disagree after an ignored
  window (`glBufferSubData` reads back the CPU copy). The spec allows this under
  `NO_RESET_NOTIFICATION`.
- **Present-thread buffers** are not counted in the loss report nor in
  `MGL_STAT_IGNORED_QUEUE_COMMITS`.
- **No test yet for the shown and present events under code 4.** The switch covers them
  (`signal:value:`), but they are only signalled on a window's swap, and the window tests need an
  unlocked screen.
- The translated vertex loop spends two thirds of its time in the sparse-texture page checks
  (`spvPageMissing`) emitted on every image load and store, even when no bound image is sparse.
  For the CTS case at 32x32x6 on a quiet machine: 5.8 ms as generated, 5.8 ms with the
  "any pages?" test hoisted to function entry, 2.2 ms with the function unswitched once at entry
  (one loop without checks, one with), 1.7 ms without checks, 2.3 ms hand-written. So the cost is
  the guarded write inside the loop, not the parameter load. Unswitching in SPIRV-Cross's
  `sparse_image_guard` emission (or building a guard-free variant of a program and choosing it
  when no bound image unit is sparse) would put such shaders back near the natural cost, three
  times further from the kill; it is a shader-generation change in the SPIRV-Cross fork, not made
  here.
- Lost work is not resubmitted and not reported through GL: `glGetGraphicsResetStatus` always
  answers `GL_NO_ERROR` and MooGL has no robust context. A killed buffer must not be replayed (it
  would be killed again); a victim of another process's hang could be, but Metal cannot recommit
  a command buffer, so that needs the encoded work kept for re-encoding.

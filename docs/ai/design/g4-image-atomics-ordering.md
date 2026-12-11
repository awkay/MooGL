# G4: order work after image atomics with an event

> Design note for the GPU pass of the performance work, written after the code, which went through two reviews and a re-review. It records the Metal fault, the mechanism and where each piece lives. **The code and its tests are the authority:** `src/MGLRenderer.m`, from `atomicsWereDone` on, and `tests/gpu/test_atomics.c`.

## 1. The fault, in Metal alone

Metal misses image (texture) atomics in work that only its hazard tracking orders after them. The fault was found on an Apple M1 Pro and nowhere else checked. The reproduction is a standalone Metal program kept with the performance pass's notes (`mtl_atomic.m`).

| After the atomics | Missed |
|---|---|
| a blit out of the texture (compute atomics; one command buffer) | 923 of 3000 |
| the same, the blit in the next command buffer, no wait | 16 to 1350 of 3000 |
| fragment atomics, then a compute read, next buffer | 287 of 300 |
| compute atomics, then a render pass reading the texture, next buffer | 2968 of 3000 |
| texture-buffer atomics, then a blit of the buffer | 7 of 3000 |
| compute atomics, then a compute read; device-buffer atomics, then a buffer blit | 0 |
| any of these with an `MTLEvent` signalled after the atomics and waited for before the work | 0 |
| a signal and a wait at the end of the atomics' buffer, the work in the next buffer with no wait | 0 of 3000 |

GL (§7.13.2) requires the reads to see the atomics once the application has issued the right barrier. Blits read the texture whether or not a barrier was issued: the GL readers that copy (`glReadPixels`, `glGetTex(ture)(Sub)Image`, `glCopyTex(Sub)Image*`, `glCopyImageSubData`, `glBlitFramebuffer`) and the driver's own copies (`keepLevels:from:`, the image-shadow copy-in and copy-back).

## 2. Mechanism

- **Stamp.** `atomicsWereDone` runs at every draw (`processGLState`) and dispatch of a program that does image atomics.
  - Which programs do is worked out once per link (`programImageAtomics`, on `link_serial`).
  - It stamps the original of every texture an atomic image unit names: `Texture.atomic_epoch` set to `ctx->gpu_epoch`, and `atomic_ctx`.
  - It notes `_atomicsEpoch` and `_atomicsUnsignalled`.
- **Signal.** One `MTLSharedEvent` per renderer (`_atomicEvent`). A buffer sealed while it holds atomics that are not yet signalled signals the next value (`sealCurrentCommandBuffer`, `signalAtomics`).
- **Order.** `orderAfterAtomics` signals on the live buffer if needed, then encodes a wait for the last value signalled, then records `_atomicsOrderedEpoch`.
  - It never waits on the GL thread.
  - Everything recorded after it, in this buffer and in later ones, runs after every atomic recorded before it.
- **Who orders.**
  - `settleAtomicsOf:` orders before a blit out of a stamped texture that is neither idle nor ordered, then clears the stamp. It is called from the five GL readers, `keepLevels:from:` and the shadow copy-in.
  - `copyBackImageShadows` orders while the live buffer holds atomics.
  - `mtlMemoryBarrier` orders, for any bit, while atomics are neither idle nor ordered.
- **Restamp.** `restampAtomics` runs after a commit captures its done epoch, and at an ordering point other than `glMemoryBarrier`. While a program with image atomics is current, it bumps `gpu_epoch` and stamps again. The reason: a draw is stamped before it is encoded, and its setup can commit (a texture's first use as an image) or order in between. A barrier is never inside a setup; restamping there made every later barrier order again.
- **Counter.** `MGL_STAT_ATOMIC_ORDERINGS` counts each `orderAfterAtomics`. The deterministic tests count orderings at a barrier; the loaded tests show that an ordering protects the data.

## 3. Lost signals

Metal never fires the signals of a buffer that fails, that it ignores after GPU hangs (error code 4), or that is dropped before its commit. A GPU wait for such a value holds the queue until the system kills the waiting buffer after 5 s.

The atomics signal (`signalAtomics`) goes on the live buffer through `signal:value:`, the renderer's one way to put an event value on it. That makes it a promise of the buffer, and the promise is kept whatever becomes of the buffer:
- run: the GPU signals it;
- failed or reported ignored: the buffer's completed handler raises it from the CPU (`commitCommandBufferWithAGXRecovery:`). An ignored buffer's signals are left out when they are encoded, as Metal never runs an ignored buffer;
- its commit throws: raised at once;
- dropped uncommitted: sent again on a buffer of its own (`resendDroppedSignals`). That is called from `newCommandBuffer`, and from `liveCommandBuffer` when it replaces a buffer dropped without its commit.

Before the join with the GPU-hang fixes this branch had a parallel raise of its own. It covered a failed buffer's handler, a throwing commit and a dropped buffer, and it went away into the promises. The `liveCommandBuffer` path was the one place the promise list did not reach before: a dropped buffer's promises rode on the next commit and were raised only if that one failed.

Raising past a value whose work still runs releases its waiters early. That gives wrong data on a path that has already lost work, not a hang.

Tests: `atomics.a_read_after_atomics_on_an_ignored_buffer_does_not_hang` and its failed-buffer guard, through `MGL_TEST_FAIL_COMPLETIONS`. A throwing commit and a dropped buffer cannot be provoked.

## 4. Cost

- **Per draw:** the cached `programImageAtomics` compare, as before this work.
- **Per barrier:** one compare, plus an event pair when atomics are pending.
  - A compute-only workload that does atomics and then a barrier now ends its compute encoder at the barrier.
  - No benchmark scenario has image atomics.
- **Per commit:** the restamp test.
- **No GL-thread wait anywhere.** Every test in `test_atomics.c` asserts the GPU waits its read makes.

## 5. Tests and what they do not cover

`tests/gpu/test_atomics.c` runs one sequence per test, parameterised by how the atomics are made and how they are read.
- Each was seen failing with its part of the fix off, except the fragment-read guard.
- The shapes that lose rarely, or not at all, unless other work shares the GPU start a load child (`startGpuLoad`) and run more rounds. The load is long fragment work or long dispatches, whichever made that shape lose more often. Run alone, the vertex read lost 0 of 40 in one set of runs and 3 to 7 in another; the rate depends on what else the GPU is doing.

Not covered:
- **The ordering-point restamp.** No shape tried loses data without it; see `restampAtomics`.
- **Lost signals of a throwing commit or a dropped buffer.** Neither can be provoked; a failed or ignored buffer can (§3).
- **Multisample image atomics.**
- **GPUs other than the M1 Pro.**

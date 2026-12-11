# G0 — GPU time: `MGL_STAT_GPU_NS`, `MGL_STAT_GPU_UNION_NS` and `gpu_ms`

The first item of the GPU pass (research report 3.2, items 2 and 6). Everything else in that pass
is judged by these numbers, so they have to be complete, cheap and repeatable.

## What is counted

Every command buffer the renderer commits, with its `GPUEndTime - GPUStartTime`, which Metal sets
before the buffer's completed handlers run. There is no single commit path, so each one is hooked:

| Path | How |
| --- | --- |
| `commitCommandBufferWithAGXRecovery` (the frame's work: flush, finish, swap, `commitCurrentCommandBuffer`) | its existing completed handler adds the time; no new block |
| the cleanup commit of a buffer being abandoned (`cleanupCommandBuffer`) | `timeOnGPU:` |
| side buffers: texture remake, zero fill of a new texture, compressed and depth-stencil uploads, the emergency fill, the dropped-buffer fence signal, multisample and depth zero fills | `timeOnGPU:` |
| `commitUpload:` and the present copy (`presentPending`) | their existing completed handlers add the time |

`grep -n '\] commit\]\|commit\];' src/MGLRenderer.m` lists every commit; each is one of the above.

## Two numbers

- `MGL_STAT_GPU_NS`: the sum of every buffer's interval.
- `MGL_STAT_GPU_UNION_NS`: the length of the union of the intervals. Consecutive buffers overlap on
  the GPU (Metal may start the next before the last has ended), so the sum
  can exceed the time the GPU was busy; the union cannot. It is kept by extending the latest end
  seen, which is exact when buffers complete in start order (true on one queue). The present copy
  waits on an event inside its buffer, so its interval can include waiting; the union absorbs it,
  the sum does not. **`gpu_ms` uses the union.**

Both are `GLuint` nanoseconds through `MGLget`: the low 32 bits, wrapping every 4.29 s. Take
differences as `GLuint` over spans shorter than that, as `mgl_bench` does.

## Thread safety and completeness

- Handlers run on Metal's thread. They add under `_gpuTimeLock` (an `os_unfair_lock` in the
  renderer, not the context, so a handler that runs after the context is freed touches nothing
  freed; the block keeps the renderer alive).
- `_gpuTimesOwed` goes up on the committing thread before the commit and down in the handler after
  the time is added. A failed commit in the AGX path gives it back, with `_handlersInFlight`.
- `MGLget(MGL_STAT_GPU_*)` waits for `_gpuTimesOwed` to reach zero (yield, then 50 µs sleeps, two
  seconds at most, then a warning). That wait is what makes `glFinish(); MGLget(...)` see every
  buffer committed before the `glFinish`: `waitUntilCompleted` returns once the buffer has
  completed, but Metal does not promise its completed handlers have run by then. Called without
  a `glFinish` the read waits for committed work to finish; work not yet committed is not counted.
- A nil buffer (a side path that runs before the queue exists) owes nothing. Counting one made
  every read wait the full two seconds; the test checks a read after `glFinish` is fast.

## Cost

On the committing thread: one atomic add per commit, plus one completed-handler block on side paths
that had none. Nothing per draw. On the handler thread: reading `GPUStartTime` and `GPUEndTime`
costs 34 ns a buffer (a standalone probe), plus the lock.

`cpu_ms`, five interleaved rounds, `--no-gpu-time` so the bench's own read is out of it: 
`game_frame_ranged` +0.2%, `stream_submit` +3.6%, `draws_uniform_table` +3.7% (1.074 -> 1.114 ms).
A layout-only control (the baseline plus an unused function) moved `stream_submit` by +2.5% and
`draws_uniform_table` by +0.1%; the same change without the handler's time reads gave +1.5% on
`draws_uniform_table`. The added work cannot cost 40 µs a frame on a scenario with one commit a
frame, so code layout is the suspect, not proven (the control shifted less code than the change).

## mgl_bench

- `gpu_ms` (and `_p10`, `_p90`): per frame, the change of `MGL_STAT_GPU_UNION_NS` from the
  `glFinish` before the frame to the one after it. The reads are outside the timed spans.
- `stat_gpu_ns`, `stat_gpu_union_ns`: the same span, in ns. The other `stat_*` stay over the
  `cpu_ms` span; `read_stats` skips the two GPU entries because reading them waits for the GPU.
- Windowed scenarios: GPU time is not split into frames (no `glFinish` per frame); `gpu_ms` is the
  loop's total over the frames drawn, and no `_p10`/`_p90` is written.
- `NSTATS` now equals the `kStats` count (a `_Static_assert` keeps it so); four counters that were
  silently dropped are reported again.
- `gpu_fill_2560_x{1,4,16,64}` calibrate it: a clear plus N additive full-screen textured quads
  into a 2560x1600 RGBA8 FBO.

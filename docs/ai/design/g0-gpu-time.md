# G0 — GPU time: `MGL_STAT_GPU_UNION_NS` and `gpu_ms`

The first item of the GPU pass (research report 3.2, items 2 and 6). Everything else in that pass
is judged by these numbers, so they have to be complete, cheap and repeatable.

## What is counted

Every command buffer the renderer commits, with its `GPUEndTime - GPUStartTime`, which Metal sets
before the buffer's completed handlers run. There is no single commit path, so each one is hooked:

| Path | How |
| --- | --- |
| `commitCommandBufferWithAGXRecovery` (the frame's work: flush, finish, swap, `commitCurrentCommandBuffer`) | its existing completed handler adds the time; no new block |
| the cleanup commit of a buffer being abandoned (`cleanupCommandBuffer`) | `commitTimed:` |
| side buffers: texture remake, zero fill of a new texture, compressed and depth-stencil uploads, the emergency fill, the dropped-buffer fence signal, multisample and depth zero fills | `commitTimed:` |
| `commitUpload:` and the present copy (`presentPending`) | their existing completed handlers add the time |

`grep -n '\] commit\]\|commit\];' src/MGLRenderer.m` lists every commit; each is one of the above.

## One number: the union

`MGL_STAT_GPU_UNION_NS` is the length of the union of the buffers' intervals, kept by extending the
latest end seen. That is exact when buffers complete in start order. Even on one queue that does
not always hold: a short side buffer that runs inside a long one completes first, and the part of
the long one before it is then lost. The review's per-buffer interval log found 69 such inversions
in `game_frame`, 6-8 µs a 15 ms frame (0.05% low); every other scenario was exact. The present copy
waits on an event inside its buffer, so its interval can include waiting; the union absorbs it.
**`gpu_ms` uses the union.**

What it measures is the time this renderer's buffers were on the GPU, which is not the same as
shader work. It includes the time a committed buffer waits behind earlier ones, another context's
work running in between, and other processes' GPU load: 400 buffers committed back to back give a
union equal to the wall time. So read it under the exclusive lock, with one context.

A sum of the intervals (`MGL_STAT_GPU_NS`) was in the first version and is removed. Metal starts the
next buffer before the last one ends (its `GPUStartTime` is earlier than the previous `GPUEndTime`),
so the sum grows with the number of buffers, not with the work. The reentry lane split the same six
passes into 1, 2, 3 and 6 command buffers: the union was 1.31, 1.30, 1.30 and 1.29 ms; the sum was
1.31, 1.93, 2.81 and 5.17 ms. Nothing needed it, and it invited the wrong reading.

The value is `GLuint` nanoseconds through `MGLget`: the low 32 bits, wrapping every 4.29 s. Take
differences as `GLuint` over spans shorter than that, as `mgl_bench` does.

## Thread safety and completeness

- Handlers run on Metal's thread. They add under `_gpuTimeLock` (an `os_unfair_lock` in the
  renderer, not the context, so a handler that runs after the context is freed touches nothing
  freed; the block keeps the renderer alive).
- `_gpuTimesOwed` goes up on the committing thread once `commit` has returned (`oweGPUTime`) and
  down in the handler after the time is added, so a commit that throws leaves nothing owed (before,
  the cleanup commit raised it first, and a throw there would have made every later read wait two
  seconds). The handler can run first and take the count below zero for a moment; a read on another
  thread then (only the present copy commits off the GL thread) could stop waiting a moment early.
  The AGX path raises it before its commit and gives it back, with `_handlersInFlight`, if the
  commit throws.
- `MGLget(MGL_STAT_GPU_UNION_NS)` waits for `_gpuTimesOwed` to reach zero (yield, then 50 µs sleeps, two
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

Later rounds (five interleaved each) put the same `draws_uniform_table` change anywhere from -2.3%
to +3.9% depending on the build: a control that shifts all of MGLRenderer.m's code +0.5%; the time
read moved to a second handler +1.8%, to the end of the handler +2.8%; the tree with the next
commits on top -2.3%. `game_frame`, `game_frame_ranged` and `redundant_state` stayed within ±1.2%.
No placement of the handler code removes it and none adds it reliably, so it is treated as
build-to-build variation, not a cost of this change.

## mgl_bench

- `gpu_ms` (and `_p10`, `_p90`): per frame, the change of `MGL_STAT_GPU_UNION_NS` from the
  `glFinish` before the frame to the one after it. The reads are outside the timed spans.
- `stat_gpu_union_ns`: the same span, in ns. The other `stat_*` stay over the `cpu_ms` span;
  `read_stats` skips the GPU entry because reading it waits for the GPU.
- Windowed scenarios: GPU time is not split into frames (no `glFinish` per frame); `gpu_ms` is the
  loop's total over the frames drawn, and no `_p10`/`_p90` is written. The 32-bit stat wraps after
  4.29 s of GPU time, so a windowed loop reads it every 2 s of wall time (a renderer's union cannot
  grow faster than the clock) and adds up in 64 bits; that read waits for the GPU, and the next
  frame's interval starts after it.
- A GPU-time read that has to wait for committed work counts in `MGL_STAT_GPU_WAITS` (it did not,
  and blocked 55 ms unseen). `mgl_bench` reads it after a `glFinish` and outside the `cpu_ms` span,
  so the bench's `gpu_waits` is unchanged. With reads on, `cpu_ms` is +0.5% to +2.7% higher (the
  review's 5 rounds): compare `cpu_ms` only between runs with the same `--no-gpu-time` setting.
- `NSTATS` is the `kStats` count, taken from the array (a separate constant fell four short and
  clang dropped `draw_buffers_made`, `texture_refills`, `restart_indices_scanned`,
  `gs_index_lists`); they are reported again.
- `gpu_fill_2560_x{1,4,16,64}` calibrate it: a clear plus N additive full-screen textured quads
  into a 2560x1600 RGBA8 FBO.

## `MGL_GPU_TIME_REPORT`: totals at exit, for programs run unchanged

An external harness (IDKEngine, SuperTuxKart, GLQuake) cannot use `MGL_STAT_GPU_UNION_NS`: each read
waits for every committed buffer, and the value wraps every 4.29 s. With `MGL_GPU_TIME_REPORT=<file>`
the library keeps process-wide 64-bit totals and appends one line to the file at exit:

```
moogl-gpu-time program=… pid=… presents=4 contexts=1 window_ns=31623042 gpu_union_ns=30352417 gpu_after_window_ns=11510667 command_buffers=9 after_s=0.2 owed=0 frames=4 wall_ns=31623042 gpu_ms_per_frame=7.5881 fps=126.49 gpu_busy=0.960
```

Everything is over one window: from the present that opens it (the first present, or the reset
below) to the last present, all contexts together.

- `presents`: presents after the one that opened the window. `contexts`: contexts that presented in
  it.
- `window_ns`: the window's length.
- `gpu_union_ns`: the union of the command buffers' GPU intervals, cut to the window. It cannot
  exceed `window_ns`.
- `gpu_after_window_ns`: GPU time after the last present, left out of the union. That is work drawn
  after the last present, or a frame still running when the present came back (a present does not
  wait for the GPU).
- `command_buffers`: buffers whose GPU interval ends after the window opened, including those in
  the after-window part.
- With one context: `frames` (= `presents`), `wall_ns` (= `window_ns`), `gpu_ms_per_frame`, `fps`,
  and `gpu_busy` (union / window). With several contexts these are left out, because the presents of
  all contexts are counted together.
- `MGL_GPU_TIME_REPORT_AFTER=<seconds>` opens the window again at the first present at least that
  long after the first present, to leave out start-up (shader compiles, loading screens). GPU time
  before it is cut off.
- Written from an `atexit` handler: a return from `main` or `exit()`. Not written on `_exit`, a crash
  or a fatal signal. It waits up to 2 s for buffers still running; `owed` says how many it gave up
  on.
- "Last context destroyed" is not used: a program can destroy its last context and make another,
  and the library cannot tell which is last.

The union is cut to the window by construction:

- Intervals arrive in completion order. That is mostly, but not always, start order (several
  contexts, the present copy).
- The last present is not known until exit.
- So recent intervals are kept as a sorted set of disjoint spans (up to 1,024, merged on arrival).
- A span is folded into a settled total once it ended before the latest present and more than half
  a second before the newest end seen.
- At exit, the spans are cut at the last present.
- When the set is full (1,024 disjoint spans since the latest present: a loading phase with idle
  gaps, or a lot of work after the last present), the oldest span is folded early. Its part before
  the latest present goes to the settled total, the rest to a pending total. A folded buffer has
  completed, so any later present comes after all of it and moves the pending total into the
  window; without one it is reported as `gpu_after_window_ns`. The only estimate is a present
  whose clock was read before such a buffer ended but which took the lock after the fold: it moves
  at most the time since the previous present.
  - The first fix (`3931b1b`) cut the folded span at the latest present so far and dropped the
    rest. The review lost 62% of 2,700 separated buffers that way; the test, with 1,500, lost
    about a third.
- The union is written as computed. Only an excess over `window_ns` of 1 µs or less (rounding of
  the parts to whole ns) is clamped. `3931b1b` clamped any excess, which made "union ≤ window"
  true by construction and its test unable to fail; the test now also checks the union against
  the renderer's own `MGL_STAT_GPU_UNION_NS` for the same buffers.

The first version (`8f0baf0`) did not do this:

- It extended a running union to the end of every buffer, while `wall_ns` stopped at the last
  present.
- IDKEngine, which draws after its last present, reported `gpu_union_ns` at 112% of `wall_ns`.
- The test reproduces that shape: the old library wrote union 40.0 ms against wall 30.1 ms.
- That version also counted two contexts' presents as frames, which doubled `fps`.

Off unless the variable is set: the hooks check one static flag. Nothing per draw. The spans are
updated in the completed handlers that already compute each buffer's interval, under their own
lock; presents are counted after each swap.

# Performance work in this fork

This document describes the performance changes made in awkay/MooGL on top of upstream MooGL v0.7.0: how the problems were found, what each change does, what was measured, and how far the results are likely to carry to programs other than the one they were found in.

The short version: the changes cut the CPU time the driver spends per frame and the number of Metal render passes a frame needs. They do not change how much work the GPU does per pixel.

## How the problems were found

The work started from one application, Project Zomboid with the Viewpoint first-person mod, which ran but was slow. Four things did most of the finding.

1. **A benchmark frame shaped like the application's.** A trace of what one frame of the game does (`MGL_DEBUG_FRAMES`: framebuffer switches, programs, draws, buffer writes, readbacks) was turned into a headless scenario in `build/mgl_bench`, `game_frame_ranged`. That made every measurement repeatable without anyone playing the game.

2. **Counters in the driver.** `MGLget(NULL, MGL_STAT_*, &value)` reports, per frame: render passes, command-buffer commits, GPU waits, buffer and texture binds sent to Metal, pipeline lookups and reuses, uniform uploads, direct and staged buffer writes. The first run of the game-shaped frame showed the main problems as counts:
   - 239 render passes for 42 framebuffer switches, because every small buffer write ended the open pass;
   - waits for the GPU in the middle of a frame;
   - every buffer, texture and sampler sent to Metal again on every draw.

3. **Reading the per-draw path.** For each step the driver takes before a draw, the question was whether it needs to happen when nothing has changed. That found state setters that marked state dirty when set to the value they already had, a linear search for uniform locations, and pipeline lookups repeated with identical inputs.

4. **One scenario per suspicion.** Each idea got its own small scenario, so a change was measured alone and then again in the game-shaped frame.

A sampling profiler was not used; `sample` hangs in the environment this was done in. The counters turned out to suit the problem better, because the large costs were structural (too many passes, too many waits) and show up as counts, not as one hot function.

### Measurement rules that mattered

- **Quiet machine.** Timings taken while a conformance run was using the GPU were thrown away and redone.
- **Interleaved rounds.** Before and after libraries run alternately, five rounds, and the median is reported.
- **Check the comparison is real.** One early comparison measured a library against itself, because macOS drops `DYLD_LIBRARY_PATH` when a script starts under `/bin/bash`. The redo found that a change believed to be a gain was 8% slower per draw, which was then fixed.
- **Tune by measurement.** The commit budget (below) was first set to 512 draws and raised frame time by 31%; measuring a range of values put it at 64.

## The changes

Each entry says what was slow, what changed, and which programs it helps.

### Streamed buffers

- **Stuck dirty bits and an orphan pool.** A buffer's dirty bit could stay set after its data was sent, so it was sent again; and every `glBufferData(NULL)` orphan allocated a new Metal buffer. Dirty bits are now cleared when the data lands, and orphaned storage comes from a pool. Helps anything that orphans buffers each frame: sprite batchers, UI libraries, particle systems.
- **Direct writes into ranges the GPU is not using.** `glBufferSubData` used to be staged as a separate copy, which ends the open render pass. The driver now tracks, per buffer, which byte ranges pending GPU work can still read or write. A write to bytes outside those ranges goes straight into memory. Helps anything that streams into a ring buffer.
- **`glCopyBufferSubData` as a GPU blit.** When a CPU copy would have to wait for the GPU, the copy is recorded as a blit in command order.
- **Readers and writers that respect pending GPU work.** CPU reads that could see a buffer's CPU copy before pending GPU writes land now wait only when they must, and CPU writers that bypassed the write guard go through it. These are what make the direct writes safe; they are correctness changes that the speed-up depends on.

### Passes and command buffers

- **Commit budget.** The command buffer is committed at a framebuffer switch once 64 draws or dispatches have been recorded, not at every switch and not only at the end of the frame. Committing too rarely delays the GPU's start; too often costs CPU.
- **Fences ride on the command buffer.** `glFenceSync` no longer forces a commit by itself when a pass is open.
- **Clears drawn into the open pass.** A scissored, masked or mid-pass clear is drawn into the current pass instead of starting a new one.
- **Upload staging is pooled.**
- **A flush with nothing recorded commits nothing.** A `glFlush`, `glFinish` or fence right after a swap used to open an empty pass and commit an empty command buffer every frame.

### Per-draw cost

- **No-op state setters.** Setting state to the value it already has returns early and marks nothing dirty.
- **Uniform location table.** Each program has a table from location to uniform; `glUniform*` no longer searches. Driver-internal uniforms are cached, and uniforms whose value did not change are not uploaded.
- **Per-slot records of what Metal already has.** For each buffer, texture and sampler slot of the open encoder, the driver records what it last sent. A draw sends only what differs.
- **Encoder state once per draw, pipeline reuse.** Viewport, scissor, cull and depth-stencil state are sent when they change. If the inputs to the render pipeline are the same as for the previous draw, the previous pipeline is used without a lookup.

### Presentation

- **Swap without a copy.** On a swap, the back buffer's texture becomes the front buffer. The new back buffer copies the shown frame back only if the application reads or partly draws over it before clearing it, which GL allows it to do.
- **Present-path details.** The command buffer is committed before the next drawable is requested, the present blit does not load a target it overwrites entirely, and the window's layer is framebuffer-only.

### Textures

- **In-place partial uploads.** A `glTexSubImage*` into a packed depth-stencil texture, or a `glCompressedTexSubImage*`, used to rebuild the whole texture from the CPU copy. It now uploads the region in place, in command order.

### Regressions caught and fixed along the way

Review and conformance runs after the first round found speed regressions introduced by later correctness fixes. They are listed because they show where the costs can hide.

- A texel-fetch barrier waited for the GPU on every call once any RGB32 buffer texture had existed. It now waits only when a buffer such a texture copies can have been written by the GPU.
- Indexed draws through the geometry-shader path rebuilt a unique-vertex list on the CPU for every draw. The lists are cached per element buffer contents (5.6 ms to 0.11 ms per draw of a million indices).
- Indirect draws with primitive restart rescanned the whole element buffer per draw. The scan result is cached per CPU write (7.7 ms to 0.08 ms per draw when alternating with direct draws on a 32 MB buffer).

## Results

`build/mgl_bench` on an Apple M1 Pro, macOS 27. Each scenario runs in a fresh headless context: 30 warm-up frames, then 200 timed frames. CPU ms is wall time from a frame's first GL call until `glFlush` returns. Five interleaved rounds, medians. "Before" is this library at commit `ac0d4da`, before the performance work; "after" is commit `bba61f7`.

| Scenario | What one frame does | CPU ms before | CPU ms after | Change |
| --- | --- | ---: | ---: | ---: |
| `game_frame_ranged` | The game-shaped frame, with the stream read through `glTexBufferRange` at each write, as Viewpoint does | 14.65 | 6.40 | −56% |
| `game_frame` | 42 framebuffer switches over 36 FBOs, 40 programs, 1,500 draws with 4 textures and uniforms, stream writes, client arrays, a multi-draw-indirect of 300, readbacks, uploads, copies, a dispatch | 14.15 | 9.29 | −34% |
| `stream_buffer_unaligned` | 200 × (61-byte `glBufferSubData` at an odd offset, then a draw reading it through `glTexBuffer`) | 55.85 | 3.26 | −94% |
| `draws_uniform_table` | 1,500 draws, one of 17 float uniforms changed per draw | 11.49 | 1.09 | −91% |
| `redundant_state` | 1,500 identical draws plus 14 calls per draw that set what is already set | 8.22 | 0.82 | −90% |
| `sprite_batch_ring` | 360 × (orphan, map unsynchronized, fill, draw) over 128 buffer pairs | 6.34 | 0.73 | −89% |
| `stream_submit` | 100 × (4 `glBufferSubData` into an 8 MB ring, then a multi-draw-indirect of 4) | 2.67 | 0.46 | −83% |
| `stream_submit_wrap` | `stream_submit` with a 48 KB ring, so writes wrap onto ranges still being read | 2.66 | 0.47 | −82% |
| `tex_sub_image` | 50 × (64×64 `glTexSubImage2D`, then 2 draws) | 1.80 | 1.00 | −45% |
| `clear_mid_pass` | Scissored, masked and depth clears in the middle of a pass | 0.25 | 0.16 | −34% |
| `pass_switch` | 42 framebuffer switches, a clear on every third, 10 draws each | 0.92 | 0.62 | −32% |
| `vao_switch_same_program` | 1,500 draws alternating 2 vertex arrays with one program | 2.02 | 1.42 | −30% |
| `pass_restart_flush` | 50 × (`glFlush`, then 30 same-state draws) | 1.60 | 1.23 | −23% |
| `draws_same_state` | 1,500 identical draws, nothing changed between them | 0.73 | 0.57 | −22% |
| `stream_buffer_64` | 200 × (64-byte aligned `glBufferSubData`, then a draw reading it) | 3.99 | 3.24 | −19% |
| `stream_buffer_4k` | The same with 4 KB writes | 4.04 | 3.29 | −19% |
| `draws_uniforms` | 1,500 draws, each after 4 `glUniform*` calls | 1.77 | 1.44 | −19% |
| `uniform_location_lookup` | 200 draws over 10 programs with `glGetUniformLocation`, `glGetError` and `glGetIntegerv` calls | 1.41 | 1.19 | −16% |
| `stream_buffer_nowrite` | `stream_buffer_64` without the writes | 0.18 | 0.15 | −15% |
| `pbo_readback_fence` | 4 `glReadPixels` into pixel buffers with fences polled among 200 draws | 0.18 | 0.16 | −14% |
| `program_switch_30` | 1,500 draws, switching among 40 programs every 30 draws | 0.87 | 0.75 | −14% |
| `draws_texture_switch` | 1,500 draws, each binding 4 textures from a pool of 300 | 2.72 | 2.36 | −13% |
| `multi_draw_indirect_rewrite` | One multi-draw-indirect of 500, its command buffer rewritten each frame | 0.044 | 0.040 | −8% |
| `multi_draw_indirect` | One multi-draw-indirect of 500 from a static buffer | 0.043 | 0.040 | −8% |
| `client_arrays_alpha_test` | 100 client-array draws with fixed-function texturing and alpha test | 0.88 | 0.83 | −6% |
| `client_arrays_range_elements` | The same through `glDrawRangeElements` | 0.89 | 0.84 | −6% |
| `program_switch_every` | 1,500 draws, switching program on every draw | 6.50 | 6.37 | −2% |

Render passes per frame: `game_frame_ranged` 239 to 42, `stream_submit` 100 to 1, `clear_mid_pass` 9 to 2. `game_frame` stayed at 237 of 239: its passes come from framebuffer switches the application asks for, not from buffer writes.

Total frame time (CPU plus waiting for the GPU) for the frames where it differs most from CPU time: `game_frame_ranged` 17.0 to 7.2 ms, `game_frame` 17.0 to 14.7 ms, `stream_submit` 11.5 to 0.9 ms, `stream_buffer_unaligned` 56.1 to 17.7 ms.

To reproduce: `make bench`, run `build/mgl_bench --save before.txt` with `DYLD_LIBRARY_PATH` set to a folder holding the older `libmoogl.dylib`, then `build/mgl_bench --compare before.txt` with the current one. Run the binary directly, not through a shell script, or macOS drops the variable.

In the game itself, on the same machine: about 40 fps with the game's resolution scaling and 20 to 23 fps at full resolution. That is an observation, not a benchmark.

## How general the gains are

The application showed where to look, but almost none of the changes are specific to it. Every one of the 27 scenarios is faster, and most of them model common patterns, not the game.

**Any OpenGL program** benefits from the no-op state setters, the uniform table, sending only changed bindings and encoder state, pipeline reuse, clears in the open pass, and the swap without a copy.

**Programs that stream data each frame** benefit most: orphaning and remapping buffers, `glBufferSubData` into a ring, persistent maps, readbacks through pixel buffers and fences. That covers sprite batchers, immediate-mode UI libraries, particle systems, and the dynamic geometry of most engines.

**Closest to application-specific** is the large drop in render passes. Viewpoint writes a little data and reads it straight back through a buffer texture, many times per frame. A program that does not use buffer textures that way gets the 34% of `game_frame`, not the 56% of `game_frame_ranged`. The unaligned small writes are also that mod's habit.

**Little or no gain:**
- A program limited by the GPU. Project Zomboid at full resolution on an M1 Pro is one; resolution scaling is what helps there.
- A program that switches shader program on nearly every draw (2% in that scenario).
- An engine that already filters its own redundant state and batches well gains less from the per-draw changes, though it still gets the streaming and presentation ones.

## Limits of this evidence

- One real application has been tested, on one machine. The benchmark scenarios are models of common patterns written for this work, not other real programs.
- The applications upstream showed running (Minecraft with Iris, IDKEngine) have not been run on this fork. Minecraft streams heavily and sets state redundantly, so it is a plausible beneficiary; that is a guess.
- The benchmark is headless except for one windowed scenario (`present_vsync`), so the presentation changes are mostly covered by tests and by the game, not by these numbers. The present-path changes showed no frame-rate gain by themselves; when the GPU is the limit they reduce queued latency.
- Conformance was checked before and after: no case of the Khronos KHR-GL46 list differs. See the README.

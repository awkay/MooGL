# Benchmarking

`build/mgl_bench` (`tests/bench/`) times game-shaped frames against MooGL. Each scenario gets a fresh compatibility-profile context with a headless renderer (no window, no present, no vsync), an untimed setup, warm-up frames, then timed frames. The results of the performance pass, and how its problems were found, are in `docs/optimizations.md`.

## Rules

- **Quiet machine.** Never run the conformance suite, the test suite or a build while timing; `tools/perf/bench-ab.sh` refuses to start while `glcts`, `mgl_tests`, `mgl_bench`, `make` or `clang` runs. Timings taken while a conformance run used the GPU were thrown away and redone. When more than one agent or tree is active, run every measurement through `tools/perf/machine-lock.py exclusive -- <command>`: it waits until every build, test and CTS run holding the lock `shared` has finished, also waits for a `glcts` run started outside the lock (the processes named in `MGL_LOCK_QUIET`; by default `glcts --deqp` and `JavaAppLauncher`, not `mgl_tests` or `mgl_bench`), and keeps new shared holders out until it is done. `tools/perf/machine-lock.py status` shows who holds it.
- **Never at background priority.** `taskpolicy -b` confines a process to the efficiency cores. `mgl_bench` sets its own thread to `QOS_CLASS_USER_INTERACTIVE`; do not wrap it in anything that lowers that.
- **Interleaved rounds, medians.** Before and after alternate, five rounds or more, and the median is the number. One run proves nothing.
- **Verify the A/B compares two libraries.** macOS strips `DYLD_*` variables from the environment of a script started through `/bin/bash`, so `DYLD_LIBRARY_PATH` exported by the caller never reaches the benchmark. Set it on the benchmark's own command line, inside the script, and check which library loaded (`DYLD_PRINT_LIBRARIES=1`). An early A/B compared a library with itself; the redo found that a change believed to be a gain was 8% slower per draw.
- **Tune thresholds by measuring a range.** The commit budget was first set to 512 draws, which raised frame time about 31%; measuring a range put it at 64.
- **Count first.** The `stat_*` metrics often explain a timing change (a new GPU wait, an extra pass) before any profiler would. `sample` has hung in this environment; do not depend on it.
- **Nothing new on the per-draw path** of an ordinary program without a scenario showing its cost.
- **A per-draw claim is instructions per draw from one scenario per process** (`--isolate`, below). Wall time moves with code layout alone; see "Code layout".
- **A CPU-time claim under 5% needs several padded builds per side** (`tools/perf/layouts.sh`, then `bench-ab.sh` with `:`-separated lists). One build per side is one sample of code layout.

## Running

```bash
make bench
build/mgl_bench --list                                    # scenarios and what one frame of each does
build/mgl_bench                                           # all headless scenarios, 30 warm-up + 200 timed frames each
build/mgl_bench --filter game_frame,stream_submit         # substrings of scenario names
build/mgl_bench --save before.txt                         # also write the BENCH lines to a file
build/mgl_bench --compare before.txt                      # print each metric's change against a saved run
build/mgl_bench --isolate --filter draws_                 # each scenario in a process of its own: exact instr_k for every one
build/mgl_bench --only draws_same_state                   # exactly this scenario
make bench-check                                          # smoke run of the benchmark's own output (needs a GPU)
```

With other trees or agents active, wrap each of these: `tools/perf/machine-lock.py exclusive -- build/mgl_bench ...`. The lock script starts the command through a system binary, so `DYLD_*` variables must be set inside the command: `tools/perf/machine-lock.py exclusive -- env DYLD_LIBRARY_PATH=<dir> build/mgl_bench`.

Other options: `--frames N`, `--warmup N`, `--seconds S` (time frames for S seconds instead of a count, for sampling), `--no-spin` (turn off the spinner thread that keeps the cluster's clock up between short frames). `build/mgl_bench --help` lists them.

The binary links `build/libmoogl.dylib` through its rpath. To run it against another build, put `DYLD_LIBRARY_PATH=<dir holding libmoogl.dylib>` on its own command line, not in a script's environment.

## Scenarios

`build/mgl_bench --list` is the authority; at the time of writing it has 28:

`draws_texture_switch`, `draws_same_state`, `draws_uniforms`, `draws_uniform_table`, `vao_switch_same_program`, `program_switch_30`, `program_switch_every`, `pass_switch`, `pass_restart_flush`, `client_arrays_alpha_test`, `client_arrays_range_elements`, `multi_draw_indirect`, `multi_draw_indirect_rewrite`, `stream_buffer_64`, `stream_buffer_4k`, `stream_buffer_unaligned`, `stream_buffer_nowrite`, `stream_submit`, `stream_submit_wrap`, `pbo_readback_fence`, `tex_sub_image`, `sprite_batch_ring`, `redundant_state`, `uniform_location_lookup`, `clear_mid_pass`, `game_frame`, `game_frame_ranged`, and `present_vsync`.

- `game_frame_ranged` models one frame of the game the work started from (Project Zomboid with the Viewpoint mod): 42 framebuffer switches, 40 programs, 1,500 draws, stream writes read through `glTexBufferRange`, client arrays, a multi-draw-indirect, readbacks, uploads, copies and a dispatch. `game_frame` is the same with the stream read through `glTexBuffer`.
- The others each isolate one pattern; add a scenario for each new suspicion (`tests/bench/bench_*.c`, registered in `kScenarios` in `tests/bench/mgl_bench.c`).
- **`present_vsync`** opens a 640x400 window through MooGL's GLFW at swap interval 1 and draws 300 full-window draws of a deliberately slow fragment shader. It runs only when `--filter` names it. `MGL_BENCH_PRESENT_ITERS` sets the shader's loop count (default 3), `MGL_BENCH_PRESENT_INTERVAL` the swap interval (default 1). It reports frames drawn per second and how long the swap blocked.

## Metrics

Per timed frame, medians and 10th/90th percentiles over the timed frames:

| Metric | Meaning |
| --- | --- |
| `cpu_ms` (`_p10`, `_p90`) | Wall time from the frame's first GL call until `glFlush` returns |
| `thread_cpu_ms` | The same span in thread CPU time: work, not waiting |
| `instr_k` (`_p10`, `_p90`), `cycles_k` | Thousands of instructions (cycles) the GL thread retired over the `cpu_ms` span, from `thread_selfcounts`. Written only for the first scenario a process runs; `--isolate` gives every scenario a process. Divide by the scenario's draws per frame for instructions per draw |
| `frame_ms` | Wall time until a `glFinish` after the flush returns, so GPU cost shows |
| `stat_<counter>` | Per-frame change of an `MGL_STAT_*` counter over the `cpu_ms` span (the closing `glFinish` is not counted, so `stat_gpu_waits` is only the waits the frame's own calls caused); written only when nonzero |
| `fps`, `swap_ms`, `drain_ms` | `present_vsync` only: frames drawn per second, time the swap blocked, work queued at the end |
| `ok` | 1 if the scenario's pixel check passed; a FAILED scenario's numbers do not measure what they claim |

Saved files hold lines `BENCH <scenario> <metric> <value>`. The counter names are those of `kStats` in `tests/bench/mgl_bench.c` (`pipelines_built`, `gpu_waits`, `render_passes`, `commits`, ...); a new `MGL_STAT_*` counter gets an entry there (CLAUDE.md, hard rule 2).

## Code layout and instruction counts

Measured on an Apple M1 Pro, macOS 27, by relinking one build's objects so that only addresses change: six layouts with unused code placed first (what `tools/perf/layouts.sh` makes) and one with unused data:

| Scenario | `cpu_ms` spread over 7 code layouts | run-to-run noise in one layout |
| --- | --- | --- |
| `draws_same_state` | 6.2% | 2.5% |
| `draws_texture_switch` | 6.0% | 2.5% |
| `draws_uniforms` | 4.8% | 1.6% |
| `redundant_state` | 3.4% | 2.3% |
| `program_switch_30` | 3.4% | 2.6% |
| `program_switch_every` | 2.6% | 1.0% |
| `game_frame` | 5.4% | 0.6% |
| `game_frame_ranged` | 7.4% | 1.6% |

So identical code differs by up to about 7% in CPU time between two builds, and one build per side cannot show a smaller change. Run `bench-ab.sh` with at least five padded layouts per side (`--same` with one library per side is the A/A control); `ab.py` then gives each side's band and says whether the change is beyond both.

Instruction counts do not have that noise, with two caveats:
- **Only the first scenario of a process counts exactly.** Later scenarios inherit state (cache and table fill) from the ones before them, and their count lands on one of several levels 30 to 49 instructions per draw apart, varying from run to run. Run alone, `draws_same_state` repeats with or without ASLR: `instr_k_p10` exactly from run to run, the median `instr_k` to about 2 instructions per draw (0.01 per draw was measured at one earlier commit). Quote `instr_k_p10` where a few instructions per draw matter. `mgl_bench` therefore writes `instr_k` only for a process's first scenario; `--isolate` runs each scenario in a child process and gathers the rows.
- **Code layout moves the count too:** between two different builds, up to about 45 instructions per draw (12 to 45 measured on `draws_same_state`) can be where MooGL's Objective-C selector strings land, after the code: the method cache hashes their addresses, so `objc_msgSend` probes a different number of times (inferred, not proven). Data placement does not move it. Below that size, show the change in the code (the disassembly, a counted path), or compare against padded builds of the base.

## A/B procedure

1. Build each library into a directory of its own, for example by building in two worktrees made with `tools/new-worktree.sh` (`docs/ai/testing.md`), each build under `tools/perf/machine-lock.py shared --`, and copying each `build/libmoogl.dylib` (and the `build/libglfw.dylib` built with it) into `<before-dir>` and `<after-dir>`. Build `build/mgl_bench` once, in the tree you run from.
2. Make the machine quiet. Close other GPU work; stop conformance runs.
3. Run interleaved rounds:
   ```bash
   tools/perf/machine-lock.py exclusive -- tools/perf/bench-ab.sh <before-dir> <after-dir> <out-dir> 5
   tools/perf/machine-lock.py exclusive -- tools/perf/bench-ab.sh <before-dir> <after-dir> <out-dir> 5 -- --filter game_frame,stream   # a subset
   ```
   It checks both libraries exist and differ, checks that `mgl_bench` really loads each one, refuses to start while other heavy processes run (`--force` overrides, and says so), and writes `before<N>.txt`, `after<N>.txt` and their `.out` logs.
   For CPU-time claims under 5%, give each side several layouts: run `tools/perf/layouts.sh <dir>` in each tree after its build (under the shared lock), and pass the printed `:`-separated lists as `<before-dir>` and `<after-dir>`. Files are then `before<N>.<L>.txt`. `--same` allows the two sides to be one library, for an A/A control.
4. Summarise:
   ```bash
   python3 tools/perf/ab.py <out-dir> 5 cpu_ms,frame_ms
   python3 tools/perf/ab.py <out-dir> 5 stat_render_passes,stat_commits,stat_gpu_waits
   python3 tools/perf/ab.py <out-dir> 5 all
   ```
   Columns: scenario, metric, median before, median after, change in percent, rounds found on each side. With several layouts per side the median is of the per-layout medians, and two more columns give each side's band, with a verdict: "beyond band" only when the two sides' per-layout ranges do not overlap.
5. Report flatly: the medians, the round count, the machine, and anything that was running.

A one-off comparison of two runs can use `build/mgl_bench --compare before.txt`, which prints each metric's change against a saved file, but one run of each is not a measurement to quote.

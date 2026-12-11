# Conformance: the Khronos GL CTS

The Khronos VK-GL-CTS (`glcts`) catches what the unit suite and reviews miss. A cull-distance rework that passed 1,887 unit tests and two reviews broke 74 `KHR-GL46.cull_distance` cases; a texture change that removed an error turned a CTS error check into a process abort. Run the CTS for any change to GL behaviour.

MooGL has not been submitted to Khronos; these runs are local checks, not a conformance claim.

## Building glcts

Not scripted in this repository (the README says so too). What was used, read back from the existing build's `CMakeCache.txt` and logs; the exact commands were not recorded:

```bash
git submodule update --init submodules/VK-GL-CTS
cd submodules/VK-GL-CTS
python3 external/fetch_sources.py            # the CTS's own dependencies (about 15 minutes)
cmake -S . -B build -DDEQP_TARGET=mgl -DCMAKE_BUILD_TYPE=Release -DSELECTED_BUILD_TARGETS=glcts
cmake --build build --target glcts -j        # about 45 minutes on an M1 Pro
```

The result is `submodules/VK-GL-CTS/build/external/openglcts/modules/glcts`. The `mgl` target (`targets/mgl/mgl.cmake`, `framework/platform/mgl/tcuMGLPlatform.cpp` in the fork) loads MooGL with `dlopen` from the path in `MGL_LIBRARY_PATH`. That is not a `DYLD_*` variable, so macOS does not strip it from scripts.

## Running

```bash
tools/cts/make-caselists.sh <lists-dir>                                     # all.txt, main.txt, cube.txt
tools/cts/run-list.sh build/libmoogl.dylib <lists-dir>/main.txt <out>/main  # about 45 minutes on an idle M1 Pro
tools/cts/run-list.sh build/libmoogl.dylib <lists-dir>/cube.txt <out>/cube  # texture_cube_map_array, alone
cat <out>/main/results.tsv <out>/cube/results.tsv | LC_ALL=C sort > <out>/all.tsv
python3 tools/cts/compare.py tests/conformance/khr-gl46-baseline.tsv <out>/all.tsv
```

A CTS run loads the GPU but is not a measurement: when more than one agent or tree is active, run it through the machine lock as a pausable job, `tools/perf/machine-lock.py pausable -- tools/cts/run-list.sh ...` (or `... pausable -- make cts`). It then runs beside builds and tests and is frozen while a benchmark holds the machine, so a long run neither spoils a timing nor keeps one waiting (a 14-minute group run under the shared lock once held up every queued benchmark and build). An exclusive holder also waits for any `glcts` started outside the lock.

For one area, write the cases to a file and run that list:

```bash
grep '^KHR-GL46\.cull_distance\.' <lists-dir>/all.txt > <out>/cull.txt
tools/cts/run-list.sh build/libmoogl.dylib <out>/cull.txt <out>/cull
python3 tools/cts/compare.py --subset tests/conformance/khr-gl46-baseline.tsv <out>/cull/results.tsv
```

`make cts CTS_CASE='KHR-GL46.cull_distance.*'` runs a pattern instead of a list, writing `tests/results/TestResults.qpa` (ignored by git); `python3 tools/cts/parse.py <out.tsv> tests/results/TestResults.qpa` turns it into per-case results. Both `make cts` and the scripts run `glcts` from its own directory, because it reads its data files relative to the directory it runs in.

### Settings, and why

- **FBO surface, 64x64** (`--deqp-surface-type=fbo --deqp-surface-width=64 --deqp-surface-height=64`). Without a size the harness makes the FBO `GL_MAX_RENDERBUFFER_SIZE` square, a 16384x16384 target that no conformance run uses; tests that allocate several surfaces that big die of allocation failures and take their group with them. 64x64 is the size Khronos's GL 4.6 must-pass configurations use.
- **`--deqp-gl-config-name=rgba8888d24s8`** by default in `tools/cts/run-list.sh` and `make cts` (override with `CTS_CONFIG=<name>`; `CTS_CONFIG=` passes none). Khronos's must-pass list (`external/openglcts/data/gl_cts/data/mustpass/gl/khronos_mustpass/main/mustpass.xml` in the CTS) runs the FBO surface only with that config. With no config, the harness's FBO gets a `DEPTH32F_STENCIL8` buffer, and two `framebuffer_blit` cases that hard-code `DEPTH24_STENCIL8` blit depth and stencil between the two formats, which GL 4.6 §18.3.1 makes `GL_INVALID_OPERATION`. Under the default config these two fail, correctly; under `rgba8888d24s8` they pass. They are the only cases whose result depends on the config.
- **Watchdog off** (`--deqp-watchdog=disable`), as in every must-pass configuration.
- **`texture_cube_map_array` as a list of its own.** In one long run with the rest of `KHR-GL46` it exhausts GPU memory. If a long run dies partway, rerun the remaining cases in a fresh process before suspecting the driver; `tools/cts/parse.py` takes several qpa files and lets later ones override earlier ones.
- **Do not run the CTS while benchmarking** (the shared lock above enforces it), and expect it to be slow when the GPU is shared: a full run takes about 45 minutes on an idle M1 Pro and several hours when another GPU job is running.

## Reading results

- `<out>/results.tsv`: `name<TAB>status`, from the qpa (`tools/cts/parse.py`). The qpa survives a crash: every case before it has its result, and `compare.py` reports the rest as `(missing)`.
- `<out>/stdout.log`: glcts's output; `Test run totals:` at the end means it finished.
- The reason for a failure is in `<out>/TestResults.qpa`, in the case's `#beginTestCaseResult` block. The case's source is under `external/openglcts/modules/` in the CTS.
- `compare.py` prints every case whose status changed and a count per (old, new) pair, and exits 1 if anything changed. `Pass -> Fail` is a regression until shown otherwise. `NotSupported -> Pass` means a feature started reporting support; check it is real.

## The baseline

`tests/conformance/khr-gl46-baseline.tsv` was taken at commit `bba61f7` on an Apple M1 Pro with macOS 27, under `rgba8888d24s8`, the config the scripts and `make cts` use. `tests/conformance/README.md` has the exact command. Results at that commit under both configs:

| List | Config | Pass | Fail | NotSupported | CompatibilityWarning | Cases |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| main | `rgba8888d24s8` | 17,962 | 0 | 1,726 | 1 | 19,689 |
| cube | `rgba8888d24s8` | 25 | 0 | 2 | 0 | 27 |
| main | default | 17,960 | 2 | 1,726 | 1 | 19,689 |
| cube | default | 25 | 0 | 2 | 0 | 27 |

The two failures under the default config are the `framebuffer_blit` cases above; they are the only difference between the two configs. The compatibility warning is `direct_state_access.framebuffers_check_status`. Under the default config no case differed from the library before the performance work (commit `ac0d4da`). To compare a default-config run (`CTS_CONFIG=`) against the baseline, expect those two cases as `Pass -> Fail`.

**The cube group is not stable on a loaded machine, and it can damage other runs.** `image_op_tessellation_evaluation_sh` and `image_op_vertex_sh` copy three 32x32x6 images texel by texel inside one vertex invocation. With the CPU busy, macOS sometimes kills that command buffer as a GPU hang (`kIOGPUCommandBufferCallbackErrorHang`), restarts the GPU and ignores the process's submissions for up to a couple of seconds; the lost work reads back as wrong values. A plain Metal program with the same shader is killed the same way, and the library as it was before the performance work fails identically. Two rules follow. Never include `texture_cube_map_array` cases in a list run beside anything else: a GPU restart discards OTHER processes' in-flight command buffers too ("Discarded (victim of GPU error/recovery)"), which showed up as one-off failures in three unrelated runs; run the group alone under `tools/perf/machine-lock.py exclusive`. And a one-off failure anywhere that does not repeat should be checked against the system log for a GPU restart before it is investigated. A failure of this group on a busy machine is not evidence of a regression; on a quiet one it is.

## After touching an area

1. Run that area's CTS group (minutes), as above, before a full run.
2. Copy the shape of any case that failed into the unit suite, in the area's existing test file, so it is caught without the CTS next time. The CTS's shaders use the preprocessor, locations and multiple shader objects more than hand-written tests do; copy those features too.
3. Before pushing, run the full list and compare with the baseline.

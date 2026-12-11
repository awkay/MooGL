# Conformance baseline

`khr-gl46-baseline.tsv` is the per-case result of the Khronos GL CTS `KHR-GL46` list for this library: one line per case, `name<TAB>status`, sorted (`LC_ALL=C`). Compare a new run against it:

```bash
python3 tools/cts/compare.py tests/conformance/khr-gl46-baseline.tsv <out-dir>/results.tsv
python3 tools/cts/compare.py --subset tests/conformance/khr-gl46-baseline.tsv <out-dir>/results.tsv   # a run of part of the list
```

`docs/ai/conformance.md` says how to build `glcts` and run it.

## How it was produced

- Library: commit `bba61f7`, built with `make` defaults.
- Machine: Apple M1 Pro, macOS 27.
- CTS: the `submodules/VK-GL-CTS` commit recorded by the repository (`d4750846c`, "vulkan-cts-1.4.6.2-530"), `glcts` built for the `mgl` target.
- Case lists: `main.txt` (19,689 cases: every `KHR-GL46` case except `texture_cube_map_array`) and `cube.txt` (the 27 `texture_cube_map_array` cases), as `tools/cts/make-caselists.sh` writes them, run as two separate runs.
- Command, for each list, from the `glcts` directory (`submodules/VK-GL-CTS/build/external/openglcts/modules`):
  ```bash
  MGL_LIBRARY_PATH=<repo>/build/libmoogl.dylib ./glcts --deqp-caselist-file=<list> \
      --deqp-log-filename=<out-dir>/TestResults.qpa --deqp-surface-type=fbo \
      --deqp-gl-config-name=rgba8888d24s8 \
      --deqp-surface-width=64 --deqp-surface-height=64 --deqp-watchdog=disable
  ```
  The same as `tools/cts/run-list.sh build/libmoogl.dylib <list> <out-dir>`.
- The two `results.tsv` files (`tools/cts/parse.py`) concatenated and sorted: 19,716 lines.

## Result

| Status | Cases |
| --- | ---: |
| Pass | 17,987 |
| Fail | 0 |
| NotSupported | 1,728 |
| CompatibilityWarning | 1 (`KHR-GL46.direct_state_access.framebuffers_check_status`) |
| Total | 19,716 |

## The config

`rgba8888d24s8` is the only config Khronos's must-pass list runs an FBO surface with. With no `--deqp-gl-config-name` (`CTS_CONFIG=` for the script and `make cts`) the suite's FBO surface gets a `DEPTH32F_STENCIL8` depth-stencil buffer, and two cases that hard-code `DEPTH24_STENCIL8` blit depth or stencil between the two formats, which GL 4.6 §18.3.1 makes `GL_INVALID_OPERATION`. They fail there, correctly, and are the only cases that differ between the two configs:

- `KHR-GL46.framebuffer_blit.multisampled_to_singlesampled_blit_depth_config_test`
- `KHR-GL46.framebuffer_blit.scissor_blit`

Run with no config, no case differed from the library as it was before the performance work (commit `ac0d4da`).

## A caution about the cube group

On a machine busy with other work, two cases of the `texture_cube_map_array` group can be killed by macOS as a GPU hang (a long copy loop in one vertex invocation), and the GPU restart that follows also discards other processes' GPU work. On a quiet machine the group passes. `docs/ai/conformance.md` has the detail and the rules for running it. Take the baseline's cube results as the quiet-machine result.

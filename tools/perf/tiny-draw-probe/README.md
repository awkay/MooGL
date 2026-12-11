# Tiny-draw probe: the texture wrapper's plain form against raw Metal

This probe runs the fragment shader of `draws_texture_switch` and `draws_same_state` in raw Metal, outside MooGL. It runs the shader in every form the library can produce, plus variants that each change one thing.

It measured two facts, recorded in `docs/ai/design/texture-wrapper-only-where-needed.md` (Measures):
- The plain form costs exactly what the shader cost before the texture wrapper existed.
- On this GPU, any conditional around a texture sample makes small scattered draws about 2% cheaper and full-screen fill about 21% dearer.

The probe does not link the library and is not part of `make`. Results are not kept here; the numbers quoted in the design note come from these runs.

## Build

From the top of a MooGL tree:

```sh
clang -O1 -fobjc-arc -framework Metal -framework Foundation tools/perf/tiny-draw-probe/tiny.m -o build/tiny_draw_probe
```

## Run

```sh
build/tiny_draw_probe <shader.metal> <draws> <bind30> <layout> <depth> [frames]
```

| Argument | Meaning |
| --- | --- |
| `bind30` | 1 binds a zeroed parameter-record buffer at fragment `buffer(30)`, as the library does for the wrapped form. 0 leaves it unbound. |
| `layout` | 0 stacks every draw on one 48×31 tile. 1 spreads draw i over tile i of a 40×38 grid, like `draws_texture_switch`. 2 draws full-screen quads. |
| `depth` | 0 has no depth attachment. 1 tests LESS, like `draws_same_state`: the first draw wins and the rest are rejected early. 2 tests LEQUAL, like `draws_texture_switch`. |
| `frames` | Measured frames, after 30 warm-up frames. |

The target is 1920×1200 RGBA8 with a Depth32Float attachment. Four 256×256 textures are sampled linearly. State is set once per frame, and each frame is one command buffer. The probe prints the median GPU time of the frames.

The design note's runs are in `run.sh`. Each is five interleaved rounds. Run every measurement through the exclusive lock, with nothing else building or testing:

```sh
tools/perf/machine-lock.py exclusive -- tools/perf/tiny-draw-probe/run.sh forms build/tiny_draw_probe tools/perf/tiny-draw-probe
```

| Run | Measures |
| --- | --- |
| `forms` | option off, plain, plain without `bias(0.0)`, and wrapped; stacked with LESS and spread with LEQUAL |
| `halves` | which half of the wrapper makes spread draws faster: the bias read or the border helper |
| `parts` | which part of the border helper's early path does it |
| `fill` | the same variants on 32 full-screen quads |
| `coord` | a sample whose coordinate is not the bare varying, spread and full-screen |

## The shaders, and how to regenerate them

Every `.metal` file holds the fragment function `mgl_fragment_main` and the probe's vertex function `tinyvs` (`tinyvs.metal`, appended). The fragment function is the library's own output for the bench's four-texture shader:
1. SPIRV-Cross's MSL, as `MGL_DEBUG_MSL=1` logs it.
2. Fenced as `spirvToMetal` fences it: `mglFenceMsl`, then `mglFenceTexWrap`. `fence.c` calls the library's own functions.
3. With the `gl_MGL` macros expanded by the C preprocessor: `gl_MGLTexWrap` is 0 for the plain form and 1 for the wrapped form.

| File | Variant |
| --- | --- |
| `v_off.metal` | the library with the texture-parameter option off: the shader before any wrapper existed |
| `v_plain.metal` | the plain form |
| `v_wrapped.metal` | the wrapped form |
| `v_plain_nobias.metal` | plain, with `bias(0.0)` removed |
| `v_plain_dynbias.metal` | plain, with a bias computed from a varying |
| `w_biasonly.metal` | plain, plus the bias read from the record |
| `w_borderonly.metal` | wrapped, without the bias read |
| `x_branch.metal` | a bare sample inside a select on the record's border bits |
| `x_lod.metal` | a bare sample inside a select on `calculate_unclamped_lod` |
| `x_size.metal` | a bare sample inside a select on the texture's size and level count |
| `x_coord.metal` | an unconditional sample at a coordinate that is no longer the bare varying |

To regenerate them, build the library twice:
1. As is: `make build/libmoogl.dylib bench`.
2. With the option off. In `spirvToMetal` (`src/program.c`), set `SPVC_COMPILER_OPTION_MSL_TEXTURE_PARAMS` to `SPVC_FALSE`, build, and copy `build/libmoogl.dylib` to a directory of its own. Then restore the source and rebuild.

Then run, from the top of the tree:

```sh
tools/perf/machine-lock.py shared -- tools/perf/tiny-draw-probe/regen.sh <out-dir> <option-off-lib-dir>
```

`regen.sh` does steps 1 to 3 for both builds. `variants.py` then derives the single-change variants from `v_plain.metal` and `v_wrapped.metal`.

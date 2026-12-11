# Coverage variant: the sample mask and alpha test out of the common fragment function

Report item 2.1 of the GPU optimization research. Touches `src/program.c`, `src/MGLRenderer.m`,
`src/state.c`, `include/glm_context.h`, `include/MGLContext.h`, `src/glm_context.c`,
`tests/bench/*`, `tests/gpu/*`.

## Problem

Every translated fragment function carries two pieces of coverage code:

- SPIRV-Cross's sample-mask output: a `uint gl_SampleMask [[sample_mask]]` member of the output
  struct, `out.gl_SampleMask = spvSampleMaskU;` before every return, and the argument
  `constant uint& spvSampleMaskU [[buffer(18)]]`. `bindSampleMask` sends all ones unless GL's mask or
  coverage applies.
- In a compatibility build, the alpha test that `rewriteAlphaTest` (`shaders.c`) adds to every
  fragment shader writing a colour: `if (mglAlphaTestFunc != 0) { ... discard_fragment(); }`, with
  `mglAlphaTestFunc` 0 unless `GL_ALPHA_TEST` is on.

On Apple GPUs a fragment function with `discard_fragment` or a `[[sample_mask]]` output is not opaque
to hidden-surface removal, whatever the uniforms say at run time. Every layer of a back-to-front
scene is shaded.

## The GL state the code serves

| State | Spec | Read by |
|---|---|---|
| `GL_SAMPLE_MASK` enable, `glSampleMaski` value | GL 4.6 core 14.9.3 (Multisample Fragment Operations) | `bindSampleMask` (`caps.sample_mask`, `var.sample_mask_value`) |
| `GL_SAMPLE_COVERAGE` enable, `glSampleCoverage` value and invert | GL 4.6 core 14.9.3 | `bindSampleMask` (`caps.sample_coverage`, `var.sample_coverage_value`, `var.sample_coverage_invert`) |
| The draw framebuffer's sample count; 14.9.3 applies only when `SAMPLE_BUFFERS` is 1 | GL 4.6 core 14.9.3, 9.2.3.1 | `bindSampleMask` (`mglDrawFramebufferSamples(ctx) > 1`) |
| A shader writing `gl_SampleMask` (ANDed with GL's mask) | GL 4.6 core 14.9.3; GLSL 4.60 7.1.5 | `rewriteSampleMask` (`shaders.c`), `mglWriteSampleMaskOff` |
| `GL_ALPHA_TEST` enable | GL 4.6 compatibility 17.3.2 (Alpha Test) | `mglWriteAlphaTest` (`caps.alpha_test`) |
| `glAlphaFunc` func and ref | GL 4.6 compatibility 17.3.2 | `mglWriteAlphaTest` (`var.alpha_test_func`, `var.alpha_test_ref`) |
| An integer colour buffer 0 skips the alpha test | GL 4.6 compatibility 17.3.2 | `rewriteAlphaTest` (`fragmentOutputName`: a `vec4` output only) |

`GL_SAMPLE_ALPHA_TO_COVERAGE` and `GL_SAMPLE_ALPHA_TO_ONE` (14.9.3, compatibility 17.3.1) are
pipeline-descriptor flags (`alphaToCoverageEnabled`, `alphaToOneEnabled`), not shader code. They need
no variant.

Pre-existing gap, not changed here: `GL_MULTISAMPLE` disabled (14.9.3: the step is skipped) is not
read by `bindSampleMask`.

## Choice: a preprocessor macro, not function constants

Both were checked against the SDK `MTLLibrary.h` (`newFunctionWithName:constantValues:error:`,
macOS 10.12; `MTLCompileOptions.preprocessorMacros`) and measured with a probe (below).

Function constants would make every one of the game's ~1,400 fragment functions a specialised
function. A function with a function constant cannot be fetched with plain `newFunctionWithName:`;
the probe's attempt failed pipeline validation ("cannot be used to build a pipeline state. Use
newFunctionWithName:constantValues:"). Every fragment function would pay the specialisation at link,
including those never alpha-tested, and the SPIR-V-to-MSL step would need to emit
`[[function_constant]]` attributes, which is a SPIRV-Cross change.

The macro keeps the common case exactly as cheap as today and needs no SPIRV-Cross change:

1. **Fence the MSL text after SPIRV-Cross** (`coverageGuards` in `program.c`, run on every fragment
   translation, including the sample-rate retranslation):
   - `#ifndef gl_MGLCoverageVariant / #define gl_MGLCoverageVariant 0 / #endif` after the pragma
     line;
   - `#if gl_MGLCoverageVariant ... #endif` around the mask member and each `.gl_SampleMask =
     spvSampleMaskU;` store;
   - `if (mglAlphaTestFunc != 0)` becomes `if (gl_MGLCoverageVariant && mglAlphaTestFunc != 0)`,
     which the compiler removes with the discard.

   The macro is `MGL_COVERAGE_MACRO` in `glm_context.h`. It replaces any identifier of that name in
   the MSL, so it has to be a name the application cannot give anything. GLSL reserves names that
   start with `gl_` (GLSL 4.60 3.7: declaring one is a compile error), and SPIRV-Cross writes no
   name of its own like this one. The first name, `MGL_COVERAGE_VARIANT`, broke a shader with a
   uniform or a function of that name: the plain function no longer compiled.

   Shaders that write `gl_SampleMask` themselves keep their mask unfenced, so both builds are the
   same for them. SPIRV-Cross picks one operator per entry point
   (`does_shader_write_sample_mask ? " &= " : " = "` in `spirv_msl.cpp`), so such a shader has
   `&= spvSampleMaskU` where the others have `= spvSampleMaskU`, and no store is found to fence.
   Anything that does not match exactly (two mask members, two alpha tests) is left unfenced:
   correct, but without the saving. `scanMsl` sets `MGL_MSL_COVERAGE` on a Spirv whose MSL has a
   fence.
2. **The default compile is the plain function.** `newLibraryWithSource` sees the macro as 0: no
   mask output, no discard. Nothing extra happens at link.
3. **The variant is one of the shared function variants** (`functionFor:macros:` in
   `MGLRenderer.m`, whose comment is the contract): the macro is `MGL_FN_COVERAGE`, named
   `gl_MGLCoverageVariant` in `MGL_FN_MACRO_NAMES`, with its flag `MGL_MSL_COVERAGE`
   (`MGL_MSL_FENCES`). The bit is provisional until the helper's owner assigns it. One variant
   covers both the mask and the alpha test; it is the function MooGL compiled before this change.
   It works on the plain function, `fs_sample_rate` or `fs_both`, and combines with the other
   macros (a page-checked fragment stage with the alpha test on is one compile with both).
   - What the helper owns: compiling it the first time a draw asks, keeping it per context on the
     plain function it was made from (so it lives exactly as long as that function, and a relink
     in another context of the group can neither hand the new link the old variant nor the old
     variant's failure), counting it (`MGL_STAT_FN_VARIANT_COMPILES`, `MGL_STAT_FN_VARIANTS_LIVE`),
     and reporting a failure once (stderr and a debug message with id `MGL_FN_VARIANT_FAILED`;
     `MGL_TEST_FAIL_FN_VARIANTS` forces one).
   - What it is not: a selected macro or a state-driven one in the helper's sense. Those are part
     of the pipeline key (`fnMacros`, `drawMacroWord`, `fn_macros`), and a change of them means a
     lookup. The coverage macro is asked per draw outside that key (`fragmentDrawMacros`, added
     only at the fragment stage's `functionFor:` calls in `generatePipelineDescriptor` and
     `buildGeometryPipelines:`), because the pipeline memo serves both values from one entry (see
     Toggling the alpha test). That is the third kind of macro in the helper's contract ("per
     draw, outside the key", above `functionFor:macros:`): it composes with the selected ones
     (page checks, the texture-parameter wrapper), so one fragment stage can take any of the
     eight sets (`compat.the_alpha_test_texture_wrapper_and_page_checks_compose_in_every_order`),
     and `swapCoverage` refuses when a selection flipped, leaving that draw to the full path.
   - The failure path. A draw whose variant fails is left out (the helper's `_fnFailed` and
     `_leftOut`), as when a pipeline fails: the plain function would write every fragment the
     alpha test discards and every sample the mask keeps out, colour and depth both. The helper
     keeps a failed set failed by the pipeline key staying unbuilt (`DIRTY_PROGRAM` or a selection
     change), but a draw after it that raises no bit at all skips the pipeline work, and the
     coverage macro is outside both; so `processGLState` raises `DIRTY_STATE` after every left-out
     draw (for now: the helper's owner is settling one rule for it). The next draw then goes the
     full way and is left out too, rather than drawn with the pipeline still bound
     (`compat.a_variant_failing_after_a_texture_parameter_change_leaves_the_next_draw_out_too`,
     with the alpha test on and off). `DIRTY_COVERAGE` alone
     is not enough: when the failing lookup came from another state change (sample shading, say),
     the memo's entry can still hold the coverage pipeline from before it, and `swapCoverage`
     would take that (review of the port, `compat.a_variant_failing_after_a_state_change_leaves_the_next_draw_out_too`).
   - Before the port, the variant was a record on the `Spirv` (`mtl_coverage`) shared by the
     group, with a compare-and-swap, a tag of the plain function and a retained plain function to
     defend it against a relink in another context. All of that is gone: the helper keeps nothing
     on the `Spirv`.
   - Test: `shared_contexts.a_relink_during_another_contexts_variant_compile_keeps_the_new_shader`
     still checks the race's outcome (the new link's shader, alpha-tested, in both contexts); its
     failing round cannot race any more, since the test switch fails without compiling.
     `shared_contexts.a_coverage_variant_lives_as_long_as_its_plain_function` checks the lifetime:
     a relink to the same source gets the same plain function back and compiles nothing; deleting
     the program and the context frees the variant.
4. **Which one a draw uses** (`drawNeedsCoverage`): the alpha test is on (compatibility build), or the
   sample mask or sample coverage is on with more than one sample.

## Pipeline keys

- The memo (`reuseLastPipeline`) keeps two pipelines per entry, one with each function, and picks
  the one `drawNeedsCoverage` names; see Toggling the alpha test. The coverage is not part of the
  memo's key.
- `cachedPipelineFor:` keys on the descriptor's function objects, so the two functions give two
  cache entries.
- The geometry-path key (`appendDrawKey`, used by the cull-distance, wide-line and geometry-stage
  twins) includes `fragmentFunction`, which `buildGeometryPipelines:` now sets to the variant.
- A rebuild happens only on dirty bits. `glSampleMaski` and `glSampleCoverage` already set
  `DIRTY_STATE`, and `GL_SAMPLE_MASK` and `GL_SAMPLE_COVERAGE` were already in `capInPipeline`.
  `GL_ALPHA_TEST` sets `DIRTY_COVERAGE` alone (see Toggling the alpha test). A framebuffer change
  sets `DIRTY_FBO`. `glPopAttrib` sets `DIRTY_STATE`.
- `bindBlendStateToPipelineStateDescriptor` recognised the FRONT_AND_BACK copy function by pointer.
  It now asks the helper whether the function is `fs_both` or any variant of it (`function:isOf:`).

A stale variant still draws correct pixels, because the uniforms then say "off". Keeping one after
the state goes off would only lose the saving. So the tests for the off direction check that the
draw does not reuse the last pipeline, and the tests for the on direction check the pixels.

## On-disk MSL cache

Every shader-cache key starts with the build's `LC_UUID` (`mglHashBegin`, `shader_cache.c`), so a new
library never reads entries an older one wrote. On top of that, `mslCacheKey` hashes the helper's
scheme tag and every fenced macro name (`MGL_FN_MACRO_NAMES`), so adding `gl_MGLCoverageVariant`
already keeps MSL cached without the fence from being read as fenced. The tag moved with it, from
`"fences 4"` (the texture-parameter wrapper) to `"fences 5"`. Cached MSL that is fenced and read back
goes through `scanMsl`, which sets the flag from the text.

## Probe

A copy of `hsr_probe.m` was used: 16 full-screen layers at 2560x1600, GPU time from command-buffer
timestamps, median of 31, second of two passes. ITER is the fragment ALU loop.

| Function | ITER 4 back-to-front | ITER 4 front-to-back | ITER 48 back-to-front | ITER 48 front-to-back |
|---|---|---|---|---|
| plain | 0.19 | 0.18 | 1.28 | 1.28 |
| today (discard + mask, uniforms off) | 2.01 | 0.43 | 1.97 | 1.49 |
| function constant, specialised false | 0.19 | 0.19 | 1.27 | 1.27 |
| function constant, specialised true | 2.01 | 0.43 | 1.97 | 1.49 |
| macro 0 (the default compile) | 0.24 (min 0.18) | 0.23 | 1.28 | 1.28 |
| macro 1 (the variant) | 2.67 min | 1.34 | 1.98 | 1.49 min |

A macro-0 function is opaque: it costs the same as a plain function back to front. Today's function
shades every layer (about 0.11 ms per 2560x1600 layer at ITER 4). Specialising only one of discard
or mask to false is also opaque, so both have to go.

Compile cost on two real translated game fragment shaders: a unique source per compile so that
Metal's own cache misses, median of 9, in ms. Library, function and pipeline times are listed
separately.

| | small shader | big shader |
|---|---|---|
| today, as emitted | 73.5 | 520.7 |
| macro, plain (the default compile) | 72.4 | 522.9 |
| macro, variant | 72.2 | 523.0 |
| function constant, specialised false | 73.1 | 519.8 |
| specialising alone, library already built | 0.04 | 0.11 |

The plain function costs what today's does, so link time is unchanged. The price of the macro is one
more full compile the first time a program is drawn with the alpha test or a sample mask on a
multisampled target: 70 to 520 ms on a cold Metal cache (about 96 ms for the game's first
alpha-tested draw), synchronous, on the draw that needs it.
- Later runs: Metal's own compiler cache has the library, so the compile is a cache read. MooGL's
  on-disk cache holds the MSL, which is the same for both functions, so it saves the translation for
  both but cannot hold the variant's Metal library.
- Compiling the variant earlier, at link or at the program's first draw when the alpha test is on
  then, would move the cost, not remove it: at link it would be paid by every compatibility
  program, almost all never alpha-tested (8 of 1,049 draws in the sampled frame). The first draw
  that needs it is where it is paid now. A background compile at link, swapped in when ready, is
  possible (`newLibraryWithSource:options:completionHandler:`) but would draw with the plain
  function, without the alpha test, until it lands; it is not done.

Function constants would avoid that compile, but every fragment function would then be specialised
at link (0.04 to 0.11 ms each, or 60 to 150 ms over the game's 1,400), and SPIRV-Cross would have to
emit the attributes. The game alpha-tests 8 of the 1,049 draws in the sampled frame, so only a few
programs pay the lazy compile.

## Benchmark

`fill_overdraw_2560` and `fill_overdraw_2560_front_to_back` (`tests/bench/bench_gpu.c`): 8 repeats
of 16 full-screen depth-tested quads with a 4-tap texture shader, at 2560x1600 into RGBA8 + D24S8,
compatibility context. Medians of 5 interleaved rounds, with the range across rounds:

| scenario | gpu_ms before | gpu_ms after | change |
|---|---|---|---|
| back to front | 19.027 [19.025..19.027] | 3.605 [3.037..3.611] | -81.1% |
| front to back | 6.616 [6.612..6.620] | 3.614 [3.611..3.739] | -45.4% |

Front to back gains too: the plain function lets the depth test run before the shader, which a
function with discard does not.

## Toggling the alpha test

S1 (`s1-noop-state-setters.md`) took `GL_ALPHA_TEST` out of `capInPipeline` because the test was
then only a uniform, so a toggle need not touch the pipeline. It chooses the function now, so it
changes the pipeline, but nothing else the pipeline is made from.

The first version put it back in `capInPipeline` and keyed the memo on the coverage
(`MGL_PIN_COVERAGE`). A memo entry held one pipeline and had to name the function it was built with,
so the bit was needed for the memo to be right; `capInPipeline` set `DIRTY_ALPHA_STATE` with it, as
for every pipeline capability. Each toggle then used an entry: past the memo's four, a program
switched between states paid a full lookup per toggle, where the baseline, whose alpha test was a
uniform, paid none. Review measured +98% cpu_ms on a pure toggle and +55 to 80% with 5 to 8 states.

Now:
- `GL_ALPHA_TEST` sets only `DIRTY_COVERAGE` (`state.c`). `DIRTY_ALPHA_STATE` is not needed: it
  refreshes the blend cache, which reads no alpha test. `DIRTY_RENDER_STATE` is not needed either:
  the shader is sent the test with every draw (`mglWriteAlphaTest`).
- A memo entry is keyed without the coverage and holds two pipelines (`_lastPipes`, `_prevPipes`),
  plain and variant, each filled the first time a draw needs it (`recordPipelineInputs`).
- With only `DIRTY_COVERAGE` dirty, `swapCoverage` takes the last entry's other pipeline: no inputs
  filled, no compare. It refuses when anything else may have moved, or that pipeline is not made
  yet, and the full path runs.
- `_coverageTwins` names, for each pipeline an entry has held with both functions, the other one,
  both ways. A new entry fills its other slot from it, so a program that falls out of the memo and
  comes back finds both pipelines; it holds only pipelines the pipeline cache holds and is emptied
  with it.

Toggling the sample mask (`GL_SAMPLE_MASK`, `GL_SAMPLE_COVERAGE`) still goes through
`capInPipeline`: `glSampleMaski` and `glSampleCoverage` change other state with it. The full path
then finds the entry and takes its pipeline for the coverage, so it uses no entry either.

The memo keeps the three lookups before the last as well (`MGL_PIPE_MEMO_PREV`, the commit before
the variant).
- The earlier entries are a ring. A new entry puts the last in place of the oldest, which is one
  entry's copy, where a shift would copy three. A hit swaps the matching entry with the last.
- Every entry is keyed as the last one is: program and link serial, pass formats and samples,
  blend serial, pin flags, functions and vertex layout.
- Entries hold their pipelines and the functions they name, so a pointer compared in the key cannot
  be reused by a new object. A relinked or deleted-and-replaced program has a new link serial. A
  pipeline-cache flush clears every entry.
- A miss compares at most three more entries than before, and only when the pipeline is dirty, the
  program matches an entry and the last entry does not match.
- The blend serial moves at every change of factors, so blend factors switched back and forth never
  hit the memo, before this change or after.
- An entry's vertex layout (`MGLVertexLayout`, about 1 KB) is a pointer into `_layoutPool`, as is
  `_builtLayout`; a lookup writes its layout into a buffer nothing points at (`spareLayout`). A
  hit, a swap of entries or a new entry moves pointers. The first two-slot version copied the
  layout on each of those and measured +5.8% on `vao_switch_same_program` and +2.2% on
  `program_switch_every`.

Tests:
- `perf.an_alpha_test_toggle_reuses_what_it_built`: one program.
- `perf.four_memo_entries_in_rotation_need_no_lookup`: the alpha test crossed with blending and two
  vertex layouts, eight pipelines in four entries.
- `perf.the_alpha_test_switched_on_after_each_program_switch_looks_nothing_up`: six programs, more
  than the memo holds, each drawn off and then on; only the program switches look up.
- `perf.two_vertex_layouts_in_rotation_draw_their_own_geometry`: the layout compare, by pixels.
- The first time a program is drawn with the test on, the variant is compiled and one pipeline is
  built.

Bench scenarios for the shapes review measured (`tests/bench/bench_draws.c`):
`alpha_toggle_one_program`, `alpha_toggle_10_programs` (each drawn off then on),
`alpha_toggle_40_programs` (40 programs in rotation, the test toggling) and `alpha_toggle_8_states`
(one program, blending, the stencil test and the alpha test each on or off).

cpu_ms, baseline library (before both commits) against the review fixes, `--no-gpu-time`, medians
of 5 interleaved rounds with the range across rounds:

| scenario | before | after | change |
|---|---|---|---|
| alpha_toggle_one_program | 0.999 [0.993..1.034] | 1.038 [1.032..1.041] | +3.9% |
| alpha_toggle_10_programs | 3.858 [3.793..3.894] | 3.948 [3.928..3.985] | +2.3% |
| alpha_toggle_40_programs | 6.679 [6.561..6.779] | 6.752 [6.712..6.777] | +1.1% |
| alpha_toggle_8_states | 3.459 [3.401..3.505] | 1.693 [1.686..1.708] | -51.1% |
| client_arrays_alpha_toggle | 0.722 [0.714..0.734] | 0.580 [0.571..0.614] | -19.6% |
| client_arrays_alpha_test | 0.858 [0.851..0.864] | 0.590 [0.579..0.597] | -31.2% |
| game_frame | 9.537 [9.511..9.602] | 9.466 [9.400..10.216] | -0.7% |
| game_frame_ranged | 6.606 [6.569..6.674] | 6.500 [6.473..7.160] | -1.6% |
| program_switch_every | 6.445 [6.408..6.529] | 6.480 [6.426..6.546] | +0.5% |
| redundant_state | 0.807 [0.803..0.814] | 0.823 [0.822..0.829] | +2.0% |
| draws_same_state | 0.571 [0.551..0.574] | 0.540 [0.536..0.546] | -5.4% |
| draws_uniform_table | 1.110 [1.094..1.121] | 1.087 [1.082..1.091] | -2.1% |
| vao_switch_same_program | 1.399 [1.391..1.409] | 1.442 [1.441..1.455] | +3.1% |

What code layout alone moves: the same tree built with 1,028 bytes of padding ahead of
`MGLRenderer.m`'s code, against itself unpadded, moved `alpha_toggle_one_program`,
`alpha_toggle_10_programs`, `redundant_state`, `vao_switch_same_program` and
`program_switch_every` by 1.0% or less.

A second session of the four whose ranges did not overlap gave `redundant_state` +0.7% and
`vao_switch_same_program` +1.4%. Neither runs the memo (the VAO switch takes the layout-equal fast
path, one memo reuse a frame, on both libraries), and run alone the two libraries measure the same
on both. `alpha_toggle_10_programs` was +2.0% and `alpha_toggle_one_program` +9.0%.

`alpha_toggle_one_program` measured +1.8%, +3.9% and +9.0% in three sessions, and
`alpha_toggle_10_programs` +2.0 to +2.6%. That is the cost that stays: each toggle changes the
encoder's pipeline (`setRenderPipelineState` with the other one), about 40 to 60 ns, where the
baseline's alpha test was a uniform and its toggle kept the pipeline. The one-program scenario
toggles at every one of its 1,500 draws. Removing the cost would mean drawing alpha-off draws with
the variant, which gives up the hidden-surface saving the change exists for.

Review measured where that cost is. With GPU time on, `alpha_toggle_one_program` went from 0.347
to 0.587 gpu_ms, and `stat_encoder_state_sets` from 10 to 1,509 a frame: one
`setRenderPipelineState` per toggle and nothing else. That is about 0.16 µs of GPU and 17 ns of CPU
per toggle, and it does not grow with the size of the draw.

Before review, the first version measured `client_arrays_alpha_test` -31.5%,
`client_arrays_alpha_toggle` -15.5%, `game_frame` -4.1% and `program_switch_every` 0.0% against
the same baseline; review then measured the shapes above, which had no scenario.

### A memo miss

Review found a miss (a draw whose state no entry holds) about 130 ns dearer than on the baseline
library: +3.9 to 4.1% cpu_ms with five or six vertex layouts in rotation, +2.2% on
`program_switch_30`. Against `b9ce1cd` the review fixes measured +0.5% and +0.1% on those shapes,
so the cost is the ring's (`30716e1`), not the two slots'. Three copies come off a miss:
- `reuseLastPipeline` compares the program, link serial and vertex layout of each entry before it
  fills the inputs (about 140 bytes), and fills them only when an entry has all three. A layout
  or program no entry has costs no fill.
- `recordPipelineInputs` fills the inputs straight into the new last entry. It fills a local and
  compares it only when the last entry has the same program, link serial and layout, the case
  where the lookup may fill that entry's other pipeline.
- The draw's vertex layout is filled into the pool buffer no pointer names (`_spareLayout`), and
  a lookup keeps it by taking the pointer, where it copied the kilobyte. The spare is found again
  only after a lookup names it: scanning the pool at every vertex array change measured +1.8% on
  `vao_switch_same_program`.

`layouts_cycling_6` and `layouts_cycling_6_alpha` (six VAOs with six layouts on one program, the
second toggling the alpha test every draw) are the miss shapes, with `program_switch_30` and
`program_switch_every`. Against the review fixes (`0747686`), 5 interleaved rounds: -2.0%, -2.8%,
-2.1% and -0.7% cpu_ms; `vao_switch_same_program` +0.1%.

### How often an entry swaps, and a rule not built

`MGL_STAT_COVERAGE_SWAPS` counts the draws that took the other of their memo entry's two pipelines:
`swapCoverage`, and a full-path draw that found the last entry and took its other pipeline. The
`MGL_DEBUG_PASSES` line carries it per pass (`v` after the draw count `n`).

Review measured that staying on the variant beats switching in every case that toggles at every
draw, opaque draws included: the alternate draws need the variant anyway, so hidden-surface
removal has little to save between them. That suggests a sticky rule: once an entry has swapped N
times within one render encoder, its later draws in that encoder take the coverage pipeline. It is
always correct, since the variant with the test off is the baseline's draw (`mglWriteAlphaTest`
sends func 0, the mask uniform is all ones). It would be an encoder serial and a swap count per
entry, carried by `memoSlotTakesLast` and `memoSwapLast` and read in `lastPipeFor:`; nothing on the
path of an entry that never swaps.

It must not be sticky at the first swap: a renderer that draws each object opaque and then
cut-out with one program would lose hidden-surface removal for every opaque draw after the first
cut-out one, which is the gain this change is for.

Not built: N needs the game's numbers. What decides it is the per-pass swap count of the game's
entries, from `MGL_DEBUG_PASSES` over a few hundred frames:
- If passes with swaps have few (under about 10 a pass), the cost is at most a few µs of GPU a
  pass (0.16 to 0.5 µs a swap) and the rule buys nothing worth its code.
- If some passes swap hundreds of times (an entry flipping per draw), the rule pays, and N is set
  above the swap count of the "opaque, then cut-out" passes, so those keep their switches: N at
  about twice the largest swap count seen in such passes.

## Tests whose premise changed

`perf.many_passes_queue_without_waiting` drew 16 opaque full-screen layers per pass to make the GPU
slower than the queueing. With the plain function, hidden-surface removal shades only the top layer.
The GPU then finished too quickly for the test's premise, and it failed under Metal validation. The
layers now blend (`GL_ONE, GL_ONE`), so every one is shaded.

The same premise, stacked opaque quads as slow GPU work, was in four more tests, which skipped
whenever the GPU finished first. Each now blends its stacked draws:
- `perf.leaving_a_framebuffer_sends_its_work`;
- `sync.a_fence_goes_off_only_after_the_work_before_it`;
- `shared_contexts.a_client_wait_on_a_fence_not_yet_reached_times_out`;
- `shared_contexts.landing_a_deferred_pack_read_does_not_hold_up_another_context`.

The benchmark's GPU scenarios that stack layers (`fill_overdraw_2560*`) are the measurement itself.

## Link time

The alpha rewrite adds a helper function (the application's main, renamed) and two loose uniforms to
every compatibility fragment shader. That forces `mglInlineSpirv`, which makes Metal's compile
slower.

Measured on 46 of the game's own fragment shaders (cold MooGL and Metal caches, 2 runs each), with
and without the rewrite:
- Shaders that have no helper of their own, so are inlined only because of the rewrite: link plus
  first draw goes from about 1,655 to 1,487 ms, or -10%.
- Shaders with helpers of their own, which are inlined anyway: from 9,353 to 9,174 ms, or -1.9%.

Of the game's 328 unique fragment shaders, 77 have no helper of their own. Weighting by that gives
about 2.4% of total link plus compile time. That is under the 5% bar, so the plain function still
gets the rewrite, now fenced out, and inlining is left as it is.

The rewrite's uniforms (`mglAlphaTestFunc`, `mglAlphaTestRef`) are hidden from the application's
reflection by `internalName` in `mgl_reflect.cpp`. The fences act on the MSL only, so the uniforms
and reflection the application sees are the same for both functions.

## Not done

- Alpha-to-coverage and alpha-to-one need nothing: they are descriptor flags.
- `GL_MULTISAMPLE` disabled is still ignored by `bindSampleMask`. This is pre-existing.
- Link time: translating the plain function without the alpha rewrite, which would avoid the forced
  inlining, was measured at about 2.4% of link plus compile time and left (see Link time).
- Core contexts of a compatibility build accept `GL_ALPHA_TEST` in `glEnable`, `glDisable` and
  `glIsEnabled`, accept `glAlphaFunc`, return `GL_ALPHA_TEST_FUNC` and `_REF`, and alpha-test
  (`rewriteAlphaTest` runs for every context). The core profile removed `AlphaFunc` and the
  `ALPHA_TEST` target with all their state (GL 4.6 core E.2.2), and `IsEnabled` of a cap that is
  not enable state is `INVALID_ENUM` (22.1). This predates the change, touches five places, and
  is listed here rather than fixed.

# The texture-parameter wrapper only where a draw needs it

## Problem

Every translated stage that samples a texture wraps each sample in MooGL's texture-parameter
emulation: SPIRV-Cross (`SPVC_COMPILER_OPTION_MSL_TEXTURE_PARAMS`, on for every stage in
`parseSPIRVShaderToMetal`) emits

    spvTexBorderF(t.sample(s, uv, bias(spvTexParams[n].lodBias)), spvTexParams[n], float3(uv, 0.5),
                  float3(float(t.get_width()), float(t.get_height()), 1.0),
                  t.calculate_unclamped_lod(s, uv), float(t.get_num_mip_levels()))

and the same idea for a gather (`spvGatherBorder`), a cube map (`spvCubeClamp`) and an integer or
explicit-level sample (`spvTexBorder`). The wrapper is there for three GL behaviours Metal's sampler
cannot express:

- **the LOD bias.** The texture's or sampler's `TEXTURE_LOD_BIAS` (GL 4.6 core 8.14.1, equation 8.9).
- **a border colour Metal cannot hold.** Metal has three border colours. `CLAMP_TO_BORDER` with any
  other float colour, or with an integer texture, takes the colour from the parameters.
- **a cube map without seamless filtering.** GL filters cube maps seamlessly only with
  `TEXTURE_CUBE_MAP_SEAMLESS` enabled, and it is disabled by default (GL 4.6 core 8.13.2). Metal
  always filters across faces, so the wrapper clamps the direction inside the face.

When none of these applies, the wrapper still costs. A throwaway build with the option off measured
(REPORT.md of the measure lane, five interleaved rounds):

| Scenario | gpu_ms wrapped → unwrapped | cpu_ms |
| --- | --- | --- |
| viewpoint_like_2560 (1,379 draws, game-shaped) | 13.20 → 11.29 (−14.5%) | −0.8% |
| gpu_fill_2560_x64 | 4.38 → 3.45 (−21.3%) | −2.4% |
| game_frame | −0.9% | −2.4% |

The GPU part is the per-sample size, level-count and LOD queries, and the branch on the parameters.
The CPU part is packing the parameter record of every slot and sending it with `setBytes` on each
texture bind.

**The game.** In the largest single session of its shader cache, 277 of 337 unique fragment shaders
call the wrapper. Every `.sample()` call in them is wrapped: median 5 samples per shader, p90 35,
maximum 106. None of the 335 fragment or 184 vertex shaders in that session declares a cube texture.
The only `texturecube` in them is SPIRV-Cross's `spvDepthCast` helper. The game's frame trace records
only which sampler object is on a unit, not its wrap modes or bias. The trace change in this branch
records them, so one run shows whether the game ever needs the wrapper.

## Design

One translation, two compiles from the same text: the same pattern as the page checks
(`page-checks-only-for-sparse-images.md`) and the coverage variant. The MSL is fenced so that the
default compile has no wrapper. The wrapped function is compiled from the same text with
`gl_MGLTexWrap=1`, the first time a draw needs it.

### 1. The fence (`program.c`, `mglFenceTexWrap`)

Applied right after `mglFenceMsl` (the helper's fences), before the MSL is cached:

- Each helper that reads the parameters (`spvTexBorder`, `spvTexBorderF`, `spvGatherBorder`,
  `spvCubeClamp`) is one line. It is kept as written under `#if gl_MGLTexWrap`, and under `#else` it
  returns its first argument (the sampled value, or the cube direction).
- Each read of a record's bias becomes `gl_MGLLodBias(<record>)`. That is `((p).lodBias)` with the
  fence on and `0.0` with it off.
  - A record is an expression rooted at a name SPIRV-Cross declares with type `spvTexParam`, found
    by its declaration outside the helpers:
    - the entry point's `constant spvTexParam* spvTexParams`;
    - a function's `constant spvTexParam& <name>TexP` (`*` for an array);
    - the constant `spvTexParamNone`.
  - The forms are `spvTexParams[n]`, `(&spvTexParams[n])[i]` and `xTexP[i]`. The bias is folded into
    `bias()`, `level()` and `level(lod + ..)` arguments, so this covers every form SPIRV-Cross
    writes.
- An application's own `lodBias` member is left alone. This holds whatever the name it is read
  through, including one SPIRV-Cross renamed (`_RESERVED_IDENTIFIER_FIXUP_spvTexP`).
  - When that name could be mistaken for a record's (it holds `spvTexParam` or `TexP`), the shader is
    left unfenced instead.
  - The first version matched names by substring, and rewrote `uTexParams.lodBias` to 0 in the plain
    function (review finding F1).
- A preamble defines `gl_MGLTexWrap` as 0 unless the compile sets it.
- **The macro names start with `gl_MGL`**, the helper's rule for every fence macro and every
  companion a fence defines or tests (`MGL_FN_MACRO_PREFIX`). GLSL makes declaring a `gl_` identifier
  a compile-time error (GLSL 4.60, 3.7), so no application name reaches the MSL as one.
  - The first names, `MGL_TEX_WRAP` and `MGL_LOD_BIAS`, broke the link of a shader with a uniform of
    that name (review finding F2).
  - A double underscore would not do: GLSL only reserves those names, and declaring one is not an
    error.
  - The cache scheme tag in `mslCacheKey` is `"fences 4"`, so text cached under the old names is
    never read.
- Anything that does not read exactly as expected leaves the whole text unfenced. That covers a
  helper line whose signature differs, and a `.lodBias` whose expression cannot be read or whose name
  could be a record's. That shader is always wrapped: correct, without the saving.
- `scanMsl` sets `MGL_MSL_TEX_WRAP` (`MGL_MSL_FENCES(MGL_FN_TEX_WRAP)`) on a fenced `Spirv`.
  `mslCacheKey` hashes every name in `MGL_FN_MACRO_NAMES`, which now holds `gl_MGLTexWrap`, so MSL
  cached before the change is never read as fenced.
- Derived MSL (the twins, `bothBuffersMsl`, the sample-rate retranslation) comes from the fenced text
  or through `parseSPIRVShaderToMetal`, as with the page checks.

No SPIRV-Cross change.

**Whether the fence reaches the option-off cost** was measured in plain Metal before choosing. The
shader was MooGL's own `gpu_fill` fragment function, at 64 full-screen 2560x1600 layers, three rounds:

| Form | 1 sample | 8 samples |
| --- | --- | --- |
| as generated (wrapped) | 4.09-4.14 ms | 23.69-23.70 ms |
| option off (a second translation) | 3.196-3.198 ms | 16.36-16.37 ms |
| **fenced, helpers returning their first argument, `bias(0.0)`** | **3.197-3.199 ms** | **16.37 ms** |
| fenced, the `bias()` argument removed | 3.197-3.200 ms | 16.37 ms |

So the fence reaches the option-off cost exactly, and a second translation is not needed. Metal's
reflection agrees: in the fenced form `spvTexParams` is an unused binding (`MTLBinding.used` 0), and
in the wrapped form it is used.

**Checked against every shader the game made.** All 335 unique fragment shaders of the session above
were run through `mglFenceTexWrap`:

- 298 were fenced: every shader that reads the parameter block. The other 37 never read it.
- None was left unfenced.
- Both forms of all 298 compile.
- In 297 pipelines reflected with a matching vertex stage, the plain form never uses `spvTexParams`,
  and the wrapped form uses it in 273.

### 2. What decides: `texWrapNeeded`

One test, used by every path. A sampled slot needs the wrapper when its texture (the unit's texture
for the sampler's target) is not NULL and any of these holds:

- `TEXTURE_LOD_BIAS` of the sampler object on the unit (or of the texture, without one), plus the
  unit's `TEXTURE_FILTER_CONTROL` bias in a compatibility context (section 6 below), is not 0;
- any of `TEXTURE_WRAP_S/T/R` is `CLAMP_TO_BORDER`, and the border colour is not one Metal holds.
  Metal holds a float border of all zeros, of zeros with alpha one, or of all ones. Any integer
  sampler fails this test.
- the sampler is a cube or cube-array sampler, and `TEXTURE_CUBE_MAP_SEAMLESS` is disabled.

This is exactly where `texParamFor` gives a record that the wrapper acts on: a bias other than 0, or
`border & 15` (the axes or the cube bit). A record with only the filter bits (16 and up) is a no-op
in every helper. A stand-in slot (nothing bound) gets a zero record, which the plain form also
matches. The test uses the texture as bound, before the completeness check: an incomplete texture
with a bias picks the wrapped form and gets the zero record its stand-in is sent, which is harmless.

The choice is **per stage**: a bit per GL stage. Only a stage that samples such a slot is compiled
wrapped. A program whose fragment stage samples a non-seamless cube map, and whose vertex stage
samples a plain 2D texture, wraps only the fragment stage.

### 3. Where the bit is computed, and what the plain case saves

The wrapper is one entry of the helper's selector table, `kFnSelectors` (see "Selected macros" in
`MGLRenderer.m`):

    { MGL_FN_TEX_WRAP, DIRTY_PROGRAM | DIRTY_TEX | DIRTY_TEX_BINDING | DIRTY_SAMPLER,
      DIRTY_TEX_BINDING, texWrapScan }

- **The scan,** `texWrapScan(ctx, program, fenced)`, walks the sampled slots of each fenced stage. It
  finds each unit's texture and sampler as `bindTexturesForStage` does, and asks `texWrapNeeded`.
- **The dirty set** is every bit of state the scan reads:
  - the program;
  - a texture's parameters. The seamless-cube enable and a compatibility unit's bias also raise
    `DIRTY_TEX`.
  - what a unit holds, and which unit a sampler uniform names (`DIRTY_TEX_BINDING`);
  - sampler objects and their parameters (`DIRTY_SAMPLER`).

  The page checks' set is not enough here: a build with only `DIRTY_PROGRAM | DIRTY_TEX` fails the
  sampler, shared-sampler and sampler-uniform tests (see Tests).
- **`on_change` is `DIRTY_TEX_BINDING`.** `bindTexturesForStage` reads the selection through
  `selectedFor:compute:`. When the stage is fenced, takes the plain function and has no storage
  image, it neither packs nor sends the parameter record: no `memset`, no `texParamFor` per slot, no
  `setBytes`. That is the CPU saving. Otherwise it packs the records as before. A flip of the
  selection raises `DIRTY_TEX_BINDING`, so the records are sent (or not) to match.

  This is a guard, not something a test can catch today. Every bit of the dirty set rebinds the
  textures anyway, and a flip from a stale note follows a dispatch, which ends the render encoder.
  A build with `on_change` 0 passes every test.

The helper does the rest once for all macros:
- the per-link mask of fenced stages, `Program.fn_stages`;
- the cached draw and dispatch selections and the stale notes between them;
- `drawMacroWord` for the pipeline inputs (memo and fast path);
- `drawSelectionKey:` for the geometry and tessellation keys.

Nothing is added per draw in the plain case. The helper tests the dirty bits of each selector, and the
selections are compared with the pipeline's in one `memcmp`.

Storage images keep the record whenever the stage has one: a multisampled image's sample count
(`pad[0]`) and the page map (`pad[1]`, owned by the page-check variant) are read by the plain form
too. Only sampling is fenced.

**The mesh and task stages, and the geometry pass-through,** always take every selected macro
(`MGL_FN_SELECTED`), as the helper's contract says.

### 4. The variant mechanism

The wrapper is one more macro of `functionFor:macros:`:
- `MGL_FN_TEX_WRAP` (0x4), named `gl_MGLTexWrap` in `MGL_FN_MACRO_NAMES`; `MGL_FN_MACRO_COUNT` is 3;
- `MGL_FN_SELECTORS` is 2, and `MGL_FN_SELECTED` holds the new bit;
- its fence flag is `MGL_MSL_TEX_WRAP = MGL_MSL_FENCES(MGL_FN_TEX_WRAP)` (0x40), set by `scanMsl`;
- `fnMacros` passes it through `selected`, with no argument of its own.

`cachedPipelineFor:` keys on function objects, so the two forms are two entries.

**What a wrapped function costs:** one Metal compile, at the first draw that needs it, per stage
function and context. It shows in `MGL_BUILD_METAL_COMPILE`. A program that never needs the wrapper
never compiles it.

**A wrapped function that cannot be compiled leaves the draw or dispatch out** (no GL error), as the
helper does for every variant. That is the right behaviour here. Drawing with the plain form where a
bias, a border colour or a non-seamless cube is needed gives a wrong picture: the wrong level, the
edge texel instead of the border, a filter across faces. Falling back would trade a missing draw for
a silently wrong one. The wrapped form is the SPIRV-Cross output every stage compiled before this
change, so a failure would be a new Metal compiler fault, not something this fence introduces.

### 5. Every way the answer can change between draws with one program

| Change | Bit that makes the next draw scan again |
| --- | --- |
| `glTexParameter*`, `glTextureParameter*` (DSA, the texture bound or not) | `DIRTY_TEX` |
| `glSamplerParameter*` (a sampler shared by two units included) | `DIRTY_SAMPLER` (`samplerChanged`) |
| `glBindSampler`, a sampler deleted while bound | `DIRTY_SAMPLER` |
| `glBindTexture*`, `glBindTextures`, `glActiveTexture` + bind | `DIRTY_TEX_BINDING` |
| `glUniform1i` on a sampler uniform (`mglResourceUnit` reads the unit) | `DIRTY_TEX_BINDING` (uniforms.c) |
| `glEnable/glDisable(TEXTURE_CUBE_MAP_SEAMLESS)` | `DIRTY_TEX` (state.c, already there for the cube bit) |
| `glTexEnvf(TEXTURE_FILTER_CONTROL, TEXTURE_LOD_BIAS)` | `DIRTY_TEX` (new, compat_state.c) |
| `glUseProgram`, `glBindProgramPipeline`, a stage of a pipeline replaced, a relink | `DIRTY_PROGRAM` |
| A compute dispatch between two draws, which takes those bits | the helper's stale note for the draw |
| Another context of the share group changing a texture's parameters | Seen at this context's next bind of the texture, as the parameters themselves are today (GL 4.6 core 5.3.3) |

The bit then differs from the one the pipeline was built with, and the pipeline is rebuilt with the
other function.

### 6. The compatibility unit bias (side fix)

GL 4.6 compatibility 8.14.1, equation 8.9: λ0 = λbase + clamp(biastexobj + biastexunit + biasshader).
biastexunit is "the value of TEXTURE_LOD_BIAS for the current texture unit (as described in section
16.1)", set with `glTexEnvf(GL_TEXTURE_FILTER_CONTROL, GL_TEXTURE_LOD_BIAS, b)`. It applies to every
texture lookup. Today MooGL adds it only in its fixed-function shaders, as their `texture(.., bias)`
argument. A GLSL program in a compatibility context ignores it.

**Fix:** `texParamFor` adds the unit's bias to the texture's before the clamp. The fixed-function
fragment shader drops its bias argument, so the bias is applied once, and the sum is clamped as the
spec says. `texWrapNeeded` sees the sum, so a unit bias picks the wrapped form.

**Not fixed: the shader's bias is outside the clamp.** Equation 8.9 clamps the sum of all three
biases to ±`MAX_TEXTURE_LOD_BIAS` (16 here). `texParamFor` clamps the texture's (or sampler's) and the
unit's sum. SPIRV-Cross then writes a shader bias as `bias(<shader> + <record>.lodBias)`, outside that
clamp.
- This is long-standing: the base does the same.
- It matters only when the three together pass ±16 and the clamp would change the level chosen.
- The fix is not one line. The clamp has to enclose the whole `bias()` argument, so either the fence
  parses back to it, or SPIRV-Cross writes it.

## Tests

**The existing tests already catch a wrapper never chosen.** With `texWrapNeeded` forced false, 11
tests fail in `test_tex_sampler_params.c` and `test_tess_geometry.c`: the border colour (float, integer,
arrays, gather, rectangle), the bias, the non-seamless cube (including its toggle between draws), and
the border read in every stage of a tessellation and geometry program.

**New tests.** Each draws one program three times in one pass, changing only what decides between the
draws, each into its own 8x8 slot, with one readback at the end. A readback between draws would dirty
state that rebuilds the pipeline anyway and hide a missing rebuild. Each runs both ways round: plain,
wrapped, plain; and wrapped, plain, wrapped.

- `tests/gpu/test_tex_sampler_params.c`:
  - `the_wrapper_follows_a_lod_bias_set_between_draws`: `glTexParameterf` and `glTextureParameterf`.
  - `the_wrapper_follows_a_border_colour_metal_cannot_hold`.
  - `the_wrapper_follows_seamless_cube_maps`.
  - `the_wrapper_follows_sampler_objects_and_sampler_uniforms`: a sampler bound and unbound; one
    sampler bound to two units and changed; the sampler uniform moved between a unit with a biased
    sampler and one without.
  - `the_wrapper_follows_the_state_in_emulated_stages`: the stages sampling, in turn:
    - the geometry stage;
    - the evaluation stage, which is the vertex function;
    - the vertex stage and the control stage of a tessellation program, which run in the tessellation
      kernels under their own pipeline key;
    - the cull-distance twin.
  - `the_wrapper_follows_the_state_in_a_dispatch`: three dispatches into one buffer.
  - `an_application_lod_bias_member_keeps_its_value_in_both_forms`: `lodBias` members read through a
    uniform block instance named `spvTexP` (which SPIRV-Cross renames), structs named `uTexParams` and
    `myTexP`, and one named `plain`. Each is drawn plain and wrapped.
  - `application_names_do_not_collide_with_the_wrapper_macros`, in the helper's style:
    - `MGL_TEX_WRAP` and `MGL_LOD_BIAS` (the macros' first names), each as a uniform, a function and a
      local, link and read their own values, plain and wrapped;
    - `gl_MGLTexWrap` and `gl_MGLLodBias` are refused by the compiler.
- `tests/gpu/test_compat_profile.c`:
  - `the_unit_lod_bias_applies_to_glsl_programs`;
  - `the_unit_lod_bias_applies_once_in_fixed_function`;
  - `wide_lines_take_the_texture_wrapper_when_needed`: the wide-line twin.
- `tests/gpu/test_shader_cache.c`, `a_cached_program_chooses_the_texture_wrapper_per_draw`: the same
  switching with the program read back from the on-disk cache.

  An entry from before the fence is never found, because the key holds the fence's scheme tag. If one
  were read, its text has no fence, so `scanMsl` would set no `MGL_MSL_TEX_WRAP` and the stage would be
  always wrapped, which is correct. Forging such an entry is not tested.

**Seen failing**, against throwaway builds of this change:

| Build | What fails |
| --- | --- |
| `texWrapNeeded` always false (the plain form with a bias, a border, a non-seamless cube) | every wrapped draw of every new test, both orders (10 of 11 `the_wrapper_*` cases, including the evaluation stage, the cull twin and the dispatch); the compatibility GLSL and fixed-function bias tests and the wide-line twin; the cache test (fresh and cached build) |
| the selector's dirty set cut to `DIRTY_PROGRAM \| DIRTY_TEX` | a sampler bound and unbound, a sampler on two units changed, the sampler uniform moved (plain first) |
| `on_change` 0 | nothing (a guard; section 3) |
| the tessellation kernels' pipeline key without the wrapper's bits | the vertex stage of a tessellation program and the control stage (plain first) |
| the fence before review: names matched by substring, macros `MGL_TEX_WRAP` and `MGL_LOD_BIAS` | the block instance and the structs named like records (plain draw reads 0); the uniforms named like the macros (the link fails) |
| fixed function keeping its shader bias (the bias applied twice) | `the_unit_lod_bias_applies_once_in_fixed_function` (level 2 instead of 1, level 3 instead of 2) |
| the library before this change | `the_unit_lod_bias_applies_to_glsl_programs` (level 0 where 1 is wanted) |

Before the helper's selector table, the wrapper had its own copy of the selection. A build with its
bits left out of the rebuild condition, the fast path, the pipeline word and the geometry and
tessellation keys failed both orders of bias, DSA bias, border, cube, sampler, shared sampler and
uniform, the geometry stage, and the cache test. That code is now the helper's, shared with the page
checks, and its own tests cover it.

## Measures

Measured against the guard branch at `fbff8a9`, the selector table this variant is an entry of,
without the variant. That way the table's own cost is neither charged to the wrapper nor hidden by its
gain. Five interleaved rounds, medians with ranges:

| Scenario | gpu_ms base → this | cpu_ms base → this |
| --- | --- | --- |
| viewpoint_like_2560 | 11.173 [11.158-11.183] → 9.394 [9.387-9.413] (−15.9%) | 1.149 → 1.122 (−2.4%) |
| gpu_fill_2560_x64 | 4.356 [4.327-4.384] → 3.445 [3.440-3.449] (−20.9%) | flat |
| game_frame | 13.92 → 13.77 (−1.1%) | 9.540 [9.510-9.844] → 9.409 [9.403-9.444] (−1.4%) |
| game_frame_ranged | 3.668 → 3.584 (−2.3%) | 6.600 → 6.534 (−1.0%) |
| draws_texture_switch | 3.502 → 3.541 (**+1.1%**) | 2.393 → 2.352 (−1.7%, overlap) |
| tex_sub_image | flat | 1.020 → 1.009 (−1.0%, overlap) |
| draws_same_state | 0.4555 → 0.4647 (**+2.0%**) | 0.5345 → 0.5416 (+1.3%; see below) |
| tex_wrap_rotate_steady | 0.593 → 0.527 (−11.0%) | 5.142 → 5.026 (−2.3%) |
| tex_wrap_rotate_toggle | 0.594 → 0.577 (−2.8%) | 5.134 [5.110-5.163] → 5.168 [5.149-5.443] (+0.7%, overlap) |

Ranges are disjoint unless marked.

**Tiny draws are slower on the GPU in the plain form. One cause is found; the other cost is bounded.**

**The trade.** On small scattered textured draws, the plain form costs about 24 ns of GPU time per
draw more than the base's always-wrapped form:
- `draws_texture_switch`: +1.0% at 3.5 ms, +1.3% at 6.9 ms (`draws_texture_switch_long`).

The plain form is not adding anything. It runs in exactly the time of the shader before any wrapper
existed: 1.8486 ms against 1.8484 ms in a raw Metal copy. The base is faster there only because, on
this GPU, any conditional around a texture sample makes small scattered draws about 2% cheaper. The
border helper's early return is such a conditional, and a select on the texture's size alone does the
same.

That conditional makes full-screen fill about 21% dearer, so nothing local to the fence can recover
the 24 ns without giving up a fifth of the fill rate. We take the fill rate.

Separately, stacked depth-rejected draws (`draws_same_state`) cost a fixed 7–10 µs per frame. That is
0.2% of `draws_same_state_long`'s 5.7 ms. The cause is unknown, and it is accepted as recorded. The
raw Metal probe behind these numbers, its shaders and the scripts that regenerate them from the
library are in `tools/perf/tiny-draw-probe/` (README there).

The control: two builds of `fbff8a9` from the same source, five rounds in both orders, differ by
0.0% to 0.1% GPU on every scenario below, with overlapping ranges.

Against the base, five rounds in both orders:

| Scenario | Draws | gpu_ms base → plain | Change |
| --- | --- | --- | --- |
| draws_texture_switch | 1,500 spread | 3.527 → 3.563 | +1.0%, disjoint |
| draws_texture_switch_long | 3,000 spread | 6.891 → 6.982 | +1.3%, overlap |
| draws_same_state | 1,500 stacked | 0.4553 → 0.4620 | +1.5%, disjoint |
| draws_same_state_long | 30,000 stacked | 5.696 → 5.706 | +0.2%, disjoint |

Every encoder counter is identical between the two builds in all four scenarios: state sets, buffer
and texture sets, pipeline reuses, passes, commits. Only GPU time differs.

*Spread draws (`draws_texture_switch`): found.*
- **The plain form is the shader as it was before any wrapper existed.**
  - The plain function is the original call with dead arguments. Its signature still declares the
    unbound record at `buffer(30)`.
  - It runs in exactly the time of SPIRV-Cross's output with the option off. In a raw Metal copy
    of this scenario's shader (`tools/perf/tiny-draw-probe/`: 48×31-pixel tiles, four 256²
    textures), 1,520 draws take 1.8484 ms with the option off and 1.8486 ms plain, with or without
    `bias(0.0)`, and with or without the record bound.
- **The base is faster because of its wrapper.**
  - Its wrapped form runs these draws in 1.812 ms (−2%).
  - The bias read from the record contributes nothing: 1.850 ms.
  - The border helper's early return alone gives all of it: 1.812 ms.
  - Any conditional wrapped around the sample gives the same: a select on the texture's size alone
    runs in 1.796 ms.
  - Perturbing only the coordinate is 2% slower, so the effect is not a lost texture prefetch.
- **The same conditional costs 21% at fill.**
  - 32 full-screen quads: 2.000 ms plain, 2.420 ms with the size select, 2.718 ms wrapped.
  - So no local fix exists: putting it back into the plain form would trade about 24 ns per tiny
    draw for a fifth of the fill rate.
  - The cost scales with the draw count (+1.3% at 3,000 draws, 6.9 ms). It is a property of Apple's
    shader compiler, not of the fence.

*Stacked draws (`draws_same_state`): unexplained, bounded.*
- Every draw after the first is depth-rejected. The cost is about 7–10 µs per frame and does not
  grow with the draw count: +6.7 µs at 1,500 draws, +9.8 µs at 30,000.
- That is 0.2% of a 5.7 ms frame, under 0.4 ns per draw.
- The raw copy of this scenario shows no difference between the forms.
- The cause is not known.

**On every game-shaped scenario, and at any real fill, the plain form is faster.**

The two `tex_wrap_rotate` scenarios are new: 1,200 draws rotating 12 programs (12 pipelines, three
times the coverage lane's four-entry memo, which once hid a +76% regression). In `toggle` the sampler
alternates every draw between a LOD bias and none, so every draw changes selection and each program
alternates between its two functions (24 pipeline states). Against `steady` in the same build,
toggling costs 0.14 ms per 1,200 draws (+2.8%, about 0.12 µs a draw). Against the base, where every
draw is wrapped, it is within noise. The reviewer's 40-program rotation (every program toggling, or
every fourth) was faster than the base in every pattern. Pipeline lookups, state sets and buffer sets are the same in both
builds in every scenario.

The plain function has no wrapper at all. The game's fragment shaders all take it unless a texture or
sampler has a bias, a border colour Metal cannot hold, or a non-seamless cube map. The frame trace
(`MGL_DEBUG_FRAMES`) lists, for every stage that samples, each slot's wrap modes, its bias with a
compatibility unit's included, its border colour, and `+w` where the slot needs the wrapper. One
traced run of the game then shows whether any draw needs the wrapper.

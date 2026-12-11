> Design note written before implementation, during the performance pass that ended at commit `bba61f7`. Line numbers and quoted code are those of the tree at the time.
> The code and its tests are the authority now; `README.md` in this directory says what later changes superseded.

# S5c — cheap pass restart, encoder-state shadow, last-key pipeline fast path

Depends on: S0, S1 (no-op setters; `GL_ALPHA_TEST` out of `capInPipeline`), S5a (its `forgetBufferShadow`, `MGL_STAT_UNIFORM_CHUNKS`), S5b. Apply order S0, S5a, S5b, S5c.
Touches: `src/MGLRenderer.m`, `include/MGLContext.h`, `include/glm_context.h`, `src/glm_context.c`, `src/query.c` (item 8), `tests/bench/*`.
Others edit `src/MGLRenderer.m` while you work: **find every anchor by function name plus the quoted code**. If a quote no longer matches, stop and report.

**Out of scope:** the per-draw driver uniform writes (`mglWriteNumSamples`, `mglWriteDepthRange`, `mglWriteIndexedDraw`, `mglWriteSampleMaskOff`, `mglWriteAlphaTest`). They are S2 item 4. Do not touch them.

## Goal

A new render pass (FBO switch, `glFlush`, a read-back, a clear) today costs on its first draw:
- a full pipeline lookup: `generatePipelineDescriptor` (a fresh `MTLRenderPipelineDescriptor`, functions, attachments, vertex descriptor), then `cachedPipelineFor:layout:error:` building an `NSMutableData` key and hashing it;
- `updateCurrentRenderEncoder` twice (from `newRenderEncoder` and again from `processGLState:`), each allocating an `MTLDepthStencilDescriptor` (plus two stencil descriptors), building an `NSData` key, and sending all 16 viewports and 16 scissors and every render-state setter;
- an unconditional `setRenderPipelineState:` per draw;
- `endRenderEncoding` sets `DIRTY_ALL`, so the buffer maps of every stage are rebuilt.

`pass_switch` (42 passes over 36 same-format FBOs) does about 42 pipeline lookups per frame for one pipeline.

Fix, in independently committed items:
1. Counters.
2. An encoder-state shadow inside `updateCurrentRenderEncoder`: it sends only what changed, only the viewport/scissor count in use, and caches the depth-stencil state by a POD key.
3. Skip `setRenderPipelineState:` when the same object is already set on this encoder.
4. Run `updateCurrentRenderEncoder` once per draw.
5. A **last-key fast path** for the pipeline lookup. When every pipeline input equals the last lookup's, reuse `_pipelineState` without building a descriptor or a key. No new cache key type.
6. Narrow what `endRenderEncoding` dirties.
7. `syncLayerSize` only for the default framebuffer.
8. `countDrawnPrimitives:` early-out.

---

## Item 1 — counters

Append after the last entry of the enum in `include/MGLContext.h` (after S5a's `MGL_STAT_UNIFORM_CHUNKS`, or whatever is last; add the comma):

```c
    MGL_STAT_PIPELINE_REUSES,       // draws whose pipeline inputs matched the last lookup's (no descriptor built)
    MGL_STAT_ENCODER_STATE_SETS     // render-state calls sent: pipeline, depth-stencil, viewports, scissors, cull, ...
```

Add the following:
- `stats` fields `GLuint pipeline_reuses; GLuint encoder_state_sets;` in `include/glm_context.h`;
- `MGLget` cases in `src/glm_context.c`, in the same form as `case MGL_STAT_BUFFERS_MADE:`;
- `kStats[]` entries `"pipeline_reuses"`, `"encoder_state_sets"` in `tests/bench/mgl_bench.c`, with `NSTATS` bumped.

`MGL_STAT_PIPELINE_LOOKUPS` keeps its meaning: slow-path lookups.
Commit: counters only.

---

## Item 2 — encoder-state shadow in `updateCurrentRenderEncoder`

### 2a. Ivars (block after `MGLVertexLayout _builtLayout;`)

```objc
    // render state last sent on _currentRenderEncoder; invalid after any
    // encoder creation or a direct setter elsewhere (see 2d)
    bool                       _rsValid;
    uint32_t                   _rsDepthKey[16];
    id<MTLDepthStencilState>   _rsDepthState;          // strong
    uint32_t                   _rsStencilRef;
    MTLCullMode                _rsCull;
    MTLWinding                 _rsWinding;
    MTLDepthClipMode           _rsClip;
    MTLTriangleFillMode        _rsFill;
    float                      _rsBias[3];             // depthBias, slopeScale, clamp
    float                      _rsBlend[4];
    NSUInteger                 _rsViewportCount;
    MTLViewport                _rsViewports[MAX_VIEWPORTS];
    NSUInteger                 _rsScissorCount;
    MTLScissorRect             _rsScissors[MAX_VIEWPORTS];
    NSMutableDictionary       *_depthStatesByKey;     // NSData(k[16]) -> state, built lazily
```

`- (void) forgetRenderStateShadow { _rsValid = false; }`.
Each `_rs*` field has its own valid flag folded into `_rsValid`: when `_rsValid` is false, everything is sent, and on completion `_rsValid = true`.

### 2b. Depth-stencil by POD key

`depthStencilStateFor:` builds a `uint32_t k[16]` from the descriptor:
- `k[0] = depthCompareFunction`, `k[1] = depthWriteEnabled`;
- per face f (front 0, back 1), `o = k + 2 + f*7`: `{1, cmp, fail, dfail, pass, readMask, writeMask}`; zeros if that face has no descriptor.

Build the same `k` **directly from GL state**, with the same logic `updateCurrentRenderEncoder` uses to fill the descriptor today:
- depth applies if `caps.depth_test && !_encoderScratchDepth && has_depth`;
- stencil applies if `caps.stencil_test && has_stencil`;
- same GL → Metal enum conversions, same masks;
- `k` is memset to 0 first.

Then:
- if `_rsValid && !memcmp(k, _rsDepthKey, sizeof k)`: send nothing;
- else look up `NSData(k)` in `_depthStatesByKey`. On a miss, build the `MTLDepthStencilDescriptor` exactly as today, call `newDepthStencilStateWithDescriptor:`, and store it.
  - Keep `depthStencilStateFor:` for other callers, or make it build `k` and call the new path; one cache, not two.
- `setDepthStencilState:`, copy k to `_rsDepthKey`, `encoder_state_sets++`.

Write a debug-only `assert` (`#ifndef NDEBUG`) on the slow path: the key built from the descriptor equals the key built from GL state.

Stencil reference: today it is set only when the stencil test is on (clamped 0..255). Keep that rule. Send only when `!_rsValid || ref != _rsStencilRef` while the test is on.
- When the test is off, leave `_rsStencilRef` alone. Metal ignores the reference without a stencil test.

### 2c. Viewports and scissors — only the count in use

```objc
static bool usesViewportIndex(Program *p)
{
    if (p == NULL) return false;
    if (mglProgramHasGeometry(p)) return true;
    // the vertex stage that feeds the rasterizer writes gl_ViewportIndex / gl_Layer
    return (stageFlags(p, _VERTEX_SHADER) | stageFlags(p, _TESS_EVALUATION_SHADER) |
            stageFlags(p, _MESH_SHADER)) & MGL_MSL_LAYER_VIEWPORT;
}
```

`stageFlags` reads the stage's `msl_flags` the way `generatePipelineDescriptor` does for `MGL_MSL_POINT_SIZE`. Use the same accessor; do not invent one.
- If `MGL_MSL_LAYER_VIEWPORT` does not cover `gl_ViewportIndex`, grep the compiler (`src/glsl*`, `spirv*`) for the flag's setter.
- If viewport-index writes are flagged elsewhere, use that flag. If they are not flagged at all, **stop and report**: the count must be 16 for any program that can select a viewport.

`n = usesViewportIndex(ctx->state.program) ? MAX_VIEWPORTS : 1`.
- Compute only viewports and scissors `0..n-1` (the loops exist; bound them by n).
- Send `setViewports:count:n` only if `!_rsValid || n != _rsViewportCount || memcmp(...)`.
- Scissors: same compare, under the existing `tw > 0 && th > 0` guard.
  - When that guard fails, nothing is sent, as today. Leave the scissor shadow unchanged.

Why 1 is enough: Metal uses viewport/scissor 0 when the vertex output has no `[[viewport_array_index]]`. Switching from n=1 to n=16 re-sends because n changed.

### 2d. The rest

Each of cull mode, front winding, depth clip mode, fill mode, depth bias (three floats), blend colour:
- compute as today;
- send only if `!_rsValid` or it differs from its `_rs*`;
- store; `encoder_state_sets++` per call sent.

Keep the exact order of setters and the tail call `[self bindBindlessToRenderEncoder]`. Set `_rsValid = true` at the end.

### 2e. Invalidation — every event

`[self forgetRenderStateShadow]` at:

| Event | Where |
|---|---|
| Encoder created | `newRenderEncoder`, next to S5a's `forgetBufferShadow` (right after `_currentRenderEncoder.label = @"GL Render Encoder";`) |
| Encoder ended / dropped | `endRenderEncoding`, `emergencyResetMetalState`, the `"Active render encoder detected"` branch |
| A direct render-state setter on `_currentRenderEncoder` outside `updateCurrentRenderEncoder` | after the setters in `drawScissoredClear:` (it sets its own depth-stencil state, stencil ref, cull None, fill, bias 0, 16 viewports); `drawGeometryOutput:…` (cull/fill/bias); `drawCulled:…`; `runTessellationForCount:` and the tess draw path; `flushGeometryBatch` |

Completeness check:

```
grep -n "_currentRenderEncoder set\(Viewport\|Scissor\|CullMode\|FrontFacing\|DepthClipMode\|TriangleFillMode\|DepthBias\|BlendColor\|DepthStencilState\|StencilReference\)" src/MGLRenderer.m
```

Every hit is inside `updateCurrentRenderEncoder` or followed in its method by `forgetRenderStateShadow`. Also check locals aliasing `_currentRenderEncoder` (`enc = _currentRenderEncoder`). An unclassified hit → stop and report.

### 2f. Tests

`tests/gpu/test_perf.c`, after `GPU_TEST(perf, state_outside_the_pipeline_skips_the_pipeline_lookup)`, same helpers. **Tests go in existing files only; never create a test file.**

1. **`GPU_TEST(perf, same_state_draws_send_no_encoder_state)`**
   - Do: warm up, then 20 identical draws.
   - Assert: `MGL_STAT_ENCODER_STATE_SETS` +0.
2. **`GPU_TEST(perf, a_viewport_change_sends_one_state)`**
   - Do: warm up; `glViewport` to the left half; draw.
   - Assert: +1 (`setViewports`, count 1).
   - Assert: the right half is still the clear colour.

Behaviour (pixel-verified, in existing files):

3. `tests/gpu/test_layered_rendering.c`, near `GPU_TEST(layered_rendering, gl_viewport_index_selects_the_viewport)`: **`a_viewport_index_program_after_a_single_viewport_program_gets_every_viewport`**
   - Do: draw with a plain program (n=1), then in the same pass with the existing viewport-index program.
   - Assert: both viewports' content appears where the existing test expects.
4. `tests/gpu/test_stencil_ops.c`, near `GPU_TEST(stencil_ops, each_operation_does_its_own_thing)`: **`stencil_op_and_reference_changed_between_draws_in_one_pass`**
   - Do: draw 1 writes ref 1 with `GL_REPLACE`; draw 2 uses `GL_EQUAL` ref 1, green; draw 3 changes only the ref to 2 with `GL_EQUAL`, red.
   - Assert: green where stencil is 1, no red.
5. `tests/gpu/test_draw.c`, near `GPU_TEST(draw, depth_test_hides_far_geometry)`: **`depth_func_changed_between_draws_in_one_pass`**
   - Do: `GL_LESS` near quad red; `GL_GREATER` far quad green.
   - Assert: green.
6. `tests/gpu/test_draw.c`: **`a_scissored_clear_between_draws_keeps_the_draw_state`**
   - Setup: `glEnable(GL_CULL_FACE)`, `glCullFace(GL_FRONT)`; viewport the right half of the target. Two quads, each covering half of that viewport: top one wound CCW (front, must be culled), bottom one wound CW (back, must draw green).
   - Do: draw both; a scissored `glClear` red on the left half of the target (it trampled cull mode, viewports and depth state); draw both again in blue.
   - Assert: left half red; right-bottom blue; right-top the original clear colour (still culled, still inside the right-half viewport).

Commit: "Send only the render state that changed".

---

## Item 3 — skip a redundant `setRenderPipelineState:`

Ivar `id<MTLRenderPipelineState> _encoderPipeline;` (strong). Invalidate (`= nil`) at the same events as 2e: creation, end, and after every other `setRenderPipelineState:` on `_currentRenderEncoder`. `grep -n "setRenderPipelineState" src/MGLRenderer.m` has 16 hits. Classify every one:
- the `processGLState:` one;
- geometry, cull, tess and clear ones (invalidate after);
- ones on other encoders (ignore).

In `processGLState:`, current:

```objc
    if (_pipelineState && !mglProgramHasGeometry(ctx->state.program))
        [_currentRenderEncoder setRenderPipelineState: _pipelineState];
```

Becomes:

```objc
    if (_pipelineState && !mglProgramHasGeometry(ctx->state.program) && _pipelineState != _encoderPipeline)
    {
        [_currentRenderEncoder setRenderPipelineState: _pipelineState];
        _encoderPipeline = _pipelineState;
        ctx->stats.encoder_state_sets++;
    }
```

If the classification turns up a path that calls `setRenderPipelineState:` through a local alias, invalidate there too.

Test, `tests/gpu/test_perf.c`: test 1 covers it (+0 includes the pipeline). Add to `GPU_TEST(perf, program_switch…)`-style: **`two_programs_alternating_set_the_pipeline_each_switch`**
- Do: A, B, A, B draws.
- Assert: `ENCODER_STATE_SETS` +4.
- Assert: pixels show B's colour last.

`tests/gpu/test_draw.c`: **`a_culled_or_geometry_draw_between_two_draws_keeps_the_pipeline`** — only if a cull-distance or geometry program is easy from existing helpers:
- model on `test_cull_distance.c` / `test_geometry_shader.c`'s setup;
- do: plain draw, the special draw, plain draw;
- assert: the third draw's pixels.

If not easy, put the case in `tests/gpu/test_geometry_shader.c` instead, still an existing file.

Commit: "Set the pipeline only when it changes".

---

## Item 4 — one `updateCurrentRenderEncoder` per draw

With item 2 in place, extra calls are cheap. This item removes the duplicate work and makes the counters honest.

`processGLState:`:
- In the `(DIRTY_VAO | DIRTY_PROGRAM)` branch, current: `if (_currentRenderEncoder == nil) { RETURN_FALSE_ON_FAILURE([self newRenderEncoder]); [self updateCurrentRenderEncoder]; }`.
  - Remove `[self updateCurrentRenderEncoder];`: `newRenderEncoder` already ran it.
- In the `DIRTY_RENDER_STATE` branch, current: `if (_currentRenderEncoder == NULL) RETURN_FALSE_ON_FAILURE([self newRenderEncoder]); [self updateCurrentRenderEncoder];`.
  - Run `updateCurrentRenderEncoder` only when the encoder was not created on this line, i.e. hold a `bool made` flag.
  - `bindSampleMask` etc. are unchanged.

`newRenderEncoder`:
- keep `[self updateCurrentRenderEncoder];` before `drawScissoredClear:`. **Do not reorder**: the scissored clear reads the scissor rects the app set.
- After `drawScissoredClear:` (which tramples state and calls `forgetRenderStateShadow`), call `[self updateCurrentRenderEncoder];` again **only if a scissored clear ran**. The shadow is forgotten, so this re-sends, and the draw then sees correct state even with no `DIRTY_RENDER_STATE`.
  - Today the same thing happens by accident: `drawScissoredClear:` sets `DIRTY_STATE | DIRTY_RENDER_STATE | DIRTY_ALPHA_STATE`. Keep that line too.

Test, `tests/gpu/test_perf.c`: **`a_new_pass_sends_each_render_state_once`**
- Do: bind FBO A, draw, bind FBO B (same format), read `ENCODER_STATE_SETS`, draw.
- Assert: the rise ≤ the number of setters in `updateCurrentRenderEncoder` + 1 (pipeline). Count them from the code when you write the test; state the number in a comment.

Behaviour: test 6 (scissored clear) and the item 6 framebuffer test.
Commit: "Update the render encoder once per draw".

---

## Item 5 — last-key pipeline fast path

### 5a. What the pipeline depends on (exhaustive)

Read `generatePipelineDescriptor`, `bindMTLProgram`, `updateBlendStateCache`, `bindBlendStateToPipelineStateDescriptor`, `cachedPipelineFor:layout:error:` and the fallbacks after it, and confirm this list. Every input, and the dirty bit or serial that catches its change:

| Input | Read in | Changes caught by |
|---|---|---|
| Program pointer | `ctx->state.program` | `DIRTY_PROGRAM` (ctx); snapshot field |
| Program compiled (link/relink/new source) | `program->dirty_bits & DIRTY_PROGRAM` → `bindMTLProgram` recompiles | refuse fast path while set; function pointers (next row) |
| VS, FS, TES, MESH, TASK `MTLFunction`s | program `mtl_data` / stage functions | snapshot holds them **strongly** (no ABA) |
| `vs_raster` / `vs_noraster` / `fs_sample_rate` / `clipVariant` variant functions | built lazily per program | snapshot holds the chosen ones strongly; the inputs that choose them are the next rows |
| `caps.rasterizer_discard` | `no_fs`/raster choice | `DIRTY_STATE` (capInPipeline); snapshot |
| FS absent (`msl_str == NULL`) | `no_fs` | part of program; function pointer |
| `caps.sample_shading`, `var.min_sample_shading` | `fs_sample_rate` choice | `DIRTY_STATE`; snapshot (both) |
| `var.clip_depth` | `clipVariant` | `mglClipControl` sets `DIRTY_STATE`; snapshot |
| `_drawTopology` | `inputPrimitiveTopology` | mode switch sets `DIRTY_STATE` on change; snapshot |
| VS `msl_flags` (`MGL_MSL_POINT_SIZE`, `MGL_MSL_LAYER_VIEWPORT`), `raster_off` | descriptor | part of program; program pointer + functions |
| `caps.program_point_size` | point size | `DIRTY_STATE`; snapshot (if read — confirm) |
| `rasterSampleCount` = `mglDrawFramebufferSamples` (default fb: ctx samples) | descriptor | `DIRTY_FBO`; pass signature |
| `caps.sample_alpha_to_coverage`, `caps.sample_alpha_to_one` | descriptor | `DIRTY_STATE`; snapshot |
| Colour attachment formats (`drawFormat(tex)`, `caps.framebuffer_srgb`) | per attachment | `DIRTY_FBO`; pass signature (5c) + `framebuffer_srgb` |
| Depth / stencil formats (FBO: `mtlPixelFormatForGLTex`; default: `_encoderDepthFormat`/`_encoderStencilFormat`, or ctx formats gated by tests; `fragmentWritesDepth` fallback) | descriptor | pass signature; `caps.depth_test`/`stencil_test` via `DIRTY_STATE`; snapshot |
| `hidesAlpha(ctx, i)` per attachment (internalformat GL_RGB / no alpha bits) | write mask | snapshot as a bitmask (computed per lookup, 8 cheap checks) |
| `caps.blend`, `caps.use_blend_i`, `caps.blend_i[8]` | blending enabled | `DIRTY_ALPHA_STATE`; snapshot |
| Blend factors and ops (`_src/_dst_blend_*`, ops), colour masks `_color_mask[8]` | blend cache | `DIRTY_ALPHA_STATE` → `updateBlendStateCache`; snapshot copies the cache arrays |
| `caps.color_logic_op` / logic op | if read — confirm | `DIRTY_STATE`; snapshot if read |
| Vertex layout (`MGLVertexLayout` from `fillVertexLayout`): formats, offsets, strides, step functions | vertex descriptor | `DIRTY_VAO`; snapshot copies it |
| Tess fields (partition, winding, factor step…) | tess | fast path refused for tess programs |
| Geometry programs | own pipelines | fast path refused |
| Mesh/task | mesh descriptor | fast path refused |
| Non-`plain` programs (vertex descriptor not from `fillVertexLayout`) | — | fast path refused |
| AGX fallback choices after `cachedPipelineFor:` | depend on the above | covered: same inputs → same result |

The framebuffer *pointer* is deliberately **not** an input. Two FBOs with the same formats and sample count share a pipeline; that is the point (`pass_switch`).

If you find an input not in this table, add it to the snapshot and to this table in your commit message. If it has no dirty bit and can change without one, **stop and report**.

### 5b. Snapshot

```objc
typedef struct {
    Program            *program;
    void               *fn[8];            // VS FS TES MESH TASK vs_raster vs_noraster fs_sample_rate (bridged; see ivars)
    uint32_t            flags;            // rasterizer_discard, sample_shading, alpha_to_coverage, alpha_to_one,
                                          // framebuffer_srgb, blend, use_blend_i, depth_test, stencil_test,
                                          // program_point_size, logic op (if read) — one bit each
    float               min_sample_shading;
    uint32_t            clip_depth;
    uint32_t            topology;
    uint32_t            samples;
    uint32_t            color_formats[MAX_COLOR_ATTACHMENTS];
    uint32_t            depth_format, stencil_format;
    uint8_t             blend_i;          // bitmask
    uint8_t             hides_alpha;      // bitmask
    // blend cache, copied element for element from the arrays updateBlendStateCache fills
    uint32_t            src_rgb[MAX_COLOR_ATTACHMENTS], dst_rgb[MAX_COLOR_ATTACHMENTS];
    uint32_t            src_a[MAX_COLOR_ATTACHMENTS],   dst_a[MAX_COLOR_ATTACHMENTS];
    uint32_t            op_rgb[MAX_COLOR_ATTACHMENTS],  op_a[MAX_COLOR_ATTACHMENTS];
    uint32_t            color_mask[MAX_COLOR_ATTACHMENTS];
    MGLVertexLayout     layout;
} MGLPipelineInputs;
```

Adjust element types to match the real cache arrays.

- Always `memset(&in, 0, sizeof in)` before filling, so padding compares equal.
- Compare with `memcmp`.
- Ivars: `MGLPipelineInputs _lastInputs; bool _lastInputsValid; id _lastFns[8];`. `_lastFns` holds strong references to the functions recorded in `_lastInputs.fn`, so a freed function's address can't be reused while it is recorded.

### 5c. Pass signature

In `newRenderEncoder`, after the pass descriptor is complete and the encoder is made, record from the pass descriptor:
- `_passColorFormats[i]` = `desc.colorAttachments[i].texture.pixelFormat`, or `MTLPixelFormatInvalid`;
- `_passDepthFormat`, `_passStencilFormat`, `_passSamples`.

Pipeline formats must equal pass formats; Metal validation enforces this. So the pass signature is a sufficient stand-in for "the attachment formats the descriptor would compute".
- On the slow path, under `#ifndef NDEBUG`, assert the descriptor's colour/depth/stencil formats and `rasterSampleCount` equal the pass signature.
- Exception: attachments the descriptor leaves `Invalid` while the pass has a texture (draw-buffer masking). If the assert fires for that reason, put the descriptor's formats in the snapshot instead (record them from the slow path's descriptor), and refuse the fast path when `DIRTY_FBO` was set on entry. Say which you did in the commit.

### 5d. Where

In `processGLState:`, inside `if (rebuild)` (current: `bool rebuild = !gs_program && (dirty_on_entry & (DIRTY_PROGRAM | DIRTY_VAO | DIRTY_FBO | DIRTY_ALPHA_STATE | DIRTY_STATE));`).
- After `fillVertexLayout` and after the existing `_builtPipeline` fast path; before `ctx->stats.pipeline_lookups++` and `generatePipelineDescriptor`.
- If `DIRTY_ALPHA_STATE` is set, run `[self updateBlendStateCache]` first (the slow path does it; skip it there when already done).

Refuse (fall through to the slow path) when any of these holds:
- `_currentRenderEncoder == nil`;
- the program is mesh, tessellating, has geometry, or is not `plain`;
- `program->dirty_bits & DIRTY_PROGRAM`;
- `ctx->state.framebuffer && (ctx->state.framebuffer->dirty_bits & DIRTY_FBO_BINDING)`;
- `!_lastInputsValid`.

Otherwise:
1. Fill `in`. Variant functions: call the same lazy getters the slow path calls (`vs_raster`/`fs_sample_rate`/`clipVariant`) only if they are already built; if one isn't built, refuse.
2. If `memcmp(&in, &_lastInputs, sizeof in) == 0 && _pipelineState`:
   - `ctx->stats.pipeline_reuses++`;
   - clear `DIRTY_PROGRAM | DIRTY_VAO | DIRTY_FBO | DIRTY_ALPHA_STATE` exactly as the slow path does;
   - update the `_built*` bookkeeping as the slow path does (`_builtPipeline = _pipelineState; _builtProgram = …; _builtVS/_builtFS …; _builtLayout = …`);
   - skip the slow path.

After a successful slow path (pipeline set, no fallback error), fill `in` the same way and store it as `_lastInputs`, `_lastFns`, `_lastInputsValid = true`. On failure set `_lastInputsValid = false`.

Also clear `_lastInputsValid` when:
- `cachedPipelineFor:` empties its cache (`removeAllObjects`); not needed for correctness, as `_pipelineState` is strong, but it keeps memory honest;
- a program is deleted, if a hook exists. Not needed for correctness: `_lastFns` and the program pointer — a reused address comes with `DIRTY_PROGRAM` and new functions.

### 5e. Tests

`tests/gpu/test_perf.c`:
7. **`a_new_pass_on_the_same_target_reuses_the_pipeline`**
   - Do: draw; `glFlush` (`flushCommandBuffer:` ends the pass); read `PIPELINE_LOOKUPS`, `PIPELINE_REUSES`, `RENDER_PASSES`; draw.
   - Assert: lookups +0, reuses +1, passes +1.
8. **`switching_between_two_targets_of_one_format_reuses_the_pipeline`**
   - Setup: two `mgl_target_create(…GL_RGBA8, depth)`.
   - Do: draw into A, B, A, B after a warm-up of each.
   - Assert: lookups +0.

Pixel tests across a pass restart. In each, draw 1, then a pass restart (`glFlush`, or a framebuffer switch where stated), then change exactly one input, then draw 2. Assert draw 2's pixels show the change, and also the unchanged case.

| File (existing) | Test | Input changed |
|---|---|---|
| `test_draw.c` | `blend_enabled_after_a_new_pass_blends` | `glEnable(GL_BLEND)` + func, near `blending_averages_two_layers` |
| `test_draw.c` | `blend_func_changed_after_a_new_pass_is_used` | `glBlendFunc` only |
| `test_draw.c` | `colour_mask_changed_after_a_new_pass_is_used` | `glColorMask`, near `colour_mask_blocks_channels` |
| `test_draw.c` | `points_after_triangles_after_a_new_pass_draw_points` | topology: `GL_TRIANGLES` → `GL_POINTS` (`gl_PointSize` 8, check a point's centre is coloured and a corner of the old quad area is not) |
| `test_draw.c` | `a_relinked_program_with_new_source_after_a_new_pass_draws_the_new_colour` | `glShaderSource` + compile + `glLinkProgram` on the bound program |
| `test_multisample.c` | `alternating_a_4x_and_a_1x_target_keeps_each_right` | sample count; near `edge_resolves_to_partial_coverage`: 4× target then 1× target then 4×, check the resolve edge and the 1× pixels |
| `test_framebuffer.c` | `an_rgba16f_target_after_an_rgba8_one_keeps_its_values` | attachment format; write 2.5 to the float target, read with `GL_FLOAT` |
| `test_framebuffer.c` | `an_rgb_target_after_an_rgba_one_keeps_alpha_one` | `hidesAlpha`; FS writes alpha 0.25; RGBA8 target reads 0.25, RGB8 target reads alpha 1.0 |
| `test_framebuffer.c` | `a_new_pass_after_a_framebuffer_switch_has_all_state` | see below |
| `test_vertex_binding_stride.c` | `an_attribute_format_change_after_a_new_pass_is_read_right` | VAO with float colour, then a VAO with `GL_UNSIGNED_BYTE` normalised colour, same program |
| `test_stencil_ops.c` | `stencil_test_enabled_after_a_new_pass_applies` | `GL_STENCIL_TEST` on (depth-stencil target) |
| `test_draw.c` | `depth_test_enabled_after_a_new_pass_applies` | `GL_DEPTH_TEST` on, `GL_LESS`, near quad first |

**`a_new_pass_after_a_framebuffer_switch_has_all_state`**:
- Setup: target A and target B, same format, with depth+stencil. Set viewport (right half), scissor (enable, top half), depth `GL_GREATER` with clear depth 0, `GL_CULL_FACE` front, blend `GL_ONE, GL_ONE`, stencil `GL_EQUAL` ref 0, colour mask without blue.
- Do: draw into A; bind B, clear, draw the same.
- Assert: B's pixels show every state applied:
  - only the top-right quadrant drawn;
  - culled quad absent;
  - blended value = clear + colour;
  - no blue.

Commit: "Reuse the last pipeline when none of its inputs changed".

---

## Item 6 — narrow `endRenderEncoding`

Current, in `endRenderEncoding`:

```objc
        // pipeline, buffers, textures and viewport all lived on that encoder and are gone with it
        ctx->state.dirty_bits = DIRTY_ALL;
```

Becomes:

```objc
        // what lived on the encoder is gone with it: render state, pipeline
        // binding, buffer and texture slots. The maps (program, vertex array,
        // buffer bindings) describe GL state and are still right; the next
        // encoder's newRenderEncoder sends every slot from them
        ctx->state.dirty_bits |= DIRTY_ALL & ~(DIRTY_PROGRAM | DIRTY_VAO | DIRTY_BUFFER | DIRTY_BUFFER_BASE_STATE);
```

It keeps `DIRTY_ALL_BIT` and all texture bits (S5b's area), and still sets `DIRTY_FBO`, `DIRTY_STATE`, `DIRTY_RENDER_STATE`, `DIRTY_ALPHA_STATE`. `|=` keeps bits that were already pending.

Why the next draw is still complete:
- `newRenderEncoder` sends all slots from the maps (S5a's shadow was forgotten), the textures, and render state.
- `DIRTY_ALL_BIT` makes `processGLState:` clear everything at its end as today.
- The pipeline rebuild still triggers via `DIRTY_FBO | DIRTY_STATE`, then item 5's fast path.

### 6a. Required companion change: compute must stop eating render bits

`processCompute:` ends with:

```objc
    ctx->state.dirty_bits &= ~(DIRTY_PROGRAM | DIRTY_SHADER | DIRTY_BUFFER |
```

and `bindBuffersToComputeEncoder:` has `ctx->state.dirty_bits &= ~DIRTY_BUFFER;`.

Today that is harmless only because the next render encoder gets `DIRTY_ALL`. After item 6 it is a bug, and it is already a bug when a dispatch happens while no render encoder is open:
- `glBindBufferBase(GL_UNIFORM_BUFFER, …)` sets `DIRTY_BUFFER_BASE_STATE`;
- `glDispatchCompute` clears it;
- the next draw opens an encoder from stale vertex/fragment maps.

Change:
- `bindBuffersToComputeEncoder:` re-maps the compute list every dispatch, so it doesn't need the ctx bit to know. Replace its `if (ctx->state.dirty_bits & DIRTY_BUFFER) { [self updateDirtyBaseBufferList: …compute…]; ctx->state.dirty_bits &= ~DIRTY_BUFFER; }` with an unconditional `[self updateDirtyBaseBufferList: &ctx->state.compute_buffer_map_list];` and **no** ctx bit clear.
  - Check `updateDirtyBaseBufferList:` is cheap for clean buffers (it should only act on buffers with bits set). If it is not, guard it with `checkForDirtyBufferData:` on the compute list.
- `processCompute:` clears only `DIRTY_SHADER | DIRTY_TEX | DIRTY_TEX_BINDING | DIRTY_IMAGE_UNIT_STATE`, the compute-owned ones as today minus `DIRTY_PROGRAM | DIRTY_BUFFER | DIRTY_BUFFER_BASE_STATE`.
  - Check that leaving `DIRTY_PROGRAM` set after a dispatch only costs the next draw a remap and a pipeline fast-path check. `glUseProgram(compute)` → dispatch → `glUseProgram(render)` sets it anyway.
  - Check whether `DIRTY_TEX*` clearing in compute has the same hole for render textures. If so, **report it** (S5b owns textures); do not fix it here.
- If anything in the compute path reads `DIRTY_PROGRAM`/`DIRTY_BUFFER*` to decide work and relies on them being cleared to avoid repeating it, **stop and report**.

Tests:
- `tests/gpu/test_buffer_uniform.c`: **`a_ubo_bound_before_a_dispatch_is_read_by_the_next_draw`**
  - Do: draw red via UBO A; `glFinish` (no encoder open); `glBindBufferBase(GL_UNIFORM_BUFFER, 0, B)` (green); `glDispatchCompute` of any small existing compute program (reuse one from `test_compute*.c`'s shader text); draw.
  - Assert: green.
  - This fails today, confirming the hole. Commit it with 6a, not before.
- `tests/gpu/test_perf.c`: **`a_new_pass_does_not_remap_uniforms`**
  - Do: draw, `glFlush`, read S5a's `MGL_STAT_UNIFORM_REMAPS`, draw.
  - Assert: +0.

Commit: "Keep the buffer maps across a new render pass" (6 and 6a together).

---

## Item 7 — `syncLayerSize` only for the default framebuffer

In `newRenderEncoder`, current:

```objc
    if (_drawable == NULL && !([self isHeadless] && _attachedToWindowSystem))
    {
        if (!_layer) { … return false; }
        [self syncLayerSize];
        _attachedToWindowSystem = true;
    }
```

Wrap only the `[self syncLayerSize];` call in `if (ctx->state.framebuffer == NULL)`. Keep:
- the `!_layer` failure (rendering without a layer is still an error in this backend);
- `_attachedToWindowSystem = true;`.

S6 adds a sync at swap; check it is in before relying on FBO-only frames resizing correctly. If S6 isn't in, report that FBO-only frames now pick up a window resize only at the next default-framebuffer pass.

Test: none new; the run below is enough. `pass_switch` `cpu_ms` should drop. Run `test_window*`, `test_default_framebuffer*`, `test_present*` (whatever exists: `ls tests/gpu | grep -i "window\|default\|present\|swap"`).
Commit: "Sync the layer size only for default framebuffer passes".

---

## Item 8 — `countDrawnPrimitives:` early-out

`countDrawnPrimitives:` loops `_MAX_QUERY_TARGETS × MAX_QUERY_STREAMS` over `ctx->state.active_query` every draw.
- Add `GLuint active_query_count;` to ctx state (next to `active_query` in `include/glm_context.h`).
- Maintain it at the sites in `src/query.c` that set and clear `active_query[…]`: begin → `++`, end → `--`, delete-while-active → `--`. Find them with `grep -n "active_query\[" src/query.c`.
- Early-out `if (ctx->state.active_query_count == 0) return;`.
- Under `#ifndef NDEBUG` assert the count matches a recount.

Test: existing `test_query*` must pass; add nothing.
Commit: "Skip query counting when no query is active".

---

## Benchmark

`make bench && build/mgl_bench --filter pass_switch,game_frame,redundant_state,draws_same_state,program_switch_every --save …` before item 1 and after each item. Expected per frame:

| Scenario | Before | After |
|---|---|---|
| `pass_switch` (42 passes) | `pipeline_lookups` ≈ 42 | `pipeline_lookups` ≈ 1 (first pass of the frame only if the previous frame ended on a different program), `pipeline_reuses` ≈ 41; `render_passes` 42 unchanged; `encoder_state_sets` per pass ≤ setter count; `cpu_ms` down |
| `redundant_state` | `pipeline_lookups` 0 (S1) | `encoder_state_sets` ≈ 0 after warm-up (no-op setters dirty nothing; repeated real changes send one each) |
| `draws_same_state` | — | `encoder_state_sets` 0 |
| `program_switch_every` | — | `encoder_state_sets` ≈ 1 per draw (pipeline only) |
| `game_frame` | lookups per pass | lookups ≈ distinct pipelines that changed; reuses ≈ passes |

New scenario, in `tests/bench/bench_passes.c`, registered in `kScenarios[]` in `tests/bench/mgl_bench.c`, modelled on `pass_switch`:
- **`pass_restart_flush`**: "50 × (glFlush + 30 same-state draws) into one RGBA8+depth FBO, one program".
- Verify:
  - `render_passes` = 50 per frame, checked in `verify`; if it isn't 50, `glFlush` did not end the pass. Use a 1×1 `glReadPixels` into a PBO instead of `glFlush`, and say so in the scenario's description.
  - a pixel is the draw colour.
- Expected after: `pipeline_lookups` 0, `pipeline_reuses` 50, `uniform_remaps` 0 (item 6), `encoder_state_sets` ≈ 50 × setter count.

---

## GL conformance risks

1. **A pipeline input missed from the snapshot.** Draws would use a stale pipeline: wrong blend, mask, format or topology. That is a silent wrong pixel, or a Metal validation error on a format mismatch.
   - Mitigation: the table in 5a is checked against the code; the debug format assert; the pixel tests per input; refusing the fast path on anything exotic (mesh, tess, geometry, non-plain).
2. **`hidesAlpha` depends on the attachment texture's internalformat**, which can change by re-specifying the texture (`glTexImage2D` with a new format) without a framebuffer rebind. The snapshot recomputes it each time, so it is covered, provided `DIRTY_FBO_BINDING` or `DIRTY_FBO` is set by re-specification. Otherwise the rebuild branch isn't even entered. This is no worse than today, as it shares the `rebuild` trigger.
3. **Viewport count.** Using 1 viewport for programs that write `gl_ViewportIndex` through a path that isn't flagged would clip to viewport 0. The rule must come from the compiler's flag (2c); stop if unflagged.
4. **Render-state shadow vs direct setters.** A missed direct setter leaves the shadow believing a state the encoder no longer has. Mitigation: the grep check (2e), the scissored-clear test, geometry/cull tests.
5. **Narrowed `endRenderEncoding`.** Correct only if nothing between passes consumes `DIRTY_PROGRAM`/`DIRTY_VAO`/`DIRTY_BUFFER*` without updating the render maps. Compute did (6a). Also grep `dirty_bits &= ~` for any other consumer outside `processGLState:`. Today the list is `processCompute:`, `bindBuffersToComputeEncoder:` and `bindTexturesToComputeEncoder:` (texture bits, S5b's area).
6. **Depth-stencil POD key built from GL state vs descriptor.** These must agree; covered by the debug assert and the stencil/depth pixel tests.
7. **Stencil reference left stale when the test is off**, then turned on with the same reference: the shadow holds the last sent value, which is what the encoder has. Correct.

## Stop and report instead of improvising if

- a quoted anchor is missing;
- a pipeline input has no dirty bit (5a);
- the viewport-index flag doesn't exist (2c);
- a direct setter or `setRenderPipelineState:` site can't be classified;
- compute relies on clearing render bits (6a);
- an existing test changes result;
- `MTL_DEBUG_LAYER=1 build/mgl_tests --filter perf,draw,framebuffer,multisample,stencil` shows a validation error the parent commit doesn't.

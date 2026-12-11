> Design note written before implementation, during the performance pass that ended at commit `bba61f7`. Line numbers and quoted code are those of the tree at the time.
> The code and its tests are the authority now; `README.md` in this directory says what later changes superseded.

# S1 — No-op state setters stop dirtying state; glBlendColor reaches Metal

## Goal
Setters that store the value already held still set dirty bits, so the next draw redoes encoder state (DIRTY_RENDER_STATE → updateCurrentRenderEncoder), a pipeline descriptor + cache key lookup (DIRTY_STATE / DIRTY_ALPHA_STATE / DIRTY_VAO → `rebuild` in processGLState, MGLRenderer.m ~13159), or full VAO/texture rebinding. Make every listed setter validate first, then return with no bit set when nothing changed, and set only the bits its state needs. Also fix glBlendColor: today it sets DIRTY_STATE|DIRTY_ALPHA_STATE but the colour is only applied in updateCurrentRenderEncoder (~7029, needs DIRTY_RENDER_STATE), so a glBlendColor alone between two draws on one encoder is lost.
Faster: mgl_bench `redundant_state`, `draws_same_state`, `draws_texture_switch`, `sprite_batch_ring`, `client_arrays_alpha_test`, `game_frame`.

Rule for every change: all existing ERROR_CHECK/ERROR_RETURN stay before the early return; the early return only skips the store and the dirty bit.

## Changes

### src/state.c
1. **mglBlendColor** (~782). Current:
   ```c
       ctx->state.var.blend_color[3] = alpha;

       ctx->state.dirty_bits |= DIRTY_STATE | DIRTY_ALPHA_STATE;
   ```
   Replace whole body with:
   ```c
       GLfloat *c = ctx->state.var.blend_color;
       if (c[0] == red && c[1] == green && c[2] == blue && c[3] == alpha)
           return;
       c[0] = red; c[1] = green; c[2] = blue; c[3] = alpha;
       // only the encoder's setBlendColor reads it; it is not in the pipeline
       ctx->state.dirty_bits |= DIRTY_RENDER_STATE;
   ```
2. **mglBlendEquation, mglBlendEquationSeparate, mglBlendFunc, mglBlendFuncSeparate** (all-attachments loops ending `ctx->state.dirty_bits |= DIRTY_STATE | DIRTY_ALPHA_STATE;`). After validation, before the loop, add a scan: `bool same = true; for (i < MAX_COLOR_ATTACHMENTS) same &= <every field the loop writes> == <new value>; if (same) return;`. Keep the loop and the existing bit line. Fields: Equation → blend_equation_rgb[i], blend_equation_alpha[i]; Func → blend_src_rgb, blend_src_alpha, blend_dst_rgb, blend_dst_alpha; Separate variants → same four/two fields with their own arguments.
3. **mglBlendEquationi, mglBlendEquationSeparatei, mglBlendFunci, mglBlendFuncSeparatei**: after the `buf` check, `if (<fields at [buf]> all equal new) return;`.
4. **mglColorMask** (~420). After computing `masked`, add: scan i < MAX_COLOR_ATTACHMENTS; if every `caps.use_color_mask[i] == masked` and `color_writemask[i][0..3] == red,green,blue,alpha` → return. Keep `DIRTY_RENDER_STATE | DIRTY_ALPHA_STATE` (mask is in the blend cache / pipeline).
5. **mglPolygonOffset / mglPolygonOffsetClamp** (~1000/1009). Current last line `ctx->state.dirty_bits |= DIRTY_STATE | DIRTY_RENDER_STATE;`. Add first: `if (factor == var.polygon_offset_factor && units == var.polygon_offset_units && <clamp or 0.0f> == var.polygon_offset_clamp) return;`. Change bit line to `ctx->state.dirty_bits |= DIRTY_RENDER_STATE;` (only setDepthBias, MGLRenderer.m ~7022, reads it).
6. **mglViewport** (~613). After the two checks compute `GLfloat w = viewportSize(ctx,(GLfloat)width), h = viewportSize(ctx,(GLfloat)height);`; scan i < MAX_VIEWPORTS, if every viewport[i] has x==(GLfloat)x, y==(GLfloat)y, w==w, h==h → return. Else existing loop (using w,h) + DIRTY_RENDER_STATE.
7. **mglScissor** (~304). Same pattern on scissor[i].x/y/width/height.
8. **mglDepthRange** (~580). After clamping, return if every depth_range[i].znear==n && zfar==f.
9. **mglLineWidth / mglPointSize / mglPolygonMode** (~267/276/285). After validation: `if (ctx->state.var.line_width == width) return;` / `point_size == size` / in PolygonMode, inside the valid-mode case: `if (ctx->state.var.polygon_mode == mode) return;` before the store.
10. **mglStencilMask** (~412): return if stencil_writemask==mask && stencil_back_writemask==mask. **mglStencilMaskSeparate** (~540): after the face switch would apply, compare per face — simplest: compute target pair (front,back) values from face, return if unchanged, else store. **mglStencilFunc** (~350): inside the valid-func case, before the six stores, `if (all six fields equal func/ref/mask) return;`. **mglStencilOp** (~395): after the three checks, return if all six fail/pass fields equal. **mglStencilFuncSeparate / mglStencilOpSeparate**: in each face case, return if the fields that case writes already equal the new values (do the check inside each case, before the stores; `default:` still errors).
11. **mglHint** (~245–264). Hints are never read by the renderer (grep `hints.` in MGLRenderer.m: no hits). Delete `ctx->state.dirty_bits |= DIRTY_STATE;` at the end. Stop and report if a grep of src/*.m shows a reader of `state.hints`.
12. **mglEnable / mglDisable GL_SCISSOR_TEST** (~165 / ~105). Current:
    `case GL_SCISSOR_TEST: changed = true; setScissorTests(ctx, true); ENABLE_CAP(scissor_test);`
    Replace with:
    `case GL_SCISSOR_TEST: changed = !allScissorTests(ctx, true); setScissorTests(ctx, true); ENABLE_CAP(scissor_test);`
    (disable: `allScissorTests(ctx, false)`, `setScissorTests(ctx, false)`). Add next to setScissorTests:
    ```c
    static bool allScissorTests(GLMContext ctx, GLboolean on)
    {
        for (int i = 0; i < MAX_VIEWPORTS; i++)
            if (ctx->state.caps.scissor_test_i[i] != on)
                return false;
        return true;
    }
    ```
    (ENABLE_CAP ORs in the scalar cap change, so a scalar/indexed mismatch still counts as a change.)
13. **capInPipeline** (~48): delete the three lines
    ```c
    #ifdef MGL_COMPAT_PROFILE
            case GL_ALPHA_TEST:
    #endif
    ```
    Alpha test is applied by mglWriteAlphaTest every draw (MGLRenderer.m ~12878), not by the pipeline; GL_ALPHA_TEST then sets only DIRTY_RENDER_STATE when changed. Stop and report if generatePipelineDescriptor or cachedPipelineFor reads `caps.alpha_test` (grep: only traceDraw and mglWriteAlphaTest do today).

### src/framebuffers.c
14. **mglBindFramebuffer** (~322–379). Find `STATE(dirty_bits) |= DIRTY_FBO;` (~375). Replace with:
    ```c
    // rebinding the bound draw framebuffer, or binding only for reading,
    // leaves the render pass as it is unless its attachments changed
    if (draw_changed || (ctx->state.framebuffer && (ctx->state.framebuffer->dirty_bits & DIRTY_FBO_BINDING)))
        STATE(dirty_bits) |= DIRTY_FBO;
    ```
    where `bool draw_changed = false;` is declared at the top and set to `ctx->state.framebuffer != <old value>` — capture `Framebuffer *was_draw = ctx->state.framebuffer;` before the target switch and set `draw_changed = (ctx->state.framebuffer != was_draw);` right after it. Keep everything else (clears, mtlFlush, var bindings, mglSyncReadBuffer). Read-buffer consumers (MGLRenderer.m 5174 blit, 15299 readpixels) read `state.readbuffer` directly, so GL_READ_FRAMEBUFFER needs no bit. If the switch structure doesn't allow this placement, stop and report.

### src/textures.c
15. **mglActiveTexture** (~969). Delete `ctx->state.dirty_bits |= DIRTY_TEX_BINDING;` — keep `syncTextureBindings(ctx);`. The renderer never reads `active_texture` (grep src/*.m). If it does now, stop.
16. **mglBindTexture** (~393–432). After all validation and after `ptr`/`index` are known, before `STATE(active_textures[active_texture]) = ptr;`, add:
    ```c
    GLuint a = STATE(active_texture);
    if (STATE(texture_units[a].textures[index]) == ptr && STATE(active_textures[a]) == ptr)
        return;
    ```
    Only when `ptr != NULL` (texture 0 path unchanged). If the mask update comes before this point, place the check before the mask update (mask is already set when active_textures[a]==ptr).
17. **mglBindTextureUnit** (textures.c 1002). In the non-zero path, after `ERROR_CHECK_RETURN(index != _MAX_TEXTURE_TYPES, GL_INVALID_OPERATION);` add:
    ```c
    if (STATE(texture_units[unit].textures[index]) == ptr && STATE(active_textures[unit]) == ptr)
        return;
    ```
    In the `texture == 0` path, add at its top: `if (STATE(active_textures[unit]) == NULL) { bool any = false; for (i) any |= STATE(texture_units[unit].textures[i]) != NULL; if (!any) return; }`.

### src/vertex_arrays.c
18. **setVertexAttrib** (372–407). It always stores and does `VAO_STATE(dirty_bits) |= DIRTY_VAO | DIRTY_VAO_BUFFER_BASE;`. At the top (after any validation it has), compute the binding values it will store (`Buffer *buf = STATE(buffers[_ARRAY_BUFFER])`, the offset and `walk_stride` it computes) and compare against current `VAO_ATTRIB_STATE(index)` and its binding: size, type, normalized, stride, pointer, relativeoffset==0, buffer_bindingindex==index, is_long==0, is_integer==0, binding->buffer==buf, binding->offset, binding->stride==walk_stride. If all equal, return before any store. Because mglVertexAttribIPointer/LPointer set is_integer/is_long *after* calling setVertexAttrib, the is_integer/is_long==0 comparison makes those re-issues always count as changed — acceptable; do not try to fold them in.
19. **setAttribFormat** (~777) / **setAttribIFormat** (~830): before the stores, return if size/type/normalized/relativeoffset/is_long/is_integer already equal what would be stored.
20. **mglEnableVertexAttribArray / mglDisableVertexAttribArray** (623–647): set `VAO_STATE(dirty_bits) |= DIRTY_VAO` only when the enabled bit actually flips.

Note: the sprite ring changes `binding->buffer` per batch, so 18 only helps same-buffer re-issues (base game's first batch per buffer, mod paths). Do not widen it.

## Must still hold
- Every invalid argument still raises the same error (errors before early returns). e.g. glBlendFunc(GL_ZERO, 0x1234) after glBlendFunc(GL_ZERO, GL_ZERO) → GL_INVALID_ENUM.
- glGet of every touched state returns the new value after a real change, and is unchanged after a no-op.
- A real change after a no-op still reaches the next draw (bits are only skipped when the store would not change memory).
- glBlendColor alone between two draws on one render pass changes the second draw.
- Changing an attachment of the bound FBO, then glBindFramebuffer of the same FBO, still draws into the new attachment (DIRTY_FBO_BINDING path).
- glBindTexture of a different texture to the same unit after a redundant bind samples the new one.
- glVertexAttribPointer with a different offset/buffer after an identical one takes effect.
- glEnable/glDisable(GL_ALPHA_TEST) between draws with the same program still changes the result.
- Shared contexts: all state touched here is per-context; no change.

## Tests to add
Existing files only — never create a new test file. Counters via `stat(MGL_STAT_*)` helper in tests/gpu/test_perf.c (which wraps `MGLget(NULL, which, &v)`). No new counters needed.

tests/gpu/test_perf.c — model on `GPU_TEST(perf, state_outside_the_pipeline_skips_the_pipeline_lookup)` (~617):
- `redundant_blend_and_mask_calls_skip_the_pipeline_lookup`: draw once with blend on, glBlendFunc(SRC_ALPHA, ONE_MINUS_SRC_ALPHA), glColorMask(1,1,1,1); record lookups; repeat those three calls + glBlendEquation(GL_FUNC_ADD) + glBlendColor(same) + glPolygonOffset(same) + glHint(GL_LINE_SMOOTH_HINT, GL_DONT_CARE) + glEnable(GL_SCISSOR_TEST) twice; draw; `CHECK_EQ_UINT(stat(MGL_STAT_PIPELINE_LOOKUPS) - lookups, 0)`.
- `rebinding_the_bound_framebuffer_keeps_the_render_pass`: bind target, draw, record MGL_STAT_RENDER_PASSES; glBindFramebuffer(GL_FRAMEBUFFER, same) and glBindFramebuffer(GL_READ_FRAMEBUFFER, 0); draw; glFlush; passes delta == 1 (model the flush/check on the test ending at ~611).
- `an_identical_attrib_pointer_skips_the_buffer_rebind`: VAO with buffer, draw, record MGL_STAT_BUFFER_REBINDS and PIPELINE_LOOKUPS; glVertexAttribPointer with identical args + glEnableVertexAttribArray(0) again; draw; both deltas 0.
- `an_alpha_test_toggle_skips_the_pipeline_lookup` (inside `#ifdef MGL_COMPAT_PROFILE`): toggling GL_ALPHA_TEST between draws → lookups delta 0.

tests/gpu/test_draw.c — model on `GPU_TEST(draw, blend_uses_the_blend_color)` (851):
- `blend_color_alone_between_draws_reaches_the_second_draw` (FAILS today): blend CONSTANT_COLOR/ZERO, glBlendColor(0.5,0.25,0,1), draw with scissor on left half; glBlendColor(0,1,0,1) only; scissor right half (scissor change is fine, it's not in the pipeline — or use two draws into separate halves via glViewport); draw; left ≈ (128,64,0), right ≈ (0,255,0).
- `a_real_change_after_a_redundant_one_takes_effect`: glBlendFunc(ONE,ZERO) twice, draw, then glBlendFunc(ZERO,ONE), draw over red clear with green shader → pixel stays red; same shape for glColorMask(1,1,1,1) ×2 then glColorMask(0,1,1,1) and glViewport same ×2 then half viewport.
- `vertex_attrib_pointer_with_a_new_offset_after_an_identical_one_moves_the_quad`: model on `new_vertex_data_survives_an_unrelated_buffer_bind` (1091).
- `binding_a_new_texture_after_a_redundant_bind_samples_it`: glBindTexture(t1) ×2, draw red, glBindTexture(t2 green), draw → green; also glBindTextureUnit variant.

tests/gpu/test_framebuffer.c — model on an existing attach-and-draw test there:
- `reattaching_on_the_bound_framebuffer_then_rebinding_it_draws_to_the_new_texture`: bind fbo with tex A, draw, glFramebufferTexture2D to tex B, glBindFramebuffer same fbo, draw green, read B → green.

tests/gpu/test_compat.c — model on `alpha_test_discards_below_the_reference` (89):
- `alpha_test_toggled_between_draws_with_one_program_takes_effect`: same program, enable+GREATER 0.5 draw 0.25 → blue; disable, draw 0.25 → red, both in one target without rebuilding the program.

tests/gpu/test_state_indexed.c / test_stencil_ops.c: add `a_no_op_setter_still_raises_its_error` (stencil func/op invalid enum after identical valid call → GL_INVALID_ENUM; glGet returns the old value).

## Order of work and stop conditions
1. Changes 1–13 (state.c) → build → run test_draw, test_state_indexed, test_stencil_ops, test_compat, test_perf.
2. 14 (framebuffers.c) → test_framebuffer, test_perf, test_multisample.
3. 15–17 (textures.c) → test_tex_*, test_shared_contexts.
4. 18–20 (vertex_arrays.c) → test_vertex_*, test_compat_profile (client arrays), test_draw.
5. Full gpu suite, then mgl_bench redundant_state, draws_same_state, sprite_batch_ring, game_frame before/after.
Stop and report (don't improvise) if: quoted code doesn't match; a grep check in 11/13/15 finds a reader; any existing suite test fails for a reason not explained by the change; the blend colour test still fails after change 1 (means another path consumes blend_color).

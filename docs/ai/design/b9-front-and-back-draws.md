> Design note written before implementation, during the performance pass that ended at commit `bba61f7`. Line numbers and quoted code are those of the tree at the time.
> The code and its tests are the authority now; `README.md` in this directory says what later changes superseded.

# B9 follow-up: draws under GL_FRONT_AND_BACK / GL_LEFT write both window buffers

Written by lane B after ee004bc (B9 in-area) and f724820 (B10). Line numbers are for lane-b at f724820; re-find them after the merge.

## Requirement
GL 4.6 §17.4.1, table 17.4. On a mono double-buffered window, `glDrawBuffer(GL_LEFT)` and `glDrawBuffer(GL_FRONT_AND_BACK)` select FRONT_LEFT and BACK_LEFT. Each fragment's colour is written to both buffers. Blending, logic op and write masks apply to each buffer separately, against that buffer's own destination values. On a single-buffered window (`ctx->present_on_flush`) the same enums select only FRONT, and nothing needs to change there.

## State after ee004bc / f724820 (what already works)
- Validation, the FRONT_LEFT/BACK_LEFT aliases, and the initial GL_BACK are done.
  - `rendering.c` `defaultHasBuffer` handles validation.
  - `MGLRenderer.m` `defaultSlotFor:reading:` (near `defaultSurface`) maps FRONT/FRONT_LEFT to `_FRONT`, and BACK/BACK_LEFT/COLOR_ATTACHMENT0 to `_BACK`. For drawing, LEFT/FRONT_AND_BACK map to `_BACK` (or to `_FRONT` when single-buffered); for reading they map to `_FRONT`.
- Clears write both buffers.
  - `rendering.c` `mglClear`: when `defaultDrawsBoth(ctx)` is true, it switches to GL_FRONT, clears colour, applies the clear at once, then switches back and clears the full mask into BACK.
  - `clearDefaultFramebuffer` does the same for `glClearBuffer(GL_COLOR, 0)`.
  - Once draws write both buffers in one pass, these can become a two-attachment clear. Keep the current code as long as it stays correct.
- Blits into the window write both buffers. `mtlBlitFramebuffer` builds a `window[]` list of slots.
- Draws land in BACK only. This is the gap this work closes.
- Depth and stencil are per `_drawBuffers` slot. FRONT and BACK each have their own depth texture, which GL does not have (GL has one depth buffer). The FRONT_AND_BACK pass must use one depth/stencil: BACK's, as today. Pre-existing; leave it unless the merged tree changes it.

## Design (the one the lead approved)
1. **Pass setup** (`newRenderEncoder`, default-framebuffer branch).
   - When `defaultDrawsBoth`: `colorAttachments[0] = _drawBuffers[_FRONT].drawbuffer` and `colorAttachments[1] = _drawBuffers[_BACK].drawbuffer`. Make each with `defaultBuffer:` (same size; check `drawBufferSizeMatches:` for both).
   - Depth and stencil come from the `_BACK` slot.
   - `_passDefaultDrawBuffer` already records the enum, so switching to and from FRONT_AND_BACK already ends the pass (processGLState DIRTY_FBO branch, `passTakesClearFor`).
   - Load and store actions go on both attachments. In the load-action clear block (`wanted_clear && !scissored_clear`), attachment 1 has to get the same colour `loadAction`/`clearColor` as 0 when the colour bit is set. Today only `colorAttachments[0]` is set for the default framebuffer.
   - `_lastDefaultTarget` should become BACK (what is presented).
   - `takeClearForDraw` / `drawScissoredClear` / `clearPipelineWithMasks` already walk every attachment with a texture. Check that `_scissorClearColorMask` covers slot 1 when `clear_fbo == NULL`: `a` is NULL there and `all_color` decides, so it should.
2. **Pipeline descriptor** (`generatePipelineDescriptor`, the default-framebuffer `else` branch near the `GL_NONE` check).
   - When `defaultDrawsBoth`: `colorAttachments[1].pixelFormat = ctx->pixel_format.mtl_pixel_format`.
   - `bindBlendStateToPipelineStateDescriptor` sets blend for every attachment with a format, from `_color_mask[i]` / the blend arrays at index i. For the second attachment it must use **index 0**'s state (draw buffer 0's blend, `glColorMaski(0)`, `glBlendFunci(0)`), because GL treats this as one draw buffer written to two buffers. Add an explicit copy of [0] into [1] for this case. Don't rely on the [1] arrays.
   - `hidesAlpha(ctx, 1)` must answer as for 0 (default-framebuffer pixel format).
3. **Pipeline key / reuse**.
   - The cache key (`KEY(...)` around line 12267) hashes each attachment's pixelFormat, writeMask and blending, so the second attachment changes the key by itself.
   - `fillPipelineInputs` copies `m->color_formats` from the pass memo, which includes slot 1, so `reuseLastPipeline` sees the difference too.
   - Add `MGL_PIN_DEFAULT_BOTH = 1u << 10` anyway if the fragment-function choice is not otherwise in `in->fn[]`: put the variant's function in `fn[1]` instead of the normal FS when it is used. That makes the memo compare right without a new flag.
4. **Fragment-output variant** (program code: the lane C area at the time of writing).
   - Model it on `mglBuildSampleRateFragment` (program.c ~6239): a `Spirv fs_both` on the Program, built lazily from `spirv[_FRAGMENT_SHADER]`, with a `building_fs_both` flag that `parseSPIRVShaderToMetal` sees.
   - It must be hashed into the shader-cache key the way `building_fs_sample_rate` is (program.c ~2003). Otherwise the cache returns the plain MSL.
   - The variant adds `[[color(1)]]` to the MSL output struct, a copy of the `[[color(0)]]` member. If the cross-compile is done with SPIRV-Cross, the easiest route is an MSL text rewrite after compile: find the output struct (`struct main0_out`), duplicate the member that has `[[color(0)]]` as `<name>_mgl_both [[color(1)]]` with the same type, and before each `return out;` in the entry point add `out.<name>_mgl_both = out.<name>;`.
     - A shader with no colour(0) output needs nothing: build no variant and use the normal FS. Attachment 1 then keeps its contents, which is what GL does for a shader that writes no colour.
     - Integer and float outputs keep their type.
     - `[[color(0), index(1)]]` dual-source blending: GL forbids more than one draw buffer with dual-source blending enabled (§17.3.6.3, `MAX_DUAL_SOURCE_DRAW_BUFFERS` = 1). Draws in that state are an INVALID_OPERATION error at draw time, or they can be treated as BACK only. Decide; at minimum don't crash.
   - It must compose with the sample-rate variant: a program can need both (sample shading on a multisampled default framebuffer is impossible, since the window is single-sample, so in practice no). Assert or fall back to the plain variant.
   - Every place a fragment function is picked for the window's pass needs the variant:
     - the plain path (`generatePipelineDescriptor` ~12504–12569);
     - the geometry-shader draw pipeline (`draw.fragmentFunction = ffn` ~10364);
     - tessellation and mesh pipelines (grep `fragmentFunction` and `spirv[_FRAGMENT_SHADER].mtl_function`);
     - compat fixed-function programs (compat_ff.c makes a GLSL FS, so it goes through the same program path);
     - the pipeline-program (`program_pipeline`) path, which takes the FS from the stage program.
   - Pipelines without a fragment function (rasterizer discard, `vs_noraster`) need nothing.
5. **Encoder bindings**. The variant has the same resources as the FS, so uniform slots and binding maps are unchanged. Confirm `mglBuildUniformSlots` / resource lists are restored as in the sample-rate builder.
6. **Things that read colour attachment 0 only** and need a look for the two-attachment pass:
   - the scratch-depth size code in `newRenderEncoder` (`colorAttachments[0].texture`);
   - `hidesAlpha`;
   - `attachmentClearIsMasked` (FBO only);
   - occlusion/visibility (unaffected);
   - `forgetRenderStateShadow` (unaffected).

## Tests to write (tests/gpu/test_framebuffer.c; never a new file)
- Draw under FRONT_AND_BACK, then under LEFT: FRONT and BACK both get the colour. Read each with glReadBuffer, which works since f724820.
- Per-buffer blending: clear FRONT red and BACK blue, enable additive blending (ONE, ONE), draw green under FRONT_AND_BACK. FRONT must be yellow (1,1,0) and BACK cyan (0,1,1).
- `glColorMask` (and `glColorMaski(0, ...)`) applies to both buffers.
- One test per stage combination, each drawing under FRONT_AND_BACK and checking both buffers: plain VS+FS, VS+GS+FS, tessellation, mesh, compat fixed function, `glUseProgramStages` pipeline.
- A shader writing no colour output leaves both buffers alone.
- Switching FRONT_AND_BACK ↔ BACK with a pass open: draws land only where they should (the pass-ending path).
- Single-buffered context (present_on_flush): FRONT_AND_BACK draws only into FRONT. Headless has no CGL pixel format; add a test hook or use a CGL context created with no kCGLPFADoubleBuffer if the harness allows it.
- `perf` tests unchanged: nothing new on the nothing-dirty draw path. The variant is chosen only during pipeline build, and `defaultDrawsBoth` is consulted only when DIRTY_FBO is set or during a pipeline build.
- Rerun the Metal-validation guard (`framebuffer.framebuffer_paths_pass_metal_validation`) with the new tests added to its list.

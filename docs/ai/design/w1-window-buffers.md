# W1 — What the default framebuffer costs the GPU each frame

Lane `window` of the GPU pass. Covers report items 2.5 (opaque window layer), 2.4 (the back buffer after a swap) and 2.11 (the present copy, evaluated only).
Touches: `src/MGLRenderer.m` (`payBackDebt`, `settleBackDebtFor:`, `turnBackToFront:queued:`, `invalidateAttachments:mask:x:y:w:h:`, `mtlBlitFramebuffer:...`, `updateLayerOpacity`, `mtlSetSurfaceOpaque:`, layer setup in `createMGLRendererAndBindToContext:view:` and `mtlSetView:sublayer:`), `src/framebuffers.c` (`invalidateAttachments`), `src/cgl.c` (`CGLSetParameter`), `src/glm_context.c`, `include/glm_context.h`, `include/MGLContext.h`. Tests in `tests/gpu/test_framebuffer.c`, `tests/window/test_window.c`, `tests/window/test_dropin.m`. Bench scenarios `swap_full_redraw*` in `tests/bench/bench_passes.c`.

## 1. Opaque window layer (report 2.5): killed as a performance item

The report's premise is wrong. `CAMetalLayer` defaults to `opaque = YES`, unlike `CALayer` (NO). Measured with a 10-line program: `[CAMetalLayer layer].opaque == 1`, `[CALayer layer].opaque == 0`, and it stays 1 when a plain `NSView` (whose `isOpaque` is NO) hosts it. Against the unchanged library, `tests/window/test_window.c` saw the GLFW window's layer opaque. So the layer was already opaque on every path (GLFW, SDL2/3, SFML, CGL/NSOpenGL sublayer); making it opaque cannot change the present mode.

What was wrong was the opposite: an application that asked for a transparent surface still got an opaque layer (GLFW_TRANSPARENT_FRAMEBUFFER: `test_window` fails against the unchanged library; `kCGLCPSurfaceOpacity` 0 was stored and never reached the layer). The kept change is a correctness fix:

- `updateLayerOpacity`: `layer.opaque = !_surfaceTransparent && (window == nil || window.isOpaque)`. Called when the layer is made and when it moves to another view. Main thread (it asks AppKit).
- `_surfaceTransparent` comes from `kCGLCPSurfaceOpacity` (`CGLSetParameter` → `mglSetSurfaceOpaque` → `mtl_funcs.mtlSetSurfaceOpaque`; off the main thread it is applied with `dispatch_async` to the main queue). `CGLTypes.h`: "1 -> Surface is opaque (default), 0 -> non-opaque".
- The window's opacity is the signal for GLFW and SDL3: their MooGL back ends do not pass `fbconfig->transparent` / `SDL_WINDOW_TRANSPARENT` to the library, but both make the `NSWindow` non-opaque for it (GLFW `cocoa_window.m` `createNativeWindow`, SDL3 `SDL_cocoawindow.m`). Their NSGL paths set `NSOpenGLContextParameterSurfaceOpacity` 0 for the same request, so this mirrors what they do on Apple's GL. No submodule change.
- Deviation to know: a non-opaque `NSWindow` whose application did not ask for a transparent GL surface now gets a non-opaque layer, so alpha below 1 in the frame shows what is behind. On Apple's GL only the surface opacity decides. One bundled back end makes such a window: SDL2's shaped windows (`SDL_cocoashape.m` `Cocoa_CreateShaper` sets `setOpaque:NO`; SDL2's NSGL path sets no surface opacity). Kept, deliberately: the application made the window non-opaque so that the outside of its shape shows what is behind, and an opaque layer would cover the whole rectangle (as Apple's GL did, which made the shape invisible for GL content); with the non-opaque layer the frame's alpha decides, so a frame cleared to alpha 0 (GL's default clear colour) outside the shape shows the shape. The cost is that the compositor blends that window. SDL3 asks for the same thing explicitly: `SDL_SetWindowShape` requires `SDL_WINDOW_TRANSPARENT` (`SDL_video.c`), which makes the window non-opaque. SFML 2 and 3 always call `setOpaque:YES` (`SFWindowController.mm`); raylib's GLFW is GLFW.

Direct or composited: not recorded. The HUD's `layersize` element shows it only on screen; `screencapture -l` of the full-screen window fails from the agent's session ("could not create image from window"), and neither `MTL_HUD_LOG_ENABLED` nor `metalperftrace overview` reports the present mode. Since `layer.opaque` is 1 before and after for the game's path (GLFW, full screen: printed by the probe `hud/fs.c` in the lane's scratch directory), this item cannot change it. The owner can check with `MTL_HUD_ENABLED=1` in the game.

## 2. The back buffer after a swap (report 2.4)

### What the contracts promise

GL itself does not define a swap; the window-system binding does (`docs/ai/opengl-spec.md`, "Default framebuffer buffers and swaps").

| API | After a swap the back buffer is | Source |
| --- | --- | --- |
| GLX | undefined: "The contents of the back buffer then become undefined." | https://registry.khronos.org/OpenGL-Refpages/gl2.1/xhtml/glXSwapBuffers.xml |
| EGL | undefined unless `EGL_SWAP_BEHAVIOR` is `EGL_BUFFER_PRESERVED`; "The initial value of EGL_SWAP_BEHAVIOR is chosen by the implementation." | https://registry.khronos.org/EGL/sdk/docs/man/html/eglSwapBuffers.xhtml, eglSurfaceAttrib.xhtml |
| WGL | per pixel format: `WGL_SWAP_EXCHANGE_ARB`, `WGL_SWAP_COPY_ARB` (back unchanged), `WGL_SWAP_UNDEFINED_ARB` ("the back buffer contents are undefined after the operation"); `PFD_SWAP_COPY` / `PFD_SWAP_EXCHANGE` are "a hint only" | https://registry.khronos.org/OpenGL/extensions/ARB/WGL_ARB_pixel_format.txt, https://learn.microsoft.com/en-us/windows/win32/api/wingdi/ns-wingdi-pixelformatdescriptor |
| CGL / NSOpenGL | valid only with `kCGLPFABackingStore` / `NSOpenGLPFABackingStore`: "back buffer contents are valid after swap" (comment on the enum in the SDK's `CGLTypes.h` and `NSOpenGL.h`); without it, not promised | macOS SDK headers |
| GLFW | nothing said (`glfwSwapBuffers`: "Swaps the front and back buffers") | https://www.glfw.org/docs/latest/group__window.html |
| SDL | nothing said | https://wiki.libsdl.org/SDL3/SDL_GL_SwapWindow |

What applications ask for: none of the bundled windowing libraries or programs (GLFW's NSGL and MooGL back ends, SDL2, SDL3, SFML 2 and 3, freeglut, raylib/RGFW, the ImGui examples) passes `kCGLPFABackingStore` or `NSOpenGLPFABackingStore` (grep of `submodules/`). The game (LWJGL → MooGL's GLFW) cannot. MooGL's CGL reports the renderer property `kCGLRPBackingStore` as 1 and, with this change, honours the attribute over `MGL_SWAP_UNDEFINED`. So by every contract above these applications may assume nothing; MooGL keeps the frame anyway, for older programs that redraw part of the window (the `backBufferFrames` case in `test_window.c`).

### Change

- Opt-in `MGL_SWAP_UNDEFINED=1` (environment, read when the context is made; also `MGLset/MGLget(ctx, MGL_SWAP_UNDEFINED, v)`; the option's value is fixed at 0x10000, apart from the counters and test switches whose values move when entries are added, and a test asserts it): after a swap BACK is undefined. `payBackDebt` drops the debt without copying, and `settleBackDebtFor:` turns BACK's `Load` into `DontCare` for the first pass on it. Readbacks of BACK and blits into the window then copy nothing either. Off (the default), behaviour is exactly as before.
- Automatic, proven by GL:
  - `glInvalidateFramebuffer` / `glInvalidateNamedFramebufferData` of the window's `COLOR` or `BACK_LEFT` (double-buffered) makes BACK's contents undefined (GL 4.6 §17.4.4: "COLOR, which is treated as BACK_LEFT for a double-buffered context"). It was ignored for the window before. Now `noteBackInvalidated` sets `_backInvalid`, unless the OPEN render pass has BACK among its colour attachments, in which case the invalidate is ignored (always allowed). The test is the open pass's attachments, not the draw binding: a binding test lost later draws when the window was invalidated through the read binding while an FBO was the draw target. So the hook can be called at any time, whatever is bound: the owed frame is not copied and the next pass on BACK does not load it. Cleared when a pass or a blit writes BACK and at the next swap. Since the join with the store lane (`g1-store-actions.md`), the hook is called from `-invalidateAttachments:mask:x:y:w:h:`, only when BACK's colour is named, after any open pass that no draw would continue has ended (so BACK is recorded when the window's pass was open while an FBO was bound for drawing). `FRONT_LEFT`, `DEPTH` and `STENCIL` go to that code's next-pass DontCare load, and a sub-rectangle that covers the whole window counts as the whole.
  - A blit that writes every pixel of BACK: GL 4.6 §18.3.1, a blit's only fragment operations are the pixel ownership test, the scissor test and sRGB conversion, so the write masks do not limit it. `mtlBlitFramebuffer` now computes the covered rectangle the way the blit itself does (`readableSpan` of the source, clipped by scissor 0) and drops the debt when it is all of BACK, only after that blit has been encoded: when the blit fails (an error is raised and nothing is written), the debt stays and is paid as before. Forcing `shaderBlitFrom:` to fail showed the earlier order lost the frame shown (BACK outside the blit's draw read as cleared, not the frame shown); nothing an application can do through GL makes that call fail, so there is no committed test. Common for programs that render into an FBO and blit it to the window.
  - Already handled before: a first pass that clears all of BACK (`settleBackDebtFor:`), and passes that do not touch BACK.
  - Not provable, not done: "the first draw covers the window". Coverage of a draw is not knowable without rasterising (depth/stencil/discard/alpha test/blending can leave pixels; a full-screen quad is not distinguishable from one with a 1-pixel gap). The game's frame (`frames2/1762.txt` line 890) starts with exactly such a draw, so the game needs the opt-in.
  - `kCGLPFABackingStore`: a context whose CGL pixel format asks for it keeps BACK across a swap even with `MGL_SWAP_UNDEFINED` set (logged once at the information level), and `CGLDescribePixelFormat` answers the attribute with what the context will do: 1 unless the variable is set and the format did not ask. `kCGLRPBackingStore` stays 1, since a context that asks gets it.
- Not done: treating CGL pixel formats without `kCGLPFABackingStore` as undefined. Allowed by the contract, but Apple's own driver kept the frame in practice for old windowed programs (inferred from MooGL keeping it deliberately); too risky as a default.

### Storage mode of the window buffers

`newDrawBuffer:isDepthStencil:` and `newDrawBufferWithCustomSize:...` leave the colour buffers at the default storage (Managed on this M1 Pro). Private storage was measured (section 4) and makes no difference to any pass that touches them, so it was not changed. Nothing reads the window buffers from the CPU (`glReadPixels` copies into a staging buffer on the GPU; `MGLgetMetalTexture` returns only GL texture objects), so either mode would work.

## 3. The present copy (report 2.11): evaluated, not implemented

MooGL never renders into the drawable. It renders into BACK (its own texture), and at a swap copies BACK into the drawable with a Y flip (vsync on: `shaderBlitFrom:` with `_blitFlipY`; vsync off: `presentPending`'s `presentMSL` pass). Removing the flip alone saves nothing: the copy is needed anyway, because BACK is not the drawable. Removing the copy needs both:

1. BACK to be the drawable for the whole frame: `nextDrawable` at the first pass of a frame instead of at the swap (it can block, which is what the vsync path avoids by committing first and asking for the drawable afterwards; the vsync-off path's "newest frame wins" present queue assumes frames are textures of MooGL's own), `framebufferOnly = NO` (GL_FRONT reads, blits and copies out of the window, `MGLgetMetalTexture` interop), and FRONT = the drawable last presented, held after presentation for GL_FRONT reads, plus the restore copy when BACK owes the frame (a drawable's contents after present are undefined, so preservation would need a copy anyway).
2. The window drawn top row first while every FBO stays bottom row first. Today `renderTargetIsFlipped` returns true for every target, so these depend on the window being stored bottom first: the viewport and scissor transform (`updateCurrentRenderEncoder`, negative-height viewport), front-face winding (flipped with the viewport), `gl_FragCoord.y` and `dFdy`/`fwidth` sign, `gl_SamplePosition` and `interpolateAtOffset` y, the point-sprite coordinate origin (`bindPointCoordFlip`), `GL_CLIP_ORIGIN` upper-left handling, scissored and masked clears drawn into the pass (`drawScissoredClear:`), every readback of the window (`glReadPixels`, `readSourceTexture`, `glCopyTex*Image*`, blits from and to the window, FRONT and BACK), compatibility raster position paths (`glDrawPixels`, `glBitmap`, `glWindowPos`, polygon and line stipple), and FSR2/interop users of the window texture. The fragment-side items need a per-draw uniform or a second shader variant for the window, i.e. new state on the per-draw path.

Cost of the copy (measured, section 4): about 0.06 ms of GPU time a frame at 2560x1600 and 0.04 ms at 1920x1200, for the full-screen pass that reads BACK and writes the drawable flipped. The vsync path's blit (`shaderBlitFrom:` with `_blitFlipY`; on the upscale lane's branch wrapped as `showFrame:in:`) is the same kind of pass. Against a GPU-bound game frame of about 45 ms that is 0.1%, while removing it would put new state on the per-draw path and change every origin-dependent path above. Recommendation: do not do it.

## 4. Measurements

### GPU cost of the window's own passes (Metal probe, not MooGL)

A standalone Metal program (kept in the lane's scratch directory, `probe/storage_probe.m`) runs the passes MooGL issues: the present pass (`presentMSL`'s Y flip, reading BACK into a Private drawable-sized target, DontCare/Store), the restore blit (FRONT→BACK `copyFromTexture`), and a constant full-screen pass on BACK with Load or DontCare. Method, after a first attempt on a cold GPU gave numbers that varied threefold between rounds: GPU warmed for 2 s; 30 copies of the operation per command buffer, time divided by 30; Managed and Private interleaved A,B,B,A in one process; 12 pairs × 10 samples per variant; the whole run done twice. ms per operation, median (p10/p90), both runs:

| Operation | 2560x1600 Managed | 2560x1600 Private | 1920x1200 Managed | 1920x1200 Private |
| --- | --- | --- | --- | --- |
| present pass | 0.060 (0.059/0.076), 0.059 (0.059/0.061) | 0.060 (0.059/0.076), 0.059 (0.059/0.060) | 0.042, 0.041 | 0.042, 0.041 |
| restore blit | 0.100 (0.070/0.145), 0.096 (0.091/0.128) | 0.112 (0.072/0.149), 0.094 (0.091/0.131) | 0.087, 0.047 | 0.085, 0.047 |
| pass on BACK, Load | 0.112, 0.090 | 0.125, 0.090 | 0.105, 0.105 | 0.104, 0.104 |
| pass on BACK, DontCare | 0.108, 0.092 | 0.107, 0.092 | 0.084, 0.065 | 0.084, 0.064 |

Private was lower in 3 to 9 of 12 pairs, depending on the row: no consistent direction. Within a pair the two block medians agree to about 0.001 ms. The spread between blocks (up to 2x) is the GPU clock, and both variants move with it.

Reading: at 2560x1600 the present copy costs about 0.06 ms and the restore copy about 0.1 ms of GPU time a frame, against a GPU-bound game frame of about 45 ms (0.1–0.2%). Load against DontCare is not measurable on an isolated pass. What `MGL_SWAP_UNDEFINED` saves in a real frame is measured with `swap_full_redraw` below.

### swap_full_redraw (mgl_bench)

A 2560x1600 headless window; each timed frame is 32 cycles of (full-screen quad sampling a 2048x2048 texture, 190 blended quads, swap), so the frame keeps the GPU busy for several milliseconds. With 8 cycles a frame (1.5–2.5 ms) the same library gave 1.57 or 2.24 ms from run to run. `tools/perf/bench-ab.sh`, 5 interleaved rounds, 100 frames each. "Before" is the library at 78d6b4d (GPU timing merged, nothing of this lane), driven by the same `mgl_bench`; it ignores `MGL_SWAP_UNDEFINED`, so its `_undefined` row is the plain behaviour.

Rows 1–3 are from one A/B run (`ab2`), rows 4–5 from another (`ab4`, which repeated rows 1–3 within 1.5%). min–max of 5 rounds:

| Scenario | gpu_ms before (5 rounds) | gpu_ms after (5 rounds) | restores per frame before → after |
| --- | --- | --- | --- |
| `swap_full_redraw` | 6.392–6.424 | 6.400–6.430 | 32 → 32 |
| `swap_full_redraw_undefined` | 6.381–6.427 | 2.474–2.491 (-61%) | 32 → 0 |
| `swap_full_redraw_clear` | 2.463–2.534 | 2.463–2.528 | 0 → 0 |
| `swap_full_redraw_invalidate` | 6.380–6.413 | 2.505–2.540 (-61%) | 32 → 0 |
| `swap_full_redraw_blit` | 5.741–5.750 | 2.494–2.507 (-57%) | 32 → 0 |

p10/p90 of the `_undefined` row after: 2.46/2.55 ms, before: 6.29/6.46 ms. The option saves (6.41 − 2.48) / 32 = 0.12 ms of GPU time per swap at 2560x1600 (the copy of the frame shown, and the load of BACK it requires), and reaches the bound of an application that clears the window first. The default is unchanged. cpu_ms of the `_undefined` scenario fell from 1.00–1.29 to 0.73–0.94 ms per frame (32 swaps), the encoding of one blit per swap.

The two automatic cases reach the same bound: an application that invalidates the window's colour before drawing (`_invalidate`), or that puts its frame on the window with one `glBlitFramebuffer` over all of it (`_blit`; the blit replaces the full-screen quad, so its "before" is lower than the others'), no longer pays the copy. 

Which real programs get the saving without the variable: none of the programs and libraries in this repository's submodules. Only the iOS UIKit back ends of SDL2 and SDL3 call `glInvalidateFramebuffer`/`glDiscardFramebufferEXT`, and no bundled library blits a whole frame into the window (SFML's blits are resolves between its own framebuffers; raylib's `rlBlitFramebuffer` is a wrapper the application calls). The game neither invalidates nor blits to the window, so it gets the saving only with `MGL_SWAP_UNDEFINED=1`. Programs that would get it automatically are those written for tile-based GPUs that invalidate after a swap, and engines that render offscreen and finish each frame with a whole-window blit. That this pattern is common in engines outside this repository is a guess; it was not checked.

## Tests

- `tests/gpu/test_framebuffer.c`
  - `a_swap_keeps_the_frame_shown_in_back_by_default`: guard (passes without the change): default behaviour, half a frame drawn after a swap keeps the other half, one restore.
  - `swap_undefined_copies_nothing_into_the_back_buffer`: with `MGL_SWAP_UNDEFINED`, a whole-window draw plus blending after a swap is correct, FRONT shows it, no restore (also not for a readback). Fails without the change (restores 2, option unknown).
  - `invalidating_the_window_back_buffer_drops_the_frame_it_owes`: `COLOR` and `BACK_LEFT` drop the restore; `FRONT_LEFT`/`DEPTH`/`STENCIL` keep it. Fails without the change (restores).
  - Each of the following fails against the library with exactly one change undone (the review's variants); each draws into the same tile it checks, since on this tile-based GPU a DontCare load keeps the pixels of a tile nothing was drawn in:
    - `an_invalidate_of_the_window_through_the_read_binding_keeps_later_draws`: an FBO bound for drawing, the window for reading, the window invalidated, then draws into the window: kept. Fails with the binding test.
    - `an_invalidate_while_the_window_pass_is_open_is_ignored`: fails without the open-pass test.
    - `draws_after_an_invalidate_survive_the_next_pass`: fails without the reset when a pass writes BACK.
    - `a_blit_into_back_after_an_invalidate_survives_the_next_pass`: fails without the reset at the blit.
    - `an_invalidate_before_a_swap_does_not_reach_the_next_frame`: fails without the reset at the swap.
  - `swap_undefined_copies_nothing_into_the_back_buffer` also asserts `MGL_SWAP_UNDEFINED == 0x10000`.
  - `a_blit_over_all_of_the_window_copies_nothing_into_back`: a stretched, colour-masked blit over all of BACK makes no restore; scissored or partial blits still restore and keep the rest.
- `tests/window/test_window.c` `layerOpacity`: GLFW window layer opaque (guard: already so), GLFW_TRANSPARENT_FRAMEBUFFER window layer not opaque (fails without the change).
- `tests/window/test_dropin.m`: NSOpenGL surface opacity 0 → layer not opaque, 1 → opaque.
- `tests/window/test_cgl.c` `backingStore`: with the variable unset and set, a format with and without `kCGLPFABackingStore`: the context's `MGL_SWAP_UNDEFINED` and the described attribute. Fails without the change.
- `tests/window/test_window.c`: the checks that rely on BACK surviving a swap are skipped when `MGLget(MGL_SWAP_UNDEFINED)` is set, so the program passes with the variable on too.

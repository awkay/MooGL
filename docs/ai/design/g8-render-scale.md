# G8: driver-level render scale with MetalFX (`MGL_RENDER_SCALE`)

Report item 2.8 of the GPU pass (`gpu-optimization-research.md`). An opt-in for unmodified programs that are limited by fill rate.
With `MGL_RENDER_SCALE=<f>` (0.5 <= f < 1), a window's default framebuffer is f times the window's size in pixels.
The application is told that size, and each frame shown is upscaled into the drawable with MetalFX's spatial scaler.
With the variable unset, or at 1, nothing changes. Code and tests are the authority; function names below, not line numbers.

## Who owns the size, and who reports it

The library owns the scale. A windowing layer asks it one question, the size to report, and turns the scale on for its context once:

- `float MGLenableRenderScale(GLMContext ctx)` (`src/glm_context.c`). It reads `MGL_RENDER_SCALE` (and `MGL_RENDER_SCALE_FILTER`) as a windowing layer binds a context to its window, and sets `ctx->render_scale` (0 = off). NULL `ctx` means the current context.
  - **Parsing (`parseDecimal`).** The factor is digits with at most one decimal point, read the same in every locale. It is not `strtod`, which follows `LC_NUMERIC`: in a decimal-comma locale such as de_DE it refused `0.67` and took `0,67`. Commas, signs, exponents, hex, spaces, `nan` and `inf` are refused.
  - **Off, quietly:** unset, empty, or a factor of 1.
  - **Off, with a message:** something that is not such a number, or a number outside 0.5 to 1. The message goes to stderr at error level, says what was refused and what is accepted, and appears each time a context asks (once per window made).
  - **`MGL_RENDER_SCALE_FILTER`:** takes `linear` or `metalfx`. Any other value is reported, and MetalFX is used.
- `void MGLscaleFramebufferSize(GLMContext ctx, int *w, int *h)`. It turns the window's pixel size into the framebuffer size with `mglRenderScaled`: `max(1, (int)(n*f + 0.5))`. Identity unless the context opted in. NULL `ctx` is the identity, not the current context, because a layer always knows its window's context.
- The renderer sizes the default framebuffer with the same function: `defaultFramebufferSize` = `framebufferSizeFor(ctx, _layer.drawableSize)`.

**Why two calls, not one.** A windowing layer that does not report the scaled size must not be scaled. The application would size its viewport from the full backing size, and the scaled framebuffer would show only its lower-left part. So the scale applies only to contexts whose layer says it reports through the library. Every other context keeps the window's size even with the variable set.

| Layer | How the application learns the size | State |
| --- | --- | --- |
| GLFW (MooGL's fork) | `glfwGetFramebufferSize`, the framebuffer-size callback, and the initial `fbWidth`. All three came from `convertRectToBacking:` in `cocoa_window.m` | **Done.** A private clone, branch `upscale-render-scale`. `framebufferRect()` wraps the three sites. `viewDidChangeBackingProperties` keeps the content scale from the unscaled rect. `_glfwCreateContextMGL` calls `MGLenableRenderScale` before binding the renderer, then re-reads `fbWidth`/`fbHeight`. Both functions are looked up with `dlsym` in `_glfwInitMGL` (see Library pairings). With `GLFW_SCALE_FRAMEBUFFER` off, `framebufferRect()` starts from the view's size in points, the size MooGL draws at; this fixes the size GLFW reported, scaled or not. |
| SDL2/SDL3 (MooGL backend) | `SDL_GL_GetDrawableSize` / `SDL_GetWindowSizeInPixels`, from the view's backing size | Not done. It needs the same two calls: `MGLenableRenderScale` where the MooGL backend creates the context, and `MGLscaleFramebufferSize` in its drawable-size function. SDL apps ignore the variable until then. |
| CGL / NSOpenGLView / drop-in framework | The application asks AppKit (`convertRectToBacking:`, bounds × backing scale) itself | Cannot be done in the library: AppKit answers, not MooGL. These never opt in. A future option is honouring `kCGLCPSurfaceBackingSize`, which CGL already stores (`cgl.c`) and which is Apple's own fixed-backing-size API. |
| SFML, raylib, GLUT | Built on GLFW (raylib) or their own Cocoa code | raylib follows GLFW. The others need the SDL-style change. |
| headless (`CppCreateMGLRendererHeadless*`) | `GL_VIEWPORT` | Applies if the context opted in (the unit test uses this). There is nothing to upscale into. |

**GLFW's Retina hint.** With `GLFW_SCALE_FRAMEBUFFER` (formerly `GLFW_COCOA_RETINA_FRAMEBUFFER`) off, GLFW sets `wantsBestResolutionOpenGLSurface` NO, and MooGL (`viewScale`) draws at the view's size in points.
- `convertRectToBacking:` does not follow that flag, so GLFW used to report the Retina backing size, twice what was drawn.
- This was long-standing, and is not specific to the render scale.
- The library side is right: the hint asks for a framebuffer in points. So the fix is in GLFW's `framebufferRect()`.

**Library pairings.** GLFW finds `MGLenableRenderScale` and `MGLscaleFramebufferSize` with `dlsym` on the libmoogl it loaded, rather than linking them by name.

| libglfw | libmoogl | Result |
| --- | --- | --- |
| With render scale | With render scale | Scaled when the variable is set. |
| With render scale | Older, but with `MGLsetContextFlags` | Loads and runs unscaled (probe with baseline `78d6b4d`: framebuffer 400x300 for a 200x150-point window at `MGL_RENDER_SCALE=0.5`). |
| Older | With render scale | Loads and runs unscaled; the context never opts in. |
| Any current one | Without `MGLsetContextFlags` | Fails to load, as before; that symbol is still linked by name. |

Window coordinates stay in points: cursor position, window size and `glfwGetWindowContentScale` do not change.
- A program that maps the cursor to framebuffer pixels by `fbWidth / windowWidth` stays right.
- One that multiplies by the content scale picks at 1/f times the right pixel.
- A program that sizes UI from the content scale draws its UI 1/f times larger relative to the frame.

## Consistency: what follows the reported size

Each of these follows from `newDrawBuffer:` / `drawBufferSizeMatches:` using `defaultFramebufferSize`:
- Default-framebuffer colour textures (BACK, FRONT, spares made by `turnBackToFront:queued:`).
- Window depth and stencil (`defaultDepthStencil:` takes the colour size).
- `gl_FragCoord`, scissor and viewport clamps.
- `glReadPixels`, `glBlitFramebuffer` and `glCopyTex*` from and to the window.
- The front buffer: the swap turns BACK into FRONT, so both are the small size.
- Single-buffered contexts (`present_on_flush`) present FRONT through the same `showFrame:in:`.

The initial `GL_VIEWPORT` and `GL_SCISSOR_BOX` (GL 4.6 §13.6.1, §14.9.2: the window's size when first attached) are set in the layer set-up from `framebufferSizeFor`.

A resize changes the drawable in `syncLayerSize` (unchanged). `drawBufferSizeMatches:` then compares against the scaled size, so the buffers are remade. GLFW reports the new scaled size through `windowDidResize` and fires the callback.

Several windows: the factor is per context, and the scaler and its texture are per renderer.

`glGetFramebufferAttachmentParameteriv` on the default framebuffer reports no sizes, so nothing there changes.

## The scaler

- **Where:** `showFrame:in:` replaces the two flipped present copies, the vsync swap into the drawable (`mtlSwapBuffers`) and the vsync-off staging copy (`queueFrame:turnBack:`).
  - Unscaled, it makes the identical `shaderBlitFrom:` call as before.
  - Scaled and sizes differ: `upscale:to:` encodes the scaler from the frame (bottom row first) into `_upscaled`, a private texture at the drawable's size. The existing flipped copy then draws `_upscaled` into the drawable or staging texture.
  - The Y flip stays in the present copy. Scaling commutes with the flip, so the scaler needs no orientation.
  - Under vsync off, a scaled BACK is never the drawable's size, so `queueFrame:turnBack:` always takes its staging path. The present queue (`presentPending`) is unchanged and only ever sees drawable-sized frames.
- **Encoders:** `[scaler encodeToCommandBuffer: [self idleCommandBuffer]]`, the same as `MGLgetMetalCommandBuffer` gives the FSR 2 library. Only the GL thread uses the scaler. The present queue never does.
- **Descriptor:** input = frame size and format, output = drawable size and format. Colour processing mode (`scalerModeFor`):
  - Perceptual for 8- and 10-bit unorm windows, which hold display values (the layer is not colour matched).
  - Linear for `_sRGB` formats, whose reads are linear.
  - HDR for float formats.
  - Only Perceptual can be reached today. GLFW always makes a BGRA8Unorm window, and the layers that could make sRGB or float windows (CGL) never opt in, so `GL_FRAMEBUFFER_SRGB` has no bearing. The Linear and HDR cases are untested and are there for a future layer.
- **Alpha and exactness:** MetalFX writes alpha 1, and can move a saturated flat colour by 1/255 (255 becomes 254 at some pixels; review probe). In an opaque layer neither shows, because alpha does not reach the screen.
  - A layer that is not opaque shows alpha: a window that asked for a transparent surface, which the window lane makes non-opaque.
  - `showFrame:in:` checks `_layer.opaque`, and only on the scaled path. Where the layer is not opaque, it upscales with the bilinear copy, which keeps alpha. Unscaled frames are untouched.
  - Any test that compares a MetalFX-upscaled image exactly needs ±1.
- **Usage flags** (measured with a probe on an M1 Pro; the probe is kept with the lane report, not in the repository): `colorTextureUsage` = ShaderRead, which the window's colour buffers already have (RenderTarget | ShaderRead). `outputTextureUsage` = RenderTarget | ShaderRead. So no texture gains ShaderWrite, PixelFormatView or Unknown, and lossless compression ([S3]) is kept. The drawable stays `framebufferOnly`. Writing the scaler output straight into the drawable would need ShaderRead on it, which is why the copy stays.
- **Cost of a resize:** the scaler fixes its sizes, so a resize makes a new one.
  - The first in a process takes 27-180 ms (pipeline build), once.
  - After that, 0.4-0.7 ms each, measured alone.
  - During a live resize, with a new size every frame (2000x1400-pixel window at 0.5, 119 rebuilds in 120 frames), the swap's CPU time is 0.86-0.91 ms per frame (worst 1.26 ms), against 0.17 ms with bilinear filtering. Frame wall time is about 1.7 ms more than steady MetalFX frames.
  - That is under the couple of milliseconds that would justify filtering bilinearly until the size settles, so a live resize rebuilds at each new size.
- **Availability and failure:** libmoogl does not link MetalFX. `spatialScalerClass` loads it with `dlopen` on the first upscale and checks `+supportsDevice:`.
  - Without MetalFX, or with `MGL_RENDER_SCALE_FILTER=linear`, the present copy samples the small frame bilinearly (`shaderBlitFrom:… linear:true`).
  - If MetalFX is missing, the scaler cannot be made, or its output texture cannot be made, `upscale:to:` remembers the sizes and formats it failed for (`_upscaleFailed`). It does not try again until they change; the frames in between are bilinear.
  - It logs once per renderer.
  - The test switch `MGL_TEST_UPSCALER_FAILS` forces both failures (1: MetalFX missing; 2: the scaler fails), since no machine here lacks MetalFX.
- **Counters:** `MGL_STAT_FRAMES_UPSCALED` counts frames that went through MetalFX. `MGL_STAT_UPSCALERS_MADE` counts scalers made or tried: one per size or format change, and none in steady frames.

## What stays unchanged when unset

`ctx->render_scale` is 0, so:
- `mglRenderScaled` returns its input, and every size is the drawable's.
- `showFrame:in:` makes the original call.
- MetalFX is not loaded.

The only new code on the unset path:
- one compare in `showFrame:in:` per presented frame;
- the `test_shown_texture` test (test-only switch, 0);
- the function call in `defaultFramebufferSize` where `_layer.drawableSize` was read (pass set-up on the default framebuffer, not per draw).

`test_window` asserts identical counters for three frames unset and at 1.

## Tests

- `tests/gpu/test_framebuffer.c`, `framebuffer.render_scale_sizes_the_default_framebuffer_of_a_context_that_asks` (headless):
  - The reported size, viewport and scissor box are 100x50 for a 200x100 view.
  - `gl_FragCoord` of the far corner, and the front buffer after a swap, are at the small size.
  - A context that did not ask is unscaled with the variable set.
  - Unset, 1, 1.0, 0.3, 2, `abc`, `0.5x`, the empty string, `0,5`, ` 0.5`, `0.5 `, `5e-1`, `0x0.8p0`, `+0.5`, `.`, `nan`, `inf` and `0.5.5` all leave it unscaled.
  - Under `LC_NUMERIC=de_DE.UTF-8`, `0.5` is still taken and `0,5` refused.
- `tests/window/test_window.c`:
  - Start of `main`: the framebuffer and first viewport are the window's pixels times the environment's `MGL_RENDER_SCALE`. The whole file runs with the variable set as well, and every existing check then runs at the small size.
  - `renderScale()`, unset against 1: the size and identical counters.
  - At 0.5, for MetalFX and bilinear, each with vsync on and off:
    - the reported size, viewport and scissor;
    - `gl_FragCoord` and `glReadPixels`;
    - the shown image at full size with filtered edges;
    - whether MetalFX ran;
    - `GL_FRONT`, a blit and `glCopyTexSubImage2D` out of the window;
    - a resize (size, callback, next frame drawn and shown at the new size);
    - six steady frames make no window texture (`MGL_STAT_DRAW_BUFFERS_MADE`) and no scaler (`MGL_STAT_UPSCALERS_MADE`). The same is checked unset. A spare sized from the drawable never matched, and every swap made a window-sized texture;
    - the first window's size left alone.
  - `MGL_TEST_UPSCALER_FAILS` 1 and 2: four frames try the scaler once and show bilinearly, and a new size tries once more.
  - A window with `GLFW_TRANSPARENT_FRAMEBUFFER` whose layer is not opaque: alpha 0.5 is shown as 128, and no frame goes through MetalFX.
  - `GLFW_SCALE_FRAMEBUFFER` off, unset and at 0.5: the reported size equals the first viewport and the extent of `gl_FragCoord`.
  - The drawable is framebuffer-only, so the shown image is read through `MGL_TEST_SHOWN_TEXTURE`: `showFrame:in:` repeats its final draw into a GL texture of the window's size.
  - Not covered: the present queue's own equal-size copy into the drawable (unchanged code), and screen capture.

## Benchmark

In `tests/bench/bench_passes.c`. All are windowed at 2560x1600 pixels with vsync off. Results are in the lane report.
- `upscale_fill_s100/s075/s067/s050`: one slow full-window draw, a swap and a `glFinish` per frame.
- `upscale_present_s100/s050/lin050`: a clear and a swap, with frames back to back and no `glFinish`.

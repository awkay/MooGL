# G1 — Encoder labels, `MGL_DEBUG_PASSES` and `MGL_CAPTURE_FRAME`

Research report 3.2, items 1, 3 and 5: make the game's frame readable in Instruments, the Metal
HUD (`toplabeledencoders`) and a GPU capture, without changing what is drawn.

## Render pass labels

With `MGL_LABEL_ENCODERS=1`, every GL render pass is labelled as it ends (`describePassEnding`, called from `endRenderEncoding`
just before `endEncoding`; a label can be set until then), so the label carries the draw count:

```
fbo77 2560x1600 c[CCCC/SSSS] z[C/S] s[C/S] n301
```

- `fbo<name>` or `win` (the default framebuffer), the attachment size.
- `c[loads/stores]` per colour attachment index, `-` where none: load `L` load, `C` clear, `D` don't
  care; store `S` store, `D` don't care, `R` resolve, `B` store and resolve, `U` unknown.
- `z` depth (`z~` is MGL's scratch depth for `gl_FragDepth` with no depth attachment), `s` stencil.
- `n` draws: `_passDraws`, reset when the encoder is made and incremented in the per-draw block
  at the end of `processGLState`, which already stores five fields per draw. The draw that opens
  a pass has bumped `ctx->work_since_commit` before the pass exists (and a draw that switches
  framebuffers before the old pass ends), so no snapshot of an existing counter counts right.
- The actions are read from `_renderPassDescriptor` at pass end. A change that decides store
  actions at pass end must decide them before `describePassEnding` runs (the `store` lane).

Cost: one `snprintf` into a stack buffer, an `NSString`, and the label setter per pass, about 2 µs.
With labels on by default, `game_frame` (237 passes) was +5.0% `cpu_ms` (9.75 to 10.24 ms) and
`game_frame_ranged` +2.7%, five interleaved rounds. So labels are opt-in. Off, a pass keeps the
fixed label "GL Render Encoder" it had, and the only new work is the draw counter.

## Other encoders

- Blit, compute and MGL-internal render encoders made through the wrappers (`newBlitEncoder`,
  `newBlitEncoderLeavingClears`, `newPassEncoder:`, `newComputeEncoderLeavingClears`) are labelled
  `MGL blit|pass|compute <method>` when labels are on. The method is the caller's, found from the return address with
  `dladdr` (MGLRenderer's methods are local symbols, which dladdr reports) and cached per call site.
  No call site had to change.
- The GL dispatch encoder is `GL dispatches`. The side command buffers' encoders have fixed names:
  `MGL upload`, `MGL upload draw`, `MGL texture remake`, `MGL zero fill`, `MGL present copy`,
  `MGL image shadow copy-back`, `MGL emergency texture fill`.

## `MGL_DEBUG_PASSES`

`=1` prints to stderr, any other value is a file appended to. One line per GL render pass as it ends:
the label, then the formats. MGL's own passes (resolve blits, the present copy, uploads) are not
logged; they are not counted in `MGL_STAT_RENDER_PASSES` either. The file is unbounded and flushed
every line, about 240 lines (some 30 KB) a frame for Project Zomboid: meant for a run of seconds.
The log is opened once (`dispatch_once`).

```
MGL pass fbo77 2560x1600 c[CCCC/SSSS] z[C/S] s[C/S] n301 | c0=RGBA8 c1=RGB10A2 c2=RGBA8 c3=RGBA16F z=D32FS8 s=same
```

After each swap it writes `MGL frame <n> presented ctx <pointer>`, numbered per context, so one
frame's passes are the lines between two of those. With several contexts their passes interleave;
the marker says whose swap it was.

Not yet in the line: which attachments a draw actually wrote. That needs write tracking per draw,
which the `store` lane is adding: `_passWrites` (bits 0-7 colour slot i, bit 8 depth, bit 9
stencil), with the store actions decided in `finishPassStores` just before `endEncoding`. At the
merge, `describePassEnding` goes after `finishPassStores` and prints that mask and the chosen
actions; no second mechanism.

## `MGL_CAPTURE_FRAME=N`

Starts an `MTLCaptureManager` capture of the device to a `.gputrace` as swap N returns, and stops it
as swap N+1 returns. So it holds frame N+1's command buffers and its present. Hooked in the C
`mtlSwapBuffers` after the swap, so it is the same for a window and for headless.

- Needs `MTL_CAPTURE_ENABLED=1`. Without it `supportsDestination:` is NO, and MGL says so on stderr.
- The file is `MGL_CAPTURE_FILE`, or `$TMPDIR/moogl-frame-<N+1>-<pid>.gputrace`. The path is
  printed on stderr.
- Swaps are counted for the whole process, all contexts together, and there is one capture per
  process (a context made later used to count from 1 and try again).
- Every outcome is said on stderr:
  - N below 1, or not a number: no capture;
  - the process ends before swap N: "ended after M swaps; no capture";
  - the process exits during the capture: the capture is stopped at exit and the file holds what
    was committed until then;
  - a context destroyed during the capture does not stop it: `destroyGLMContext` does not free the
    renderer, so the capture runs on and the exit message reports it (the renderer's `dealloc`
    would stop it and say so, if it ran).
- The commented-out capture code at renderer creation is gone.

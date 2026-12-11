# G1: store actions and invalidation

This is report item 2.2 of the GPU research (`gpu-optimization-research.md`). Find code by function name.

## Outcome

The research proposed deciding each GL pass's store actions when the pass ends (`MTLStoreActionUnknown` at creation, then `setColorStoreAction:atIndex:` etc. before `endEncoding`), so that attachments a pass did not write, or that the program invalidated, would not be stored.

That was built, measured and **removed**:
- Metal does not promise to keep the contents of a DontCare attachment, so "loaded and not written" could never be DontCare.
- What remained, not storing an attachment invalidated in the open pass, gave nothing measurable.
- The deferral itself cost CPU.

Every GL pass again stores every attachment, as before.

What landed are fixes to `glInvalidateFramebuffer` and its forms (GL 4.6 17.4.4), whose only use is that the next pass on the framebuffer need not **load** what was invalidated. The old code applied that DontCare load wrongly, with data loss, in five ways, and missed two forms entirely.

## Metal's contract for DontCare

- **SDK header** `MTLRenderPass.h`: `MTLStoreActionDontCare` is declared with no statement of what the attachment holds afterwards.
- **SDK header** `MTLRenderCommandEncoder.h`: an Unknown store action "must be used to finalize the store action before endEncoding is called", to "any value other than MTLStoreActionUnknown".
- **`man MetalValidation`**, `MTL_DEBUG_LAYER_VALIDATE_STORE_ACTIONS`:
  > Setting this value to "1" will write an alternating red and white checkerboard into each render target with a store action of MTLStoreActionDontCare. This can be used to debug incorrect store action modes or assumptions on DontCare behavior.

  Relying on a DontCare attachment's contents is, by Apple's own tooling, an "assumption on DontCare behavior".
  - On macOS 27.2 / M1 Pro the option has no visible effect: a probe read the old contents back in every mode.
  - `MTL_DEBUG_LAYER_VALIDATE_LOAD_ACTIONS` does work: an attachment loaded DontCare reads fuchsia. The tests use it.
- **MoltenVK**, `mvk_datatypes.mm`, `mvkMTLStoreActionFromVkAttachmentStoreOp`: it maps `VK_ATTACHMENT_STORE_OP_NONE` ("contents kept, not written") to **Store**, with the comment "Metal does not support VK_ATTACHMENT_STORE_OP_NONE. Next best option is store." `STORE_OP_DONT_CARE` maps to DontCare.
- **ANGLE's Metal backend**, `FrameBufferMtl.mm`: loaded attachments keep Store. DontCare is used only in these cases:
  - after `glInvalidateFramebuffer`/`glDiscardFramebufferEXT` (`invalidateImpl`);
  - for depth and stencil of a non-preserved default framebuffer at frame end;
  - for slots with no texture.
- **Hardware:** MooGL runs only on Apple silicon (README). On Apple GPUs a DontCare store writes nothing back, which the tests observed; that is behaviour, not contract.

## Measured on M1 Pro (gpu_ms from MGL_STAT_GPU_UNION_NS)

One library, with the store decision switched at run time. Rounds were interleaved in rotating order under the exclusive lock. Each cell is the median, then p10–p90.

| Scenario (10 rounds) | DontCare for invalidated | Unknown, then Store | Store at creation |
| --- | --- | --- | --- |
| `invalidate_depth_then_switch`: 10 invalidated D24S8 per frame | 4.897 (4.890–5.006) | 4.937 (4.898–5.027) | 4.934 (4.892–4.983) |
| `post_chain_depth_attached` | 4.545 (4.530–4.566) | 4.543 (4.532–4.549) | 4.544 (4.538–4.566) |
| cpu_ms, `invalidate_depth_then_switch` | 0.323 | 0.321 | 0.315 |
| cpu_ms, `post_chain_depth_attached` | 0.194 | 0.194 | 0.188 |

What the numbers show:
- **Not storing an invalidated depth-stencil** saves 0.04 ms over 10 of them (4 µs each, 0.8%), inside the overlap of the ranges.
- **Deferring with Unknown** costs no GPU time, but about 0.4 µs of CPU per pass for the store-action calls.
- **The withdrawn rule** (DontCare for loaded-and-unwritten, 32 depth and stencil attachments per frame in the post chain) also saved nothing: 4.551 against 4.543 ms over 6 rounds.
- **`post_chain_no_depth`** (the same chain with no depth-stencil attached) ran 4.541 ms. So neither loading nor storing an untouched depth-stencil costs anything measurable here, and the research's part 4 (opening such passes without depth) has nothing to win either.

## Invalidation: the rules

`-invalidateAttachments:mask:x:y:w:h:` (`src/MGLRenderer.m`) is the backend of `glInvalidate{Sub,}Framebuffer` and `glInvalidateNamedFramebuffer{Sub,}Data`.

1. Only an attachment the area covers whole is acted on (`areaCoversAttachment`; the window by its buffer size). Whole invalidations pass the largest viewport. Covering part of an attachment keeps it, which 17.4.4 allows ("need not preserve").
2. Which pass is open is asked of the encoder (`_currentRenderEncoder`, `_encoderFramebuffer`), never of the bindings. An invalidation may come through the read binding, or by name for a framebuffer not bound at all.
3. Then:
   - **A draw now would go on in the open pass**, whatever framebuffer that pass is on (the draw framebuffer is the pass's, and on the window so is the draw buffer): ignored. Acting on it would mean knowing whether anything draws after it, which is the per-draw tracking that was removed. When the pass is on another framebuffer that may hold the same images, its later draws are kept (bug 5). New attachments of the draw framebuffer not yet taken up are not looked at: the invalidation is then ignored, which is safe.
   - **Otherwise:** the open pass, if any, ends there, as it would at the next draw. The invalidation waits for the next pass; if that pass is on the same framebuffer, it loads the named attachments DontCare.

   The second case covers the usual frame: "bind X; invalidate X; bind textures; draw X" while the previous pass, on Y, is still open. b902a42 ignored that case as "another framebuffer's pass", so the feature acted only when no pass happened to be open. In the reviewer's probe (100 frames of that shape, 200 possible skipped loads: colour and depth), 6 loads were skipped on b902a42 and 198 after the change, with the same 200 render passes. Y's pass ends at the invalidation instead of at X's first draw, so no pass is added. Render-pass counts on the seven pass-shaped bench scenarios (`pass_switch`, `pass_restart_flush`, both `post_chain_*`, `invalidate_depth_then_switch`, `game_frame`, `game_frame_ranged`) are identical to the baseline.

   This is not for speed on this GPU: the measurements above put a skipped load at about nothing on Apple silicon. It is so that what MGL does with `glInvalidateFramebuffer` is what it says it does, on GPUs and frames where a skipped load may matter.
4. A waiting invalidation is dropped by anything that may write the attachment before the next GL pass, and is consumed or dropped by the next GL pass whatever framebuffer that pass is on. The droppers:
   - MGL's own passes (`newPassEncoder:`), blits (`newBlitEncoderLeavingClears`) and compute (`newComputeEncoderLeavingClears`, `liveComputeEncoder`);
   - new attachments or draw buffers taken up by the next draw (the `attachments_changed` branch of `processGLState`). The invalidation named the images attached when it was made;
   - a swap, for the window (`turnBackToFront:queued:`). The invalidation named the old BACK, which is FRONT now. The new BACK gets the frame shown restored into it, as usual;
   - a bind of the attachment's image or of its framebuffer, for that attachment only (`passBitsBoundSince:framebuffer:`). GL 4.6 5.3.3 rule 4: binding an object makes what another context of the share group changed in it visible, and 5.3.2 says re-binding a container (the framebuffer) re-attaches what it holds. The waiting invalidation knows nothing of that change.
     - **Where it is set:** `glBindTexture`, `glBindTextureUnit` (and so `glBindTextures`), `glBindImageTexture(s)`, `glBindRenderbuffer` and `glBindFramebuffer` stamp the object with `mglNoteBind`, from one clock for the whole process (`mgl_bind_clock`), so stamps compare across contexts that share a texture. The invalidation records the clock when it is made (`_invalidSince`). At the next pass, an attachment whose texture, renderbuffer or framebuffer has a later stamp is loaded after all.
     - **Only in a share group that has had a second context** (`ctx->bind_stamps`, set in every context of the group when the second joins, under the group's lock, and never cleared). Before that there is no other context's change to show, so a context on its own keeps its invalidations whatever it binds, the framebuffer included.
     - **The flag is kept in the context, not the share group.** A bind touches only memory its own thread owns. With the flag read from the share group (3cdddc6), two threads binding in two separate share groups had one thread at 19.5 ns per bind instead of 15.5 in about half the runs, and c0d627f never did. Its placement in memory decided it; the same library with another build of the probe did not show it. With the flag in the context, the reviewer's probe interleaved with ef3bf50 over 12 runs: ef3bf50 had the slow thread (19.5–19.6 ns) in 7, the fix in none (15.5–16.0 ns on both threads). Which object the other thread writes on that line was not identified.
     - **Stamps are relaxed atomic stores and loads** (`mglNoteBind`, `mglBoundAt`), since two threads may bind one texture.
     - **Cost:** a test, plus an atomic add and a store, per bind call; nothing per draw. A 7-round A/B against c0d627f: `draws_texture_switch` 2.363 against 2.353 ms cpu, `redundant_state` 0.807 against 0.783, `game_frame_ranged` 6.569 against 6.561.
     - c0d627f dropped the invalidation on a bind of any texture, which turned the feature off in that frame shape (the reviewer's probe: 6 skipped loads on b902a42, 0 on c0d627f);
   - uploads, through the texture-data check at bind. This is a backstop: every upload path known drops the invalidation earlier (an encoder wrapper, or new attachments), and knocking the check out changed nothing a review's 21 write paths could reach.
5. On a framebuffer object, colour attachment n is matched to whichever draw buffer selects it (`passBitsNamedBy:framebuffer:`). On the window, buffers are matched by texture; `COLOR` is BACK, or FRONT when single-buffered (17.4.4).

**Correctness does not depend on judging whether the pass goes on.** If the pass ends, later draws are in a new pass, which loads DontCare only what was invalidated before them, and stores what they draw. If it does not end, the invalidation is ignored.

### Bugs fixed (each has a test that fails on main for that reason)

1. **Draw buffers instead of attachments.** The pending mask's bit n was applied to draw buffer n. With `glDrawBuffers` reordering, invalidating attachment 1 discarded attachment 0.
2. **MGL's own passes.** A pending invalidation survived them (for example a drawn `glBlitFramebuffer`), so the next GL pass discarded what the blit wrote.
3. **Binding instead of encoder.** "Is a pass open on fbo" was decided from the draw binding. Draw into X, bind Y for drawing, invalidate X through the read binding or by name, bind X and draw: the draws joined X's old pass, and the next pass on X discarded them.
4. **New attachments.** A pending invalidation applied to whatever was attached at the next pass, so a texture attached after the invalidation was discarded.
5. **Another framebuffer's open pass.** With a pass open on Y, an invalidation of X was left waiting. If Y holds the same texture, Y's later draws into it were discarded by the next pass on X.

Also fixed on the way, found by the review's probes (no test of their own; they are the drops above): a framebuffer deleted and a new one made with the same texture (the pointer is reused, and the next pass applied the old invalidation), and another context's write made visible by re-attaching the texture.

A long-standing case fixed after review: another context's write, made visible by a bind of the texture or of its framebuffer (5.3.3 rule 4), was discarded by a waiting invalidation. Test: `a_texture_bind_shows_another_contexts_writes_despite_an_invalidation`, which covers both binds. It fails on main, and on c0d627f for the framebuffer bind.

An introduced case fixed after review: a window invalidation made before a swap was applied to the next frame's BACK, a different texture, so MGL's restore of the shown frame was skipped. GL allows it (BACK is undefined after a swap), but it broke this note's own rule that an invalidation names the images attached when it was made. Test: `a_window_invalidation_does_not_outlive_a_swap`.

### Effects added

- The default framebuffer's `COLOR`, `FRONT_LEFT`, `BACK_LEFT`, `DEPTH` and `STENCIL` (17.4.4) are handled; `framebuffers.c` used to return early for it. The right buffers do not exist on a mono window and name nothing.
- `glInvalidateSubFramebuffer` and `glInvalidateNamedFramebufferSubData` reach the backend; they validated and did nothing before.
- An invalidation made while an open pass would not be continued by a draw (rule 3, second case), on whatever framebuffer, takes effect for the next pass. The old code did this only for a pass on the same framebuffer, and judged that from the binding (bug 3).

### The window's BACK: the window lane's flag

BACK's colour belongs to the window lane's bookkeeping (`w1-window-buffers.md`):
- `noteBackInvalidated` sets `_backInvalid`;
- `settleBackDebtFor:` turns BACK's load into DontCare and skips restoring the frame shown, counting `MGL_STAT_INVALIDATED_LOADS` when the flag, not `MGL_SWAP_UNDEFINED`, did it;
- a pass or blit into BACK clears the flag, and so does a swap (`turnBackToFront:`).

The invalidation's own waiting state covers the window's `FRONT`, `DEPTH` and `STENCIL`.

In the `fbo == NULL` branch of `-invalidateAttachments:mask:x:y:w:h:`, after the area check:
- **When BACK counts as named.** On a double-buffered window, `BACK` or `COLOR` (17.4.4: `COLOR` is BACK there) sets `back` and leaves `mask`. On a single-buffered window (`present_on_flush`), `COLOR` is FRONT and stays in `mask`, and `BACK` names nothing.
- **Never for `DEPTH`, `STENCIL` or `FRONT` alone.** The flag makes BACK undefined until it is written or swapped. Raised for `DEPTH` alone, a frame blitted into the window and then given a HUD after `glInvalidateFramebuffer(GL_DEPTH)` would load BACK DontCare and lose the scene.
- **The hook is called after the open pass is settled.** When a draw would not continue the open pass (for example, the window's pass is open while an FBO is bound for drawing), that pass ends first, so the hook, which ignores only a pass drawing into BACK, records BACK too. When a draw would continue a pass, the hook is still called and judges that pass itself, as it always did.
- **Order in `newRenderEncoder`.** The invalidation's DontCare block runs before `settleBackDebtFor:`. That function's restore blit goes through `newBlitEncoderLeavingClears`, which drops a waiting invalidation.
- **Guard:** `invalidation.a_window_depth_invalidation_keeps_the_colour` (blit into the window, invalidate DEPTH, draw a HUD: the colour survives). It fails when the hook is called for any whole-window invalidation.

## Image stores into an attachment of the open pass (not fixed)

What GL requires:
- **9.3.1** makes only *texel fetches* combined with fragment-output writes of the same texels a feedback loop.
- **8.26** (texture image loads and stores) says nothing that makes a store to an attached image undefined.
- **17.4.1**: the colour of an output the fragment shader does not write is undefined, and is still written to its draw buffer. So "no fragment output writes the attachment" means its draw buffer is `NONE` or its colour mask is all off.
- **7.13.2**: after `MemoryBarrier(FRAMEBUFFER_BARRIER_BIT)`, "Reads and writes via framebuffer object attachments after the barrier will reflect data written by shaders prior to the barrier".

So **an image store into a texel of an attached texture that no fragment output writes is defined**, and must be visible to framebuffer reads after that barrier.

On Metal it is lost: the store writes the texture's memory, and the pass's Store writes the tile, holding the contents loaded at the start, back over it. This is pre-existing, and is unchanged here.
- DontCare for that attachment happens to keep the store on Apple hardware, but by the contract above that is not a fix.
- The contract-safe fix is an alias check when a program that may write images is bound for a draw. If an image unit (or resident handle) with write access aliases an attachment of the open pass that no fragment output writes, either end the pass before the draw and reopen it without that attachment, or end it with Store before the draw and reopen it with Load after. Either way the pass ends before the image store's result is read through the framebuffer. It costs a pass split for exactly those draws.

## Counters and scenarios

- `MGL_STAT_INVALIDATED_LOADS`: attachments a render pass did not load because an invalidation named them.
- Scenarios in `tests/bench/bench_passes.c`, kept as the record of the measurements:
  - `post_chain_depth_attached`: 2×8 full-screen 5-tap passes at 2560x1600, D24S8 attached and seeded with per-pixel depth, depth test off;
  - `post_chain_no_depth`: the same chain without the depth-stencil;
  - `invalidate_depth_then_switch`: 10× (clear, 3 depth-tested layers, invalidate depth-stencil in the open pass, a post pass elsewhere).

## Tests

All tests are in `tests/gpu/test_framebuffer.c`, group `invalidation`, plus `framebuffer_layers.layered_attachments_keep_their_layers_across_passes_that_do_not_write_them`.

The data-loss tests run in a child under `MTL_DEBUG_LAYER_VALIDATE_LOAD_ACTIONS=1`, so a wrong DontCare load reads fuchsia on every run. Without it, a wrong load would show only when tile memory happened to hold something else. Each child first checks that the fill is in effect (`invKitExpectFill`, or `windowExpectFill` for the window): an attachment deliberately invalidated and loaded must read 255,0,255, so a test cannot pass vacuously if the variable stops working. Against the main library they read fuchsia at the checked pixel:
- `an_invalidation_names_attachments_not_draw_buffers` (bug 1);
- `a_blit_after_an_invalidation_is_loaded_by_the_next_pass` (bug 2);
- `an_invalidation_by_the_read_binding_or_by_name_spares_later_draws` (bug 3);
- `an_image_attached_after_an_invalidation_is_loaded` (bug 4);
- `an_invalidation_during_another_framebuffers_pass_spares_its_draws` (bug 5).

Introduced or long-standing cases fixed after review:
- `a_window_invalidation_does_not_outlive_a_swap` (reads fuchsia with the swap drop removed);
- `a_texture_bind_shows_another_contexts_writes_despite_an_invalidation` (reads fuchsia on main and with the bind check removed).

After the second review:
- `an_invalidation_after_binding_away_from_an_open_pass_acts`: Y's pass open; bind X; invalidate X's colour 0 and depth; bind a texture; draw X. It requires 2 skipped loads and 2 passes. It fails on b902a42, on c0d627f, and with the old open-pass rule knocked back in.
- `a_bind_of_something_else_keeps_an_invalidation`: an unrelated texture bind keeps the skip, alone and with a second context in the share group. Alone, a framebuffer re-bind keeps it too. It fails on c0d627f, and with the company gate knocked out.

Merge guard: `a_window_depth_invalidation_keeps_the_colour` (passes on the branch; fails when a window DEPTH invalidation also marks BACK, as an unconditional `noteBackInvalidated` would).

Effects, by the counter:
- `the_next_pass_does_not_load_what_was_invalidated`;
- `a_sub_invalidation_acts_only_on_what_it_covers`;
- `the_windows_buffers_can_be_invalidated`.

Guards:
- `a_copy_or_upload_after_an_invalidation_is_loaded_by_the_next_pass` (those drops predate this);
- `an_invalidation_of_the_pass_still_drawn_into_is_ignored` (main ignored that case too; it checks that no pass is split and no load skipped, since ending the pass there would be safe, only slower);
- `passes_that_write_nothing_keep_every_attachment` (MRT);
- the layered/cube test.

Each fails when its mechanism is knocked out, with one exception: the upload check at bind, a backstop that nothing reaches (above).

## Residual risks

- A new way for GL to write a texture outside a GL pass must drop a waiting invalidation. That happens automatically when it goes through the encoder wrappers (CLAUDE.md rule 1), but not for a CPU write to a Metal texture outside the upload path.
- The image-store case above.

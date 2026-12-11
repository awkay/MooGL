# G3: keep a large render pass open across a small unrelated pass (report item 2.3)

> Design note for the GPU pass of the performance work. Outcome: **killed at the measurement step; not built.** Section 3 has the numbers and section 6 the reasons. Sections 4 and 5 record the safety analysis done while waiting for GPU timing. It is complete enough to show the item's cost, but it is not a verified spec. The benchmark scenarios (`gbuffer_reentry*` and `gbuffer_commits_*` in `tests/bench/bench_passes.c`) stay.

## 1. Goal and why

A deferred renderer draws its G-buffer (4 or 5 colour targets plus depth-stencil, about 300 draws) and, partway through, binds a small unrelated framebuffer, draws into it, and binds the G-buffer again. MooGL ends the G-buffer's Metal render pass at the switch and opens a new one when the application comes back. On Apple's tile-based GPU that stores every attachment of the G-buffer to memory and loads it all back again.

The idea (research report §2.3): keep the G-buffer's encoder open, encode the interrupting pass into a second command buffer, and commit that one ahead of the G-buffer's. This is allowed only when it provably cannot change what either pass sees.

## 2. Evidence from the real frame (`frames2/1762.txt` and the 14 other in-game frames)

Every in-game frame (1744 to 2069) has the same order:

```
77 (301 draws) -> 114 -> 115 -> 116 -> 77 (about 5 draws) -> 117 -> 77 (22 draws) -> 118
```

(1920 and 1950 lack 114.) What each side pass samples, from the bound-texture lists in the trace:

| Pass | Size | Program | Samples | Writes (inferred) |
|---|---|---|---|---|
| 114 | 32x32 viewports on a 32-pixel grid up to (480,480), plus 11 scissored clears | 307 | `uPages` 7411 (160x160) | a 512x512 atlas. Nothing of that size and format is sampled by name in the frame |
| 115 | 1024x1024, blended | 259 | `uArt` 6946 | most likely the grass atlas 7435 (1024x1024), which only the first draw of the second G-buffer segment samples, right after this pass |
| 116 | 384x384, depth | 126 | the character "look" textures 7488-7492, 7372 and 539 | a 384x384 depth target. Nothing of that size is sampled in the frame |
| 117 | 128x72 | 553 | **`uSource` 7376**, `GL_DEPTH24_STENCIL8`, 1920x1200 | a 128x72 target |
| 118 | 1x1 | 572 | `uDepth` 7376 | after the last G-buffer segment; not an interruption |

Texture 7376 is the G-buffer's depth (**inferred, high confidence**). It is the only 1920x1200 depth texture in the frame, and later passes bind it as `uMainDepth` (48 draws) and `uDepth`. Its neighbours 7373, 7374 and 7375 are bound as `uAlbedo`, `uNormal` and `uEngineLight`, and 7378 as `uVelocity`, all at 1920x1200: those are the G-buffer's colour targets. Fbo 77 is the only depth-tested 1920x1200 pass before 117.

Conclusions:
- **The second re-entry (around 117) is required.** 117 samples the G-buffer's depth as segments 1 and 2 left it, before segment 3 adds to it. GL requires exactly that order. A Metal render pass cannot sample its own depth attachment, so the pass must end and be stored.
- **The first re-entry (around 114-116) is plausibly avoidable, but this cannot be proven from the trace.** None of the side passes samples a G-buffer attachment. Segment 1 samples none of the side passes' (inferred) outputs. But the trace records neither framebuffer attachments nor uploads, buffer writes, SSBOs or image units, so a write into something segment 1 read cannot be ruled out.
- At best, for this game, one G-buffer store plus load per frame can go, at 1920x1200 (0.56 times the pixels of 2560x1600).

## 3. Upper bound (benchmark)

Scenarios (`tests/bench/bench_passes.c`), all with the same work: a 2560x1600 G-buffer (RGBA8, RGBA16F, RGBA8, RG16F, D24S8 texture) with 300 depth-tested draws covering it once, plus three small unrelated passes (a 512x512 atlas cell update with 11 scissored clears, a 1024x1024 blended draw, and a 128x72 draw):

| Scenario | Order | G-buffer entries | Passes per frame |
|---|---|---|---|
| `gbuffer_reentry` | G 0-99, side 1+2, G 100-199, side 3, G 200-299 | 3 | 6 |
| `gbuffer_reentry_once` | side 3, G 0-149, side 1+2, G 150-299 | 2 | 5 |
| `gbuffer_reentry_hoisted` | side 1+2+3, G 0-299 | 1 | 4 |

`gbuffer_reentry` minus `gbuffer_reentry_hoisted` is the most this item can ever save. `gbuffer_reentry_once` minus `gbuffer_reentry_hoisted` is the most it can save for this game, at 2560x1600: `_once` keeps the interruption the game cannot lose (side 3, like 117) and removes the one it could (side 1+2, like 114-116).

Further forms of the same frame, to separate effects:
- `_60`: the same three orders with 60 larger draws (10x6 tiles) instead of 300. 300 draws commit at the switch after 100 or 150 of them (`MGL_COMMIT_WORK_BUDGET`), so the game-shaped orders commit 3, 2 and 1 times. The `_60` forms commit once in every order.
- `_warm`: the `_60` forms after 16 unrelated full-screen blended layers into another 2560x1600 target, so the GPU is busy, as in a GPU-bound game frame, instead of idling between short frames.
- `gbuffer_commits_{2,3,6}`: the `gbuffer_reentry_60` frame split into 2, 3 or 6 command buffers by a `glFlush` at pass boundaries, with the passes unchanged.

Medians of 5 rounds on one library (one `mgl_bench` run per round, each scenario 30 warm-up and 200 timed frames). Exclusive machine lock, Apple M1 Pro (16-core GPU), measure-lane `gpu_ms` (the per-frame union of command-buffer GPU intervals). "Rounds" is the min to max of the five round medians:

| Scenario | G-buffer entries | Commits | gpu_ms | Rounds | p10 .. p90 (median round) |
|---|---|---|---|---|---|
| `gbuffer_reentry` | 3 | 3 | 1.349 | 1.348 .. 1.351 | 1.336 .. 1.365 |
| `gbuffer_reentry_once` | 2 | 2 | 1.205 | 1.205 .. 1.207 | 1.196 .. 1.214 |
| `gbuffer_reentry_hoisted` | 1 | 1 | 0.843 | 0.842 .. 0.844 | 0.837 .. 0.849 |
| `gbuffer_reentry_60` | 3 | 1 | 1.314 | 1.313 .. 1.315 | 1.302 .. 1.323 |
| `gbuffer_reentry_once_60` | 2 | 1 | 1.173 | 1.171 .. 1.173 | 1.167 .. 1.178 |
| `gbuffer_reentry_hoisted_60` | 1 | 1 | 0.835 | 0.834 .. 0.837 | 0.832 .. 0.839 |
| `gbuffer_reentry_warm` | 3 | 1 | 2.219 | 2.213 .. 2.225 | 1.854 .. 2.941 |
| `gbuffer_reentry_once_warm` | 2 | 1 | 2.164 | 2.153 .. 2.201 | 1.803 .. 2.857 |
| `gbuffer_reentry_hoisted_warm` | 1 | 1 | 1.969 | **1.757 .. 1.997** | 1.599 .. 2.614 |

What the most this item can save comes to (three entries against one):

| Condition | Both re-entries | The one this game could lose (side 1+2: `once` minus `hoisted`) |
|---|---|---|
| Idle GPU between frames, game-shaped (300 draws) | 0.51 ms | 0.36 ms |
| Idle GPU, equal commits (`_60`) | 0.48 ms | 0.34 ms |
| Busy GPU (`_warm`), the game's case | **0.25 ms** (0.22 to 0.46 over the hoisted form's round range) | **0.20 ms** |

Rounds of one library agree to 0.1-0.5%, except `gbuffer_reentry_hoisted_warm` (12%, one round at 1.757), so the busy-GPU difference is uncertain by about ±0.2 ms. Within a frame the warm forms alternate between two speeds (wide p10 .. p90). In earlier runs, single rounds of `gbuffer_reentry`, `gbuffer_commits_3` and `gbuffer_commits_6` came out at a whole-frame speed-up (`gpu_ms` and `frame_ms` both about 40% lower), probably a GPU performance-state change. Medians are unaffected.

**Commits cost no GPU time.** The same six passes in 1, 2, 3 and 6 command buffers (`gbuffer_reentry_60`, `gbuffer_commits_*`):

| Commits | gpu_ms (union) | sum of command-buffer intervals | frame_ms |
|---|---|---|---|
| 1 | 1.314 | 1.31 | 1.76 |
| 2 | 1.300 | 1.93 | 1.60 |
| 3 | 1.302 | 2.81 | 1.60 |
| 6 | 1.288 | 5.17 | 1.59 |

A later command buffer's `GPUStartTime` comes before the previous one's end (it is scheduled and waiting), so the sum of intervals grows with each commit while the union stays flat. The difference between the game-shaped and `_60` forms (0.51 against 0.48 ms) is not commits.

**For this game.** Only the first interruption can go (section 2). It runs at 1920x1200, 0.56 times the pixels; store and load scale with pixels. Its frame is GPU-bound at about 45 ms. The most this item could save there is about 0.20 x 0.56 = 0.11 ms per frame with the GPU busy, and 0.19 ms on the idle-GPU figure: 0.25-0.4% of the frame (**inferred** from the benchmark, not measured in the game).

**Kill criterion** ("under about 0.3 ms per frame at this size, or within the noise floor"):
- Met for the game's case. With the GPU busy, as in a GPU-bound frame, both re-entries together are worth 0.25 ms at 2560x1600, about the size of the uncertainty of that measurement.
- Not met for a program whose short frames leave the GPU idle: 0.48 ms there. Such programs are not GPU-bound, so GPU time is not what limits them.

## 4. How a second command buffer is ordered ahead of the open one

- `MTLCommandQueue` is "a serial queue of command buffers to be executed by the device" (`MTLCommandQueue.h`). `-enqueue` "append[s] this command buffer to the end of its MTLCommandQueue" (`MTLCommandBuffer.h`), and `-commit` enqueues implicitly. A side buffer B committed (or enqueued) while the open buffer A is still `NotEnqueued` therefore runs ahead of A. Metal allows one encoder at a time per command buffer, not per queue, so A can keep its render encoder open while B records.
- A cannot be enqueued early to reserve its place. The library treats `status == MTLCommandBufferStatusNotEnqueued` as "current and uncommitted" throughout: `commitCurrentCommandBuffer` and `sealCurrentCommandBuffer` return early for any other status, and `flushCommandBuffer:` treats any other status as an unexpected state and cleans up. B must go first.
- Since A runs after B, everything already recorded on A must be allowed to run after B. That holds only if A holds nothing but the open pass. Otherwise B also jumps ahead of the work recorded before it on A, such as pass 112, which draws with the same "look" textures that 116 samples. So the big pass must start on a fresh command buffer: the "cheaper first step" (section 7).

### Mechanisms that assume command buffers complete in commit order

Each of these breaks when B is committed ahead of a still-open A. Each was found by reading the code; none is hypothetical:

1. **Scratch memory.** `MGLScratchBufferPool` keeps one `_inFlight` list, "taken since the last recycle". `recycleWhenComplete:` hands everything on it to the completion of the command buffer being committed. Committing B would return A's uniform chunks, index conversions and staging buffers to the pool when B completes, while A has not even been committed. The next draw would overwrite memory A still reads. Fix: one in-flight list per command buffer (stash A's list when B starts, restore it on resume). The arena (`_arenaChunk`, `_arenaCommandBuffer`) is keyed by command buffer and survives.
2. **Idle epoch.** `commitCommandBufferWithAGXRecovery:` records `doneEpoch = ctx->gpu_epoch`, and its completed handler calls `mglNoteIdleEpoch(doneCtx, doneEpoch)`: "everything recorded up to now is done". B's handler would report A's segment-1 draws as done. Direct buffer writes (busy ranges, `src/buffers.c`), the CPU-read checks (`cpuCopyMayLag`, `prepareCPUReadRange`) and `mtlFlush`'s `mglNoteIdleEpoch` all rely on that. A direct `glBufferSubData` would then write bytes A has yet to read. Fix: B's handler reports A's starting epoch, not its own.
3. **Fences.** `mtlGetSync` sets `submit_serial = _sealCount + 1`, and `syncUnsent` is `submit_serial > _sealCount`. Sealing B increments `_sealCount`, so a fence recorded on A before the switch would count as sent although A is not committed. `glClientWaitSync(s, 0, 0)` would then never flush, and a poll loop with no `glFlush` would never end, which S3 promises it does. A fence made during the side pass would ride on B and signal before A's earlier work. Fix: a fence during the suspension resumes A and ends the pass first; `_sealCount` counts A's seals only.
4. **`_lastCommitted`** (`glFinish` waits on it when nothing is recorded) would name B. `_cbUsed`, `_pendingSignalValue`, `_currentEvent`, `_currentSyncName` and the sync list (`retireSyncList`) are all one-per-renderer and describe "the" current command buffer.
5. **Encoder shadows.** The binding shadows (`MGLSlotShadow`, `MGLTexShadow`), the render-state shadow `_rs`, `_seenEncoder`, `_encoderBound`, `_encoderSamplers`, `_encoderFramebuffer`, `_encoderDepthFormat` and `_encoderStencilFormat`, `_passDefaultDrawBuffer`, the pipeline-reuse memo, `_renderPassDescriptor` (which `scissorClipsTarget` and `passTakesClearFor:` read), the occlusion visibility offset, image shadows and short-storage copy-backs (`copyBackImageShadows`, `copyBackShortStorage` at pass end) and `_gsBatch` all describe the one open encoder. A suspension has to save them and restore them on resume, or forget them (rebind everything, as a pass restart does) and restore at least the descriptor and the formats.

## 5. When the pass may stay open, and how the library would know

Let A be the suspended pass (on a command buffer holding only it) and B everything recorded from the switch until the application binds A's framebuffer again.

| Condition | Why | How the library could know | Cost |
|---|---|---|---|
| B samples, image-loads or fetches no texture whose storage root (`view_of` chain) is an attachment of A | B runs first: it would see the attachment before A's draws | At each draw in B: walk the program's used texture and image units, compare `storageOf()` with A's 4-9 attachment roots | per draw, during suspension only |
| B's program reads no bindless handle | a resident handle can name an attachment of A; the reads are invisible to the binding state | per-program flag (uses bindless) | per program change |
| B writes no texture A has sampled so far (B's attachments, clears into them) | A's already-encoded draws would see B's result (WAR): the hazard the lead names | **needs a per-texture "sampled in command buffer N" stamp at every texture send in every pass**: the GL draw path's `sendTexture:stage:index:` and the mesh/object texture sets, the bindless texture tables (`useResources:` on the table), and the image units. Twelve `set*Texture` calls on render encoders exist in all, some of them MGL's own passes | one store per texture send, on the ordinary per-bind path of every program (rule 10: needs a benchmark) |
| B's attachments are not attachments of A, and do not alias them through views | the same storage written in two orders | compare storage roots once per side pass | per pass |
| No shader in A or B writes memory (SSBO, image store, atomic counter, transform feedback) | GPU writes A made would be read early by B, and B's writes would reach A's earlier draws | per-program "writes memory" flag OR'd into a pass flag at each program change; transform feedback state at pass start | per program change |
| B records no blit, copy, upload, staged buffer write, compute dispatch, readback, query, fence, `glFlush`, `glFinish`, swap, `glInvalidate*` or DSA clear of A's framebuffer, conditional render, and no MGL-internal pass (resolve, conversion, back-buffer restore) | each either writes something A may read (an upload into a texture A sampled, a staged write into a buffer A reads), or needs GL order across both buffers | every one of them goes through `idleCommandBuffer` (rule 1), so one hook there ends the suspension. The exceptions are the paths that commit command buffers of their own: `commitUpload:`, `zeroNewTexture:`, `remake:atomic:formatViews:`, `uploadDepthStencil:`, `createMTLTextureFromGLTexture:` (emergency), the dropped-buffer fence signal in `newCommandBuffer`, and the present queue. Each needs its own check | per call, cheap |
| No occlusion or statistics query is active across the switch | the visibility offset lives on A's encoder | state check at the switch | per switch |
| The share group has one context | another context can use a texture B wrote, or wait on a fence, while A holds work back | `context_count` check at the switch (as S4 does) | per switch |
| No geometry batch is pending (`_gsBatch.count == 0`), and B's draws need no compute (geometry, tessellation and transform-feedback emulation run compute first) | the batch's scratch is tied to A; compute goes through `idleCommandBuffer` | covered by the hook above | none |
| A's attachments are not re-specified, and A's framebuffer is not re-attached, during B | on resume the encoder would draw into the old storage | `DIRTY_FBO_BINDING` on resume already ends the pass; the resume must run that check before restoring A | per resume |
| Context switch (`makeCurrent` to another context), context destruction, `resetMetalState`, the AGX recovery paths | A is held back with an open encoder | end the suspension in each | per event |

Anything that cannot be proven ends the suspension the same way: commit B (everything in it was proven independent), end A's encoder, make A current again, and continue. The pass then ends exactly where it ends today, so the fallback is always as correct as today.

**What the store lane's tracking gives.** The store lane (item 2.2) records per pass which attachments may have been written (`_passWrites`, marked where a pipeline or depth-stencil state is set, so it costs nothing per draw). A suspension would need it: a suspended pass ends through `finishPassStores` like any other, and a resumed encoder keeps its `_passUnknown` and `_passWrites`, so both belong in the saved encoder state of section 4, item 5. It records nothing a pass READ, though, and the WAR row above needs exactly that.

**Buffers.** B could read a buffer A wrote only through shader writes (refused above), because A holds only one render pass. A direct CPU write during the suspension into bytes A's draws read is held off by the busy ranges, but only after fix 2 above. B never writes a buffer: staged writes and copies go through `idleCommandBuffer`.

**Readbacks, `glFinish`, `glFlush` and fence waits during B** end the suspension first (the hook above), then behave as today.

## 6. Why it was not built

1. **The measured gain is under the threshold where it matters.**
   - In a GPU-bound frame, keeping the pass open saves about 0.25 ms per frame at 2560x1600 for two re-entries.
   - This game can lose only one of its two re-entries, which is about 0.1-0.2 ms of a 45 ms frame at its resolution.
   - The larger figure (0.48 ms) holds only when the GPU idles between short frames, which is not a GPU-bound case.
2. **The safety conditions cannot be decided cheaply.**
   - Write-after-read (the side pass writes a texture the open pass's earlier draws sampled) needs a new "sampled in this command buffer" stamp at every texture send of every program. That is new work on the per-bind path of ordinary programs, against rule 10. The store lane's write tracking does not record reads.
   - Bindless handles make a program's read set unknowable from the binding state.
3. **Three shared mechanisms assume that command buffers complete in commit order** (section 4: scratch recycling, the idle epoch, the fence seal count).
   - Each would need changing, and each of the three is a known source of past crashes or hangs (lessons-learned §1 and §8, S3, S7).
   - A miss gives silent corruption (scratch reused under a pending draw, a direct buffer write under a pending read) or a hang (a fence that is never flushed).
4. **The list of paths that must end a suspension is long and partly outside the encoder wrappers.** These are the side command buffers of uploads, zero fills, remakes and the emergency path, plus context switches and recovery. Its completeness rests on reading, not on a mechanism.

Per the brief, an item whose safety rests on a list that cannot be completed is not built. If a later profile of a GPU-bound program shows re-entry costs far above these numbers, start from sections 4 and 5. Fix the three FIFO assumptions first, as a change of their own with their own tests: they are latent hazards for any future second command buffer.

## 7. The cheaper first step alone

Opening every full-screen pass on a fresh command buffer is a precondition for the reordering (section 4). Alone it saves no GPU work: the passes, loads and stores stay the same. What it costs: one more commit per full-screen pass (about 15 in the game's frame, against 3 to 6 commits now). S3 tuned the commit budget (`MGL_COMMIT_WORK_BUDGET`, 64) because commits cost CPU time and leave GPU gaps. It gives no benefit of its own and is not worth landing without the rest.

## 8. Tests that a later implementation would need (in existing files only)

`tests/gpu/test_framebuffer.c` and `tests/gpu/test_perf.c`. One test per hazard, each where the side pass DOES interfere and the result must match strict GL order:
- the side pass samples A's colour attachment, a view of it, and its depth;
- the side pass renders into a texture A's earlier draws sampled;
- a `glTexSubImage2D` into a texture A sampled, issued during the side pass;
- a staged and a direct `glBufferSubData` into A's vertex buffer during the side pass;
- an SSBO or image write in either pass;
- a fence made before the switch and polled with no flush during the side pass (it must end);
- `glFinish` and `glReadPixels` of A during the side pass;
- an occlusion query spanning the switch;
- two contexts in a share group.

The positive case is counted with a new stat (`MGL_STAT_PASSES_KEPT_OPEN`).

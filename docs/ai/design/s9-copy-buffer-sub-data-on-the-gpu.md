> Design note written before implementation, during the performance pass that ended at commit `bba61f7`. Line numbers and quoted code are those of the tree at the time.
> The code and its tests are the authority now; `README.md` in this directory says what later changes superseded.

# S9: glCopyBufferSubData on the GPU instead of waiting

**Depends on:**
- S4: busy ranges, `busyUse`, `busyStart`, `stageWrite`.
- S7: `cpu_lag_epoch` gate and the CPU-reader syncs.
- S3: `newBlitEncoderLeavingClears`; the "2d" commit clause in `mglBindFramebuffer`.
- S8: land it first. Both edit `copyBufferSubData` and the code around `prepareCPUWrite`; S9 keeps S8's dirty bits on the CPU path.

The base is HEAD `a7f698a`; `buffers.c` and `framebuffers.c` are byte-identical to `ef30671`.

**Touches:**
- `src/buffers.c`: `copyBufferSubData`, two predicates split out of the guards, one GPU-copy routine.
- `src/MGLRenderer.m`: `copyBufferRange:` method + `mtlCopyBufferRange` C entry, registered in `bindObjFuncsToGLMContext`.
- `include/glm_context.h`: one `mtl_funcs` slot.
- `src/framebuffers.c` `mglBindFramebuffer`: step 2 only.
- Tests: the **existing** files in §6 only.

Another implementer may be editing the tree, so line numbers drift. Every change is anchored by function name and quoted code.

Two units of work, so **two commits** (§9): step 1 is the GPU copy; step 2 is the measured removal of the S3 2d clause.

---

## 0. The problem and the decision

### Today

`copyBufferSubData` (buffers.c), after its error checks:
```c
    prepareCPUReadRange(ctx, src_buf, (size_t)readOffset, (size_t)readOffset + (size_t)size);
    prepareCPUWrite(ctx, dst_buf, writeOffset, size, NULL);
    ... memcpy(dst_data, src_data, size);
```
Both guards can wait (`mtlFlush(ctx, true)`):
- `prepareCPUReadRange` waits when a pending GPU write (staged or shader) overlaps the source range;
- `prepareCPUWrite` with `data == NULL` cannot stage, so it waits when the destination range is busy and the buffer cannot be renamed (> 256 KiB, `gpu_written`, or a buffer-texture view).

**`game_frame`** (`tests/bench/bench_game.c`, `game_frame`):
- it streams 256 B writes into a whole-buffer RGBA8 TBO (`glBufferStorage(GL_TEXTURE_BUFFER, STREAM_SIZE, ..., GL_DYNAMIC_STORAGE_BIT)`); these are staged, because the whole buffer is busy;
- twice per frame (`p % 10 == 5`) it does `glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, src, copies * 4096, 4096)`, with `src = base * 4`, the newest write;
- the source range has a pending staged write, so each copy waits: **2 GPU waits per frame**.

`copy_dst` is a 64 KiB `GL_DYNAMIC_DRAW` buffer nothing else uses. `game_frame_ranged` reads each write through `glTextureBufferRange`, so its writes go direct, its copies never wait, and it is not expected to change.

### Decision

When the CPU path **would wait**, do the copy as a GPU blit recorded in command order:
- work recorded earlier sees the destination's old bytes and the source as it stood;
- work recorded later sees the copy.

The blit is recorded as:
- a GPU **read** of `[readOffset, +size)` on the source;
- a GPU **write** of `[writeOffset, +size)` on the destination.

The destination becomes `gpu_written`, and `cpu_lag_epoch` is raised, exactly as a staged write does. A later CPU read of the destination waits (once) through the existing S4/S7 paths.

**Not** "whenever either side has pending GPU use". When the CPU path would not wait, it is direct, a rename from the pool, or an idle memcpy; all are cheaper than a blit. A blit also ends the open render pass (§3), and a copy into a renameable busy buffer between two draws on one target would pay a pass restart that today's rename avoids. So the memcpy stays whenever nothing would wait.

---

## 1. Rules

### 1.1 GL errors

Unchanged. The GPU decision runs after every existing check in `copyBufferSubData`, and after `if (size == 0) return;`:
- `size < 0` → `GL_INVALID_VALUE`;
- read or write overflow → `GL_INVALID_VALUE`;
- same buffer with equal offsets or overlapping ranges → `GL_INVALID_VALUE`;
- either buffer mapped without `GL_MAP_PERSISTENT_BIT` → `GL_INVALID_OPERATION`.

The callers' target/name errors in `mglCopyBufferSubData`/`mglCopyNamedBufferSubData` are untouched. The GPU path raises no error. If it declines or the renderer refuses, the CPU path runs as today.

### 1.2 When the GPU path is taken

All of these must hold. Otherwise use the CPU path.

| # | Condition | Why |
|---|---|---|
| 1 | `ctx->mtl_funcs.mtlCopyBufferRange != NULL` | headless or test tables |
| 2 | `((readOffset \| writeOffset \| size) & 3) == 0` | **Alignment: fall back.** Metal's buffer blit on macOS moves whole 4-byte words. Widening a copy cannot reuse `stageWrite`'s edge handling: the padding bytes would come from the *source* word, while the destination's own edge bytes are what must survive. Those are known only through `edgeBytes`, and the source bytes may themselves lag. A split (aligned core on the GPU, edges on the CPU) needs the source edges current, which is the wait we are avoiding. Unaligned copies are rare (game_frame is 4 KiB at word offsets), so the CPU path is the cheapest correct answer. |
| 3 | `SHARED(context_count) <= 1` | **More than one context: fall back.** Another context's CPU read checks *its* `idle_epoch`/`gpu_epoch`, not ours, so it would not wait for this blit. S4 poisons busy records across contexts for the same reason. |
| 4 | `src->data.mtl_data != NULL` | A source without Metal storage has no pending GPU use, so the CPU path never waits for it. The GPU path would only be justified by the destination, and binding the source just for a copy is not worth it. |
| 5 | source **not** `GL_CLIENT_STORAGE_BIT`/`GL_MAP_PERSISTENT_BIT` storage, **not** `mapped`, **not** `bindless` | **Persistent and client storage: fall back.** The app writes those bytes through a live pointer. GL makes it fence before reusing them, but `copies_into_a_busy_buffer_stay_fast` (test_perf.c) is exactly a 64-slot ring rewritten without fences. A deferred read would change which values it copies. Keep today's immediate semantics. Bindless: residency, not bindings, orders those uses, so ordering is not provable here. |
| 6 | `dst->size >= 4096` | Buffers under 4096 B are read from the **CPU copy** at encode time: `inlineable` → `setBytes`, `metalUniformLayout` ("laid", ≤ 3072 B). A GPU write never reaches them. Same threshold as the staged path. |
| 7 | destination **not** client/persistent storage, **not** `mapped`, **not** `bindless` | As 5. A persistent mapping exposes `buffer_data` to the app, and a GPU write behind it is invisible to the app's reads until a wait it does not know to make. |
| 8 | `!dst->data.texture_copied` | **RGB32 buffer texture: fall back.** Its texture is a copy made from `contents` at bind (`createMTLBufferTexture`), so a GPU write lags it. Other buffer textures (`texture_view`) **are allowed**: they view the `MTLBuffer`, and the blit is ordered before later samples. This is the case the staged path already relies on: game_frame's stream is such a TBO. |
| 9 | `!hasConvertedCopies(dst)` | Converted attribute copies are made from the CPU copy. Same rule as staging. |
| 10 | `cpuReadWouldWait(src, r, r+size) \|\| cpuWriteWouldWait(dst, w, w+size)` | Only when the CPU path would block (§0). |

**Allowed on purpose:**
- `shader_bound` / `gpu_written` destinations: SSBO, XFB, atomic, image buffers. The blit is ordered after earlier shader writes by encoder order and Metal's hazard tracking (all buffers are tracked: no `MTLHazardTrackingModeUntracked` in `MGLRenderer.m`). Their CPU readers already wait on `gpu_written`.
- Indirect and element buffers: their CPU readers are synced by S7 (`cpu_lag_epoch`) or wait in full (`readIndirect:`).
- Destinations with no Metal storage yet: the renderer creates it (§2.2). No GPU use can be pending on them.
- **Untracked or poisoned destinations** (no usable busy record): correctness rests on `gpu_written = true`. `prepareCPUReadRange` then waits whenever the GPU is not idle, and `prepareCPUWrite`'s untracked path renames or waits. Only precision is lost.

### 1.3 Source == destination, disjoint ranges

GL has already rejected overlap. Metal allows a copy between disjoint ranges of one buffer. Record both the read and the write range on the one record (two `busyUse` calls). Nothing else differs.

### 1.4 Deferred pack reads

Before deciding, call `mglBufferFinishReads` on the source and, if different, the destination. Today's guards do the same as their first step, and the same rule applies: a read landing on the CPU **after** a GPU copy into the same bytes would undo it. Landing may itself flush and wait (`endReadPixels`). That cost is unchanged from today, and the predicates then see an idle GPU and pick the CPU path.

---

## 2. Code

### 2.1 buffers.c: predicates split out of the guards (no behaviour change)

Split the decision out of `prepareCPUReadRange`, so both callers read the same rule:
```c
// whether a CPU read of [lo, hi) would have to wait for a pending GPU write
static bool cpuReadWouldWait(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    if (!(ptr->data.mtl_data && ptr->data.gpu_written && ctx->idle_epoch != ctx->gpu_epoch))
        return false;

    MGLBufferBusy *busy = busyOf(ctx, ptr);

    // CPU writes are in the CPU copy already, unless they were staged, and
    // staged writes are recorded as GPU writes like shader ones
    return !(busy && lo < hi && !busyGPUWrites(ctx, busy, lo, hi));
}

static void prepareCPUReadRange(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    mglBufferFinishReads(ctx, ptr);

    if (cpuReadWouldWait(ctx, ptr, lo, hi))
        ctx->mtl_funcs.mtlFlush(ctx, true);
}
```

Add the write-side twin next to `prepareCPUWriteEx` (S8). It must mirror its branch order for `data == NULL, may_discard == true`; put a comment on both functions saying so:
```c
// whether prepareCPUWrite(ctx, ptr, lo, hi - lo, NULL) would wait for the GPU:
// it would not if the bytes are free (direct), or the buffer can be renamed
// keep this in step with prepareCPUWriteEx
static bool cpuWriteWouldWait(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    if (!(ptr->data.mtl_data && ptr->data.write_epoch != ctx->gpu_epoch && ctx->idle_epoch != ctx->gpu_epoch))
        return false;

    bool unshared = !(ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_MAP_PERSISTENT_BIT)) && !ptr->mapped;
    bool own_memory = unshared && !ptr->data.texture_view;
    bool whole = lo == 0 && hi >= (size_t)ptr->size;
    MGLBufferBusy *busy = hi > lo && busyDirectOK(ptr) ? busyOf(ctx, ptr) : NULL;

    if (busy && !busyForCPUWrite(ctx, busy, lo, hi))
        return false;

    if (own_memory && (whole || (!ptr->data.gpu_written && ptr->data.buffer_size <= MGL_RENAME_LIMIT)))
        return false;

    return true;
}
```

Split the CAS loop out of `prepareCPUWrite`'s staged branch into a helper, and call it there in place of the inline loop:
```c
// an atomic max: joinShareGroup may store UINT64_MAX here from another
// thread, and a plain read-modify-write could lower it
static void raiseCPULag(GLMContext ctx)
{
    uint64_t lag = __atomic_load_n(&ctx->cpu_lag_epoch, __ATOMIC_RELAXED);

    while (lag < ctx->gpu_epoch &&
           !__atomic_compare_exchange_n(&ctx->cpu_lag_epoch, &lag, ctx->gpu_epoch, true,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        ;
}
```

### 2.2 MGLRenderer.m: the blit

Put this after `stageBufferWrite:`:
```objc
// glCopyBufferSubData done by the GPU in command order: work recorded earlier
// sees dst's old bytes, work recorded later the copy
- (bool) copyBufferRange: (Buffer *) src offset: (size_t) src_off to: (Buffer *) dst offset: (size_t) dst_off
                    size: (size_t) size
{
    // nothing recorded can use a buffer that has no Metal storage yet
    if (dst->data.mtl_data == NULL)
        [self bindMTLBuffer: dst];

    id<MTLBuffer> s = (__bridge id<MTLBuffer>)src->data.mtl_data;
    id<MTLBuffer> d = (__bridge id<MTLBuffer>)dst->data.mtl_data;

    // blit copies on macOS move whole 4-byte words
    if (s == nil || d == nil || size == 0 || (src_off | dst_off | size) & 3 ||
        src_off + size > s.length || dst_off + size > d.length)
        return false;

    // buffer to buffer: a waiting clear is not in the way
    id<MTLBlitCommandEncoder> blit = [self newBlitEncoderLeavingClears];
    [blit copyFromBuffer: s sourceOffset: src_off toBuffer: d destinationOffset: dst_off size: size];
    [blit endEncoding];

    return true;
}

bool mtlCopyBufferRange(GLMContext glm_ctx, Buffer *src, size_t src_off, Buffer *dst, size_t dst_off, size_t size)
{
    @autoreleasepool {
        return [(__bridge id) glm_ctx->mtl_funcs.mtlObj copyBufferRange: src offset: src_off to: dst offset: dst_off
                                                                     size: size];
    }
}
```
In `bindObjFuncsToGLMContext`, after `glm_ctx->mtl_funcs.mtlStageBufferWrite = mtlStageBufferWrite;`:
```objc
    glm_ctx->mtl_funcs.mtlCopyBufferRange = mtlCopyBufferRange;
```
In `include/glm_context.h`, after the `mtlStageBufferWrite` slot:
```c
    bool (*mtlCopyBufferRange)(GLMContext glm_ctx, Buffer *src, size_t src_off, Buffer *dst, size_t dst_off, size_t size);
```

**Deferred clear (S3):** `newBlitEncoderLeavingClears` does not run `applyPendingClears`. That is S3's rule for blits that touch no image (the same call `stageBufferWrite:` uses): a pending clear stays pending and loads with the next pass on its framebuffer. Do **not** use `newBlitEncoder`.

`bindMTLBuffer:` on a non-client buffer copies `buffer_data` into a new `MTLBuffer` and moves `buffer_data` to its `contents`. `busyOf` notices the storage change and clears any record, which is correct: nothing used the new storage.

### 2.3 buffers.c: the GPU copy and the call

Above `copyBufferSubData`:
```c
// storage whose bytes the CPU path must not have changed behind it by a GPU copy
static bool gpuCopySideOK(Buffer *ptr)
{
    return !(ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_MAP_PERSISTENT_BIT)) && !ptr->mapped &&
           !ptr->data.bindless;
}

// A copy the CPU would have to wait for, done by the GPU in command order
// instead. True when it was recorded.
static bool copyOnGPU(GLMContext ctx, Buffer *src, Buffer *dst, size_t r, size_t w, size_t size)
{
    if (ctx->mtl_funcs.mtlCopyBufferRange == NULL || ((r | w | size) & 3) || SHARED(context_count) > 1)
        return false;

    // a buffer under 4096 bytes is read from its CPU copy as draws are encoded;
    // so is an RGB32 buffer texture's copy and a converted attribute
    if (src->data.mtl_data == NULL || !gpuCopySideOK(src) || !gpuCopySideOK(dst) ||
        dst->size < 4096 || dst->data.texture_copied || hasConvertedCopies(dst))
        return false;

    if (!cpuReadWouldWait(ctx, src, r, r + size) && !cpuWriteWouldWait(ctx, dst, w, w + size))
        return false;

    // what was recorded before now: whole-buffer use until it is done, as a
    // staged write starts a record
    if (src->data.busy == NULL && busyDirectOK(src))
        busyStart(ctx, src, false);
    if (dst->data.busy == NULL && busyDirectOK(dst))
        busyStart(ctx, dst, false);

    if (!ctx->mtl_funcs.mtlCopyBufferRange(ctx, src, r, dst, w, size))
        return false;

    uint64_t serial = ctx->gpu_epoch;       // after the blit was recorded

    busyUse(ctx, src, r, r + size, false, serial);
    busyUse(ctx, dst, w, w + size, true, serial);

    // dst's CPU copy is behind until the GPU has done it; write_epoch stays
    // old so later CPU writes queue behind the copy
    dst->data.version++;
    dst->data.gpu_written = true;
    raiseCPULag(ctx);
    ctx->staged_since_commit = true;

    return true;
}
```
In `copyBufferSubData`, after `if (size == 0) return;`, insert before the existing `prepareCPUReadRange(...)`:
```c
    // deferred reads land first, so neither copy path is undone by them
    mglBufferFinishReads(ctx, src_buf);
    if (dst_buf != src_buf)
        mglBufferFinishReads(ctx, dst_buf);

    if (copyOnGPU(ctx, src_buf, dst_buf, (size_t)readOffset, (size_t)writeOffset, (size_t)size))
        return;
```
The rest of the function (the CPU path, with S8's two dirty bits) is unchanged.

**Invariants:**
- `busyStart` runs **before** the blit, so its `all_use`/`all_write` (= `gpu_epoch` then) cover untracked earlier work, not the copy itself. It also runs **before** `gpu_written` is set on dst, so `all_write` reflects only earlier GPU writes.
- `busyUse(..., writes = true)` drops `edge.valid` when the copy covers the newest staged blit's edge words. Required: the copy's bytes are not known on the CPU, so `edgeBytes` must not trust the old edge.
- `busyUse` returns early when a buffer has no usable record (none, or poisoned). Correctness then rests on `gpu_written` (§1.2).
- No `DIRTY_BUFFER_DATA` on dst: the GPU reads the copy through the same `MTLBuffer`, and no CPU-side copy of a ≥ 4096 B, non-RGB32, non-converted buffer exists to re-send. Setting it would only cost a slot rebind.
- `src->data.version`, `write_epoch` and `gpu_written` are not touched: nothing wrote the source.

---

## 3. Cost: the blit ends the render pass

`newBlitEncoderLeavingClears` calls `endRenderEncoding`. If a render pass is open and the next draw targets the same framebuffer, it opens a new pass with a load action: +1 render pass, plus re-sending pipeline/state/buffers.

It is never worse than the path it replaces. `mtlFlush(ctx, true)` also ends the pass, **and** commits and blocks.

In `game_frame` the copy follows the pass's last draw, and the next pass binds another target (`bench_bind_target(&s->fbo[s->seq[p]])`). So the pass count does not change.

A pending deferred clear is not applied (§2.2). `MGL_STAT_CLEAR_PASSES` must not rise.

---

## 4. Step 2: remove the S3 2d clause (separate, measured)

`mglBindFramebuffer`, `framebuffers.c`:
```c
        if (ctx->mtl_funcs.mtlCommitWork &&
            (ctx->work_since_commit >= MGL_COMMIT_WORK_BUDGET ||
             (ctx->staged_since_commit && ctx->work_since_commit >= 16)))
            ctx->mtl_funcs.mtlCommitWork(ctx);
```
The 2d clause commits early while a staged write is pending, "so with a staged buffer write pending the GPU is kept fed". It existed because game_frame's copies waited on staged writes: a wait drains everything sent, so sending earlier shortened it. With step 1 those waits are gone.

**Change:**
- Reduce the condition to `ctx->work_since_commit >= MGL_COMMIT_WORK_BUDGET` (`MGL_COMMIT_WORK_BUDGET` is 64 in `include/glm_context.h`).
- Delete the comment's last sentence.
- Delete the now-unused `staged_since_commit`: the field in `glm_context.h`, the set in `prepareCPUWrite`'s staged branch, the set in `copyOnGPU`, and the clear in `sealCurrentCommandBuffer` (`ctx->staged_since_commit = false;`).

No test pins the clause (`git grep staged_since_commit tests/` is empty).

**Measure, then keep or revert.** Measure before and after step 2 only, with step 1 in both: `build/mgl_bench --filter game_frame,game_frame_ranged,pass_switch --save s9-step1.txt`, then `--compare s9-step1.txt`.

**Keep step 2 only if all of these hold:**
- `game_frame` cpu_ms and frame_ms regress ≤ 1.5%;
- `game_frame_ranged` cpu_ms and frame_ms regress ≤ 1.5%;
- `pass_switch` `commits` per frame is identical.

Otherwise drop step 2 (do not commit it) and report the numbers. Run each scenario at least 3 times; use the median, as `mgl_bench` reports.

---

## 5. Out of scope

- An unaligned GPU copy (aligned core plus CPU edges once the source edges are known not to lag).
- GPU copies across shared contexts: they would need cross-context epochs.
- Copies from persistent or client storage: a GL-legal speedup, but behaviour-visible to unfenced rings.
- Taking the GPU path when the CPU path would only rename. Revisit only if a profile shows renames of large busy buffers.

---

## 6. Tests (existing files only, never a new test file)

Every test goes in the **existing** file named. Do not create a test file. Reuse each file's helpers:
- `stat()`, `pixel()`, `FS_UBO`, `VS` in `test_perf.c`;
- `busyStat`, `BUSY_WRITE`, `primeTracking`, `busyPixel`, `BUSY_VS`, `BUSY_FS_UBO` in `test_buffer_uniform.c`;
- `primeTracking` in `test_perf.c`.

**Setup "staged source":**
- `src` = 1 MiB UBO (`glBufferStorage(..., GL_DYNAMIC_STORAGE_BIT)`), red at 256, `glBindBufferRange(GL_UNIFORM_BUFFER, 0, src, 256, 16)`;
- `primeTracking(GL_UNIFORM_BUFFER)`;
- a draw;
- `BUSY_WRITE`/a `glBufferSubData` into the drawn range: assert `MGL_STAT_STAGED_BUFFER_WRITES` +1.

The precondition fails if setup is wrong, not if the fix is wrong.

### test_perf.c (counters)

**P1 `copies_out_of_staged_writes_do_not_wait`**
- Staged source.
- `dst` = 64 KiB `glBufferData(GL_DYNAMIC_DRAW)`, never drawn.
- Loop i = 0..7:
  - `glBindBufferRange(GL_UNIFORM_BUFFER, 0, src, 256 + i * 4096, 16)`, then draw. After `primeTracking` the busy ranges are exact, so only a range a pending draw reads stages;
  - stage 256 B of pattern `i` at `256 + i * 4096`; assert staged +1;
  - copy those 256 B to `dst` at `i * 256`;
  - even i: `glCopyBufferSubData`; odd i: `glCopyNamedBufferSubData`.
- Then:
  - `MGL_STAT_GPU_WAITS` delta **0** over the loop (before: 8);
  - `glGetBufferSubData(dst, 0, 2048)`: each 256 B block holds pattern `i`; `MGL_STAT_GPU_WAITS` **at most +1**. The read sends the copies and waits, but the wait counts only if they are still running when it looks, and a descheduled thread can find them done; the bytes show that it waited;
  - a second `glGetBufferSubData`: +0;
  - `mgl_drain_errors() == GL_NO_ERROR`.

**P2 `a_draw_before_a_gpu_copy_still_reads_the_old_destination`**
- `dst` = 64 KiB UBO, red at 0, bound `glBindBufferRange(GL_UNIFORM_BUFFER, 0, dst, 0, 16)`.
- `src` = staged source, with the staged write green at `[256, 272)`. Use binding 1 for the source draw, or stage the source before binding `dst`.
- `D1`: left half reads `dst` (red).
- `glCopyBufferSubData(src → dst, 256 → 0, 16)`.
- `D2`: right half.
- Expect:
  - left **red**, right **green**;
  - `MGL_STAT_GPU_WAITS` +0 up to the pixel read;
  - `MGL_STAT_RENDER_PASSES` +2 across D1, copy, D2 (the blit ends the pass, §3; before: +2 as well, via the wait);
  - `MGL_STAT_COMMITS` +0 up to the pixel read (before: +1).

**P3 `a_clear_before_a_gpu_copy_joins_the_next_pass`**
- Model it on `a_clear_before_a_buffer_upload_joins_the_next_pass`.
- `glClear`, then a GPU-path copy (staged source as in P1), then a draw.
- Expect `MGL_STAT_CLEAR_PASSES` +0; the cleared colour shows where the draw does not cover; waits +0.

### test_buffer_uniform.c (behaviour)

**B1 `a_copy_within_one_buffer_runs_on_the_gpu`**
- Staged source with green at `[256, 272)`.
- `glBindBuffer(GL_COPY_READ_BUFFER, src)` and `glBindBuffer(GL_COPY_WRITE_BUFFER, src)`.
- Copy `256 → 8192`, 16 B.
- Expect: waits +0; then `glGetBufferSubData(8192, 16)` = green, waits +1; `[256, 272)` still reads green.
- Also: copy `256 → 256` → `GL_INVALID_VALUE`; overlapping `256 → 260` → `GL_INVALID_VALUE`.

**B2 `an_unaligned_copy_out_of_a_staged_write_takes_the_cpu_path`**
- Staged source.
- Copy 6 B from 258 to a 64 KiB dst at 2.
- Expect waits **+1** (CPU path, §1.2 #2), and the 6 bytes are right.

**B3 `a_copy_into_a_small_buffer_out_of_a_staged_write_takes_the_cpu_path`**
- Staged source; dst = 1 KiB UBO bound for a later draw.
- Copy 16 B.
- Expect: waits **+1**; the next draw reading dst shows the copied colour (inline path, §1.2 #6).

**B4 `a_copy_out_of_a_persistent_buffer_stays_immediate`**
- Source: `glBufferStorage(..., GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT)`, mapped.
- dst = 1 MiB UBO, no busy record yet. Draw once reading it. Above `MGL_RENAME_LIMIT` it cannot be renamed, so `cpuWriteWouldWait` is true; only §1.2 #5 keeps the copy on the CPU.
- Copy, then immediately overwrite the source slot through the mapping.
- Expect `glGetBufferSubData(dst)` = the value at copy time (CPU path, §1.2 #5).

**Existing tests that must stay unchanged** (they take the CPU path by §1.2):
- `a_copy_sees_a_staged_write_and_skips_the_wait_when_none_is_pending`: dst 1 KiB;
- `a_copy_out_of_bytes_written_directly_does_not_wait` (test_perf.c): dst 64 B;
- `copies_into_a_busy_buffer_stay_fast` (test_perf.c): persistent source.

### test_buffer_texture.c (fallback guard)

**X1 `a_copy_into_an_rgb32_texel_buffer_out_of_a_staged_write_reaches_the_texture`**
- dst = 64 KiB buffer behind a `GL_RGB32F` buffer texture (`texture_copied`).
- Staged source; copy 12 B (one texel) to dst at 0.
- Expect: waits +1 (fallback, §1.2 #8); the next draw sampling texel 0 shows the copied value.

This is a guard: it passes before S9 too. It fails if the fallback is dropped.

**Failing-before evidence:**
- P1 waits 8 → 0;
- P2 commits +1 → +0 and waits +1 → +0;
- B1 waits +1 → +0.

The rest are guards. Say so in the report.

**Regression:** the full GPU suite (`make test`; one test with `build/mgl_tests --filter <name>`), in particular:
- `test_perf.c`, `test_buffer_uniform.c`, `test_buffer_dsa.c`, `test_buffer_storage_map.c`;
- `test_buffer_texture.c`, `test_ssbo.c`, `test_draw_indirect.c`, `test_vertex_attrib_int.c`;
- `test_shared_contexts.c`.

---

## 7. Counters and benchmarks

`make bench`. Before step 1: `build/mgl_bench --filter game_frame,game_frame_ranged,stream_submit,stream_submit_wrap,stream_buffer_64,stream_buffer_unaligned,stream_buffer_nowrite,pass_switch --save s9-before.txt`. After step 1: `--compare s9-before.txt`. Step 2 as in §4.

| Bench | gpu_waits / frame | render_passes | commits | cpu_ms / frame_ms |
|---|---|---|---|---|
| `game_frame` | **2 → 0** | unchanged | ≤ before (the two wait-commits go) | **cpu_ms lower**; frame_ms ≤ before |
| `game_frame_ranged` | unchanged (0) | unchanged | unchanged | unchanged ±1% (its copies take the CPU path) |
| `stream_submit`, `stream_submit_wrap` | unchanged | unchanged | unchanged | ±1% (no copies) |
| `stream_buffer_*` | unchanged | unchanged | unchanged | ±1% (no copies) |
| `pass_switch` | unchanged | unchanged | unchanged | ±1% |

**Stop conditions (step 1):**
- `game_frame` still shows gpu_waits > 0: find which copy declined (log the failing §1.2 row once per buffer under `MGL_DEBUG`) and report. Do not widen the rules.
- `game_frame` cpu_ms is not lower, or render_passes rose: report with the numbers.
- Any other row moves more than its bound: report the scenario and the counters.

---

## 8. GL conformance risks

| Risk | Assessment |
|---|---|
| Copy order | GL §2.1 and §6.6: the copy behaves as if executed between the commands around it. The blit is recorded in the same command buffer in call order, and Metal tracks hazards on every buffer involved. Earlier draws read old dst bytes; later ones read the copy. P2 pins it. |
| CPU visibility of dst | `glGetBufferSubData`, `glMapBufferRange(READ)`, CPU index/attribute/indirect readers: S4/S7 wait on `gpu_written` plus busy write ranges (or untracked + not idle). P1 bounds it to one wait. |
| CPU writes into dst after the copy | `prepareCPUWrite` sees the busy write range (or untracked, not idle) and stages, renames or waits after it. A `MAP_UNSYNCHRONIZED` write over the copy's range is the app's race (GL §6.3); S8's edge check covers partial words. |
| Source written after the copy | `busyUse(src, ..., false)` makes a later `glBufferSubData` over the range stage, rename or wait, so the GPU copy reads the pre-write bytes. |
| Persistent/client storage | Falls back (§1.2 #5, #7), so mapped-pointer semantics are unchanged. |
| Shared contexts | Falls back (§1.2 #3). No cross-context visibility change. |
| Buffer textures | RGB32 falls back. Viewed TBOs read the `MTLBuffer` in order, as with staged writes today. |
| Deleting src or dst after the copy | The command buffer retains both `MTLBuffer`s; pooled storage is recycled only after its command buffer completes, which staged writes already rely on. |
| Errors | Unchanged: the decision follows every check (§1.1). |
| Step 2 | Commit timing is not GL-visible; only cost. |

---

## 9. Order of work

1. §2.1 refactors (`cpuReadWouldWait`, `cpuWriteWouldWait`, `raiseCPULag`). Build and run `test_buffer_uniform.c` and `test_perf.c`: no change.
2. Write P1–P3, B1–B4, X1. Run on the tree before §2.2/§2.3 and record P1/P2/B1 failing.
3. §2.2, §2.3. Tests pass, then the regression list, then the full GPU suite.
4. Benches per §7. Check the stop conditions.
5. **Commit 1:** a single-sentence summary, a blank line, then bullets. No AI attribution, no `Co-Authored-By` trailer.
6. §4 step 2: measure, then keep or drop. If kept, **commit 2** in the same format. Report both bench comparisons either way.

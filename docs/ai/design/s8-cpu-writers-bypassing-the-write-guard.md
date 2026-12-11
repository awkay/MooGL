> Design note written before implementation, during the performance pass that ended at commit `bba61f7`. Line numbers and quoted code are those of the tree at the time.
> The code and its tests are the authority now; `README.md` in this directory says what later changes superseded.

# S8: CPU writers that bypass the buffer write guard

**Depends on:**
- S4: busy ranges, `stageWrite`, edge words.
- S7: `prepareCPUReadRange` exported as `mglBufferCPUReadRange`; `cpu_lag_epoch` gate.

Both have landed. The base is HEAD `a7f698a`; `buffers.c`, `query.c`, `textures.c`, `uniforms.c`, `rendering.c` and `glm_context.c` are byte-identical to `ef30671`.

**Touches:**
- `src/buffers.c`, `src/buffers.h`: three small exported helpers; a `may_discard` flag on the write guard; the unsynchronized-map edge check; the deferred-read owner fix; one dirty-bit line in `copyBufferSubData`.
- `src/query.c`: `queryIntoBuffer`.
- `src/textures.c`: `getTexImageLevel`, `mglGetTextureSubImage`, `getCompressedTexImage`.
- `src/rendering.c`: `mglReadPixels`.
- `src/uniforms.c`: `programUniformWrite`, `writeStructLeaf`.
- `src/MGLRenderer.m`: one new C function, `mtlReadPixelsCollect`, registered in `bindObjFuncsToGLMContext`.
- `include/glm_context.h`: one `mtl_funcs` slot.
- Tests: in the **existing** files listed in §5 only.

Another implementer may be editing the tree, so line numbers drift. Every change below is anchored by function name and quoted code.

---

## 0. The bug and the decision

### How the bug happens

`ptr->data.buffer_data` **is** the shared `MTLBuffer`'s `contents` once the buffer has Metal storage. A CPU write into it therefore changes bytes that GPU work already recorded will read. That work does not run until its command buffer is committed, which can be much later.

The library guards this in one place: `prepareCPUWrite` (buffers.c). It does four things:
1. finishes deferred pack reads;
2. bumps `version`;
3. then does one of: a direct write (busy ranges say no recorded work touches the bytes), a rename to fresh storage, a staged GPU blit, or a wait;
4. sets `write_epoch` (rename/wait/idle paths), or `gpu_written` + `cpu_lag_epoch` + `staged_since_commit` (staged path).

Callers then set `DIRTY_BUFFER_DATA` on the buffer and `DIRTY_BUFFER` on the context.

Every CPU writer that skips this can break three things:
- **(a) Ordering:** a draw recorded *before* the write reads the *new* bytes.
- **(b) Lost write:** a staged blit recorded *before* the write runs *after* it and puts back older bytes. This includes the edge bytes `stageWrite` adds when it widens a write to whole words.
- **(c) Tracking:** `version` and the dirty bits are not moved. So these go stale:
  - converted-attribute copies (`convertedVertexBuffer:`, keyed on `version`);
  - `restart_scan`;
  - the RGB32 TBO copy (remade only when `DIRTY_TEX` is set);
  - the inline/laid slot and table shadows. `slot:index:holds:...` and `fillPlainTable` skip re-sending when `bind_serial` is unchanged and `DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR` is clear.

### Decision

Route each writer through the guard, picking the cheapest correct variant:

| Variant | When | What it does |
|---|---|---|
| `mglBufferWriteBytes` | The writer has the bytes in hand and writes one contiguous range | `prepareCPUWrite` **with data**: direct, rename, **stage**, or wait. Then memcpy unless staged, then dirty bits. Same as the dynamic branch of `glBufferSubData`. |
| `mglBufferPrepareCPUWrite` + `mglBufferCPUWrote` | The writer produces bytes in place, possibly with gaps (pack row padding), or its CPU copy must stay current (uniforms) | The guard with **no data** and **no discard**: direct, keep-rename, or wait. Never stage, never whole-discard. |
| `mglBufferCPUWrote` only | The renderer already waits for **all** prior GPU work before writing (sync `glReadPixels`, `mtlGetTexImage`), so (a) and (b) cannot happen | Bookkeeping only: `version++`, dirty bits, `DIRTY_TEX` when `texture_copied`. |

Two writers need their own fix:
- **Unsynchronized map:** GL makes overlap with pending work the app's problem. But a widened staged blit writes bytes *outside* the app's earlier GL range. Wait only when the map's first or last word is partial **and** a pending GPU write covers that word.
- **Deferred pack reads landed by another context:** today this dereferences the owner context, which may already be destroyed (use-after-free), or calls the owner's renderer from another thread. It now lands through a renderer-free collect function, keyed on a context id instead of a pointer.

---

## 1. Audit: every CPU write into a GL buffer's storage

Method: every `memcpy`/`memset`/store whose destination is `data.buffer_data` or an `MTLBuffer.contents` of a GL buffer, and every caller of `mtlBufferSubData`, `mtlMapUnmapBuffer`, `initBufferData`, `mtlReadPixels*`, `mtlGetTexImage`, across `src/`.

| # | Site (function) | (a) order | (b) lost | (c) tracking | Fix |
|---|---|---|---|---|---|
| 1 | `query.c` `queryIntoBuffer`: `memcpy((char *)buf->data.buffer_data + offset, &value, value_size);`. Reached from `glGetQueryObject*` with `GL_QUERY_BUFFER` bound (`queryToBoundBuffer`) and `glGetQueryBufferObject*` | **bug** | **bug** | **bug**: no version, no dirty bits | `mglBufferWriteBytes` (§3.1) |
| 2 | `textures.c` `getCompressedTexImage` with a PACK buffer: `memcpy(pixels, (const void *)levelData(tex, 0, level), image_size);` (`glGetCompressedTexImage`, `glGetnCompressedTexImage`, `glGetCompressedTextureImage`) | **bug** | **bug** | **bug** | `mglBufferWriteBytes` (§3.2) |
| 3 | `textures.c` `getTexImageLevel`, RGTC branch (`mglFormatIsRGTC`): `mglConvertPixels(plain, ..., pixels, ...)` straight into the PBO, no wait | **bug** | **bug** | **bug** | prepare (no data) + `mglBufferCPUWrote` (§3.3) |
| 4 | `textures.c` `getTexImageLevel`, other formats: `ctx->mtl_funcs.mtlGetTexImage(...)` per slice into the PBO | ok: commits and waits for all work first | ok: same wait | **bug** | `mglBufferCPUWrote` (§3.4) |
| 5 | `textures.c` `mglGetTextureSubImage` with a PACK buffer: `mtlGetTexImage` per image | ok | ok | **bug** | `mglBufferCPUWrote` (§3.4) |
| 6 | `rendering.c` `mglReadPixels` sync path: `ctx->mtl_funcs.mtlReadPixels(ctx, pixels, ...)` + `mglReadPixelsFixups` into a PACK buffer. Also the defer-failed fallback `mtlReadPixelsEnd(ctx, read, pixels, ...)` | ok: `endReadPixels` flushes with `flushCommandBuffer: true` | ok | **bug** | `mglBufferCPUWrote` (§3.5) |
| 7 | `uniforms.c` `programUniformWrite` in-place branch: `memcpy((GLubyte *)buf->data.buffer_data + offset, data, n);`. Also `writeStructLeaf` (both memcpys) and `initBufferData(..., isUniformConstant = true)` in-place branch (`memcpy((void *)ptr->data.buffer_data, data, size);`) | **bug** when the program-internal buffer has `mtl_data`: ≥ 4096 B and the program has no plain table (`plain_table` needs `plain > 8 && plain + blocks > 16`), so `processBuffer` binds it with `setBuffer` | n/a: never staged | ok: sets `DIRTY_BUFFER_DATA` | prepare (no data) when `mtl_data` (§3.6) |
| 8 | `buffers.c` `mapBufferRange` with `GL_MAP_WRITE_BIT \| GL_MAP_UNSYNCHRONIZED_BIT`: skips `prepareCPUWrite` | app's problem per GL | **bug** at partial edge words: a pending widened staged blit carries old bytes from *outside* its GL range | ok: unmap bumps `version` | edge check (§3.7) |
| 9 | `buffers.c` `mglBufferFinishReads` landing a deferred read: `r->owner->mtl_funcs.mtlReadPixelsEnd(r->owner, ...)`. Also `dropPendingReads`: `r->owner->mtl_funcs.mtlReadPixelsEnd(r->owner, r->handle, NULL, 0, 0, 0);` | ok in one context: deferral needs `!beyond_pack`, so no GPU use is recorded, and any write lands the reads first | ok | ok: `version++` + dirty | **bug across contexts:** use-after-free when the owner was destroyed (A defers with count 1, B joins, A is destroyed with `last == false`, B lands). Also a cross-thread call into A's renderer. §3.8 |
| 10 | `buffers.c` `copyBufferSubData` destination: `prepareCPUWrite(ctx, dst_buf, writeOffset, size, NULL)`, then memcpy through `mtlMapUnmapBuffer` | ok | ok: data NULL never stages; rename/wait | **gap**: no `DIRTY_BUFFER_DATA` / `DIRTY_BUFFER`. It matters only on the laid path (a vec3/mat3 uniform ≤ 3 KB); a `< 4096` dst gets `mtl_data` from `mtlMapUnmapBuffer` and leaves the inline path | add the two bits (§3.9) |
| 11 | `clearBufferData` | ok: `prepareCPUWrite(ctx, ptr, offset, size, NULL)` | ok | ok | none |
| 12 | `mglBufferSubData`, `mglNamedBufferSubData` | ok | ok | ok | none |
| 13 | `initBufferData` (non-uniform): orphan path (`mtlOrphanBuffer`, `gpu_written = shader_bound`, `version++`) and new-store path (`mglReleaseBufferStorage` → `busyFree`); `bufferStorage` | ok: new storage | ok | ok | none |
| 14 | `mapBufferRange`/`mglMapBuffer` write without UNSYNCHRONIZED (`prepareCPUWrite(ctx, ptr, offset, 0, NULL)` / `(0, ptr->size, NULL)`) | ok | ok | ok: unmap bumps `version` | none |
| 15 | Persistent maps (`GL_MAP_PERSISTENT_BIT`) | GL makes the app sync (fences). `busyDirectOK` and staging both exclude persistent storage, so no widened blit is ever pending | ok | ok: unmap / `DIRTY_BUFFER_DATA` on map | none |
| 16 | `mglFlushMappedBufferRange` (no-op on shared storage), `mglInvalidateBuffer(Sub)Data` (dirty bit only) | n/a | n/a | ok | none |
| 17 | `compat_draw.c` small client copy (`mtl_data == NULL`, `version++`, dirty) and `mglCompatStream` (append-only, new storage when full); `compat_immediate.c`; `draw_buffers.c` client indices (`initBufferData`) | ok: no `mtl_data` = no pending GPU use, or new storage | ok | ok | none |
| 18 | `MGLRenderer.m` `mtlBufferSubData` (`memcpy((void *)(buf->data.buffer_data + offset), ptr, size);`), `renameBuffer` copy | ok: only after `prepareCPUWrite` | ok | ok | none |
| 19 | XFB gather (`finishFeedbackGather`), SSBO/image/atomic stores | GPU writes, not CPU | n/a | `noteGPUWrites` | none |
| 20 | `textures.c` `mglGetCompressedTextureSubImage` | does not write a buffer: it ignores `GL_PIXEL_PACK_BUFFER` and treats the offset as a client pointer | n/a | n/a | out of scope (§6) |

---

## 2. Helpers (buffers.c / buffers.h)

### 2.1 `may_discard` on the guard

Rename the body of `static bool prepareCPUWrite(GLMContext ctx, Buffer *ptr, GLintptr offset, GLsizeiptr size, const void *data)` to:
```c
static bool prepareCPUWriteEx(GLMContext ctx, Buffer *ptr, GLintptr offset, GLsizeiptr size, const void *data,
                              bool may_discard)
```
Change exactly one line:
```c
        bool whole = offset == 0 && size >= ptr->size;
```
becomes
```c
        // a whole-buffer write may drop the old contents; one that leaves
        // gaps (pack row padding) or reads them back (uniforms) may not
        bool whole = may_discard && offset == 0 && size >= ptr->size;
```
Keep the old name as a wrapper. Every existing caller is unchanged:
```c
static bool prepareCPUWrite(GLMContext ctx, Buffer *ptr, GLintptr offset, GLsizeiptr size, const void *data)
{
    return prepareCPUWriteEx(ctx, ptr, offset, size, data, true);
}
```

### 2.2 Exports

`src/buffers.h`, after `mglBufferCPUReadRange`:
```c
// A CPU write of [offset, offset + size) from data, ordered after the GPU work
// recorded so far: written now, into fresh storage, or by a staged GPU copy.
// The range must lie inside the buffer's storage.
void mglBufferWriteBytes(GLMContext ctx, Buffer *ptr, size_t offset, size_t size, const void *data);

// Makes [lo, hi) safe to write in place on the CPU: no recorded GPU work still
// reads or writes it once this returns. Never stages and never drops the old
// contents. It may move the storage: take buffer_data again afterwards.
void mglBufferPrepareCPUWrite(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi);

// After the CPU changed the buffer's bytes in place: caches keyed on the
// contents (converted attributes, restart scans, RGB32 texture copies,
// inline slots) see the change.
void mglBufferCPUWrote(GLMContext ctx, Buffer *ptr);
```

`src/buffers.c`, directly after `mglBufferCPUData`:
```c
void mglBufferWriteBytes(GLMContext ctx, Buffer *ptr, size_t offset, size_t size, const void *data)
{
    if (ptr == NULL || ptr->data.buffer_data == 0 || size == 0)
        return;

    if (!prepareCPUWrite(ctx, ptr, (GLintptr)offset, (GLsizeiptr)size, data))
        memcpy((GLubyte *)ptr->data.buffer_data + offset, data, size);

    ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
    ctx->state.dirty_bits |= DIRTY_BUFFER;
}

void mglBufferPrepareCPUWrite(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    if (ptr == NULL || ptr->data.buffer_data == 0)
        return;

    if (hi > ptr->data.buffer_size)
        hi = ptr->data.buffer_size;

    if (lo >= hi)
    {
        mglBufferFinishReads(ctx, ptr);
        return;
    }

    prepareCPUWriteEx(ctx, ptr, (GLintptr)lo, (GLsizeiptr)(hi - lo), NULL, false);
}

void mglBufferCPUWrote(GLMContext ctx, Buffer *ptr)
{
    if (ptr == NULL)
        return;

    ptr->data.version++;
    ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
    ctx->state.dirty_bits |= DIRTY_BUFFER;

    // an RGB32 buffer texture reads a copy, made again when it is bound
    if (ptr->data.texture_copied)
        ctx->state.dirty_bits |= DIRTY_TEX;
}
```

Invariants:
- `mglBufferPrepareCPUWrite` passes `data == NULL`. So the staged branch (`... && data && ptr->size >= 4096 ...`) can never run, and the CPU copy is current when it returns. The uniform path depends on this: `programUniformWrite`'s memcmp and `glGetUniform` read the CPU copy.
- With `data == NULL`, the wait branch never starts a busy record (`if (ptr->data.busy == NULL && data && size > 0 ...)`). That is unchanged and intended.
- After any prepare call, **recompute every pointer derived from `buffer_data`**: `renameBuffer` swaps `buffer_data`.

---

## 3. Fixes per site

### 3.1 `query.c` `queryIntoBuffer`

Replace
```c
    memcpy((char *)buf->data.buffer_data + offset, &value, value_size);
```
with
```c
    // GPU work recorded earlier may read these bytes, and a staged write
    // recorded earlier may still land on them: order this write after both
    mglBufferWriteBytes(ctx, buf, (size_t)offset, value_size, &value);
```
`#include "buffers.h"` is already there.

Behaviour:
- busy and ≥ 4096 → staged, no wait;
- small → rename;
- otherwise a wait only where today's code was wrong.

`value` is a `GLuint64`; the first `value_size` bytes are the little-endian low half, as now.

### 3.2 `textures.c` `getCompressedTexImage`

Replace the final
```c
    memcpy(pixels, (const void *)levelData(tex, 0, level), image_size);
```
with
```c
    if (pbo)
        mglBufferWriteBytes(ctx, pbo, (size_t)pbo_offset, image_size, (const void *)levelData(tex, 0, level));
    else
        memcpy(pixels, (const void *)levelData(tex, 0, level), image_size);
```
`pixels` for the PBO case is still computed earlier and used only for the NULL check; leave that. The bounds check `pbo_offset + image_size <= pbo->size` already precedes this.

### 3.3 `textures.c` `getTexImageLevel`, RGTC branch

The second `if (STATE(buffers[_PIXEL_PACK_BUFFER]))` block computes `used`. Hoist two locals above it:
```c
    Buffer *pack = STATE(buffers[_PIXEL_PACK_BUFFER]);
    uintptr_t pack_used = 0;
```
In that block, after `uintptr_t used = ...;`, add `pack_used = used;`.

In the RGTC branch, before `ok = mglDecompressRGTC(...)`, add:
```c
        // the decode writes straight into the pack buffer: nothing recorded
        // may still read or write those bytes
        if (pack)
        {
            mglBufferPrepareCPUWrite(ctx, pack, (size_t)pack_used,
                                     (size_t)pack_used + bytes_per_row * (size_t)height);
            pixels = (GLubyte *)(uintptr_t)pack->data.buffer_data + pack_used;
        }
```
Before its `return true;`, add `if (pack) mglBufferCPUWrote(ctx, pack);`.

The RGTC branch reads only image 0 (`levelData(tex, 0, level)`, `width × height`), so the span is one image.

Cost: with no data it cannot stage. A busy PBO ≤ 256 KiB is keep-renamed; a larger one waits once. RGTC readback into a busy PBO is rare.

### 3.4 `textures.c` `getTexImageLevel` (other formats) and `mglGetTextureSubImage`

After the `for (GLsizei slice ...)` loop in `getTexImageLevel`, before `return true;`:
```c
    if (pack)
        mglBufferCPUWrote(ctx, pack);
```
In `mglGetTextureSubImage`, after its `for (GLsizei i = 0; i < images; i++)` loop:
```c
    if (STATE(buffers[_PIXEL_PACK_BUFFER]))
        mglBufferCPUWrote(ctx, STATE(buffers[_PIXEL_PACK_BUFFER]));
```
No prepare call is needed. `mtlGetTexImage` commits and waits for the command buffer holding all earlier work before converting. That covers draws reading the PBO and staged blits into it. Adding a prepare would only add a rename or a copy.

### 3.5 `rendering.c` `mglReadPixels`

Sync path. After
```c
    ctx->mtl_funcs.mtlReadPixels(ctx, pixels, pitch, format, type, x, y, width, height);
    mglReadPixelsFixups(pixels, (GLuint)pitch, format, type, width, height, pixel_size, fixups);
```
add `if (pack) mglBufferCPUWrote(ctx, pack);`.

Defer-failed fallback inside `if (pack && mglBufferDefersReads(ctx, pack))`. After its `mtlReadPixelsEnd(...)` + `mglReadPixelsFixups(...)`, before `return;`, add `mglBufferCPUWrote(ctx, pack);`.

### 3.6 `uniforms.c` in-place uniform writes, and `initBufferData`'s uniform branch

Only buffers with Metal storage can have pending GPU readers. A buffer without `mtl_data` is sent with `setBytes` or copied into the arena at encode time. So the call costs one branch on the hot `glUniform*` path.

`programUniformWrite`, the `else if (offset + n <= have)` branch: before the memcpy add
```c
            if (buf->data.mtl_data)
                mglBufferPrepareCPUWrite(ctx, buf, offset, offset + n);
```
The memcpy already re-reads `buf->data.buffer_data`, so it picks up a rename.

`writeStructLeaf`: after `buf->size = res->block_size;` and before the `paddedColumns` / memcpy writes, add
```c
    if (buf->data.mtl_data)
        mglBufferPrepareCPUWrite(ctx, buf, 0, (size_t)res->block_size);
```
That is the whole struct, because the column loop writes several spots. Both memcpys index `buf->data.buffer_data` afresh.

`buffers.c` `initBufferData`, in `if (isUniformConstant) { if (size <= ptr->data.buffer_size) { ... if (data) {`, before `memcpy((void *)ptr->data.buffer_data, data, size);`:
```c
                    if (ptr->data.mtl_data)
                        prepareCPUWriteEx(ctx, ptr, 0, size, NULL, false);
```

Behaviour:
- a program-internal buffer never has a busy record before its first prepare;
- it is never `gpu_written`;
- it is `own_memory`;
- so a busy one is **keep-renamed** from the pool (`MGL_RENAME_LIMIT` 256 KiB). Arrays above that wait.

### 3.7 `buffers.c` `mapBufferRange`, unsynchronized write maps

Add above `mapBufferRange`, after `waitForGPUWrites`:
```c
// An unsynchronized map skips the write guard, which GL allows for bytes no
// pending command touches. But a staged write is widened to whole words, and
// the bytes it adds on either side are the ones the CPU held when it was
// recorded. If the map shares such a word, the blit would put those old bytes
// back over what the application writes now. Only a partial first or last word
// can be shared; wait there if a pending GPU write may cover it.
static void unsyncMapEdges(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    if (((lo | hi) & 3) == 0 || ptr->data.busy == NULL || ptr->data.mtl_data == NULL ||
        !ptr->data.gpu_written || idleEpoch(ctx) == ctx->gpu_epoch)
        return;

    MGLBufferBusy *b = busyOf(ctx, ptr);
    bool hit = b == NULL;       // a poisoned record no longer says where blits are

    if (b && (lo & 3))
        hit = busyGPUWrites(ctx, b, lo & ~(size_t)3, (lo & ~(size_t)3) + 4);
    if (b && !hit && (hi & 3))
        hit = busyGPUWrites(ctx, b, hi & ~(size_t)3, (hi & ~(size_t)3) + 4);

    if (hit)
        ctx->mtl_funcs.mtlFlush(ctx, true);
}
```
In `mapBufferRange`, after the two `if ((access_flags & GL_MAP_..._BIT) && !(access_flags & GL_MAP_UNSYNCHRONIZED_BIT))` blocks, add
```c
    if ((access_flags & GL_MAP_WRITE_BIT) && (access_flags & GL_MAP_UNSYNCHRONIZED_BIT))
        unsyncMapEdges(ctx, ptr, (size_t)offset, (size_t)offset + (size_t)length);
```

Why `ptr->data.busy == NULL` returns early: `stageWrite` widens only when it has a record (`if (b == NULL || ...) return false;` in the unaligned branch). A buffer that never had a record has no widened blit.

Why a poisoned record waits: it once had one.

`sprite_batch_ring` maps at offset 0 with lengths 80 and 12, so `(lo | hi) & 3 == 0` returns at the first test.

### 3.8 Deferred reads landed by a context other than the owner

**`PendingRead`:** replace `GLMContext owner;  // whose renderer holds the read` with
```c
    uint64_t    owner_id;   // busyId() of the context whose renderer recorded the read
```
Add a prototype above `mglBufferFinishReads`: `static uint64_t busyId(GLMContext ctx);`. In `mglBufferDeferRead`, replace `r->owner = ctx;` with `r->owner_id = busyId(ctx);`.

**`mglBufferFinishReads`:** replace the loop so that:
- the owner lands its reads as today;
- any other context collects only reads whose command buffer has been sent;
- the first read it cannot collect is kept, with everything after it, so overlapping reads keep their order.

```c
void mglBufferFinishReads(GLMContext ctx, Buffer *ptr)
{
    PendingRead *r = ptr->pending_reads;
    bool landed = false;

    if (r == NULL)
        return;

    ptr->pending_reads = NULL;

    while (r)
    {
        PendingRead *next = r->next;
        GLubyte *base = (GLubyte *)ptr->data.buffer_data;
        bool fits = base && r->offset <= ptr->data.buffer_size && r->bytes <= ptr->data.buffer_size - r->offset;
        void *at = fits ? base + r->offset : NULL;

        if (r->owner_id == busyId(ctx))
            ctx->mtl_funcs.mtlReadPixelsEnd(ctx, r->handle, at, r->pitch, r->format, r->type);
        // another context's read: until its owner sends the copy, GL does not
        // make it visible here (GL 4.6 section 5.3), and its renderer belongs
        // to another thread and may be gone
        else if (!ctx->mtl_funcs.mtlReadPixelsCollect(ctx, r->handle, at, r->pitch, r->format, r->type))
        {
            ptr->pending_reads = r;
            break;
        }

        if (fits)
            mglReadPixelsFixups(at, r->pitch, r->format, r->type, r->width, r->height, r->pixel_size, r->fixups);

        free(r);
        r = next;
        landed = true;
    }

    if (!landed)
        return;

    ptr->data.version++;
    ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
    ctx->state.dirty_bits |= DIRTY_BUFFER;
}
```

**`dropPendingReads`:** change it to `static void dropPendingReads(GLMContext ctx, Buffer *ptr)`. Release through the caller's table:
```c
        ctx->mtl_funcs.mtlReadPixelsEnd(ctx, r->handle, NULL, 0, 0, 0);
```
With `pixelBytes == NULL`, `mtlReadPixelsEnd` only does `CFBridgingRelease(handle)`; it never touches the renderer. Update its one caller, `releaseBufferDerived(GLMContext ctx, Buffer *ptr)`: `dropPendingReads(ctx, ptr);`.

**`MGLRenderer.m`:** add after `mtlReadPixelsEnd`:
```objc
// A read another context's renderer recorded: collected here, on the caller's
// thread, once that renderer has sent the command buffer holding the copy.
// Touches no renderer, so the owner may be busy elsewhere or destroyed.
bool mtlReadPixelsCollect(GLMContext glm_ctx, void *handle, void *pixelBytes, GLuint bytesPerRow, GLenum format, GLenum type)
{
    @autoreleasepool {
        MGLReadback *peek = (__bridge MGLReadback *)handle;
        id<MTLCommandBuffer> cb = peek.commandBuffer;

        if (cb && cb.status < MTLCommandBufferStatusCommitted)
            return false;

        MGLReadback *rb = CFBridgingRelease(handle);

        if (cb && cb.status < MTLCommandBufferStatusCompleted)
        {
            glm_ctx->stats.gpu_waits++;
            [cb waitUntilCompleted];
        }

        if (pixelBytes &&
            !mglConvertPixels([rb.staging contents], rb.pitch, rb.native, pixelBytes, bytesPerRow, format, type,
                              (GLsizei)rb.width, (GLsizei)rb.height, GL_FALSE))
            glm_ctx->error_func(glm_ctx, __FUNCTION__, GL_INVALID_OPERATION);

        return true;
    }
}
```
`readDepthStencil` reads leave `rb.commandBuffer` nil (already waited), so they collect at once. Register it in `bindObjFuncsToGLMContext` next to `glm_ctx->mtl_funcs.mtlReadPixelsEnd = mtlReadPixelsEnd;`. Add the slot in `include/glm_context.h` after `mtlReadPixelsEnd`:
```c
    bool (*mtlReadPixelsCollect)(GLMContext glm_ctx, void *handle, void *pixelBytes, GLuint bytesPerRow, GLenum format, GLenum type);
```

**`destroyGLMContext` needs no change.** Its `mtlFlush(ctx, true)` commits and waits before `leaveShareGroup`, so a surviving context collects the read without the owner. Nothing dereferences the owner any more.

### 3.9 `buffers.c` `copyBufferSubData`, destination bits

After `ctx->mtl_funcs.mtlMapUnmapBuffer(ctx, dst_buf, writeOffset, size, GL_WRITE_ONLY, false);` add
```c
    dst_buf->data.dirty_bits |= DIRTY_BUFFER_DATA;
    ctx->state.dirty_bits |= DIRTY_BUFFER;
```
(`prepareCPUWrite` already bumped `version`.)

---

## 4. Invariants after S8

1. No code outside `buffers.c` writes into `buffer_data` / `contents` of a GL buffer **with Metal storage** without one of these first:
   - `mglBufferWriteBytes`;
   - `mglBufferPrepareCPUWrite`;
   - a renderer call that waits for all prior work (`mtlGetTexImage`, sync `mtlReadPixels`).
2. Every CPU write ends with `version` moved and `DIRTY_BUFFER_DATA` set, and `DIRTY_TEX` when `texture_copied`.
3. `PendingRead` holds no context pointer. Only the owner (matched by `busyId`) calls its own renderer for a read.
4. `cpu_lag_epoch` is raised only by the staged path, unchanged. `mglBufferWriteBytes` gets it from `prepareCPUWrite`.

---

## 5. Tests (existing files only, never a new test file)

Every test goes in the **existing** file named. Do not create a test file. Reuse each file's helpers:
- `mgl_target_create`, `mgl_build_program`, `mgl_fullscreen_quad`, `mgl_read_rgba8`/`mgl_pixel_at`;
- `busyStat`/`BUSY_WRITE`/`primeTracking`/`busyPixel`/`BUSY_VS`/`BUSY_FS_UBO` in `test_buffer_uniform.c`;
- `format_is_advertised` in `test_texture_compressed.c`;
- `newContext` in `test_shared_contexts.c`.

Every test below is deterministic before the fix. The command buffer holding `D1` is not committed until the test reads pixels or bytes, so an unguarded CPU write lands before `D1` runs.

**Setup "busy UBO":**
- a buffer of 1 MiB, `glBufferData(..., zeros, GL_DYNAMIC_DRAW)` (above `MGL_RENAME_LIMIT`, so it stages rather than renames);
- `glBindBufferRange(GL_UNIFORM_BUFFER, 0, buf, 0, 16)`;
- the FS reads `layout(std140, binding = 0) uniform B { uvec4 w; };` and writes green if `w.x == WANT`, else red;
- `D1` = left-half viewport draw, `D2` = right-half viewport draw.

| # | File | Test | Steps | Expect (before fix → after) |
|---|---|---|---|---|
| T1 | `tests/gpu/test_query_xfb.c` | `a_query_result_written_into_a_buffer_lands_after_draws_that_read_it` | Busy UBO, `WANT = 1`. `D1`. `glBindBuffer(GL_QUERY_BUFFER, buf)`; `glGetQueryObjectuiv(q, GL_QUERY_RESULT_AVAILABLE, (GLuint *)0)` with `q` a finished `GL_TIME_ELAPSED` query, as `query_result_lands_in_the_bound_query_buffer` makes it. `D2`. | left green → **left red**, right green. `MGL_STAT_STAGED_BUFFER_WRITES` +1, `MGL_STAT_GPU_WAITS` +0 up to the pixel read. |
| T2 | same | `a_query_result_survives_a_pending_staged_write` | Busy UBO. `D1`. `glBufferSubData([0,16), 0xEE…)`: assert staged +1. Query AVAILABLE into offset 4. `glGetBufferSubData([0,16))`. | word 1 = `0xEEEEEEEE` → **1**; word 0 = `0xEEEEEEEE`. |
| T3 | same | `a_query_result_in_a_small_uniform_buffer_reaches_the_next_draw` | A 16 B UBO (inline, no `mtl_data`), zeros, `WANT = 1`. `D1` (right half) red. Query AVAILABLE into offset 0. `D2` (right half). | right red → **green**. This is the slot-shadow staleness. |
| T4 | `tests/gpu/test_texture_compressed.c` | `a_compressed_image_read_into_a_pack_buffer_lands_after_draws_that_read_it` | Skip unless `format_is_advertised(GL_COMPRESSED_RED_RGTC1)`. 4×4 RGTC1 from `{0x11,0x22,0x33,0x44,0,0,0,0}`. Busy UBO, `WANT = 0x44332211u`. `D1`. Bind `buf` as `GL_PIXEL_PACK_BUFFER`; `glGetCompressedTexImage(GL_TEXTURE_2D, 0, (void *)0)`. `D2`. | left green → **red**; right green; staged +1; waits +0 to the read. |
| T5 | same | `an_rgtc_image_read_into_a_pack_buffer_lands_after_draws_that_read_it` | Same guard. RGTC1 block `{0x80,0x80,0,0,0,0,0,0}` (every texel 0x80). Busy UBO, `WANT = 0x80808080u`. `D1`. Pack buffer bound; `glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_BYTE, (void *)0)`. `D2`. | left green → **red**; right green. `MGL_STAT_GPU_WAITS` +1 at the read: a 1 MiB PBO waits, by design (§3.3). |
| T6 | `tests/gpu/test_vertex_attrib_int.c` | `a_readback_into_a_converted_attribute_buffer_reaches_the_next_draw` | Use S7 test 5's setup: positions from `gl_VertexID`, codes at location 1 via `glVertexAttribPointer(1, 1, GL_INT, GL_FALSE, 0, 0)`, FS `in int code` → green if `code == 7`. The array buffer holds three `GLint` 1. `D1`: assert `MGL_STAT_ATTRIB_CONVERSIONS` +1 (converted and cached, keyed on `version`), red. Then a source FBO cleared to `(7/255, 0, 0, 0)` and bound as `GL_READ_FRAMEBUFFER`. Bind the array buffer as `GL_PIXEL_PACK_BUFFER` (it is beyond pack, so the read is synchronous). `glReadPixels(0, 0, 3, 1, GL_RGBA, GL_UNSIGNED_BYTE, 0)` writes `{7,0,0,0}` × 3. `D2`. Repeat both halves with `glGetTexImage` (a 3×1 RGBA8 texture of `(7,0,0,0)` texels, `GL_RGBA`/`GL_UNSIGNED_BYTE`) and with `glGetTextureSubImage`. | `D2`: conversions +0 and red → **+1 and green**, for each of the three readbacks. Waits: +1 per readback (unchanged). This is the version-cache staleness. A slot-shadow test cannot be used here: the readback ends the render encoder, which forgets the shadows. |
| T7 | `tests/gpu/test_plain_uniforms.c` | `a_large_uniform_array_written_between_draws_keeps_the_first_draw` | FS `uniform vec4 pal[256]; uniform int idx; ... frag = pal[idx];`. Two plain uniforms, so no plain table: `pal` is a 4096 B buffer with `mtl_data`. `glUniform4fv(pal, 256, all red)`, `idx = 0`. `D1` left. `glUniform4fv(loc of pal[0], 1, green)`. `D2` right. | left green → **red**; right green; waits +0 (keep-rename). Add a case that writes all 256 again (the `initBufferData` in-place branch): same result. |
| T8 | `tests/gpu/test_buffer_uniform.c` | `an_unsynchronized_map_next_to_a_staged_write_keeps_its_bytes` | The `a_uniform_range_a_draw_still_reads_is_written_after_it` setup, with `glBufferStorage(..., GL_DYNAMIC_STORAGE_BIT \| GL_MAP_WRITE_BIT)`, `primeTracking`. `D1` reads `[256,272)`. `BUSY_WRITE(GL_UNIFORM_BUFFER, 257, 1, &x11, 1, 0)` (staged, widened to `[256,260)`). `glMapBufferRange(GL_UNIFORM_BUFFER, 258, 1, GL_MAP_WRITE_BIT \| GL_MAP_UNSYNCHRONIZED_BIT)`, write `0xAB`, unmap. `glGetBufferSubData(256, 4)`. | byte 2 = old → **0xAB**; byte 1 = 0x11. Waits: +1 at the map. Control in the same test: an aligned unsync map of `[264,268)` after another staged write waits +0. |
| T9 | `tests/gpu/test_shared_contexts.c` | `a_pack_read_left_by_a_destroyed_context_still_lands` | `A = newContext(NULL)`, current. Target cleared green. 16 B buffer, PACK only. `glReadPixels(1×1, GL_RGBA, GL_UNSIGNED_BYTE, 0)`; assert waits +0 (deferred). Destroy the target. `B = newContext(A)`. `destroyGLMContext(A)`. `MGLsetCurrentContext(B)`; bind the buffer to `GL_COPY_READ_BUFFER`; `glGetBufferSubData`. | **green bytes, no crash**. Before the fix this is a use-after-free. It can pass by luck: run it once with `MallocScribble=1` in the environment, where the freed `mtl_funcs` reads `0x55…` and it crashes. Report that run as the failing-before evidence. |

Bookkeeping site §3.9 has no failing-before test. Its only visible effect is on the laid path, and no app-visible UBO layout reaching it was found. Say so in the report.

**Regression:** the full GPU suite (`make test`; single tests with `build/mgl_tests --filter <name>`). In particular:
- `test_perf.c`, `test_buffer_uniform.c`, `test_buffer_texture.c`;
- `test_readback_rules.c`, `test_texture_compressed.c`;
- `test_query_xfb.c`, `test_plain_uniforms.c`, `test_program_uniform.c`;
- `test_shared_contexts.c`, `test_pixel_unpack_buffer.c`.

`reading_pixels_into_a_pack_buffer_does_not_wait` and `a_pack_buffer_bound_elsewhere_gets_its_pixels_at_once` must stay unchanged.

---

## 6. Counters and benchmarks

No new counters.

`make bench`, then run `build/mgl_bench --filter stream_submit,stream_submit_wrap,game_frame,game_frame_ranged,pbo_readback_fence,sprite_batch_ring --save before.txt` on the pre-change tree and `--compare before.txt` after.

| Bench | gpu_waits / frame | render_passes / frame | commits | cpu_ms | Why |
|---|---|---|---|---|---|
| `stream_submit`, `stream_submit_wrap` | unchanged | unchanged | unchanged | ≤ +1% | no site on its path; `glUniform` buffers are < 4096 (no `mtl_data`): one branch |
| `game_frame_ranged`, `game_frame` | unchanged | unchanged | unchanged | ≤ +1% | the two copies gain two dirty bits |
| `pbo_readback_fence` | unchanged | unchanged | unchanged | ≤ +1% | owner path: `owner_id == busyId(ctx)`, same call as before |
| `sprite_batch_ring` | unchanged (0) | unchanged | unchanged | ≤ +1% | aligned unsync maps return at `((lo \| hi) & 3) == 0` |

**Stop conditions:**
- Any new GPU wait or render pass in these four groups: stop and report the site. Do not tune around it.
- cpu_ms above +1% in any of them: report it with a profile of the hot site (`programUniformWrite` or `mglBufferFinishReads`).

---

## 7. Out of scope

- **`mglGetCompressedTextureSubImage` ignores `GL_PIXEL_PACK_BUFFER`:** it writes to the offset as a client pointer, so it crashes. Separate bug; it needs the same PBO translation as `mglGetTextureSubImage`, then `mglBufferWriteBytes` per row span.
- **Concurrent use of one buffer's `pending_reads` list from two threads** without app sync is a data race. GL leaves that undefined; S8 only removes the use-after-free and the cross-thread renderer call.
- **The RGTC readback waits** on a busy PBO > 256 KiB. Decoding to a temp and staging needs the gap bytes, which may lag. Not worth it.
- **`glCopyBufferSubData` on the GPU:** S9.

---

## 8. GL conformance risks

| Risk | Assessment |
|---|---|
| New waits or renames are visible | No. GL §2.1 requires in-order behaviour; these restore it. Only cost changes. |
| Unsynchronized maps now sometimes wait | GL 4.6 §6.3: `MAP_UNSYNCHRONIZED_BIT` says the GL *need not* synchronize; syncing anyway is allowed. It happens only on a partial edge word under a pending GPU write. |
| Uniform rename changes what `glGetUniform` sees | No: a keep-rename copies the contents, then the write lands. The memcmp short-cut reads the CPU copy, which `mglBufferPrepareCPUWrite` never lets lag (no staging). |
| A cross-context pack read is no longer forced through | GL 4.6 §5.3: a change made in context A is guaranteed visible in B only after A's command has completed (A flushes, B syncs or rebinds). A `glFlush`/`glFinish`/fence flush in A commits the command buffer, and B then collects. Without one, B may see the old bytes, which GL allows. An app that read across contexts with no flush used to get the bytes by MooGL flushing A behind its back; it now may not. |
| `glGetQueryObject*` into a buffer that is staged | The value lands in GPU order; `glGetBufferSubData` waits on the staged range (S7 path). Matches GL §4.2 query-buffer semantics. |
| Readback into a PBO also used as a texel buffer (RGB32) | `DIRTY_TEX` remakes the copy at next bind. This fixes a stale read. |

---

## 9. Order of work

1. §2 helpers. Build.
2. Write T1–T9 in their files. Run each on the unfixed tree and record the failure: T9 under `MallocScribble=1`.
3. §3.1–§3.9.
4. T1–T9 must pass. Then the regression list, then the full GPU suite.
5. Benches per §6 against the saved baseline. Report waits, passes, commits and cpu_ms per scenario.
6. One commit: a single-sentence summary, a blank line, then bullets. No AI attribution, no `Co-Authored-By` trailer.

> Design note written before implementation, during the performance pass that ended at commit `bba61f7`. Line numbers and quoted code are those of the tree at the time.
> The code and its tests are the authority now; `README.md` in this directory says what later changes superseded.

# S4 — write streamed buffer ranges the GPU is not using straight into memory

Depends on: nothing. S0 may land before or after this; see "Living with S0".
Touches:
- `include/glm_context.h`: new types, a `BufferData` field, a context field, a share-group field, two stats fields.
- `include/MGLContext.h`: two counters.
- `src/glm_context.c`: `MGLget` cases.
- `src/buffers.h`, `src/buffers.c`: busy tracking, `prepareCPUWrite`, CPU-read helpers, `copyBufferSubData`, `mglGetBufferSubData`, `mglGetNamedBufferSubData`, `mglReleaseBufferStorage`.
- `src/draw_buffers.c`, `src/compute.c`, `src/mesh_shader.c`, `src/transform_feedback.c`: one call after each Metal draw or dispatch.
- `src/bindless.c`: one flag.
- `tests/gpu/*.c` (existing files only), `tests/bench/bench_buffers.c`, `tests/bench/bench_game.c`, `tests/bench/mgl_bench.c`.

`src/MGLRenderer.m` is **not** touched: `stageBufferWrite:` keeps its signature, and the widened blit is put together in C.

Other agents are editing `src/` right now, so line numbers drift. Find code by the quoted text, never by line number. Line numbers given here are only hints.

## Changes from the brief (read first)

1. **Whole-buffer buffer textures cannot gain anything.** `stream_buffer_64`, `stream_buffer_4k`, `stream_buffer_unaligned` and `game_frame` read the stream through `glTexBuffer` on the *whole* 8 MiB buffer, and pick the texel with a uniform. Any draw may then read any byte, so every write overlaps a pending read and must still be staged.
   - Expected result for those four: render passes unchanged.
   - Two new scenarios use ranges the way the mod does: `stream_submit` and `stream_submit_wrap`.
   - One `game_frame` variant does too: `game_frame_ranged`.
   - `game_frame` itself is left alone because other specs measure against it.
2. **The CPU copy is behind after a staged write.** `stageBufferWrite:` blits into the same shared `MTLBuffer` whose `contents` *is* `buffer_data`. The CPU bytes cannot be updated early, because earlier draws would see them. So `glCopyBufferSubData` and `glGetBufferSubData` still wait when the source range has a pending GPU write: a staged blit, or an SSBO/atomic/image/XFB binding. They skip the wait only when no pending GPU write overlaps the range. In `game_frame` the copy reads the range just staged, so it keeps waiting. In `game_frame_ranged` the writes go direct, so the copy does not wait.
3. **Filling unaligned edges from the CPU copy is wrong in the common case.** Consecutive unaligned writes share a 4-byte word with the previous write's still-pending blit, and the CPU copy of that word is stale. The design therefore remembers the first and last word of the **newest** staged blit (`edge` below). The order for filling an edge byte:
   - from the CPU copy, if no pending GPU write covers it;
   - else from `edge`, if that word is one of the newest blit's two end words;
   - otherwise the write keeps today's wait.
4. **The serial must be read after the Metal draw call returns.** Some draw paths commit or wait inside the call (`readIndirect`, the expansion paths, `countIndirect`, AGX recovery). A serial taken before the call could be `<=` the `doneEpoch` of a command buffer that does not contain the draw. See "Completion".
5. **Start-up.** Uses before tracking began were never recorded, so a new record starts with the whole buffer busy until the current epoch. A wait (`mtlFlush(ctx, true)`) leaves everything idle, so tracking also starts, with an empty record, right after the existing wait branch. That is how `stream_buffer_unaligned`'s buffer becomes tracked.
6. **A direct write must leave `write_epoch` alone.** `write_epoch == gpu_epoch` means "no GPU work since this storage became the CPU's alone". A direct write does not make it the CPU's alone.
7. **Mapping passes `size == 0`.** `glMapBufferRange` (write, not invalidate) calls `prepareCPUWrite(ctx, ptr, offset, 0, NULL)` and then lets the app write anywhere in the mapping. The direct path is therefore only taken for `size > 0`; size 0 keeps today's path.
8. **SSBO and atomic-counter bindings count as GPU writes**, and so do image units and transform-feedback buffers. Whether a shader really writes is not known. A CPU read of those bytes waits until the draw is done.
9. **Also excluded:** buffers whose buffer texture has a resident bindless handle, and any buffer once a second context exists in the share group (the record is "poisoned" and stays on today's path).
10. **Not tracked: buffers ≤ 256 KiB that are not buffer textures.** Today a partial write renames them (`MGL_RENAME_LIMIT`), so they never take the staged path and never get tracked. Unchanged; listed under Out of scope.

## Goal and expected numbers

A `glBufferSubData` into a buffer that the GPU may still use goes straight into memory with `memcpy` when no recorded GPU work can read or write any byte of that range. No blit, no scratch buffer, no pass end, no wait. Otherwise today's path runs unchanged: rename, staged blit, or wait.

| scenario | today (from the brief) | after this spec |
|---|---|---|
| `stream_submit` (new) | ~1 pass per write, staged | `render_passes` 1/frame, `gpu_waits` 0, `staged_buffer_writes` 0, `direct_buffer_writes` = 4 × submits/frame |
| `stream_submit_wrap` (new) | — | `gpu_waits` 0, `staged_buffer_writes` > 0 (writes that land on ranges this frame's draws still read), pixels verify |
| `game_frame_ranged` (new) | ≈ `game_frame` | `staged_buffer_writes` 0, `direct_buffer_writes` 200/frame, `gpu_waits` −2/frame (the copies), `render_passes` −≈197/frame (to 42 FBO switches plus the passes texture uploads, readbacks and compute end, which this spec does not touch) |
| `stream_buffer_unaligned` | 199 waits/frame, 56 ms | `gpu_waits` 0, `staged_buffer_writes` 200/frame (widened blits); passes unchanged |
| `stream_buffer_64`, `stream_buffer_4k`, `game_frame` | | unchanged (whole-buffer texture); `cpu_ms` within +3 % |
| `stream_buffer_nowrite` | | unchanged; nothing is tracked, so the per-draw hook returns at its first test |

## How "completed" is known today, and the rule used here

- `ctx->gpu_epoch` (GL thread only) is incremented:
  - by `processGLState:` with `draw_command`;
  - by both dispatch methods;
  - by **every** `liveCommandBuffer` call. That covers every new render, blit and compute encoder, and every scratch allocation.
- `commitCommandBufferWithAGXRecovery:` captures `uint64_t doneEpoch = ctx->gpu_epoch;` at commit. Its completed handler (on a Metal thread) calls `mglNoteIdleEpoch(doneCtx, doneEpoch)`, which is a monotonic CAS with `__ATOMIC_RELEASE`.
- `mtlFlush:finish:` with `finish` calls `mglNoteIdleEpoch(glm_ctx, glm_ctx->gpu_epoch)` after waiting.
- Headless (`mtlSwapBuffers:` → `flushCommandBuffer: false`), the present path (`handFrameToPresent:`) and `flushCommandBuffer:` all commit through `commitCommandBufferWithAGXRecovery:`.
- A few rare paths call a raw `[... commit]`, which registers no handler. Those only delay `idle_epoch`, which is safe.
- Existing assumption, kept: command buffers on `_commandQueue` complete in commit order, so `idle_epoch = E` means every command buffer committed while `gpu_epoch <= E` is done.

**Rule:** an interval recorded with serial `S` is idle once `__atomic_load_n(&ctx->idle_epoch, __ATOMIC_ACQUIRE) >= S`. `S` is `ctx->gpu_epoch` read **after** the Metal call that recorded the work has returned.

Why the rule holds:
- If the command buffer holding the work is still uncommitted when `S` is read, it is committed later with `doneEpoch >= S`.
- If it was committed inside the call after the work was encoded, then `doneEpoch <= S` and the interval may stay busy longer than needed. That is safe.
- A command buffer committed inside the call *before* the work was encoded cannot be mistaken for the one holding the work. The work then needs a new encoder on a new command buffer, which goes through `liveCommandBuffer` (`ctx->gpu_epoch++`). Every `doneEpoch` from before the encode is therefore `< S`.

Do not add new `gpu_epoch++` sites, and do not move the existing ones.

## Data structures — `include/glm_context.h`

Add before `typedef struct BufferData_t`:

```c
// Which bytes of a buffer recorded GPU work may still touch, kept only for
// buffers written while the GPU may be using them (buffers.c, "busy ranges").
// A serial is the context's gpu_epoch after the work was recorded; the range
// is idle once idle_epoch >= serial.
#define MGL_BUSY_USE_RANGES     16
#define MGL_BUSY_WRITE_RANGES   8

typedef struct MGLBusyRange_t {
    size_t      lo, hi;         // bytes [lo, hi) of the storage
    uint64_t    serial;
} MGLBusyRange;

typedef struct MGLBufferBusy_t {
    uint64_t    owner;          // busy_id of the context whose epochs the serials count
    void        *storage;       // the mtl_data the ranges describe
    bool        poisoned;       // used where ranges cannot follow: never write directly again
    uint64_t    all_use;        // the whole buffer is read or written until this serial (0: none)
    uint64_t    all_write;      // the whole buffer is written until this serial (0: none)
    int         nuse, nwrite;
    MGLBusyRange use[MGL_BUSY_USE_RANGES];      // GPU may read or write these
    MGLBusyRange write[MGL_BUSY_WRITE_RANGES];  // GPU may write these
    // the first and last 4-byte words the newest staged blit writes, so an
    // unaligned write next to it can fill its edge bytes
    struct {
        bool        valid;
        uint64_t    serial;
        size_t      first_off, last_off;
        uint8_t     first[4], last[4];
    } edge;
} MGLBufferBusy;
```

In `typedef struct BufferData_t`, after `GLboolean texture_copied;`, add:

```c
    // a resident bindless handle reads it through a buffer texture: any draw
    // may read any byte of it
    GLboolean       bindless;
    // busy ranges, once the buffer has been written while the GPU used it
    struct MGLBufferBusy_t *busy;
```

In the context struct, next to `uint64_t idle_epoch;`:

```c
    // names this context in MGLBufferBusy.owner; 0 until first needed
    uint64_t    busy_id;
```

In `typedef struct MGLShareGroup_t`, after `GLuint context_count;`:

```c
    // buffers with a busy record: draws skip the range bookkeeping when 0
    GLuint busy_buffers;
```

In the `stats` struct (the one holding `GLuint gpu_waits;` and `GLuint render_passes;`), append:

```c
        GLuint staged_buffer_writes;
        GLuint direct_buffer_writes;
```

**Check:** the context is made with `malloc(sizeof(GLMContextRec))` in `src/glm_context.c`. Confirm that it is zeroed afterwards (search for `memset(ctx` or `bzero(ctx`, or a per-field reset near where `gpu_epoch` is set). If it is not, set `ctx->busy_id = 0;` where `idle_epoch` is initialised. Share groups are `calloc`ed, so `busy_buffers` starts at 0.

## Counters — `include/MGLContext.h`, `src/glm_context.c`, `tests/bench/mgl_bench.c`

Append at the end of the `MGL_STAT_*` enum (after whatever is last, currently `MGL_STAT_BUFFERS_MADE`; add a comma to that line):

```c
    MGL_STAT_STAGED_BUFFER_WRITES,  // CPU buffer writes done as a GPU copy because recorded GPU work still uses the bytes
    MGL_STAT_DIRECT_BUFFER_WRITES   // CPU buffer writes into storage the GPU is using, done in place because no recorded work touches the bytes
```

In `MGLget`, next to `case MGL_STAT_BUFFERS_MADE:`:

```c
        case MGL_STAT_STAGED_BUFFER_WRITES: *data = ctx->stats.staged_buffer_writes; break;
        case MGL_STAT_DIRECT_BUFFER_WRITES: *data = ctx->stats.direct_buffer_writes; break;
```

In `tests/bench/mgl_bench.c`, add to the counter table (the one holding `{ MGL_STAT_BUFFERS_MADE, "buffers_made" },`):

```c
    { MGL_STAT_STAGED_BUFFER_WRITES, "staged_buffer_writes" },
    { MGL_STAT_DIRECT_BUFFER_WRITES, "direct_buffer_writes" },
```

## `src/buffers.h`

Append before `#endif`:

```c
// What a draw reads, for the busy ranges of buffers written while the GPU
// uses them. Filled by the draw entry points in draw_buffers.c.
typedef struct MGLDrawUse_t {
    GLenum      mode;
    GLenum      index_type;         // 0 for array draws
    GLint       first;              // array draws
    GLsizei     count;              // vertices or indices
    uintptr_t   indices;            // element draws: byte offset into the element buffer
    GLsizei     instancecount;      // 1 when not instanced
    GLuint      baseinstance;
    bool        multi;              // glMultiDraw* with CPU arrays
    bool        indirect;           // the commands come from GL_DRAW_INDIRECT_BUFFER
    uintptr_t   indirect_offset;
    GLsizei     drawcount;
    GLsizei     stride;
    bool        opaque;             // no reasoning possible: every tracked buffer bound anywhere counts whole
} MGLDrawUse;

// call right after the Metal draw or dispatch has been recorded
void mglBusyNoteDraw(GLMContext ctx, const MGLDrawUse *u);
void mglBusyNoteDispatch(GLMContext ctx, bool indirect, GLintptr offset);
```

`src/draw_buffers.c`, `src/compute.c` and `src/mesh_shader.c` add `#include "buffers.h"` after `#include "glm_context.h"`. `transform_feedback.c` already includes it. `draw_buffers.c` keeps its own `extern` lines, which match.

## `src/buffers.c` — busy ranges

Put this block immediately **after** `static bool hasConvertedCopies(Buffer *ptr)` and **before** `prepareCPUWrite`. It needs `<stdlib.h>`; add the include if it is missing.

```c
#pragma mark busy ranges
/* A buffer written while the GPU may be using it starts keeping the byte
   ranges recorded GPU work can read or write. A later CPU write that touches
   none of them changes bytes no pending command can see, so it goes straight
   into memory; one that touches them keeps the ordered paths. Only the
   context that owns the record keeps it; a second context poisons it. */

static uint64_t g_busy_ids;

static uint64_t busyId(GLMContext ctx)
{
    if (ctx->busy_id == 0)
        ctx->busy_id = __atomic_add_fetch(&g_busy_ids, 1, __ATOMIC_RELAXED);
    return ctx->busy_id;
}

static inline uint64_t idleEpoch(GLMContext ctx)
{
    return __atomic_load_n(&ctx->idle_epoch, __ATOMIC_ACQUIRE);
}

static void busyPrune(MGLBusyRange *r, int *n, uint64_t idle)
{
    int k = 0;

    for (int i = 0; i < *n; i++)
        if (r[i].serial > idle)
            r[k++] = r[i];
    *n = k;
}

// adds [lo, hi); when the set is full the nearest range grows over the new
// one, so the set only ever covers more than what was recorded
static void busyAdd(MGLBusyRange *r, int *n, int cap, size_t lo, size_t hi, uint64_t serial, uint64_t idle)
{
    if (lo >= hi)
        return;

    busyPrune(r, n, idle);

    for (bool merged = true; merged; )
    {
        merged = false;
        for (int i = 0; i < *n; i++)
        {
            if (r[i].lo <= hi && lo <= r[i].hi)     // overlaps or touches
            {
                lo = r[i].lo < lo ? r[i].lo : lo;
                hi = r[i].hi > hi ? r[i].hi : hi;
                serial = r[i].serial > serial ? r[i].serial : serial;
                r[i] = r[--*n];
                merged = true;
                break;
            }
        }
    }

    if (*n < cap)
    {
        r[(*n)++] = (MGLBusyRange){ lo, hi, serial };
        return;
    }

    int best = 0;
    size_t gap = SIZE_MAX;

    for (int i = 0; i < *n; i++)
    {
        size_t g = r[i].hi < lo ? lo - r[i].hi : r[i].lo - hi;

        if (g < gap)
        {
            gap = g;
            best = i;
        }
    }

    MGLBusyRange m = r[best];

    r[best] = r[--*n];
    busyAdd(r, n, cap, m.lo < lo ? m.lo : lo, m.hi > hi ? m.hi : hi,
            m.serial > serial ? m.serial : serial, idle);
}

static bool busyHits(const MGLBusyRange *r, int n, size_t lo, size_t hi, uint64_t idle)
{
    for (int i = 0; i < n; i++)
        if (r[i].serial > idle && r[i].lo < hi && lo < r[i].hi)
            return true;
    return false;
}

static void busyClear(MGLBufferBusy *b)
{
    b->nuse = b->nwrite = 0;
    b->all_use = b->all_write = 0;
    b->edge.valid = false;
}

// the record this context may reason with, or NULL
static MGLBufferBusy *busyOf(GLMContext ctx, Buffer *ptr)
{
    MGLBufferBusy *b = ptr->data.busy;

    if (b == NULL || b->poisoned)
        return NULL;

    if (b->owner != busyId(ctx) || SHARED(context_count) > 1)
    {
        b->poisoned = true;
        return NULL;
    }

    // new storage (rename, orphan, reallocation): nothing recorded touches it
    if (b->storage != ptr->data.mtl_data)
    {
        busyClear(b);
        b->storage = ptr->data.mtl_data;
    }

    return b;
}

static MGLBufferBusy *busyStart(GLMContext ctx, Buffer *ptr, bool all_idle)
{
    MGLBufferBusy *b = (MGLBufferBusy *)calloc(1, sizeof *b);

    if (b == NULL)
        return NULL;

    b->owner = busyId(ctx);
    b->storage = ptr->data.mtl_data;

    // what was recorded before now was not tracked
    if (!all_idle)
    {
        b->all_use = ctx->gpu_epoch;
        b->all_write = ptr->data.gpu_written ? ctx->gpu_epoch : 0;
    }

    ptr->data.busy = b;
    SHARED(busy_buffers)++;
    return b;
}

static void busyFree(GLMContext ctx, Buffer *ptr)
{
    if (ptr->data.busy == NULL)
        return;

    free(ptr->data.busy);
    ptr->data.busy = NULL;
    SHARED(busy_buffers)--;
}

static bool busyForCPUWrite(GLMContext ctx, MGLBufferBusy *b, size_t lo, size_t hi)
{
    uint64_t idle = idleEpoch(ctx);

    return b->all_use > idle || busyHits(b->use, b->nuse, lo, hi, idle);
}

static bool busyGPUWrites(GLMContext ctx, MGLBufferBusy *b, size_t lo, size_t hi)
{
    uint64_t idle = idleEpoch(ctx);

    return b->all_write > idle || busyHits(b->write, b->nwrite, lo, hi, idle);
}

static bool wordIn(size_t w, size_t lo, size_t hi)
{
    return w < hi && lo < w + 4;
}

// records a GPU use of [lo, hi); hi == SIZE_MAX means to the end
static void busyUse(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi, bool writes, uint64_t serial)
{
    MGLBufferBusy *b;

    if (ptr == NULL || ptr->data.busy == NULL || (b = busyOf(ctx, ptr)) == NULL)
        return;

    if (hi > ptr->data.buffer_size)
        hi = ptr->data.buffer_size;

    if (lo >= hi)
        return;

    uint64_t idle = idleEpoch(ctx);

    busyAdd(b->use, &b->nuse, MGL_BUSY_USE_RANGES, lo, hi, serial, idle);

    if (writes)
    {
        busyAdd(b->write, &b->nwrite, MGL_BUSY_WRITE_RANGES, lo, hi, serial, idle);

        // a shader write may land on the newest blit's end words after it
        if (b->edge.valid && (wordIn(b->edge.first_off, lo, hi) || wordIn(b->edge.last_off, lo, hi)))
            b->edge.valid = false;
    }
}

static void busyUseAll(GLMContext ctx, Buffer *ptr, bool writes, uint64_t serial)
{
    busyUse(ctx, ptr, 0, SIZE_MAX, writes, serial);
}
```

`busyUseAll` is written as a full range on purpose, not through `all_use`. The `all_*` fields exist only for start-up.

**Eligibility for the direct path** (also put it in this block):

```c
// storage the CPU may write under pending GPU work it does not touch
static bool busyDirectOK(Buffer *ptr)
{
    return !(ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_MAP_PERSISTENT_BIT)) && !ptr->mapped &&
           !ptr->data.texture_copied && !ptr->data.bindless && !hasConvertedCopies(ptr);
}
```

### Edge bytes and the staged write

```c
// the bytes [a, b) (at most 3, inside one word) as the GPU will hold them
// when a blit recorded now runs; false when that is not known
static bool edgeBytes(GLMContext ctx, Buffer *ptr, MGLBufferBusy *b, size_t a, size_t e, uint8_t *out)
{
    if (a == e)
        return true;

    if (!busyGPUWrites(ctx, b, a, e))
    {
        memcpy(out, (const uint8_t *)ptr->data.buffer_data + a, e - a);
        return true;
    }

    size_t w = a & ~(size_t)3;

    // the newest staged blit writes this whole word, so its bytes are what
    // the word holds after every GPU write recorded so far
    if (b->edge.valid && b->edge.serial > idleEpoch(ctx))
    {
        if (w == b->edge.last_off)
        {
            memcpy(out, b->edge.last + (a - w), e - a);
            return true;
        }
        if (w == b->edge.first_off)
        {
            memcpy(out, b->edge.first + (a - w), e - a);
            return true;
        }
    }

    return false;
}

// The write done by a blit ordered after the work recorded so far, widened to
// whole words when needed. True when the blit was recorded.
static bool stageWrite(GLMContext ctx, Buffer *ptr, MGLBufferBusy *b, size_t lo, size_t hi, const void *data)
{
    if (b == NULL && ptr->data.busy == NULL && busyDirectOK(ptr) && SHARED(context_count) <= 1)
        b = busyStart(ctx, ptr, false);

    size_t alo = lo & ~(size_t)3, ahi = (hi + 3) & ~(size_t)3;
    const uint8_t *src = (const uint8_t *)data;
    uint8_t *wide = NULL;

    if (alo != lo || ahi != hi)
    {
        if (b == NULL || ahi > ptr->data.buffer_size || (wide = (uint8_t *)malloc(ahi - alo)) == NULL)
            return false;

        if (!edgeBytes(ctx, ptr, b, alo, lo, wide) || !edgeBytes(ctx, ptr, b, hi, ahi, wide + (hi - alo)))
        {
            free(wide);
            return false;
        }

        memcpy(wide + (lo - alo), data, hi - lo);
        src = wide;
    }

    bool ok = ctx->mtl_funcs.mtlStageBufferWrite(ctx, ptr, alo, ahi - alo, src);

    if (ok && b)
    {
        uint64_t serial = ctx->gpu_epoch;       // after the blit was recorded
        uint64_t idle = idleEpoch(ctx);

        busyAdd(b->use, &b->nuse, MGL_BUSY_USE_RANGES, alo, ahi, serial, idle);
        busyAdd(b->write, &b->nwrite, MGL_BUSY_WRITE_RANGES, alo, ahi, serial, idle);

        b->edge.valid = true;
        b->edge.serial = serial;
        b->edge.first_off = alo;
        b->edge.last_off = ahi - 4;
        memcpy(b->edge.first, src, 4);
        memcpy(b->edge.last, src + (ahi - alo) - 4, 4);
    }

    free(wide);
    return ok;
}
```

### `prepareCPUWrite` — replace the whole function

The current function begins `static bool prepareCPUWrite(GLMContext ctx, Buffer *ptr, GLintptr offset, GLsizeiptr size, const void *data)` and ends `ptr->data.write_epoch = ctx->gpu_epoch; return false; }`. Replace it with:

```c
// Makes a CPU write safe while the GPU may still use the buffer. Given the
// bytes, it may do the write itself on the GPU and return true.
static bool prepareCPUWrite(GLMContext ctx, Buffer *ptr, GLintptr offset, GLsizeiptr size, const void *data)
{
    // reads recorded earlier land first, so this write comes after them
    mglBufferFinishReads(ctx, ptr);

    ptr->data.version++;

    if (ptr->data.mtl_data && ptr->data.write_epoch != ctx->gpu_epoch && ctx->idle_epoch != ctx->gpu_epoch)
    {
        // a buffer texture views the Metal buffer it was made from, so that
        // one cannot be swapped for another, but the GPU can still write it
        bool unshared = !(ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_MAP_PERSISTENT_BIT)) && !ptr->mapped;
        bool own_memory = unshared && !ptr->data.texture_view;
        bool whole = offset == 0 && size >= ptr->size;
        size_t lo = (size_t)offset, hi = (size_t)offset + (size_t)size;
        // a mapping passes size 0 and is then written anywhere: never direct
        MGLBufferBusy *busy = size > 0 && busyDirectOK(ptr) ? busyOf(ctx, ptr) : NULL;

        // no recorded work that is still pending reads or writes these
        // bytes, so they can change under it; the storage stays shared, so
        // write_epoch keeps its old value
        if (busy && !busyForCPUWrite(ctx, busy, lo, hi))
        {
            ctx->stats.direct_buffer_writes++;
            return false;
        }

        if (own_memory && whole)
            ctx->mtl_funcs.mtlRenameBuffer(ctx, ptr, false);
        else if (own_memory && !ptr->data.gpu_written && ptr->data.buffer_size <= MGL_RENAME_LIMIT)
            ctx->mtl_funcs.mtlRenameBuffer(ctx, ptr, true);
        // buffers under 4 KB are sent with setBytes from the CPU copy, so only
        // larger ones can take the write on the GPU
        // attribute conversion reads the CPU copy, which a GPU write leaves behind
        // nor one whose texture is a copy made from the CPU's bytes
        else if (unshared && !ptr->data.texture_copied && data && ptr->size >= 4096 && !hasConvertedCopies(ptr) &&
                 stageWrite(ctx, ptr, busy, lo, hi, data))
        {
            // the CPU copy is behind until the GPU has done it, and write_epoch
            // stays old so later writes queue behind it too
            ptr->data.gpu_written = true;
            ctx->stats.staged_buffer_writes++;
            return true;
        }
        else
        {
            ctx->mtl_funcs.mtlFlush(ctx, true);

            // all work is done: from here on the ranges are exact
            if (ptr->data.busy == NULL && data && size > 0 && unshared && ptr->size >= 4096 &&
                busyDirectOK(ptr) && SHARED(context_count) <= 1)
                busyStart(ctx, ptr, true);
        }
    }

    ptr->data.write_epoch = ctx->gpu_epoch;
    return false;
}
```

Notes:
- The rename / staged / wait chain is today's, in today's order. The only changes are:
  - the direct check in front of it;
  - `stageWrite` instead of the direct `mtlStageBufferWrite` call;
  - the counter;
  - tracking start after the wait.
- In the wait branch, `ptr->data.busy` may already exist (a tracked write whose edges were unknown). It needs no change, because after the wait everything prunes away.

### CPU reads

Replace `prepareCPURead`:

```c
// a CPU read of [lo, hi), which the GPU may still be writing
static void prepareCPUReadRange(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    mglBufferFinishReads(ctx, ptr);

    if (!(ptr->data.mtl_data && ptr->data.gpu_written && ctx->idle_epoch != ctx->gpu_epoch))
        return;

    MGLBufferBusy *busy = busyOf(ctx, ptr);

    // CPU writes are in the CPU copy already, unless they were staged, and
    // staged writes are recorded as GPU writes like shader ones
    if (busy && lo < hi && !busyGPUWrites(ctx, busy, lo, hi))
        return;

    ctx->mtl_funcs.mtlFlush(ctx, true);
}

static void prepareCPURead(GLMContext ctx, Buffer *ptr)
{
    prepareCPUReadRange(ctx, ptr, 0, ptr->data.buffer_size);
}
```

Use the range form at exactly three places:
- `copyBufferSubData`: replace `prepareCPURead(ctx, src_buf);` with `prepareCPUReadRange(ctx, src_buf, (size_t)readOffset, (size_t)readOffset + (size_t)size);`. Leave the following `prepareCPUWrite(ctx, dst_buf, writeOffset, size, NULL);` as it is. It now takes the direct path when the destination is tracked and the range is free.
- `mglGetBufferSubData` and `mglGetNamedBufferSubData`: each has `waitForGPUWrites(ctx, ptr);` just before `memcpy(data, ...)`. Replace it with `prepareCPUReadRange(ctx, ptr, (size_t)offset, (size_t)offset + (size_t)size);`.

`waitForGPUWrites` itself, the map paths and `mglBufferCPUData` keep the whole-buffer form.

### Freeing

In `mglReleaseBufferStorage` (or in S0's `releaseBufferDerived`, if S0 has landed), add `busyFree(ctx, ptr);` as the **first** statement of `mglReleaseBufferStorage`. Do not add it to `releaseBufferDerived`: an S0 orphan keeps the record, and `busyOf` resets it because `storage` changed.

Then `grep -n "free(ptr)\|free(buf)\|deleteBuffer" src/buffers.c` to find the delete path. Make sure every way a `Buffer` is destroyed runs `mglReleaseBufferStorage` or `busyFree` first. If one does not, add `busyFree`.

## `src/buffers.c` — recording uses (the scan)

Put these after `stageWrite`. They read the GL state the draw just used. Every binding point a shader, the vertex fetch, the index fetch or the indirect fetch can reach is visited, **whether or not the current program uses it**.

```c
static void noteBase(GLMContext ctx, const BufferBaseTarget *t, bool writes, uint64_t serial)
{
    Buffer *buf = t->buf;

    if (buf == NULL || buf->data.busy == NULL)
        return;

    if (t->whole)
        busyUseAll(ctx, buf, writes, serial);
    else
        busyUse(ctx, buf, (size_t)t->offset, (size_t)t->offset + (size_t)t->size, writes, serial);
}

static void noteTexelBuffer(GLMContext ctx, Texture *tex, bool writes, uint64_t serial)
{
    Buffer *buf = NULL;
    GLintptr off = 0;
    GLsizeiptr size = 0;

    if (tex == NULL || tex->target != GL_TEXTURE_BUFFER ||
        !mglBufferTextureSource(ctx, tex, &buf, &off, &size) || buf == NULL || buf->data.busy == NULL)
        return;

    busyUse(ctx, buf, (size_t)off, (size_t)off + (size_t)size, writes, serial);
}

// uniform and storage blocks, atomic counters, buffer textures and image
// buffers: what any shader stage can reach
static void noteShaderBindings(GLMContext ctx, uint64_t serial, bool draw)
{
    for (int i = 0; i < MAX_UNIFORM_BUFFER_BINDINGS; i++)
        noteBase(ctx, &STATE(buffer_base[_UNIFORM_BUFFER]).buffers[i], false, serial);
    // whether a shader writes a storage block is not known here
    for (int i = 0; i < MAX_SHADER_STORAGE_BUFFER_BINDINGS; i++)
        noteBase(ctx, &STATE(buffer_base[_SHADER_STORAGE_BUFFER]).buffers[i], true, serial);
    for (int i = 0; i < MAX_ATOMIC_COUNTER_BUFFER_BINDINGS; i++)
        noteBase(ctx, &STATE(buffer_base[_ATOMIC_COUNTER_BUFFER]).buffers[i], true, serial);

    for (int u = 0; u < TEXTURE_UNITS; u++)
    {
        noteTexelBuffer(ctx, STATE(texture_units[u].textures[_TEXTURE_BUFFER_TARGET]), false, serial);
        noteTexelBuffer(ctx, STATE(image_units[u].tex), true, serial);
    }

    if (draw)
    {
        TransformFeedback *tf = STATE(transform_feedback);

        if (tf && tf->active)
        {
            for (int i = 0; i < MAX_TF_BUFFERS; i++)
                if (tf->buffers[i].buf && tf->buffers[i].buf->data.busy)
                    busyUseAll(ctx, tf->buffers[i].buf, true, serial);
            for (int i = 0; i < MAX_TRANSFORM_FEEDBACK_BUFFERS; i++)
                noteBase(ctx, &STATE(buffer_base[_TRANSFORM_FEEDBACK_BUFFER]).buffers[i], true, serial);
        }
    }
}
```

Before relying on these names, check:
- `STATE(buffer_base[...]).buffers[i]` is the right spelling: `buffer_base` is an array of `BufferBase`, whose field is `buffers`.
- `BufferBaseTarget.buf` is cleared when a buffer is deleted (see `GPU_TEST(ssbo, deleting_a_bound_range_clears_it)`).
- `ImageUnit.tex` is the `Texture *` that `glBindImageTexture` stored.

If any of them is different, adapt the code but keep the coverage.

**The plain-draw test**: whether the vertex, index and indirect fetches are what the GL draw says.

```c
static bool drawIsPlain(GLMContext ctx, GLenum mode)
{
    Program *p = STATE(program);
    TransformFeedback *tf = STATE(transform_feedback);

    if (p == NULL || mglProgramHasGeometry(p) || p->tess.active || (tf && tf->active))
        return false;
    if (primitive_mode_needs_expand(mode) || STATE(var.polygon_mode) != GL_FILL)
        return false;

    switch (mode)
    {
        case GL_POINTS: case GL_TRIANGLES: case GL_TRIANGLE_STRIP:
            return true;
        case GL_LINES: case GL_LINE_STRIP:
            return STATE(var.line_width) <= 1.0f;
    }
    return false;
}
```

- Needs `#include "primitive_expand.h"` in `buffers.c`.
- `mglProgramHasGeometry` is a `static inline` in `glm_context.h`.
- `p->tess.active` is what `drawRunsStages` in `MGLRenderer.m` reads.
- A program pipeline with no `STATE(program)` counts as not plain.

**Vertex attribute bytes:**

```c
// bytes one element of an attribute occupies; 0 when not known
static size_t attribBytes(const VertexAttrib *a)
{
    size_t comps, each;

    switch (a->type)
    {
        case GL_INT_2_10_10_10_REV: case GL_UNSIGNED_INT_2_10_10_10_REV:
        case GL_UNSIGNED_INT_10F_11F_11F_REV:
            return 4;
    }

    comps = a->size == GL_BGRA ? 4 : a->size;
    if (comps < 1 || comps > 4)
        return 0;

    switch (a->type)
    {
        case GL_BYTE: case GL_UNSIGNED_BYTE: each = 1; break;
        case GL_SHORT: case GL_UNSIGNED_SHORT: case GL_HALF_FLOAT: each = 2; break;
        case GL_INT: case GL_UNSIGNED_INT: case GL_FLOAT: case GL_FIXED: each = 4; break;
        case GL_DOUBLE: each = 8; break;
        default: return 0;
    }
    return comps * each;
}
```

**Commands the CPU may read** for an indirect draw: those the GPU will read are the CPU copy only if no pending GPU write covers them.

```c
#define MGL_BUSY_MAX_COMMANDS 4096

static bool commandsOnCPU(GLMContext ctx, Buffer *ind, size_t lo, size_t hi)
{
    MGLBufferBusy *b;

    if (ind == NULL || ind->data.buffer_data == 0 || hi > ind->data.buffer_size)
        return false;
    if ((b = busyOf(ctx, ind)) != NULL)
        return !busyGPUWrites(ctx, b, lo, hi);
    return !ind->data.gpu_written || idleEpoch(ctx) == ctx->gpu_epoch;
}
```

**The draw hook:**

```c
void mglBusyNoteDraw(GLMContext ctx, const MGLDrawUse *u)
{
    if (ctx->state.share == NULL || SHARED(busy_buffers) == 0)
        return;

    uint64_t serial = ctx->gpu_epoch;
    VertexArray *vao = STATE(vao);
    Buffer *ind = STATE(buffers[_DRAW_INDIRECT_BUFFER]);
    bool plain = !u->opaque && !u->multi && drawIsPlain(ctx, u->mode);
    size_t isz = u->index_type == GL_UNSIGNED_BYTE ? 1 : u->index_type == GL_UNSIGNED_SHORT ? 2 :
                 u->index_type == GL_UNSIGNED_INT ? 4 : 0;
    size_t cmd_size = u->index_type ? sizeof(DrawElementsIndirectCommand) : sizeof(DrawArraysIndirectCommand);
    size_t step = u->stride ? (size_t)u->stride : cmd_size;
    size_t clo = u->indirect_offset, chi = 0;
    bool cmds = false;

    // Whether the CPU holds the commands is a question about writes recorded
    // by EARLIER work, so ask it before this draw records anything. This
    // draw's own shader writes cannot change the commands it fetches (GL
    // reads them at the draw; a same-draw write to them is undefined), and
    // once its storage ranges are recorded, the hull merging of a full write
    // set can cover these commands. (Found in implementation: in
    // stream_submit, palette SSBO ranges merged over the command bytes, the
    // instance binding fell back to the whole tail, and from then on every
    // write staged.)
    if (u->indirect && u->drawcount > 0)
    {
        chi = clo + (size_t)(u->drawcount - 1) * step + cmd_size;
        cmds = plain && u->drawcount <= MGL_BUSY_MAX_COMMANDS && commandsOnCPU(ctx, ind, clo, chi);
    }

    noteShaderBindings(ctx, serial, true);

    // the commands themselves
    if (u->indirect && u->drawcount > 0)
    {
        if (ind && ind->data.busy)
            busyUse(ctx, ind, clo, chi, false, serial);
    }
    else if (u->opaque && ind && ind->data.busy)
        busyUseAll(ctx, ind, false, serial);

    if (vao == NULL)
        return;

    // indices
    Buffer *eb = vao->element_array.buffer;

    if (eb && eb->data.busy && (u->index_type || u->opaque))
    {
        if (!plain || isz == 0 || (u->indirect && !cmds))
            busyUseAll(ctx, eb, false, serial);
        else if (!u->indirect)
            busyUse(ctx, eb, u->indices, u->indices + (size_t)u->count * isz, false, serial);
        else
        {
            size_t lo = SIZE_MAX, hi = 0;

            for (GLsizei i = 0; i < u->drawcount; i++)
            {
                DrawElementsIndirectCommand c;

                memcpy(&c, (const uint8_t *)ind->data.buffer_data + clo + (size_t)i * step, sizeof c);
                if (c.count == 0 || c.instanceCount == 0)
                    continue;
                if ((size_t)c.first * isz < lo) lo = (size_t)c.first * isz;
                if (((size_t)c.first + c.count) * isz > hi) hi = ((size_t)c.first + c.count) * isz;
            }
            busyUse(ctx, eb, lo, hi, false, serial);
        }
    }

    // vertex buffers
    for (GLuint b = 0; b < MAX_BINDABLE_BUFFERS; b++)
    {
        const BufferBinding *bind = &vao->bindings[b];
        Buffer *buf = bind->buffer;
        size_t ext = 0;
        bool known = true, used = false;

        if (buf == NULL || buf->data.busy == NULL)
            continue;

        for (int i = 0; i < MAX_ATTRIBS; i++)
        {
            const VertexAttrib *a = &vao->attrib[i];
            size_t n;

            if (!(vao->enabled_attribs & (1u << i)) || a->buffer_bindingindex != b)
                continue;
            used = true;
            if ((n = attribBytes(a)) == 0)
                known = false;
            else if ((size_t)a->relativeoffset + n > ext)
                ext = (size_t)a->relativeoffset + n;
        }

        if (!used && !u->opaque)
            continue;                       // nothing fetches from it

        size_t off = (size_t)bind->offset, stride = (size_t)bind->stride;
        size_t d = bind->divisor;

        if (!plain || !known)
        {
            busyUse(ctx, buf, off, SIZE_MAX, false, serial);
            continue;
        }

        // elements [e0, e1) of this binding
        size_t e0 = SIZE_MAX, e1 = 0;

        if (d == 0 && u->index_type)
        {
            // the index values decide: everything from the binding on
            busyUse(ctx, buf, off, SIZE_MAX, false, serial);
            continue;
        }
        else if (!u->indirect)
        {
            if (d == 0)
            {
                if (u->count > 0) { e0 = (size_t)u->first; e1 = (size_t)u->first + (size_t)u->count; }
            }
            else if (u->instancecount > 0)
            {
                e0 = u->baseinstance / d;
                e1 = (size_t)u->baseinstance + ((size_t)u->instancecount + d - 1) / d;
            }
        }
        else if (!cmds)
        {
            busyUse(ctx, buf, off, SIZE_MAX, false, serial);
            continue;
        }
        else
        {
            for (GLsizei i = 0; i < u->drawcount; i++)
            {
                const uint8_t *at = (const uint8_t *)ind->data.buffer_data + clo + (size_t)i * step;
                GLuint count, ic, first, bi;

                if (u->index_type)
                {
                    DrawElementsIndirectCommand c;
                    memcpy(&c, at, sizeof c);
                    count = c.count; ic = c.instanceCount; first = c.first; bi = c.baseInstance;
                }
                else
                {
                    DrawArraysIndirectCommand c;
                    memcpy(&c, at, sizeof c);
                    count = c.count; ic = c.instanceCount; first = c.first; bi = c.baseInstance;
                }

                if (count == 0 || ic == 0)
                    continue;

                size_t lo = d == 0 ? first : bi / d;
                size_t hi = d == 0 ? (size_t)first + count : (size_t)bi + ((size_t)ic + d - 1) / d;

                if (lo < e0) e0 = lo;
                if (hi > e1) e1 = hi;
            }
        }

        if (e0 < e1)
            busyUse(ctx, buf, off + e0 * stride, off + (e1 - 1) * stride + ext, false, serial);
    }
}

void mglBusyNoteDispatch(GLMContext ctx, bool indirect, GLintptr offset)
{
    if (ctx->state.share == NULL || SHARED(busy_buffers) == 0)
        return;

    uint64_t serial = ctx->gpu_epoch;
    Buffer *ind = STATE(buffers[_DISPATCH_INDIRECT_BUFFER]);

    noteShaderBindings(ctx, serial, false);

    if (indirect && ind && ind->data.busy)
        busyUse(ctx, ind, (size_t)offset, (size_t)offset + 3 * sizeof(GLuint), false, serial);
}
```

Why these ranges are what can be read (GL 4.6 core):
- **Instanced elements.** §10.5 gives an instanced attribute's element as `floor(instance / divisor) + baseinstance`. Some backends compute `floor((baseinstance + instance) / divisor)` instead, so the range is the union of both: from `baseinstance / d` to `baseinstance + ceil(instancecount / d)`.
- **Per-vertex, indexed.** The vertex range depends on the index values, which are not read here, so the range is `[binding offset, end)`. This also covers robust access (§10.3.7: out-of-range indices read zero, never outside the buffer).
- **Bytes per element.** Each element occupies `[off + e*stride + relativeoffset, + attribBytes)`. With stride 0, every vertex reads element 0.
- **UBO/SSBO ranges.** A shader reads outside its bound range only through out-of-bounds access, which is undefined without robust access (§11.1.3.12). With robust access it "may return values from anywhere within the buffer object", which a changed byte also satisfies.
- **Buffer textures.** The Metal view covers exactly `[off, off + size)`. `glTexBufferRange` drops the old view (`texture_buffer.c`, "Release any previous Metal buffer texture"), so the view a draw uses always matches `mglBufferTextureSource` at that draw.

## Call sites

Every call goes **immediately after** the Metal call, inside the same branch, so a draw skipped by an early return records nothing (it encoded nothing).

`src/draw_buffers.c`. For each of the 18 `ctx->mtl_funcs.mtlDraw*` / `mtlMultiDraw*` calls, add the hook. Fields not listed are 0 / false, with `.instancecount = 1` unless given:

| function | after | `MGLDrawUse` |
|---|---|---|
| `mglDrawArrays` | `mtlDrawArrays(ctx, mode, first, count);` | `.mode=mode, .first=first, .count=count, .instancecount=1` |
| `mglDrawElements` | `mtlDrawElements(...)` | `.mode, .index_type=type, .count, .indices=(uintptr_t)indices, .instancecount=1` |
| `mglDrawRangeElements` | `mtlDrawRangeElements(...)` | as `mglDrawElements` |
| `mglDrawArraysInstanced` | | `.first, .count, .instancecount=instancecount` |
| `mglDrawElementsInstanced` | | `.index_type, .count, .indices, .instancecount` |
| `mglDrawElementsBaseVertex` | | as `mglDrawElements` |
| `mglDrawRangeElementsBaseVertex` | | as `mglDrawElements` |
| `mglDrawElementsInstancedBaseVertex` | | as `mglDrawElementsInstanced` |
| `mglDrawArraysIndirect` | | `.indirect=true, .indirect_offset=(uintptr_t)indirect, .drawcount=1` |
| `mglDrawElementsIndirect` | | `.index_type=type, .indirect=true, .indirect_offset, .drawcount=1` |
| `mglDrawArraysInstancedBaseInstance` | | `.first, .count, .instancecount, .baseinstance` |
| `mglDrawElementsInstancedBaseInstance` | | `.index_type, .count, .indices, .instancecount, .baseinstance` |
| `mglDrawElementsInstancedBaseVertexBaseInstance` | | same |
| `mglMultiDrawArrays` | | `.multi=true, .instancecount=1` |
| `mglMultiDrawElements` | | `.multi=true, .index_type=type, .instancecount=1` |
| `mglMultiDrawElementsBaseVertex` | | same |
| `mglMultiDrawArraysIndirect` | | `.indirect=true, .indirect_offset, .drawcount, .stride` |
| `mglMultiDrawElementsIndirect` | | `.index_type=type, .indirect=true, .indirect_offset, .drawcount, .stride` |

- Form: `mglBusyNoteDraw(ctx, &(MGLDrawUse){ .mode = mode, ... });`
- The `*IndirectCount` entry points go through `mglMultiDraw*Indirect` and need nothing of their own.
- Client-side indices: `beginClientIndices` stages them into `ctx->state.client_indices`. Place the hook right after the Metal call wherever that lands relative to `endClientIndices`. Either way the app's element buffer is not read, and a range computed from a client pointer clamps to nothing or to the tail, both of which are safe.

Other files:
- `src/compute.c`: after `ctx->mtl_funcs.mtlDispatchCompute(ctx, num_groups_x, num_groups_y, num_groups_z);` add `mglBusyNoteDispatch(ctx, false, 0);`. After `ctx->mtl_funcs.mtlDispatchComputeIndirect(ctx, indirect);` add `mglBusyNoteDispatch(ctx, true, indirect);`.
- `src/mesh_shader.c`: after each of the 5 `ctx->mtl_funcs.mtlDrawMeshTasks(...)` add `mglBusyNoteDraw(ctx, &(MGLDrawUse){ .opaque = true });`.
- `src/transform_feedback.c`: after `ctx->mtl_funcs.mtlDrawArraysInstanced(ctx, mode, 0, count, instancecount);` add `mglBusyNoteDraw(ctx, &(MGLDrawUse){ .mode = mode, .opaque = true });`.
- Then run `grep -n "mtl_funcs\.mtl[A-Za-z]*Draw\|mtl_funcs\.mtlDispatch" src/*.c`. **Every** hit must be followed by a hook. A hit not listed here: hook it with `.opaque = true` and report it.
- `src/bindless.c`, `makeResident`, when `resident` becomes true for a texture handle whose texture has `target == GL_TEXTURE_BUFFER`: look up its buffer with `mglBufferTextureSource(ctx, tex, &buf, &off, &size)` and set `buf->data.bindless = GL_TRUE`. If `buf->data.busy`, also set `buf->data.busy->poisoned = true`. Find the `Texture *` from the handle record the same way the function already validates it. If the record does not lead to a texture, **stop and report**.

### Non-draw GPU uses of a GL buffer's `MTLBuffer` (audited)

These do not need hooks:
- `stageBufferWrite:` records itself (above).
- Pixel pack and unpack, `glReadPixels` into a PBO, `glGetTexImage` into a PBO, query-buffer results, `glClearBuffer*Data`, `glCopyBufferSubData` and `mtlBufferSubData` all read or write `buffer_data` on the CPU. Deferred PBO reads land through `mglBufferFinishReads`, on the CPU.
- Buffer textures are views (recorded at draws) or `texture_copied` copies (excluded).
- Geometry and tessellation emulation record through their draw, as not plain. The geometry batch is flushed at the top of `flushCommandBuffer:`, before the commit, so its serial is still covered.
- `MGLInterop.m` exports textures and the command buffer, not buffers.

**Audit step:** `grep -n "data\.mtl_data" src/*.m src/*.c`. For each use, confirm it is one of:
- creation;
- a draw or dispatch binding reached from a hooked entry point;
- the blit in `stageBufferWrite:`;
- `mtlMapUnmapBuffer` / `mtlBufferSubData` (CPU).

Any other GPU use: **stop and report**.

## Must still hold

1. **Earlier draws see old bytes.** A write that overlaps any byte a pending draw or dispatch may read or write is staged (aligned or widened) or waits. It is never `memcpy`'d. The tests below fail if that is broken.
2. **Later draws see new bytes.**
   - Direct writes land in shared storage before the next commit.
   - Staged writes are blits ordered before later encoders, as today.
   - Leave `mglBufferSubData`'s `ptr->data.dirty_bits |= DIRTY_BUFFER_DATA; ctx->state.dirty_bits |= DIRTY_BUFFER;` alone. Inline (setBytes) copies of small buffers depend on it.
3. **Reads see every earlier command.** `glGetBufferSubData`, `glCopyBufferSubData` and `glMapBuffer*(READ)` wait whenever a pending GPU write (staged blit, SSBO, atomic, image, XFB, or whole-buffer at start-up) overlaps what they read.
4. **No direct write in these cases:**
   - client storage, persistent, or mapped;
   - `texture_copied`, converted attribute copies, or `bindless`;
   - poisoned records, or `context_count > 1`;
   - `size == 0`;
   - a record whose `owner` is another context.
5. **`write_epoch` stays old on the direct and staged paths.** It is set only on the rename / wait / idle path, as today.
6. **Storage changes reset the record.** Rename, S0 orphan, `glBufferData` (`busyFree` in `mglReleaseBufferStorage`): no stale range survives onto new storage, and no range is lost from storage still in use.
7. **Serial after the Metal call.** Never read `gpu_epoch` for a record before the Metal draw, dispatch or blit call has returned.
8. **No `gpu_written` semantics change.** It is still set by the staged path, by buffer textures and by XFB, and is still read by `primitive_expand.c`, the rename rule and `prepareCPURead`.
9. **No cost without tracked buffers.** With `SHARED(busy_buffers) == 0`, the hooks cost one load and one branch.

## GL conformance risks

| Rule | Risk | How the design avoids it |
|---|---|---|
| §2.1/§5.3: commands take effect in order; a `BufferSubData` after a draw must not change what that draw sees | a range computed too small lets a direct write reach bytes the pending draw reads | every binding point visited whether used or not; per-vertex indexed reads → whole tail; non-plain draws (GS, tess, XFB, expanded modes, polygon/line emulation, multi, mesh, DrawTransformFeedback) → whole tail/buffer; unknown attribute types → whole tail; indirect commands are read only when the CPU copy is current; instanced range is the union of both base-instance formulas |
| §6 (buffer objects): `GetBufferSubData`/`CopyBufferSubData`/`MapBufferRange(READ)` return the results of all earlier commands | skipping a wait while the GPU still writes the bytes | GPU writes from staged blits, SSBO, atomic, image units, XFB and pre-tracking work (`all_write`) are all recorded as writes; any overlap waits |
| §6: writes after a pending GPU write must land after it | a direct write followed by an older, pending blit to the same bytes would be undone | staged blits are in the use set, so an overlapping write is staged behind them; widened blits write neighbour bytes only with the value the GPU will hold (`edgeBytes`) or the write waits |
| §11.1.3.12 / §10.3.7 robust access | an out-of-range read may observe a changed byte | permitted: out-of-range reads are undefined, or "any value within the buffer object" |
| §4.1 sync objects, §5.3 shared contexts | another context's draws are not recorded | any second context poisons the record (direct path off for good); `context_count > 1` disables it |
| persistent / coherent maps (§6.2) | the app writes through the pointer at any time | excluded by `busyDirectOK`; mapping passes `size 0`, which never takes the direct path |
| bindless handles (ARB_bindless_texture) | a resident buffer texture is readable by every draw without a binding | `bindless` flag excludes the buffer; the record is poisoned |
| memory model (MSL follows C++: distinct bytes are distinct memory locations) | a GPU store or cache write-back clobbering a neighbouring CPU-written byte | relies on byte-granular stores and dirty-byte write-back on Apple GPUs, which Metal's shared storage mode already assumes for disjoint CPU/GPU access. Tested by the SSBO-adjacent test. If it ever fails, widen recorded *shader* write ranges to 64 B (not staged blits) |
| completion ordering | `idle_epoch` advanced by a later command buffer before an earlier one finishes | unchanged assumption of today's code (single queue, in-order completion) |

## Living with S0

- S0's orphan path sets `write_epoch`, `gpu_written = false` and new `mtl_data`. `busyOf` resets the record on the `storage` mismatch.
- S0's `releaseBufferDerived` must **not** free the record.
- If S0 has turned `mglReleaseBufferStorage` into `releaseBufferDerived(ctx, ptr);` + rest, put `busyFree(ctx, ptr);` before that call.
- S0 says it stops if `write_epoch`/`gpu_written` were replaced. This spec keeps both.

## Tests (existing files only — never a new test file)

Each test that needs a tracked buffer uses a **1 MiB** buffer from `glBufferStorage(..., GL_DYNAMIC_STORAGE_BIT)`. Over 256 KiB, a partial write after a draw is staged rather than renamed. Each such file gets its own `static` helper, `primeTracking(GLenum target)`:
1. one `glDrawArrays` of whatever the test has bound;
2. `glBufferSubData(target, (1 << 20) - 16, 16, junk)`;
3. `CHECK_EQ_UINT(staged + 1)`, using `MGL_STAT_STAGED_BUFFER_WRITES` read with `MGLget(NULL, ...)` (as `stat()` in `test_perf.c`; copy that helper);
4. `glFinish()`.

After that the ranges are exact. Pixel checks use `mgl_read_rgba8` / `mgl_pixel_at` (copy `pixel()` from `test_perf.c`). Draw the "before" draw into the left half (`glViewport(0, 0, W/2, H)`) and the "after" draw into the right half. **Never** call `glFinish` between the first draw and the overlapping write.

Each adversarial test has the same shape:
- `D1` reads range R.
- A write overlapping R must stage (staged +1, direct +0).
- A write to bytes exactly adjacent to R (`[R.hi, …)` and `[…, R.lo)`) must go direct (direct +1 each, staged +0).
- `D2` reads R.
- `D1`'s half shows OLD and `D2`'s half shows NEW.

A too-optimistic implementation fails the pixel checks; a too-pessimistic one fails the counters.

1. `tests/gpu/test_buffer_uniform.c`:
   - **`GPU_TEST(buffer, a_uniform_range_a_draw_still_reads_is_written_after_it)`**
     - UBO range `[256, 272)` holds red; FS reads `vec4 colour`.
     - Writes, in order:
       - `[256, 272)` green: staged;
       - `[272, 288)`: direct;
       - `[240, 256)`: direct;
       - `[268, 272)` (alpha only, 1.0): staged.
     - Left red, right green.
   - **`GPU_TEST(buffer, a_copy_sees_a_staged_write_and_skips_the_wait_when_none_is_pending)`**
     - After `D1` (UBO `[256, 272)`), write `[256, 272)` (staged). `glCopyBufferSubData` `[256, 272)` → a second 1 KiB buffer. Read it back: the new bytes, and `MGL_STAT_GPU_WAITS` +1 is allowed.
     - Then `glFinish`, draw `D1` again, write `[1024, 1040)` (direct), and copy `[1024, 1040)` out. The new bytes, with `MGL_STAT_GPU_WAITS` +0.
2. `tests/gpu/test_ssbo.c`:
   - **`GPU_TEST(ssbo, a_storage_range_a_draw_still_reads_is_written_after_it)`**
     - Same shape as the UBO test, with `layout(std430, binding = 0) readonly buffer B { vec4 colour; }` bound by `glBindBufferRange` at an offset that is a multiple of `GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT`.
     - Also: `glGetBufferSubData` of the 16 bytes right after the range waits +0. The SSBO range is a GPU write, but the adjacent bytes are not.
   - **`GPU_TEST(ssbo, a_read_of_bytes_a_dispatch_writes_waits_for_it)`**
     - A compute shader writes 4 `uint`s into an SSBO range `[R, R+16)` of the tracked buffer.
     - Immediately (no `glFinish`) `glGetBufferSubData(R + 16, 16)`: old bytes; waits +0. Do this read first: after a wait everything is idle, and a +0 would prove nothing.
     - Then `glGetBufferSubData(R, 16)`: the compute's values; waits +1.
   - **`GPU_TEST(ssbo, an_unaligned_write_next_to_a_dispatch_write_waits)`**
     - The compute writes `[R, R+16)`; then `glBufferSubData(R + 1, 2, …)`.
     - The neighbour bytes are pending shader writes, so waits +1.
     - After `glFinish`, read back: byte `R` and `R+3` are the compute's, `R+1..R+2` the CPU's.
3. `tests/gpu/test_buffer_texture.c`:
   - **`GPU_TEST(buffer_texture, a_range_a_draw_still_reads_is_written_after_it)`**
     - `glTexBufferRange(GL_RGBA32F, buf, 4096, 16)`. `D1` = red, then write green into `[4096, 4112)`: staged.
     - `[4112, 4128)` and `[4080, 4096)`: direct.
     - Left red, right green.
   - **`GPU_TEST(buffer_texture, a_ring_that_wraps_onto_ranges_still_read_keeps_each_draw_s_bytes)`**
     - A logical ring of 8 KiB inside the buffer.
     - 40 submits, each: write 256 B (one RGBA32F texel of colour k, the rest padding) at the ring head; `glTexBufferRange(…, head, 256)`; draw into tile k of a 8×5 grid of viewports.
     - Without any `glFinish`, submits 33–40 wrap onto ranges submits 1–8 read.
     - Counters: staged ≥ 8, direct ≥ 31, waits 0.
     - Every tile shows its own colour.
   - **`GPU_TEST(buffer_texture, unaligned_writes_beside_and_into_a_busy_range)`**
     - GL_R8 range `[8192, 8256)`. FS outputs `texelFetch` at a uniform index.
     - `D1` reads index 5.
     - `glBufferSubData(8300, 3)`: outside the range, so direct.
     - Writes in this order, all inside the busy range. Each step gives its counter deltas:
       - `8193`(3): blit `[8192,8196)`; edge bytes come from the CPU copy. Staged +1, waits +0.
       - `8196`(3): blit `[8196,8200)`; byte 8199 comes from the CPU copy. Staged +1, waits +0.
       - `8199`(3): blit `[8196,8204)`; bytes 8196..8198 come from the newest blit's **last** word. Staged +1, waits +0.
       - `8197`(3): blit `[8196,8200)`; byte 8196 comes from the newest blit's **first** word. Staged +1, waits +0.
       - `8194`(1): byte 8192 has a pending write from an older blit and is not in the newest blit's end words, so this step falls back to today's wait. Waits +1. Do not count anything after this step: the next write takes the fast path, which counts as neither staged nor direct.
     - `D2` reads index 5 (it must come after the chain and before the last step). `D1` shows the old byte, `D2` the new.
     - After `glFinish`, `glGetBufferSubData(8192, 16)` equals a CPU model of every write applied in order. This catches edge bytes taken from a stale CPU copy.
4. `tests/gpu/test_draw_indirect.c`:
   - **`GPU_TEST(draw_indirect, a_command_a_draw_still_reads_is_written_after_it)`**
     - A static VBO holds a left quad (vertices 0–5) and a right quad (6–11).
     - Commands in the tracked buffer at `C = 1024`: `{6,1,0,0}`. `D1` = `glDrawArraysIndirect(GL_TRIANGLES, (void *)C)`.
     - Write `{6,1,6,0}` at `C`: staged. Write `[C+16, C+32)`: direct.
     - `D2` = same call.
     - Both halves drawn. If `D1` saw the new command, the left half is empty.
   - **`GPU_TEST(draw_indirect, an_instance_element_a_draw_still_reads_is_written_after_it)`**
     - Attribute 3 is `glVertexAttribIFormat(3, 1, GL_UNSIGNED_INT, 0)`, binding 6 = tracked buffer at `I = 2048`, stride 4, divisor 1. FS gives red for key 1, green for key 2.
     - Elements: `[I+12)` = 1.
     - `D1` = `glDrawArraysInstancedBaseInstance(GL_TRIANGLES, 0, 6, 1, 3)` on the left quad.
     - Write element 3 = 2: staged. Elements 2 and 4: direct.
     - `D2` on the right quad, same base instance.
     - Left red, right green.
   - **`GPU_TEST(draw_indirect, an_instance_element_named_by_a_command_is_written_after_the_draw)`**
     - Same buffer layout. A command `{6,1,0,5}` is written into the buffer directly (CPU current). `D1` = `glMultiDrawArraysIndirect(GL_TRIANGLES, (void *)C, 1, 0)`.
     - Write element 5: staged. Element 6: direct. This shows the range came from the command, not the tail.
     - Then make the next command a staged one, so the CPU does not hold it:
       - draw once with `glDrawArraysIndirect` from `C+16`;
       - write `{6,1,6,5}` at `C+16`, which stages because that draw reads it;
       - `D2` = `glMultiDrawArraysIndirect` from `C+16`.
     - Element 7 is now written, and must be staged (+1). `D2`'s command is not on the CPU, so the whole tail of binding 6 is busy.
     - Pixels: left red, right green.
5. `tests/gpu/test_draw_variants.c`:
   - **`GPU_TEST(draw_variants, indices_a_draw_still_reads_are_written_after_it)`**
     - Static VBO: left quad vertices 0–3, right quad 4–7. The tracked buffer is the element buffer, with `GLushort` indices at `X = 2048` `{0,1,2,0,2,3}`.
     - `D1` = `glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (void *)X)`.
     - Write `{4,5,6,4,6,7}` at `X`: staged. `[X+12, X+16)`: direct.
     - `D2`. Both halves drawn.
6. `tests/gpu/test_shared_contexts.c`:
   - **`GPU_TEST(shared_contexts, a_second_context_keeps_streamed_writes_on_the_ordered_path)`**
     - With a second context made by the file's `newContext(share)` alive, prime and then run the UBO shape.
     - `direct` +0 throughout, and pixels correct.
7. `tests/gpu/test_perf.c` (counter guards; model on `GPU_TEST(perf, a_partial_buffer_update_after_a_draw_does_not_wait)`):
   - **`GPU_TEST(perf, streamed_writes_between_draws_keep_one_render_pass)`**
     - After priming, 30 × { `glBufferSubData` 16 B at a head that advances by `GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT` (≥ 16); `glTexBufferRange(…, head, 16)`; draw a 4×4-pixel viewport tile }.
     - Assert:
       - `MGL_STAT_RENDER_PASSES` +1;
       - `MGL_STAT_STAGED_BUFFER_WRITES` +0;
       - `MGL_STAT_DIRECT_BUFFER_WRITES` +30;
       - `MGL_STAT_GPU_WAITS` +0;
       - tiles 0 and 29 show their colours.
   - **`GPU_TEST(perf, an_unaligned_write_into_a_busy_range_does_not_wait)`**: staged +1, waits +0, pixels.
   - **`GPU_TEST(perf, a_copy_out_of_bytes_written_directly_does_not_wait)`**: waits +0.
   - Existing `a_write_into_a_buffer_textures_buffer_after_a_draw_does_not_wait` must still pass unchanged. Its write overlaps the view, so it stages.

Run with `build/mgl_tests --filter <name>` (and `make test` for the full suite). Run the whole suite before and after; no existing test may change result.

## Benchmarks

Read before changing: `tests/bench/bench_buffers.c` (`stream_*`) and `tests/bench/bench_game.c` (`game_frame`). Confirmed:
- `stream_buffer_*` write `glBufferSubData(GL_TEXTURE_BUFFER, off, chunk)` into an 8 MiB storage buffer viewed **whole** as `GL_R8`, 200 writes and draws per frame.
- `game_frame` views the stream whole as `GL_RGBA8` on unit 4, makes 200 writes of 256 B, and does 2 `glCopyBufferSubData` of 4 KiB from `base * 4`, the range just written.

Neither binds the stream as indirect, instanced or SSBO. Add the following to the **existing** bench files, and register the new scenarios in `mgl_bench.c` (`extern` + list, next to their siblings).

### `stream_submit` and `stream_submit_wrap` (in `bench_buffers.c`)

`typedef struct { int ring; int submits; } SubmitParam;` with:
- `SUBMIT = { 8 << 20, 100 }`
- `SUBMIT_WRAP = { 48 << 10, 100 }`

Setup:
- `bench_target(&t, 1920, 1200, 1)`.
- `bench_grid(&g, 40, 38, 42, 0)`. Add to `g.vao`:
  - `glVertexAttribIFormat(3, 1, GL_UNSIGNED_INT, 0)`
  - `glVertexAttribBinding(3, 6)`
  - `glVertexBindingDivisor(6, 1)`
  - `glEnableVertexAttribArray(3)`
- Ring: `glBufferStorage(GL_COPY_WRITE_BUFFER, ring, zeroes, GL_DYNAMIC_STORAGE_BIT)`. One buffer texture `rec_tex`. Query `GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT` and `GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT` once.
- Program:
  - VS: `layout(location=0) in vec2 pos; layout(location=3) in uint key; flat out uint v_key;` and `gl_Position = vec4(pos,0,1)`.
  - FS: `uniform samplerBuffer recs; layout(std430, binding=0) readonly buffer Pal { vec4 pal[]; }; flat in uint v_key;` and `o = vec4(texelFetch(recs, int(v_key)).rg, pal[v_key].b, 1)`.

Frame:
1. Bind target, clear, bind program and `g.vao`, `glActiveTexture(GL_TEXTURE0)`, `glBindTexture(GL_TEXTURE_BUFFER, rec_tex)`.
2. For `s` in `0..submits-1`, with `j` in `0..3` and `k = s*4 + j` (tile):
   - `put` = `glBindBuffer(GL_COPY_WRITE_BUFFER, ring); glBufferSubData(GL_COPY_WRITE_BUFFER, head, n, p); glBindBuffer(GL_COPY_WRITE_BUFFER, 0);`.
   - The head is aligned up first. If `head + n > ring`, the head becomes 0.
   - Puts, in the mod's order:
     1. records: 4 RGBA32F texels `(R, G, 0, 1)` with `R = byte(k*37 + f*11)/255`, `G = byte(k*91 + f*5)/255`; 64 B, aligned to the texture-buffer alignment. Then `glTexBufferRange(GL_TEXTURE_BUFFER, GL_RGBA32F, ring, off, 64)`.
     2. commands: 4 × `{6, 1, k*6, 0, j}` (`DrawElementsIndirectCommand`, 20 B each); 80 B, aligned to 4.
     3. instances: 4 × `uint j`; 16 B, aligned to 4. Then `glBindVertexBuffer(6, ring, off, 4)`.
     4. palette: 4 × `vec4(0, 0, byte(k*13 + f*29)/255, 0)`; 64 B, aligned to the SSBO alignment. Then `glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, ring, off, 64)`.
   - Then `glBindBuffer(GL_DRAW_INDIRECT_BUFFER, ring); glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, (void *)cmd_off, 4, 20);`.

Verify: tiles `0`, `1`, `(submits/2)*4 + 2` and `submits*4 - 1` show `(R, G, B, 255)` for the last frame, tolerance 1 (use `check_px`).

Expected:
- `stream_submit`: `render_passes` 1/frame, `gpu_waits` 0, `staged_buffer_writes` 0, `direct_buffer_writes` 400/frame.
- `stream_submit_wrap`: verify passes, `gpu_waits` 0, `staged_buffer_writes` > 0. It is the wrap-onto-busy stress test; record its numbers, no target.

### `game_frame_ranged` (in `bench_game.c`)

- Add `int stream_ranged;` to `GameRecipe` (last field), and `kRecipeRanged` = `kRecipe` with `.stream_ranged = 1`.
- Give `setup` the recipe through the scenario `param`, as `stream_setup` does; `game_frame` keeps `&kRecipe`.
- When `r->stream_ranged`:
  - round `s->stream_off` up to `GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT` (queried in setup) before each write;
  - after the write, call `glTextureBufferRange(s->stream_tex, GL_RGBA8, s->stream, s->stream_off, r->stream_bytes)`. That is DSA, so the active unit does not matter;
  - set `base = 0` (the shader reads texel `u_base` of the range);
  - keep the write offset in `s->last_write_off`;
  - make the copy source `s->last_write_off`, clamped as today.
- Register `bench_game_frame_ranged` ("game_frame with the stream read through glTexBufferRange at each write, as the mod does").

Expected: see the table at the top. Run each of `stream_submit`, `stream_submit_wrap`, `game_frame_ranged`, `game_frame`, `stream_buffer_64`, `stream_buffer_unaligned` and `stream_buffer_nowrite`, before and after (`build/mgl_bench --filter … --save`, then `--compare`).
- The bench files land first, as their own commit, so the "before" numbers exist.
- Report `cpu_ms` and the `render_passes`, `gpu_waits`, `staged_buffer_writes` and `direct_buffer_writes` deltas per frame.

## Out of scope

- The pass ends that texture uploads (`uploadTexRegion` → `newBlitEncoder`), readbacks, compute dispatches and fences cause.
- Coalescing several staged blits into one blit encoder.
- Doing `glCopyBufferSubData` on the GPU.
- Range tracking for buffers ≤ 256 KiB that rename today.
- Dropping the per-write `DIRTY_BUFFER` / `DIRTY_BUFFER_DATA` bits (S0 area).
- Telling `readonly` SSBOs from written ones.
- Caching the per-draw scan between state changes (~600 slot checks per draw while any buffer is tracked; measure on `game_frame`, and report it if over +3 % `cpu_ms`).

## Order of work and stop conditions

1. Add the bench scenarios and counters (`MGLContext.h`, `glm_context.c`, `mgl_bench.c`, stats fields). The counters stay 0 for now. Build and record the "before" numbers. Commit.
2. Add the types and fields, the busy block, `prepareCPUReadRange`, `stageWrite` and the new `prepareCPUWrite`.
   - **Do not build a commit without step 3.** Without the draw hooks no use is ever recorded, so writes would go direct under pending draws.
3. Add the scan and every call site, `busyFree`, and `bindless`. Build. Run:
   - `test_perf.c`, `test_buffer_uniform.c`, `test_buffer_texture.c`, `test_ssbo.c`;
   - `test_draw_indirect.c`, `test_draw_variants.c`, `test_vertex_binding_stride.c`;
   - `test_shared_contexts.c`, `test_transform_feedback.c`, `test_compute.c`, `test_buffer_storage_map.c`, `test_scratch.c`.
4. Add the tests above. Each must fail if you temporarily make `busyForCPUWrite` return `false`. Check that once and say so in the report. Then run the full `make test`.
5. Benchmarks after; report.

**Stop and report** instead of improvising if:
- a `mtl_funcs` draw or dispatch call site exists that is not covered;
- the `data.mtl_data` audit finds another GPU use of a GL buffer;
- `BufferBaseTarget.buf`, `ImageUnit.tex` or `vao->enabled_attribs` do not mean what this spec assumes;
- `bindless.c` cannot reach the texture of a handle;
- any existing test changes result;
- `stream_submit` still shows more than 1 render pass per frame, or any `staged_buffer_writes` in steady state. Find out which write overlapped, and why, before changing any rule.

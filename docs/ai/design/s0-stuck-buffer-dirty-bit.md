> Design note written before implementation, during the performance pass that ended at commit `bba61f7`. Line numbers and quoted code are those of the tree at the time.
> The code and its tests are the authority now; `README.md` in this directory says what later changes superseded.

# S0 — stuck buffer dirty bits, and a Metal buffer allocated on every orphan

Depends on: nothing. Apply first. S5a builds on the `updateDirtyBuffer` shape and the buffer pool defined here.
Touches: `src/MGLRenderer.m`, `src/buffers.c` (`initBufferData`, `mglReleaseBufferStorage`, `mglBindBuffer` element-array branch), `src/vertex_arrays.c` (element-buffer setter), `include/glm_context.h`, `include/MGLContext.h`, `src/glm_context.c`. Others are editing the write path of `src/buffers.c` (`prepareCPUWrite`, `mglBufferSubData`). Locate code by the quotes below, not by line numbers.

## Goal

**Dirty bits.** A buffer's `data.dirty_bits` tells the draw path to re-send that buffer's stage. Today, bits set on a buffer whose `MTLBuffer` was created *outside* `updateDirtyBuffer` are never cleared:

- `DIRTY_BUFFER_ADDR` from `glBufferData`/`glBufferStorage`;
- `DIRTY_BUFFER_DATA` on buffers under 4 KB;
- the stray context bit `DIRTY_BUFFER` (0x4), written into buffer bits by the element-array binders.

The `MTLBuffer` gets created outside `updateDirtyBuffer` by `glMapBuffer*` (`mtlMapUnmapBuffer`), by first use as an index or indirect buffer (`processBuffer`), and by `glCopyBufferSubData`. From then on, `checkForDirtyBufferData` is true on every draw that uses the buffer. Each of those draws re-sends the buffer's whole stage: every uniform, every VBO, the attribute constants and the plain table.

**Orphan allocation.** `glBufferData(NULL)` on a buffer that already has a Metal buffer does this:
- releases it (`mglReleaseBufferStorage` → `mtlDeleteMTLObj`);
- `vm_allocate`s fresh pages;
- on the following `glMapBufferRange`, `bindMTLBuffer` wraps those pages with a new `newBufferWithBytesNoCopy:`.

So each orphan costs one `MTLBuffer` creation, one `vm_allocate`, one `vm_deallocate` (in the old buffer's deallocator) and zero-fill page faults. The base game does this for a VBO and an IBO in each of ~360 sprite batches per frame (ring of 128 pairs, `glBufferData(NULL, GL_STREAM_DRAW)` → `glMapBufferRange(WRITE|INVALIDATE_RANGE|UNSYNCHRONIZED)` → `glDrawRangeElements`).

**Fix.**
1. Clear a buffer's bits once a stage has consumed them and the buffer has a Metal buffer.
2. Stop writing the context bit into buffer bits.
3. Orphan into a pooled `MTLBuffer` of a bucketed size, instead of freeing and allocating.

**Benchmarks:** `sprite_batch_ring` and `stream_submit` get faster.
**Counters:**
- `MGL_STAT_BUFFER_REBINDS` per draw drops to 0 for a static VAO whose buffers were mapped once.
- New `MGL_STAT_BUFFERS_MADE` (change 7) stops growing in steady state of `sprite_batch_ring`.

## Changes

### 1. `src/MGLRenderer.m`, `- (bool) updateDirtyBuffer:(Buffer *)ptr`

Replace the whole body. It currently begins:

```objc
- (bool) updateDirtyBuffer:(Buffer *)ptr
{
    // buffers less than 4k will be uploaded using setVertexBytes
    if (ptr->size < 4096)
    {
        ptr->data.dirty_bits &= ~DIRTY_BUFFER_ADDR;
        
        return true;
    }
```

and ends with the `"MGL ERROR: Assertion hit in MGLRenderer.m at line %d"` else branch and `return true; }`.

Replacement:

```objc
// Called only from updateDirtyBaseBufferList, after the caller has already
// decided from these bits whether to re-send the stage.
- (bool) updateDirtyBuffer:(Buffer *)ptr
{
    // a small buffer with no Metal buffer is sent inline; the inline binder
    // clears DIRTY_BUFFER_DATA when it copies the bytes
    if (ptr->data.mtl_data == NULL && ptr->size < 4096)
    {
        ptr->data.dirty_bits &= ~DIRTY_BUFFER_ADDR;
        return true;
    }

    if (ptr->data.mtl_data == NULL)
    {
        [self bindMTLBuffer: ptr];
        RETURN_FALSE_ON_NULL(ptr->data.mtl_data);
    }

    // The Metal buffer aliases buffer_data (bindMTLBuffer copies or wraps it, and
    // every store that sets DIRTY_BUFFER_ADDR releases the old one first), so
    // nothing is left to upload.
    ptr->data.dirty_bits = 0;
    return true;
}
```

The `SafeMetalBridge` call and the "Assertion hit" branch go away.

### 2. `src/MGLRenderer.m`, `-(bool) processBuffer:(Buffer*)ptr`

Current:

```objc
    if (ptr->data.mtl_data == NULL)
    {
        [self bindMTLBuffer: ptr];
        RETURN_FALSE_ON_NULL(ptr->data.mtl_data);
    }

    if (ptr->data.dirty_bits)
    {
        [self updateDirtyBuffer: ptr];
    }

    return true;
```

Delete the `if (ptr->data.dirty_bits) { [self updateDirtyBuffer: ptr]; }` block. `processBuffer` only creates the Metal buffer.

Reason: `resolveIndices` calls `processBuffer` before `processGLState`. If it cleared the bits, a buffer that is also a VBO and was bound inline (under 4 KB) would lose the `DIRTY_BUFFER_DATA` the vertex stage needs to replace its stale inline copy. Bits left on a buffer that is only an index or indirect buffer are never read by anything.

### 3. `src/buffers.c`, `mglBindBuffer` (element-array branch)

Current:

```c
        if (VAO()->element_array.buffer != ptr)
        {
            VAO()->element_array.buffer = ptr;
            VAO()->dirty_bits |= DIRTY_VAO_BUFFER_BASE;

            if (ptr)
                ptr->data.dirty_bits |= DIRTY_BUFFER;
        }
```

Delete the two lines `if (ptr)` / `ptr->data.dirty_bits |= DIRTY_BUFFER;`.

`DIRTY_BUFFER` is a context bit (0x4). It has no meaning in `BufferData.dirty_bits` (only `DIRTY_BUFFER_DATA` 0x1 and `DIRTY_BUFFER_ADDR` 0x2 are defined there). The element buffer is read straight from the VAO at each draw by `resolveIndices`.

### 4. `src/vertex_arrays.c`, the element-buffer setter (`glVertexArrayElementBuffer`)

Current:

```c
    ptr->element_array.buffer = buf_ptr;

    buf_ptr->data.dirty_bits |= DIRTY_BUFFER;
    ptr->dirty_bits |= DIRTY_FBO_BINDING;
```

Delete `buf_ptr->data.dirty_bits |= DIRTY_BUFFER;`. Leave the `DIRTY_FBO_BINDING` line alone; it is outside this spec.

### 5. `src/MGLRenderer.m`: buffer pool keyed by number, with a byte cap

Current:

```objc
#define MGL_BUFFER_POOL_DEPTH 4

static NSString *poolKey(NSUInteger length, MTLResourceOptions options)
{
    return [NSString stringWithFormat: @"%lu-%lu", (unsigned long)length, (unsigned long)options];
}
```

Replace with:

```objc
// retired Metal buffers kept for reuse, by total size rather than count: a
// ring of streamed buffers retires hundreds a frame
#define MGL_BUFFER_POOL_BYTES ((NSUInteger)64 << 20)

static NSNumber *poolKey(NSUInteger length, MTLResourceOptions options)
{
    return @(((uint64_t)options << 44) ^ (uint64_t)length);
}
```

Then:
- Change the ivar `NSMutableDictionary<NSString *, NSMutableArray<id<MTLBuffer>> *> *_bufferPool;` to `NSMutableDictionary<NSNumber *, NSMutableArray<id<MTLBuffer>> *> *_bufferPool;`.
- Add an ivar `NSUInteger _bufferPoolBytes;` next to it.
- In `pooledBuffer:options:`, after `[list removeLastObject];`, add `_bufferPoolBytes -= buf.length;`.
- In `retireBuffer:`'s completion block, replace `if (list.count < MGL_BUFFER_POOL_DEPTH) [list addObject: buf];` with:

  ```objc
  if (me->_bufferPoolBytes + buf.length <= MGL_BUFFER_POOL_BYTES)
  {
      [list addObject: buf];
      me->_bufferPoolBytes += buf.length;
  }
  ```

- Change the local `NSString *key` in that block to `NSNumber *key`.
- `grep -n "_bufferPool" src/MGLRenderer.m`: any other place that empties `_bufferPool` must also set `_bufferPoolBytes = 0`.

### 6. Orphan into a pooled buffer

**6a. `src/MGLRenderer.m`.** Add a method next to `renameBuffer:keepContents:`, and its C shim next to `mtlRenameBuffer`:

```objc
// glBufferData on a buffer the GPU may still read: new storage of a bucketed
// size from the pool, the old one back to the pool once the GPU is done
static NSUInteger orphanLength(size_t size)
{
    NSUInteger n = (NSUInteger)16384;          // one Apple silicon page

    while (n < size)
        n <<= 1;

    return n;
}

- (bool) orphanBuffer: (Buffer *) ptr size: (size_t) size
{
    MTLResourceOptions options = MTLResourceCPUCacheModeDefaultCache | MTLResourceStorageModeShared;
    NSUInteger length = orphanLength(size);
    id<MTLBuffer> old = (__bridge id<MTLBuffer>)(ptr->data.mtl_data);
    id<MTLBuffer> fresh = [self pooledBuffer: length options: options];

    if (fresh == nil)
    {
        fresh = [_device newBufferWithLength: length options: options];
        if (fresh == nil)
            return false;
        ctx->stats.buffers_made++;
    }

    [self retireBuffer: old];
    CFBridgingRelease(ptr->data.mtl_data);
    ptr->data.mtl_data = (void *)CFBridgingRetain(fresh);
    ptr->data.buffer_data = (vm_address_t)fresh.contents;
    ptr->data.buffer_size = fresh.length;
    return true;
}

bool mtlOrphanBuffer(GLMContext glm_ctx, Buffer *buf, size_t size)
{
    @autoreleasepool {
        return [(__bridge id) glm_ctx->mtl_funcs.mtlObj orphanBuffer: buf size: size];
    }
}
```

Register it in `bindObjFuncsToGLMContext:` next to `glm_ctx->mtl_funcs.mtlRenameBuffer = mtlRenameBuffer;`:

```objc
glm_ctx->mtl_funcs.mtlOrphanBuffer = mtlOrphanBuffer;
```

**6b. `include/glm_context.h`.** In the `mtl_funcs` struct, after `void (*mtlRenameBuffer)(GLMContext glm_ctx, Buffer *buf, bool keep_contents);`, add:

```c
bool (*mtlOrphanBuffer)(GLMContext glm_ctx, Buffer *buf, size_t size);
```

**6c. `src/buffers.c`.** Split `mglReleaseBufferStorage` so the orphan path can drop pending reads and converted copies without freeing the store. Current:

```c
void mglReleaseBufferStorage(GLMContext ctx, Buffer *ptr)
{
    dropPendingReads(ptr);

    for (int i = 0; i < 4; i++)
    {
        if (ptr->data.converted[i].mtl_data)
            ctx->mtl_funcs.mtlDeleteMTLObj(ctx, ptr->data.converted[i].mtl_data);
        ptr->data.converted[i].mtl_data = NULL;
    }
```

Becomes:

```c
// what goes with the contents whether or not the store itself does
static void releaseBufferDerived(GLMContext ctx, Buffer *ptr)
{
    dropPendingReads(ptr);

    for (int i = 0; i < 4; i++)
    {
        if (ptr->data.converted[i].mtl_data)
            ctx->mtl_funcs.mtlDeleteMTLObj(ctx, ptr->data.converted[i].mtl_data);
        ptr->data.converted[i].mtl_data = NULL;
    }
}

void mglReleaseBufferStorage(GLMContext ctx, Buffer *ptr)
{
    releaseBufferDerived(ctx, ptr);
```

The rest of `mglReleaseBufferStorage` stays as it is.

**6d. `src/buffers.c`, `initBufferData`.** Current:

```c
    // a Metal buffer made with no data behind it has no pages but still owns
    // memory, so this runs whatever the pages say
    mglReleaseBufferStorage(ctx, ptr);
```

Insert immediately before it:

```c
    // An orphan of a buffer that already has a Metal buffer takes pooled
    // storage: draws recorded so far keep the old one, and nothing is
    // allocated in the steady state. Not for memory the app or a texture
    // views directly, nor while mapped.
    if (!isUniformConstant && size > 0 && ptr->data.mtl_data && !ptr->mapped &&
        !ptr->data.texture_view &&
        !(ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_MAP_PERSISTENT_BIT)) &&
        ctx->mtl_funcs.mtlOrphanBuffer)
    {
        releaseBufferDerived(ctx, ptr);

        if (ctx->mtl_funcs.mtlOrphanBuffer(ctx, ptr, (size_t)size))
        {
            ptr->size = size;
            ptr->data.version++;
            ptr->data.gpu_written = false;
            ptr->data.write_epoch = ctx->gpu_epoch;
            ptr->data.dirty_bits |= DIRTY_BUFFER_ADDR;

            if (data)
            {
                memcpy((void *)ptr->data.buffer_data, data, size);
                ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
            }

            return 0;
        }
    }
```

Pooled storage is not zeroed. GL leaves the contents undefined after `glBufferData(NULL)`, so this is allowed.

If the busy-tracking work (another reviewer) has replaced `write_epoch`/`gpu_written` by the time you apply this, do **not** guess: stop and report. The new storage must be marked "not in use by the GPU, never written by the GPU", and you need that API's name for it.

### 7. New counter `MGL_STAT_BUFFERS_MADE`

- `include/MGLContext.h`: append after `MGL_STAT_SAMPLERS_BUILT` (add a comma to that line):

  ```c
      MGL_STAT_BUFFERS_MADE           // Metal buffers allocated for GL buffer storage
  ```

- `include/glm_context.h`, `stats` struct: add `GLuint buffers_made;` after `GLuint samplers_built;`.
- `src/glm_context.c`, the `MGLget` switch: add `case MGL_STAT_BUFFERS_MADE: *data = ctx->stats.buffers_made; break;` after the `MGL_STAT_SAMPLERS_BUILT` case.
- Increment `ctx->stats.buffers_made++` at each of these:
  - in `bindMTLBuffer:`, right after each of the three `newBuffer...` calls succeeds: `newBufferWithBytesNoCopy:`, `newBufferWithBytes:` and `newBufferWithLength:`;
  - in `renameBuffer:keepContents:`, when `fresh` came from `newBufferWithBytes:` or `newBufferWithLength:` (not from `pooledBuffer:`);
  - in `orphanBuffer:size:` (already written above).

## Must still hold

1. **Inline buffers.** A buffer under 4 KB without a Metal buffer, written with `glBufferSubData` between two draws, shows the new bytes in the second draw. `DIRTY_BUFFER_DATA` is cleared only by the inline binder or the plain-table fill, never by `updateDirtyBuffer` and never by `processBuffer`.
2. **Buffer that is both VBO and index buffer.** If a buffer is a VBO bound inline and also the element buffer, a `glBufferSubData` followed by a draw re-sends the vertex stage. `processBuffer` no longer clears bits; check that this holds.
3. **Clearing rule.** Every caller of `updateDirtyBaseBufferList` evaluates `checkForDirtyBufferData` (or re-sends unconditionally) before calling it. Re-check every call site in `processGLState`, `updateMeshStageBuffers` and the tessellation/geometry paths. A site that calls `updateDirtyBaseBufferList` and then decides whether to rebind from the same bits violates this. **Stop and report** if you find one.
4. **Orphan correctness.** Draws encoded before an orphan read the old storage: the retired `MTLBuffer` returns to the pool only from the current command buffer's completion handler (`retireBuffer:`). Draws after the orphan read the new one: `DIRTY_BUFFER_ADDR` makes the stage re-send it, and `resolveIndices` and the indirect paths read `ptr->data.mtl_data` afresh at every draw.
5. **Orphan exclusions.**
   - A buffer that backs a buffer texture (`texture_view`), or uses client or persistent storage, still takes the old free-and-allocate path.
   - A mapped buffer is not orphaned through the pool.
   - Uniform-constant buffers (`isUniformConstant`) are untouched.
6. **Size bookkeeping.** After an orphan, `glGetBufferParameteriv(GL_BUFFER_SIZE)` returns the new GL size, not the bucket size. `buffer_size` (the bucket) is only used for range checks against the backing store.
7. **Converted copies.** Attribute-converted copies made from the old contents are dropped (`releaseBufferDerived`), and `data.version` increments.
8. **Pool sharing.** Buffers created with `newBufferWithBytesNoCopy:` that get retired into the pool are still valid storage for another GL buffer; their deallocator frees the wrapped pages when the pool finally drops them.

## Tests to add

Tests go in existing files only. In `tests/gpu/test_perf.c`, model on `GPU_TEST(perf, a_partial_buffer_update_after_a_draw_does_not_wait)`: same helpers `stat()`, `pixel()`, `mgl_fullscreen_quad`, `mgl_build_program`.

1. **`GPU_TEST(perf, a_mapped_vertex_buffer_is_not_rebound_on_every_draw)`**
   - Setup: VAO with one VBO created with `glBufferData(GL_ARRAY_BUFFER, 64 KiB, NULL, GL_STATIC_DRAW)`, filled once through `glMapBufferRange(..., GL_MAP_WRITE_BIT)` + `glUnmapBuffer`; program `VS`/`FS_GREEN`.
   - One warm-up draw, then read `MGL_STAT_BUFFER_REBINDS`, then 20 × `glDrawArrays`.
   - Assert: the rebind count increased by 0.
   - Assert: centre pixel is green.
2. **`GPU_TEST(perf, a_buffer_first_used_for_indices_is_not_rebound_on_every_draw)`**
   - Setup: one 64 KiB buffer holding vertices from offset 0 and `GLuint` indices from offset 32 KiB, bound both as the VAO's array buffer and as its element buffer.
   - Draw: first draw with `glDrawElements` (so `processBuffer` creates the Metal buffer), then 20 more.
   - Assert: rebinds +0 after the first.
3. **`GPU_TEST(perf, orphaning_a_streamed_buffer_reuses_metal_storage)`**
   - Setup: 4 VBO/IBO pairs of 20 KiB each.
   - Per batch: `glBufferData(NULL, GL_STREAM_DRAW)`, `glMapBufferRange(WRITE|INVALIDATE_RANGE|UNSYNCHRONIZED)`, write a quad, unmap, `glDrawRangeElements`.
   - Loop: 4 batches per frame for 8 frames, with `glFinish` after each frame. Read `MGL_STAT_BUFFERS_MADE` after frame 4.
   - Assert: `MGL_STAT_BUFFERS_MADE` rose by 0 over frames 5–8.
   - Assert: each frame's last quad colour (it changes per frame) is read back correctly.

In `tests/gpu/test_buffer_uniform.c`, model on `GPU_TEST(buffer, map_range_write_and_read_back)`. Each of these fails if a bit is cleared too early or the orphan leaks into earlier draws.

4. **`GPU_TEST(buffer, an_orphan_between_two_draws_leaves_the_first_draw_alone)`**
   - Setup: VBO holding a left-half red quad.
   - Draw 1.
   - Then `glBufferData(NULL)` on the same buffer, map it, write a right-half blue quad, unmap.
   - Draw 2, with no `glFinish` in between, then read pixels.
   - Assert: left pixel red, right pixel blue.
5. **`GPU_TEST(buffer, a_small_buffer_used_for_vertices_and_indices_shows_new_vertices)`**
   - Setup: 1 KiB buffer, vertices (red quad) at 0, `GLushort` indices at 512, bound as both array and element buffer.
   - `glDrawElements` → read pixel (red).
   - `glBufferSubData` the vertices so the quad moves to the other half → `glDrawElements` → read pixels.
   - Assert: the new half is red. This guards Must-still-hold 2.
6. **`GPU_TEST(buffer, orphaned_storage_reports_the_size_asked_for)`**
   - Calls: `glBufferData(5000, NULL)` → map/unmap → draw → `glBufferData(7000, NULL)` → `glGetBufferParameteriv(GL_BUFFER_SIZE)`.
   - Assert: 7000.
   - Then `glMapBufferRange(0, 7000, WRITE)` succeeds, and `glMapBufferRange(0, 7001, WRITE)` gives `GL_INVALID_VALUE`.

## Order of work and stop conditions

1. Do changes 1–4 (bits) first. Build. Run `tests/gpu/test_perf.c`, `test_buffer_uniform.c`, `test_buffer_storage_map.c`, `test_draw.c`, `test_draw_indirect.c`, `test_compat_profile.c` and `test_vertex_binding_stride.c`. Add tests 1, 2 and 5.
2. Then change 7 (counter), then 5 and 6 (pool and orphan). Add tests 3, 4 and 6. Run the same suites plus `test_buffer_texture.c` and `test_scratch.c`.
3. **Stop and report** instead of improvising if any of these happens:
   - a call site violates Must-still-hold 3;
   - `prepareCPUWrite`'s replacement no longer has `write_epoch`/`gpu_written`;
   - `initBufferData` has been restructured so that the insertion point (just before `mglReleaseBufferStorage(ctx, ptr);`) no longer exists;
   - any existing test changes result.

> Design note written before implementation, during the performance pass that ended at commit `bba61f7`. Line numbers and quoted code are those of the tree at the time.
> The code and its tests are the authority now; `README.md` in this directory says what later changes superseded.

# S7: CPU readers that can see a buffer's CPU copy before pending GPU writes land

**Depends on:** S4 (landed in 09bdae9 / a624ea7 / eaaa2e6): busy ranges, `prepareCPUReadRange`, staged writes set `gpu_written`.

**Touches:**
- `src/buffers.c`, `src/buffers.h`: one exported range-read helper.
- `src/draw_buffers.c`: one pre-draw sync, called from every draw entry point.
- `src/transform_feedback.c`: the same call in `glDrawTransformFeedback*`.
- `src/MGLRenderer.m`: `attribNeedsConversion` exported under a new name. No logic change.
- `include/glm_context.h`: that declaration.
- `src/textures.c`, `src/compat_apple.c`: range-read calls in the pixel-unpack sources.
- Tests: in the existing files listed under §5.

Line numbers drift: impl-s3 is editing the tree. Anchor every change by function name and quoted code.

---

## 0. The bug and the decision

### How the bug happens

1. `glBufferSubData` into a buffer that recorded GPU work still uses goes through `prepareCPUWrite` → `stageWrite` → `mtlStageBufferWrite`. That records a GPU blit from a scratch buffer into the buffer's `MTLBuffer`. It then sets `ptr->data.gpu_written = true`.
2. The CPU copy `ptr->data.buffer_data` **is** that `MTLBuffer`'s memory. `bindMTLBuffer` either:
   - copies with `newBufferWithBytes:` and then sets `ptr->data.buffer_data = (vm_address_t)buffer.contents`; or
   - wraps with `newBufferWithBytesNoCopy:`.
3. So until the blit executes, the CPU copy still holds the **old** bytes. The same holds for any shader write (SSBO, image, atomic, XFB) into the buffer.

Any code that reads `buffer_data` to drive a draw therefore reads stale bytes. The bug impl-s4 reproduced:
- a staged index write;
- then an indexed draw through a geometry-shader program;
- `drawGeometry:` copies indices out of `eb->data.buffer_data`;
- so the draw uses the old indices.

### Decision: wait only on overlap, before the draw records anything

Every affected reader asks S4's pending-GPU-write test for exactly the bytes it will read. It waits (`mtlFlush(ctx, true)`) only if a pending GPU write overlaps them:
- tracked buffers: `busyGPUWrites`;
- untracked buffers: `gpu_written && idle_epoch != gpu_epoch`.

That is already what `prepareCPUReadRange` does. S7 exports it and calls it in the right places.

**Rejected: mirroring staged bytes into the CPU copy at stage time.** The CPU copy is the `MTLBuffer`'s own memory (see 2 above). Writing it at stage time changes what already-recorded GPU work reads, which is exactly the race staging exists to avoid. A separate CPU shadow copy would fix staged writes only. It would not fix shader writes, and it doubles memory. So the mirror is incorrect, not merely harder.

### Where the wait happens

Several readers run inside the renderer's draw method, after `processGLState:` has opened the render encoder:
- `drawGeometry:`
- `expandDraw:`
- `convertedVertexBuffer:`, via `bindVertexBuffersToCurrentRenderEncoder`

Waiting there would commit the command buffer mid-draw. Worse, `resolveIndices:` may already have encoded a uint8→uint16 conversion into scratch tied to `_currentCommandBuffer`. A flush would release that scratch while the draw still uses it.

So the sync happens **in the C layer, before the renderer is called**, in `draw_buffers.c`, right before each entry point's `countDraw`/`countIndirect` call. That point is between draws: the existing `countIndirect` already calls `mtlFlush(ctx, true)` there. The wait ends the current render pass (+1 render pass, +1 GPU wait) only when bytes actually overlap.

---

## 1. Audit result

| # | Site (function) | Reads | Stale today? | Fix |
|---|---|---|---|---|
| 1 | `MGLRenderer.m` `drawGeometry:` (indexed, `!tess`): `const uint8_t *from = (const uint8_t *)eb->data.buffer_data + _gsElementOffset;` | element bytes `[off, off+count*elem)` | **Yes** (reported bug) | §3 pre-draw sync, element range |
| 2 | `MGLRenderer.m` `prepareFeedbackGather:...indexed:`: `const uint8_t *from = indexed ? (const uint8_t *)eb->data.buffer_data + _gsElementOffset : NULL;` | same | **Yes** | §3, element range |
| 3 | `primitive_expand.c` `primitive_expand_elements`: `const uint8_t *src = ((const uint8_t *)eb->data.buffer_data) + offset;`, reached from `expandDraw:` for fans, loops, adjacency, and restart-bearing lists | same | **Yes**. `list_holds_restart` returns `true` for `gpu_written` buffers, which sends restart lists into this stale read too | §3, element range |
| 4 | `primitive_expand.c` `list_holds_restart` | same | No: it skips the scan when `gpu_written`. Its version-keyed cache is fine once 3 is synced | none |
| 5 | `MGLRenderer.m` `convertedVertexBuffer:`: `const uint8_t *src = (const uint8_t *)map->buf->data.buffer_data + at;` | `[binding offset + relativeoffset, size)` | **Yes**. `prepareCPUWrite` refuses to stage only when `hasConvertedCopies(ptr)`, and a `gpu_written` buffer is never cached, so it converts from scratch on every draw, from stale bytes | §3, attribute range |
| 6 | `draw_buffers.c` `countDraw` (statistics with restart): `const uint8_t *from = (const uint8_t *)eb->data.buffer_data + at;` | element range | **Yes**: wrong `GL_VERTICES_SUBMITTED` / `GL_PRIMITIVES_SUBMITTED` | §3 runs before `countDraw`, so it is covered by the same call |
| 7 | `textures.c` `resolveUnpackSource`, `compressedSrcData`; `compat_apple.c` `ycbcrToRGBA` (all through `getBufferData`) | PBO `[offset, offset+bytes)` | **Yes**, in two ways: a staged or shader write into the PBO, and a deferred `glReadPixels` into it (`rendering.c` `mglBufferDeferRead`), because none of them calls `mglBufferFinishReads` | §4 range read at each site |
| 8 | `MGLRenderer.m` `readIndirect:` | indirect command | No: `[self flushCommandBuffer: true]` waits for everything, element-buffer blits included. The direct method it forwards to then reads current bytes | none. Ranged waiting is a possible later improvement, out of scope |
| 9 | `draw_buffers.c` `countIndirect`, `indirectDrawCount`; `compute.c` `mglDispatchComputeIndirect` statistics; `mesh_shader.c` NV indirect and count reads | indirect / count | No: each calls `ctx->mtl_funcs.mtlFlush(ctx, true)` first | none |
| 10 | `buffers.c` `commandsOnCPU` (S4 `mglBusyNoteDraw`) | MDI commands | No. Tracked: `!busyGPUWrites` counts staged writes as GPU writes. Untracked: `!gpu_written \|\| idle == gpu_epoch`. A pending write gives `false`, and the draw is recorded conservatively | none |
| 11 | `buffers.c` `copyBufferSubData`, `mglGetBufferSubData`, `mglGetNamedBufferSubData` (`prepareCPUReadRange`); `mglMapBuffer`/`MapBufferRange` read (`waitForGPUWrites`) | requested range / whole | No | none |
| 12 | `compat_draw.c` (2 sites), `compat_raster.c` bitmap unpack (`mglBufferCPUData`) | whole | No: `prepareCPURead` | none |
| 13 | `MGLRenderer.m` `inlineable`, `metalUniformLayout`, `fillPlainTable`, the `setVertexBytes`/`setFragmentBytes` inline paths, `bindTessBuffers...` (`in_table`) | small buffers | No. Inline needs `mtl_data == NULL` and `size < 4096`, and staging needs `mtl_data` and `size >= 4096`. `in_table` buffers are program-internal `uniform_constants` buffers, written only by `glUniform*` on the CPU | none |
| 14 | `uniforms.c` (memcmp, `glGetUniform`) | program-internal uniform buffers | No: never GL-visible, never staged | none |
| 15 | `MGLRenderer.m` RGB32 buffer-texture widening: `const uint8_t *src = (const uint8_t *)mtlbuf.contents + offset;` | TBO range | Staging is already refused (`texture_copied`). Stale only after a **shader** write into an RGB32 TBO's buffer. It runs mid-encoder at texture bind | **Out of scope**, §7 |
| 16 | `mtlRenameBuffer` copy (`memcpy(fresh.contents, old.contents, ...)`) | whole | No: rename needs `!gpu_written`, and `prepareCPUWrite` finishes deferred reads first | none |

Not readers, but the same bug class (out of scope, §7): CPU **writers** that bypass `prepareCPUWrite`:
- `rendering.c` read-pixels CPU path into a PACK buffer;
- `textures.c` `glGetTexImage`-into-PBO sites;
- `query.c` `queryIntoBuffer`.

Each can be overwritten later by an older pending staged blit, or can race GPU reads.

---

## 2. Helper (buffers.c / buffers.h)

`src/buffers.h`, next to `mglBufferFinishReads`:
```c
// Makes the CPU copy of [lo, hi) current: finishes deferred reads into the
// buffer, then waits for the GPU only if a pending GPU write (a staged CPU
// write or a shader write) overlaps those bytes. Call it between draws, never
// while the renderer is encoding one.
void mglBufferCPUReadRange(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi);
```

`src/buffers.c`, directly after `prepareCPURead`:
```c
void mglBufferCPUReadRange(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    if (ptr == NULL || ptr->data.buffer_data == 0)
        return;

    if (hi > ptr->data.buffer_size)
        hi = ptr->data.buffer_size;

    if (lo < hi)
        prepareCPUReadRange(ctx, ptr, lo, hi);
}
```

Do not change `prepareCPUReadRange` itself. Note its early return: `if (!(ptr->data.mtl_data && ptr->data.gpu_written && ctx->idle_epoch != ctx->gpu_epoch)) return;`.

---

## 3. Pre-draw sync (draw_buffers.c)

### 3.1 Export the conversion test

In `MGLRenderer.m`, rename `static bool attribNeedsConversion(GLMContext ctx, int a)` to the non-static `bool mglAttribNeedsConversion(GLMContext ctx, int a)`. Update its two callers:
- in the buffer-map builder: `bool convert = attribNeedsConversion(ctx, att);`
- the one near `else if (attribNeedsConversion(ctx, i))`.

Declare it in `include/glm_context.h` beside `mglBufferTextureSource`:
```c
// whether attribute a is read from a CPU-converted copy of its buffer
bool  mglAttribNeedsConversion(GLMContext ctx, int a);
```
Its body is unchanged. Moving it is forbidden: it must stay the single source of truth for `convertedVertexBuffer:`.

### 3.2 The sync

Add to `draw_buffers.c`, above `countDraw`. It needs `#include "primitive_expand.h"` for `primitive_mode_needs_expand`, if not already included.

```c
// The CPU copy of a buffer lags while a GPU write into it (a staged
// glBufferSubData or a shader write) is pending.
static bool cpuCopyMayLag(GLMContext ctx, Buffer *b)
{
    return b && b->data.mtl_data && b->data.buffer_data && b->data.gpu_written &&
           __atomic_load_n(&ctx->idle_epoch, __ATOMIC_ACQUIRE) != ctx->gpu_epoch;
}

static bool restartEnabled(GLMContext ctx)
{
    return ctx->state.caps.primitive_restart || ctx->state.caps.primitive_restart_fixed_index;
}

// Whether the renderer reads this draw's indices on the CPU: the geometry
// emulation (drawGeometry:), the feedback gather (prepareFeedbackGather:),
// CPU expansion of fans, loops, adjacency and restart-bearing lists
// (expandDraw:), and the restart-aware statistics count (countDraw).
// Over-answering only costs a range check; under-answering is the bug.
static bool indicesReadOnCPU(GLMContext ctx, GLenum mode)
{
    Program *p = STATE(program);
    TransformFeedback *tf = STATE(transform_feedback);

    if (p && mglProgramHasGeometry(p))
        return true;
    if (tf && tf->active && !tf->paused)
        return true;
    if (mode != GL_PATCHES && primitive_mode_needs_expand(mode))
        return true;
    if (restartEnabled(ctx) && (mode == GL_LINES || mode == GL_TRIANGLES || mglAnyStatisticActive(ctx)))
        return true;

    return false;
}

// Before a draw: bring the CPU copy up to date for every byte the renderer
// will read on the CPU while encoding it. This runs between draws, where a
// wait is safe; inside the renderer it would cut the draw's own command
// buffer in two. type == 0 means no index range (arrays or indirect draws).
static void syncCPUReads(GLMContext ctx, GLenum mode, GLenum type, const void *indices, GLsizei count)
{
    VertexArray *vao = STATE(vao);

    if (vao == NULL)
        return;

    if (type && count > 0)
    {
        Buffer *eb = vao->element_array.buffer;

        if (cpuCopyMayLag(ctx, eb) && indicesReadOnCPU(ctx, mode))
        {
            size_t at = (size_t)(uintptr_t)indices;

            mglBufferCPUReadRange(ctx, eb, at, at + (size_t)count * indexTypeSize(type));
        }
    }

    // converted attributes are copied from binding offset to the buffer's end
    for (unsigned m = vao->enabled_attribs; m; m &= m - 1)
    {
        int a = __builtin_ctz(m);
        BufferBinding *bind = VAO_ATTRIB_BINDING(a);
        Buffer *b = bind->buffer;

        if (!cpuCopyMayLag(ctx, b) || !mglAttribNeedsConversion(ctx, a))
            continue;

        mglBufferCPUReadRange(ctx, b, (size_t)bind->offset + (size_t)VAO_ATTRIB_STATE(a).relativeoffset,
                              (size_t)b->size);
    }
}
```

Implementation notes:
- **Check names first:** the element-buffer field (`vao->element_array.buffer`), `VertexArray`, and `indexTypeSize`. `primitive_expand.c` uses `ctx->state.vao->element_array.buffer`, and `countIndirect` uses `indexTypeSize`. Use whatever the file already uses. `enabled_attribs` is a field of `VertexArray`.
- **Check order:** `cpuCopyMayLag` comes first, so a draw with nothing pending pays only a few loads and branches. `mglAttribNeedsConversion` walks shader inputs, so it runs only for lagging buffers.
- **Fallbacks:** if `ctx->state.caps` has no `primitive_restart_fixed_index`, copy the expression from `countDraw`. If `mglAnyStatisticActive` is not visible, it is declared in `glm_context.h`.

### 3.3 Call sites

In every entry point below, insert the call on the line **before** the existing `countDraw`/`countIndirect` call. All validation has already run there, and it comes before the `ctx->mtl_funcs` call.

| Entry point | Insert |
|---|---|
| `mglDrawArrays`, `mglDrawArraysInstanced`, `mglDrawArraysInstancedBaseInstance` | `syncCPUReads(ctx, mode, 0, NULL, 0);` |
| `mglDrawElements`, `mglDrawRangeElements`, `mglDrawElementsInstanced`, `mglDrawElementsBaseVertex`, `mglDrawRangeElementsBaseVertex`, `mglDrawElementsInstancedBaseVertex`, `mglDrawElementsInstancedBaseInstance`, `mglDrawElementsInstancedBaseVertexBaseInstance` | `syncCPUReads(ctx, mode, type, indices, count);` |
| `mglMultiDrawArrays` | `syncCPUReads(ctx, mode, 0, NULL, 0);` once, before the `countDraw` loop |
| `mglMultiDrawElements`, `mglMultiDrawElementsBaseVertex` | before the `countDraw` loop: `for (GLsizei i = 0; i < drawcount; i++) syncCPUReads(ctx, mode, type, indices[i], count[i]);` The attribute part repeats harmlessly: after the first wait nothing lags. |
| `mglDrawArraysIndirect`, `mglDrawElementsIndirect`, `mglMultiDrawArraysIndirect`, `mglMultiDrawElementsIndirect` | `syncCPUReads(ctx, mode, 0, NULL, 0);`. Index ranges are unknown here. The renderer's CPU-index paths go through `readIndirect:`, which already waits for everything (§1 row 8). |
| `mglMultiDraw*IndirectCount` | nothing new: they forward to the two above (`indirectDrawCount` already flushed). Confirm by reading; if one calls `ctx->mtl_funcs` directly, add the arrays form. |
| `transform_feedback.c`, the function containing `ctx->mtl_funcs.mtlDrawArraysInstanced(ctx, mode, 0, count, instancecount);` | `syncCPUReads` is static in `draw_buffers.c`. Export it as `void mglSyncCPUReadsForDraw(GLMContext ctx, GLenum mode, GLenum type, const void *indices, GLsizei count)` in `buffers.h`, keeping the static name as a thin alias or using the exported one everywhere. Then call `mglSyncCPUReadsForDraw(ctx, mode, 0, NULL, 0);` before that line. |

Mesh draws and compute have no CPU readers left (§1 row 9). Add nothing there.

`mglBusyNoteDraw` stays **after** the renderer call, unchanged. The sync does not record uses.

---

## 4. Pixel-unpack sources

`getBufferData` stays a raw accessor. Each caller syncs the exact bytes it will read, after its bounds check and before returning or using the pointer.

1. **`textures.c` `resolveUnpackSource`**: after the `if (base == NULL || offset > ... ) { ... }` block, before `*pixels = base + offset;`:
   ```c
   mglBufferCPUReadRange(ctx, ptr, offset, offset + bytes);
   ```
2. **`textures.c` `compressedSrcData`**: after `if (buffer_data == NULL || offset + (size_t)imageSize > (size_t)ptr->size) {...}`, before `return &buffer_data[offset];`:
   ```c
   mglBufferCPUReadRange(ctx, ptr, offset, offset + (size_t)imageSize);
   ```
3. **`compat_apple.c` `ycbcrToRGBA`**: after the `if (base == NULL || need > (size_t)pbo->size) {...}` block:
   ```c
   mglBufferCPUReadRange(ctx, pbo, (size_t)(uintptr_t)pixels, need);
   ```
   Add the prototype beside the existing `void *getBufferData(GLMContext ctx, Buffer *ptr);` declaration, or include `buffers.h`.

`prepareCPUReadRange` calls `mglBufferFinishReads` first, so a deferred `glReadPixels` into the PBO completes before the upload reads it. Check that each caller is a GL entry path, not inside renderer encoding. All three are reached from `glTex*Image*` / `glCompressedTex*` in C, so they are.

---

## 5. Tests (existing files only, never a new test file)

Every test below goes in the **existing** test file named. Do not create a new test file. Reuse each file's helpers (target setup, `mgl_read_rgba8`, `mgl_pixel_at`, counter readers). Use the `busyStat`/`BUSY_WRITE` pattern from `tests/gpu/test_buffer_texture.c`, copied as a small static helper if the target file lacks one; copying 10 lines is fine, a new shared file is not. Each test must **fail before the fix**: run it on the tree without §2–§4, confirm the failure, then apply the fix. Report each pre-fix failure line.

### Common setup: making a write stage

A partial `glBufferSubData` stages only if all of these hold:
- the buffer has `mtl_data`;
- it is larger than `MGL_RENAME_LIMIT` (256 KiB), so it is not renamed, or it is already `gpu_written`;
- size ≥ 4096 and it has no cached converted copies;
- recorded GPU work still uses the bytes.

So in every test:
1. Create the buffer at **1 MiB** with `glBufferData(..., data, GL_DYNAMIC_DRAW)`.
2. Draw `D1`, a plain draw that reads the bytes on the GPU, **without `glFinish`**.
3. Then `glBufferSubData` the overlapping range and assert `MGL_STAT_STAGED_BUFFER_WRITES` +1. That proves the precondition; if it fails, the test setup is wrong, not the fix.
4. Then issue `D2` through the CPU-reading path. Assert `MGL_STAT_GPU_WAITS` delta and pixels.

### Test 1: `tests/gpu/test_geometry_shader.c`

**`GPU_TEST(geometry_shader, staged_index_write_reaches_a_geometry_draw)`**
- **Setup:**
  - Element buffer 1 MiB. Indices at offset 0 draw a left-half quad, as 6 `GL_UNSIGNED_SHORT` values over 8 vertices (left quad 0–3, right quad 4–7).
  - `D1`: the plain pass-through program, drawing those 6 indices, red.
- **Write:** rewrite indices `[0, 12)` to the right quad. Staged +1.
- **`D2`:** a pass-through geometry program (`triangles` → `triangle_strip`, max 3), green, `glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0)`. Waits +1.
- **Expect:**
  - right-half pixel green;
  - left-half pixel red, from `D1`;
  - before the fix the right half is not green.
- **Adversarial range check, same test, after a `glFinish` and a fresh `D1`:**
  - stage a write at offset 512 KiB (staged +1);
  - then a `D2` geometry draw over indices `[0, 12)`;
  - waits +0. The pending staged write does not overlap the indices, which proves the wait is ranged.

### Test 2: `tests/gpu/test_transform_feedback.c`

**`GPU_TEST(transform_feedback, staged_index_write_reaches_the_feedback_gather)`**
- **Setup:**
  - A program with an XFB varying `out float id = float(gl_VertexID);` captured by `glTransformFeedbackVaryings`. No geometry shader.
  - Element buffer 1 MiB, indices `{0,1,2}`.
  - `D1`: a plain draw of them, no XFB active.
- **Write:** indices `[0, 6)` = `{5,6,7}`. Staged +1.
- **`D2`:** begin XFB `GL_TRIANGLES`, `glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, 0)`, end. Waits +1 at the draw.
- **Expect:** `glGetBufferSubData` of the XFB buffer gives `{5,6,7}` (not `{0,1,2}`).

### Test 3: `tests/gpu/test_draw_variants.c`

**`GPU_TEST(draw_variants, staged_index_write_reaches_an_expanded_fan)`**
- **Setup:**
  - Element buffer 1 MiB, fan `{0,1,2,3}` over a left quad; vertices 4–7 form a right quad.
  - `D1`: a plain `GL_TRIANGLES` draw reading indices `[0, 8)`.
- **Write:** `{4,5,6,7}` at offset 0. Staged +1.
- **`D2`:** `glDrawElements(GL_TRIANGLE_FAN, 4, GL_UNSIGNED_SHORT, 0)`, green. `MGL_STAT_CPU_EXPANSIONS` +1, waits +1.
- **Expect:** right-half pixel green.

### Test 4: `tests/gpu/test_index_restart.c`

**`GPU_TEST(index_restart, staged_restart_index_reaches_a_restarted_list)`**
- **Setup:**
  - `glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX)`.
  - Element buffer 1 MiB: `{0,1,2, 4,5,6}`, two triangles, left and right.
  - `D1`: a red draw of them with restart **disabled**, so both halves are red.
  - Re-enable restart.
- **Write:** indices 3..5 = `0xFFFF`. Staged +1.
- **`D2`:** green `glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0)`. Waits +1.
- **Expect:**
  - left pixel green;
  - **right pixel still red**;
  - before the fix it turns green from the stale `{4,5,6}`.

### Test 5: `tests/gpu/test_vertex_attrib_int.c`

**`GPU_TEST(vertex_attrib_int, staged_write_reaches_a_converted_attribute)`**
- **Setup:**
  - Array buffer 1 MiB holding `GLint` codes, all `1`, at offset 0.
  - Location 1 is set with `glVertexAttribPointer(1, 1, GL_INT, GL_FALSE, 0, 0)`, the non-`I` form.
  - Positions come from `gl_VertexID` (a full-screen triangle), so only the code attribute reads the buffer.
- **`D1`:** a program with `layout(location=1) in float code;`. No conversion; the GPU reads the buffer directly. Assert `MGL_STAT_ATTRIB_CONVERSIONS` +0.
- **Write:** codes `[0, 12)` = `7`. Staged +1.
- **`D2`:** a program with `layout(location=1) in int code;` → `frag = code == 7 ? green : red`. `MGL_STAT_ATTRIB_CONVERSIONS` +1, waits +1.
- **Expect:** pixel green.
- **Ordering:** `D1` must not convert. A conversion cached before the write would make `prepareCPUWrite` refuse staging, and the precondition assert would catch that.

### Test 6: `tests/gpu/test_pipeline_statistics.c`

**`GPU_TEST(pipeline_statistics, staged_restart_index_counts_in_vertices_submitted)`**
- **Guard:** skip like the file's other tests if the extension is missing.
- **Setup:**
  - `GL_PRIMITIVE_RESTART_FIXED_INDEX` on.
  - Element buffer 1 MiB `{0,1,2,3,4,5}`.
  - `D1`: a plain `GL_TRIANGLE_STRIP` draw of 6 indices, outside any query.
- **Write:** index 2 = `0xFFFF`. Staged +1.
- **`D2`:** inside a `GL_VERTICES_SUBMITTED_ARB` query, the same draw.
- **Expect:**
  - result **5**;
  - before the fix it is 6;
  - waits +1.

### Test 7: `tests/gpu/test_pixel_unpack_buffer.c`

**Case a: `GPU_TEST(pixel_unpack_buffer, staged_write_reaches_a_texture_upload)`**
- **Setup:**
  - Buffer 1 MiB, bound as `GL_ARRAY_BUFFER` for `D1`, whose positions read bytes `[0, 48)`.
  - Then bind it as `GL_PIXEL_UNPACK_BUFFER`.
- **Write:** `[0, 16)` = four RGBA8 green texels. Staged +1.
- **Upload:** `glTexSubImage2D` 2×2 from offset 0. Waits +1.
- **Expect:** sampling or reading the texture gives green.

**Case b: `GPU_TEST(pixel_unpack_buffer, read_pixels_into_a_buffer_then_upload_from_it)`**
- **Steps:**
  1. Clear the framebuffer to blue.
  2. `glReadPixels` 2×2 `GL_RGBA, GL_UNSIGNED_BYTE` into a buffer bound as `GL_PIXEL_PACK_BUFFER`.
  3. Unbind pack, bind the same buffer as unpack.
  4. `glTexSubImage2D` from it, with no `glFinish`, then draw the texture to a second region.
- **Expect:** blue.
- This covers the missing `mglBufferFinishReads`.
- **If it passes before the fix** (the read was not deferred), keep it as a guard and say so in the report. Do not count it as the site's failing test.

### Regression

The S4 tests in these files must still pass unchanged:
- `test_perf.c`
- `test_buffer_uniform.c`
- `test_buffer_texture.c`
- `test_ssbo.c`
- `test_draw_indirect.c`
- `test_draw_variants.c`
- `test_shared_contexts.c`

Then run the full GPU suite.

---

## 6. Counters and benchmarks

No new counters. Wait counts go through the existing `MGL_STAT_GPU_WAITS`.

The bench recipes use none of these: geometry shaders, transform feedback, fans/loops/adjacency, primitive restart, pipeline-statistics queries or pixel-unpack buffers (checked by grepping `tests/bench/*.c`). So in each bench, `indicesReadOnCPU` is false and §4 never runs.

The only new per-draw cost is the attribute loop. Per enabled attribute it costs one `cpuCopyMayLag` test. `mglAttribNeedsConversion` runs only for buffers with a pending GPU write.

| Bench | GPU waits / frame | Render passes / frame | Staged / direct | cpu_ms |
|---|---|---|---|---|
| `stream_submit` | unchanged (0) | unchanged (1) | unchanged | ≤ +1% |
| `stream_submit_wrap` | unchanged | unchanged | unchanged | ≤ +1% |
| `game_frame_ranged` | unchanged (0) | unchanged | unchanged | ≤ +1% |
| `game_frame` | unchanged | unchanged | unchanged | ≤ +1% |
| `stream_buffer_*` | unchanged | unchanged | unchanged | ≤ +1% |

**Stop conditions:**
- If any wait or pass count moves, stop and send the trace. The cause would be a bench attribute needing conversion on a buffer that is written while busy. The fix must not be "skip the sync".
- If cpu_ms rises by more than 1%, send a profile of `syncCPUReads`.

---

## 7. Out of scope (documented gaps)

- **RGB32 buffer-texture widening** (§1 row 15): runs during texture binding, inside encoding. It is stale only after a shader write into an RGB32 TBO's buffer; staging is already refused. A fix needs the sync moved to the C layer over all bound texture units. Separate item.
- **CPU writers that bypass `prepareCPUWrite`:**
  - the `rendering.c` CPU read-pixels path into PACK buffers;
  - the `textures.c` `glGetTexImage`/`glGetCompressedTexImage`-into-PBO sites, those that compute `pixels = ... pbo->data.buffer_data + offset` after `mglBufferFinishReads(ctx, pbo)`;
  - `query.c` `queryIntoBuffer`.

  Each can be overwritten later by an older pending staged blit, or can race a GPU read. Proposed as S8; same pattern, `prepareCPUWrite`-style.
- **`readIndirect:`** full wait → ranged wait. A performance item, not a correctness one.

---

## 8. GL conformance risks

| Risk | Assessment |
|---|---|
| Waiting is visible to GL | No. GL requires commands to behave as if executed in order (§2.1). An implicit wait only restores that. Cost is performance, never results. |
| Range too narrow (a reader touches bytes outside its synced range) | Element ranges are exactly `[indices, indices + count*elem)`, matching every reader: `drawGeometry:` and `prepareFeedbackGather:` read `count` elements from `_gsElementOffset`, which `resolveIndices:` sets from the same `indices`; `primitive_expand_elements` reads `count` from `offset`; `countDraw` reads `count` from `at`. Attribute ranges run from the binding offset to the buffer end, a superset of `convertedVertexBuffer:`'s `[at, at + (n-1)*stride + elem)`. |
| Predicate misses a CPU-index path | `indicesReadOnCPU` is a superset of `drawGeometry:`'s `indexed && !tess` (it ignores `tess`), of `prepareFeedbackGather:`'s conditions (it ignores mode, culls and the `rewritten_src` test), of `expandDraw:` (`primitive_mode_needs_expand` plus restart lists), and of `countDraw` (statistics with restart). A new CPU index reader added later must extend it. Add a comment at `drawGeometry:`, `prepareFeedbackGather:` and `expandDraw:` pointing at `indicesReadOnCPU`. |
| Restart lists now wait where they silently drew wrong | A frame that streams indices into a busy element buffer with restart on and list modes gets +1 wait per overlapping draw. That is correct, and slower than today's wrong output. Reported as a risk, not fixed. GPU-side restart compaction is a separate design. |
| Untracked buffers (bindless-resident or multi-context, per S4) | `prepareCPUReadRange` waits for the whole GPU when `gpu_written` and not idle, so a CPU-index draw over such a buffer waits every time the GPU is busy. Correct; perf only. |
| Persistent and coherent mappings | The app's writes through a persistent mapping go straight into the CPU copy, so staging never applies. A shader write into a persistently mapped element buffer followed by a CPU-index draw now waits. GL requires the app to sync there anyway (`glMemoryBarrier` / fence); waiting is a superset. |
| Pixel-unpack wait ordering | A deferred `glReadPixels` into a PBO followed by an upload from it now completes the read first. GL §8.4.4 / §18.2 require the upload to see the pack result. This fixes conformance. |
| Shared contexts | S4 poisons busy tracking with more than one context, so the untracked full-wait path applies. No cross-context hazard is added. |

---

## 9. Order of work

1. §2 helper, then §3.1 rename. Build.
2. Write tests 1–7 in their existing files. Run them on the unfixed tree and record each failure, including case 7b's outcome.
3. §3.2–§3.3 sync and call sites, and §4 unpack sites.
4. Run tests 1–7 (must pass), then the S4 regression files, then the full GPU suite.
5. Benches per §6 (`stream_submit`, `stream_submit_wrap`, `game_frame_ranged`, `game_frame`, `stream_buffer_*`). Report waits, passes, staged/direct and cpu_ms against the pre-change baseline.
6. One commit: a single-sentence summary, a blank line, then bullets. No AI attribution.

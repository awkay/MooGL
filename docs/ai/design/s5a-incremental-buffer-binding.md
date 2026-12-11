> Design note written before implementation, during the performance pass that ended at commit `bba61f7`. Line numbers and quoted code are those of the tree at the time.
> The code and its tests are the authority now; `README.md` in this directory says what later changes superseded.

# S5a — incremental buffer binding (vertex and fragment stages)

Depends on: S0 (already being applied; its `updateDirtyBuffer` body, `orphanBuffer:size:` and `MGL_STAT_BUFFERS_MADE` are assumed present). Apply order is S0, S5a, S5b, S5c.
Touches: `src/MGLRenderer.m`, `include/glm_context.h`, `include/MGLContext.h`, `src/glm_context.c`, `src/buffers.c` (`newBuffer` only), `tests/bench/*` (counters and two scenarios).
Others are editing `src/MGLRenderer.m` and the write path of `src/buffers.c` while you work. Line numbers move: **find every anchor by function name and the quoted code**. If a quote no longer matches, stop and report; do not guess.

## Goal

Today any of these re-sends *every* buffer slot of a stage:
- a dirty buffer (one `glUniform*` is enough: the post-chain check in `processGLState`);
- a VAO switch, a program switch, `DIRTY_BUFFER_BASE_STATE`;
- `renameBuffer:keepContents:` (a `glBufferSubData` into a busy buffer).

"Every slot" means, per stage:
- each uniform/storage/attribute slot (`setVertexBytes` / `setVertexBuffer`), even when unchanged;
- `bindAttribConstants` (800 B `setVertexBytes`, vertex stage), the 124-byte sizes table, the sample mask and point-coord flip (fragment);
- `fillPlainTable`: a 64–128 KB scratch buffer from `_scratchPool` per call (a `@synchronized` lock, a completion handler and a weak ref per call).

And a VAO switch re-maps the uniforms of every stage (`mapBuffersToMTL`), not just the attributes.
`setVertexBufferOffset:atIndex:` / `setFragmentBufferOffset:atIndex:` are never used.

Fix:
1. A per-stage, per-slot shadow of what the encoder holds. A binder still walks its map, but sends only slots that differ. Same buffer, new offset → `set*BufferOffset`.
2. Inline (`set*Bytes`) slots are identified by {GL buffer, offset, length, layout, *bind serial*}. The bind serial moves whenever anyone consumes the buffer's dirty bits.
3. Plain-uniform table: per-entry shadow; changed entries are copied into a per-command-buffer bump arena (one pooled chunk, one completion handler per command buffer).
4. VAO-only change re-maps only the vertex stage's attribute tail.
5. `renameBuffer:` stops forcing a full re-map.

Benchmarks: `draws_uniforms`, `program_switch_every`, `program_switch_30`, `game_frame`, `sprite_batch_ring`, plus two new scenarios (Benchmark section).

Shadowing applies only to the vertex and fragment stages of programs that are not mesh, not tessellating and not geometry programs. Mesh, task, tessellation, geometry and compute paths keep sending everything, exactly as today.

---

## Item 1 — counters

Add four counters, after the last entry of the enum in `include/MGLContext.h` (it ends with `MGL_STAT_BUFFERS_MADE`; if S5b's `MGL_STAT_TEXTURE_SETS` is already there, append after it). Add the comma on the previous line.

```c
    MGL_STAT_BUFFER_SETS,           // vertex/fragment buffer slots sent to the encoder (set*Buffer, set*Bytes, set*BufferOffset)
    MGL_STAT_BUFFER_OFFSET_SETS,    // of those, set*BufferOffset: same buffer, new offset
    MGL_STAT_UNIFORM_REMAPS,        // full re-maps of the stages' uniform and storage slots (mapBuffersToMTL)
    MGL_STAT_UNIFORM_CHUNKS         // uniform arena chunks taken from the scratch pool
```

- `include/glm_context.h`, `stats` struct: after `GLuint buffers_made;` add `GLuint buffer_sets; GLuint buffer_offset_sets; GLuint uniform_remaps; GLuint uniform_chunks;`.
- `src/glm_context.c`, `MGLget` switch, after `case MGL_STAT_BUFFERS_MADE: *data = ctx->stats.buffers_made; break;`, add one case each in the same form.
- `tests/bench/mgl_bench.c`: add the four to `kStats[]` (names `"buffer_sets"`, `"buffer_offset_sets"`, `"uniform_remaps"`, `"uniform_chunks"`) and raise `#define NSTATS` to match.

Increments are placed in the items below. Leave `MGL_STAT_BUFFER_REBINDS` exactly as it is: it still counts binder calls.

Commit: counters only.

---

## Item 2 — bind serial (no behaviour change)

**2a. `include/glm_context.h`, `BufferData_t`.** After `uint32_t        version;` add:

```c
    // moves whenever a binder consumes this buffer's dirty bits; a stage that
    // copied the bytes inline compares it to see if its copy is stale.
    // Unique across all buffers for all time (mglNextBindSerial).
    uint64_t        bind_serial;
```

Declare next to the other buffer prototypes in the same header: `uint64_t mglNextBindSerial(void);`

**2b. `src/buffers.c`.** Add above `Buffer *newBuffer(GLMContext ctx, GLenum target, GLuint name)`:

```c
uint64_t mglNextBindSerial(void)
{
    static uint64_t serial = 0;

    return __atomic_add_fetch(&serial, 1, __ATOMIC_RELAXED);
}
```

In `newBuffer`, after `bzero(ptr, sizeof(Buffer));` add `ptr->data.bind_serial = mglNextBindSerial();`.
Why: a buffer freed and a new one malloc'd at the same address must never match a shadow entry. With every serial unique, the pair (pointer, serial) never repeats.

**2c. `src/MGLRenderer.m`.** Add near `inlineable` (static helpers above `metalUniformLayout`):

```c
// Clears bits a binder has acted on. Clearing them moves the bind serial, so
// any other stage, encoder or context that copied the old bytes sees the
// change even though the bits are gone.
static inline void consumeBufferBits(Buffer *ptr, GLuint bits)
{
    if (ptr->data.dirty_bits & bits)
    {
        ptr->data.dirty_bits &= ~bits;
        ptr->data.bind_serial = mglNextBindSerial();
    }
}
```

Route **every** clear of a buffer's `data.dirty_bits` in `src/MGLRenderer.m` through it:
- `ptr->data.dirty_bits &= ~DIRTY_BUFFER_DATA;` becomes `consumeBufferBits(ptr, DIRTY_BUFFER_DATA);`
- in `updateDirtyBuffer:`, `ptr->data.dirty_bits &= ~DIRTY_BUFFER_ADDR;` becomes `consumeBufferBits(ptr, DIRTY_BUFFER_ADDR);`
- in `updateDirtyBuffer:`, S0's `ptr->data.dirty_bits = 0;` becomes `consumeBufferBits(ptr, ~0u);`

Find them all with:

```
grep -n "data.dirty_bits &= ~\|data.dirty_bits = 0" src/MGLRenderer.m
```

Expected sites, by method: `updateDirtyBuffer:` (2), `fillPlainTable:`, `bindVertexBuffersToCurrentRenderEncoder` (2), `bindMeshStageBuffers:stage:` (2), `bindFragmentBuffersToCurrentRenderEncoder` (2), `bindBuffersToComputeEncoder:` (2).
- Also run `grep -rn "data.dirty_bits &= ~\|data.dirty_bits = 0" src/*.c`. If any clear of a *buffer's* bits exists in a `.c` file, route it through an exported copy of the helper.
- `ctx->state.dirty_bits` clears are not buffer bits. Leave them.

Commit: "Give buffers a bind serial" (no behaviour change; full gpu suite must be unchanged).

---

## Item 3 — slot shadow for the vertex and fragment binders

### 3a. Data (`src/MGLRenderer.m`)

Above `@implementation MGLRenderer` (next to `MGLVertexLayout`):

```objc
// What one buffer slot of the vertex (0) or fragment (1) stage holds on the
// current render encoder. UNKNOWN means "send whatever is wanted".
enum { MGL_SLOT_UNKNOWN = 0, MGL_SLOT_BUFFER, MGL_SLOT_BYTES, MGL_SLOT_ZERO, MGL_SLOT_WORD,
       MGL_SLOT_SIZES, MGL_SLOT_CONSTANTS, MGL_SLOT_TABLE };
#define MGL_SHADOW_SLOTS 31

typedef struct {
    uint8_t       kind;
    uint8_t       laid;        // BYTES: made by metalUniformLayout
    uint32_t      length;      // BYTES
    void         *object;      // BUFFER: the id<MTLBuffer>; not retained, see invariant 2
    NSUInteger    value;       // BUFFER: the offset; WORD: the 32-bit value
    const Buffer *src;         // BYTES: the GL buffer the bytes came from
    GLintptr      src_offset;  // BYTES
    uint64_t      serial;      // BYTES: src->data.bind_serial after the send
} MGLSlotShadow;

static bool bufferShadowable(Program *p)
{
    return p && !mglProgramIsMesh(p) && !p->tess.active && !mglProgramHasGeometry(p);
}
```

Ivars, in the block after `MGLVertexLayout            _builtLayout;`:

```objc
    // what each vertex/fragment buffer slot holds on _currentRenderEncoder
    MGLSlotShadow              _slotShadow[2][MGL_SHADOW_SLOTS];
    uint32_t                   _sizesShadow[2][31];
    // a stage whose slots something else wrote since its binder last ran
    uint8_t                    _bufferBindPending;
```

### 3b. Forget helpers

```objc
- (void) forgetBufferShadow
{
    memset(_slotShadow, 0, sizeof _slotShadow);
    [self forgetTableShadow];          // item 4; until then an empty method

    // only a shadowed program needs its binders run to put slots back; the
    // others send everything whenever they bind, and forcing their binders
    // every draw would cost them
    if (bufferShadowable(ctx->state.program))
        _bufferBindPending = 3;
}

// For any write to a vertex (s 0) or fragment (s 1) buffer slot that does not
// go through the shadowed senders below
- (void) forgetBufferSlot: (int) s index: (NSUInteger) i
{
    if (i < MGL_SHADOW_SLOTS)
        _slotShadow[s][i].kind = MGL_SLOT_UNKNOWN;
    if (bufferShadowable(ctx->state.program))
        _bufferBindPending |= (uint8_t)(1u << s);
}
```

`_bufferBindPending` is read only in the post-chain check (3f), which runs only with an encoder. After `newRenderEncoder` has run the binders, the pending pass finds every slot matching and sends nothing.

### 3c. Senders

Each one is a no-op when the slot already holds what is asked, otherwise sends and records. `on` is `bufferShadowable(ctx->state.program)`. With `on` false they always send and record nothing.

```objc
- (void) sendBuffer: (id<MTLBuffer>) b offset: (NSUInteger) o stage: (int) s index: (NSUInteger) i
{
    MGLSlotShadow *sh = (i < MGL_SHADOW_SLOTS && bufferShadowable(ctx->state.program)) ? &_slotShadow[s][i] : NULL;

    if (sh && sh->kind == MGL_SLOT_BUFFER && sh->object == (__bridge void *)b)
    {
        if (sh->value == o)
            return;

        // Apple's BufferBindings guidance: only the offset moved
        if (s == 0) [_currentRenderEncoder setVertexBufferOffset: o atIndex: i];
        else        [_currentRenderEncoder setFragmentBufferOffset: o atIndex: i];
        sh->value = o;
        ctx->stats.buffer_sets++;
        ctx->stats.buffer_offset_sets++;
        return;
    }

    if (s == 0) [_currentRenderEncoder setVertexBuffer: b offset: o atIndex: i];
    else        [_currentRenderEncoder setFragmentBuffer: b offset: o atIndex: i];
    ctx->stats.buffer_sets++;

    if (sh)
    {
        memset(sh, 0, sizeof *sh);
        sh->kind = MGL_SLOT_BUFFER;
        sh->object = (__bridge void *)b;
        sh->value = o;
    }
}

// whether slot i already holds len bytes of src from off, as they are now
- (bool) slot: (int) s index: (NSUInteger) i holds: (const Buffer *) src offset: (GLintptr) off
       length: (size_t) len laid: (bool) laid
{
    if (i >= MGL_SHADOW_SLOTS || !bufferShadowable(ctx->state.program))
        return false;

    const MGLSlotShadow *sh = &_slotShadow[s][i];

    if (src == NULL)
        return sh->kind == MGL_SLOT_ZERO;

    return sh->kind == MGL_SLOT_BYTES && sh->src == src && sh->src_offset == off &&
           sh->length == len && sh->laid == laid && sh->serial == src->data.bind_serial &&
           !(src->data.dirty_bits & (DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR));
}

// sends bytes copied from src (NULL: the zero word), then consumes src's bits
- (void) sendBytes: (const void *) p length: (size_t) len stage: (int) s index: (NSUInteger) i
              from: (Buffer *) src offset: (GLintptr) off laid: (bool) laid
{
    if (s == 0) [_currentRenderEncoder setVertexBytes: p length: len atIndex: i];
    else        [_currentRenderEncoder setFragmentBytes: p length: len atIndex: i];
    ctx->stats.buffer_sets++;

    if (src)
        consumeBufferBits(src, DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR);

    if (i < MGL_SHADOW_SLOTS && bufferShadowable(ctx->state.program))
    {
        MGLSlotShadow *sh = &_slotShadow[s][i];

        memset(sh, 0, sizeof *sh);
        sh->kind = src ? MGL_SLOT_BYTES : MGL_SLOT_ZERO;
        sh->src = src;
        sh->src_offset = off;
        sh->length = (uint32_t)len;
        sh->laid = laid;
        sh->serial = src ? src->data.bind_serial : 0;
    }
}

- (void) sendWord: (uint32_t) v stage: (int) s index: (NSUInteger) i
{
    MGLSlotShadow *sh = (i < MGL_SHADOW_SLOTS && bufferShadowable(ctx->state.program)) ? &_slotShadow[s][i] : NULL;

    if (sh && sh->kind == MGL_SLOT_WORD && sh->value == v)
        return;

    if (s == 0) [_currentRenderEncoder setVertexBytes: &v length: sizeof v atIndex: i];
    else        [_currentRenderEncoder setFragmentBytes: &v length: sizeof v atIndex: i];
    ctx->stats.buffer_sets++;

    if (sh)
    {
        memset(sh, 0, sizeof *sh);
        sh->kind = MGL_SLOT_WORD;
        sh->value = v;
    }
}
```

Inline ADDR consumption: the old inline paths cleared only `DIRTY_BUFFER_DATA`, and `updateDirtyBuffer:` cleared `DIRTY_BUFFER_ADDR` for small buffers. Consuming both in `sendBytes:` is deliberate. Without it, a leftover ADDR bit is consumed later, the serial moves, and the slot is sent a second time.

### 3d. Layout length without the copy

Split `metalUniformLayout`. Its checks up to `if (vectors * 16 > room || have > vectors * 12) return 0;` become:

```c
static size_t metalUniformLayoutLength(const BufferMap *map, const Buffer *buf, size_t room)
```

It returns `vectors * 16` or 0, and copies nothing. `metalUniformLayout` calls it and then does the `memset`/`memcpy` loop. Same results for every caller.

### 3e. `bindVertexBuffersToCurrentRenderEncoder` and `bindFragmentBuffersToCurrentRenderEncoder`

Keep the walk, the routing order (laid → converted (vertex only) → inline → Metal buffer), the error checks and `ctx->stats.buffer_rebinds++`. Change only how each slot is sent. With `s` = 0 (vertex) / 1 (fragment) and `i = map->buffer_base_index`:

- **Entry.** If `!bufferShadowable(ctx->state.program)`, call `[self forgetBufferShadow]` first. Nothing is recorded while off, so the next shadowable binder starts from UNKNOWN.

- **Laid route.** Current:

  ```objc
            GLubyte laid[4096];
            size_t laid_len = metalUniformLayout(map, ptr, laid, sizeof laid);

            if (laid_len)
            {
                [_currentRenderEncoder setVertexBytes: laid length: laid_len atIndex: map->buffer_base_index];
  ```

  Becomes:
  ```objc
  size_t laid_len = metalUniformLayoutLength(map, ptr, 4096);
  if (laid_len)
  {
      if (![self slot: s index: i holds: ptr offset: map->offset length: laid_len laid: true])
      {
          metalUniformLayout(map, ptr, laid, sizeof laid);
          [self sendBytes: laid length: laid_len stage: s index: i from: ptr offset: map->offset laid: true];
      }
      continue;
  }
  ```

  The old explicit clear of `DIRTY_BUFFER_DATA` goes away: `sendBytes:` consumes. A skipped slot has no pending bits, by the `holds:` check.

- **Converted route (vertex).** `[self sendBuffer: converted offset: 0 stage: 0 index: i];`

- **Inline route.** The `!writable && ptr->size < 4096 && ptr->data.mtl_data == NULL` branch.
  - When `inline_len > 0`: `if (![self slot: s index: i holds: ptr offset: offset length: inline_len laid: false]) [self sendBytes: … from: ptr offset: offset laid: false];`
  - When `inline_len <= 0` (the `none` word): `if (![self slot: s index: i holds: NULL …]) [self sendBytes: &none length: sizeof none … from: NULL offset: 0 laid: false];`
  - Then also `consumeBufferBits(ptr, DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR);`, which the old path did for DATA.

- **Metal buffer route.** Keep `bindMTLBuffer:` (vertex) / `processBuffer:` (fragment) creation. Replace `[_currentRenderEncoder setVertexBuffer:buffer offset:offset atIndex:map->buffer_base_index];` with `[self sendBuffer: buffer offset: (NSUInteger)offset stage: s index: i];`. Same for the fragment `setFragmentBuffer:`.

- **Sizes table.** Replace the unconditional `set*Bytes: sizes … atIndex: MGL_BUFFER_SIZES_MSL_SLOT` with:
  - skip when `bufferShadowable(...) && _slotShadow[s][MGL_BUFFER_SIZES_MSL_SLOT].kind == MGL_SLOT_SIZES && !memcmp(_sizesShadow[s], sizes, sizeof sizes)`;
  - otherwise send, `buffer_sets++`, and when shadowable set kind `MGL_SLOT_SIZES` and `memcpy` into `_sizesShadow[s]`.

- **Vertex: `[self bindAttribConstants];`** stays at the top. Change `bindAttribConstants` itself:
  - skip when shadowable, `_slotShadow[0][MGL_CONSTANT_ATTRIB_BUFFER_INDEX].kind == MGL_SLOT_CONSTANTS` and `ctx->state.attrib_constant_dirty == 0`;
  - otherwise send as now, `buffer_sets++`, set kind `MGL_SLOT_CONSTANTS` when shadowable, clear `attrib_constant_dirty` as now.

  The post-chain call `if (ctx->state.attrib_constant_dirty) [self bindAttribConstants];` stays.

- **Fragment: `[self bindSampleMask]; [self bindPointCoordFlip];`.**
  - `bindSampleMask`: replace its `setFragmentBytes: &mask …` with `[self sendWord: mask stage: 1 index: MGL_SAMPLE_MASK_MSL_SLOT];`.
  - `bindPointCoordFlip`: replace its `setFragmentBytes: &flip …` with `[self sendWord: flip stage: 1 index: MGL_POINT_COORD_FLIP_MSL_SLOT];`.
  - `bindDrawID:`: in the non-mesh `else` branch, replace `setVertexBytes: &draw_id …` with `[self sendWord: draw_id stage: 0 index: MGL_DRAW_ID_MSL_SLOT];`. The mesh branch is unchanged.

- **`fillPlainTable:`.** Unchanged in this item.
  - Before calling it, forget the table slot: `[self forgetBufferSlot: s index: MGL_PLAIN_TABLE_MSL_SLOT]` — but only when the list has an `in_table` entry.
  - Without that, a cached `UNKNOWN`/other entry at slot 20 could be wrong once the table is written there. Item 4 replaces this with a real shadow.

- **Exit.** `_bufferBindPending &= ~(1u << s);`

### 3f. When the binders run

Keep every existing call site; the binders are now cheap when nothing changed. Add two triggers.

New method:

```objc
// whether stage s (0 vertex, 1 fragment) must run its binder: a buffer bit is
// pending, something else wrote its slots, or a slot's inline copy is older
// than its buffer (another stage, encoder or context consumed the bits)
- (bool) stage: (int) s needsRebind: (BufferMapList *) list
{
    if (_bufferBindPending & (1u << s))
        return true;
    if ([self checkForDirtyBufferData: list])
        return true;
    if (!bufferShadowable(ctx->state.program))
        return false;

    for (GLuint k = 0; k < list->count; k++)
    {
        const BufferMap *map = &list->buffers[k];
        const MGLSlotShadow *sh;

        if (map->buf == NULL || map->in_table || map->buffer_base_index >= MGL_SHADOW_SLOTS)
            continue;

        sh = &_slotShadow[s][map->buffer_base_index];
        if (sh->kind == MGL_SLOT_BYTES && sh->src == map->buf && sh->serial != map->buf->data.bind_serial)
            return true;
    }

    return [self tableNeedsRebind: s list: list];      // item 4; until then return false
}
```

In `processGLState:`:
- In the post-chain block (`// a uniform write changes data behind a binding that's already set.`), replace
  `bool vertex_dirty = [self checkForDirtyBufferData: &ctx->state.vertex_buffer_map_list];` with `bool vertex_dirty = [self stage: 0 needsRebind: &ctx->state.vertex_buffer_map_list];`, and the fragment line with `stage: 1`.
- In the `else if (ctx->state.dirty_bits & DIRTY_BUFFER)` branch, make the same replacement for `vertex_data` / `fragment_data`.
- Both checks are still computed before either stage is bound. Keep that order.

### 3g. Reset and invalidation — every event

Whole shadow (`forgetBufferShadow`):

| Event | Where |
|---|---|
| A render encoder is created | `newRenderEncoder`, right after `_currentRenderEncoder.label = @"GL Render Encoder";` (before `updateCurrentRenderEncoder`, `drawScissoredClear:` and the binders) |
| `_currentRenderEncoder` becomes nil | `endRenderEncoding` (inside `if (_currentRenderEncoder)`), `emergencyResetMetalState`, and the `"Active render encoder detected"` branch of `newRenderEncoder`. Belt and braces: the creation reset alone is sufficient. |
| A draw with a non-shadowable program (mesh, tessellating, geometry) | top of `processGLState:` when `draw_command && !bufferShadowable(ctx->state.program)`. Their draw paths write slots outside the senders. |

Not reset, and why:
- **Program switch / relink.** The shadow describes the encoder, not the program. A new program's slots are compared against what the encoder holds.
  - Relink keeps the program's `uniform_constants.buffers[]` (freed only on program delete), so a relink alone changes no bytes and no slot needs re-sending; any later uniform write sets `DIRTY_BUFFER_DATA`. If relink resizes or re-specifies a buffer it goes through `initBufferData` (sets `DIRTY_BUFFER_ADDR`). Slot numbers that move are caught because slots are compared one by one.
  - Relink changes MSL slot numbers? Then the comparison is by slot, so changed slots are re-sent.
- **Buffer orphan (S0 `orphanBuffer:size:`), rename, `glBufferData` realloc.** A Metal-buffer slot is keyed by the `id<MTLBuffer>`, which changes. An inline slot is keyed by serial and bits, which are set by these paths.
- **Buffer delete + new buffer at the same address or name.** Serial is unique (2b).
- **Context switch (`MGLsetCurrentContext`).** Each context has its own `MGLRenderer` and its own encoder.
  - Shared buffers written by another context set bits, or move the serial when that context consumes them. `stage:needsRebind:` catches both.
- **New command buffer.** An encoder never spans command buffers, so the encoder reset covers it.

Single slots (`forgetBufferSlot:index:`), after every write to a vertex/fragment buffer slot of `_currentRenderEncoder` that is not one of the senders:

| Method | Slot(s) |
|---|---|
| `drawScissoredClear:` | after `[_currentRenderEncoder setVertexBytes: &in …atIndex: 0]` / `setFragmentBytes: &in …`: stage 0 slot 0 and stage 1 slot 0 |
| `bindBindlessToRenderEncoder` | each `vs->slot[i]` (stage 0) and `fs->slot[i]` (stage 1) it sets |
| `setUpTransformFeedback:…` | each `program->xfb.buffer_slot[b]` it sets with `setVertexBuffer:` (stage 0) |
| `drawCulled:…` | `program->cull.cap_out_slot` after its `setVertexBuffer: cull_buf …` (stage 0) |
| `bindTexturesForStage:` vertex wrapper | in `setParams:` → stage 0 `MGL_VERTEX_TEX_PARAM_MSL_SLOT`; in `setTable:` → stage 0 `MGL_TEX_TABLE_MSL_SLOT` (0) |
| `bindTexturesForStage:` fragment wrapper | in `setParams:` → stage 1 `MGL_TEX_PARAM_MSL_SLOT`; in `setTable:` → stage 1 `MGL_TEX_TABLE_MSL_SLOT` (0) |
| `bindTexturesForStageAsVertex:` | same as the vertex wrapper (tessellation only, but keep it correct) |

- **S5b note.** S5b wraps the `setParams:` blocks with its own skip. Its implementer must keep these `forgetBufferSlot` calls inside the branch that actually sends.
- Geometry, tessellation and mesh paths (`drawGeometry:`, `drawGeometryOutput:…`, `bindTessBuffersToRenderEncoder`, `runTessellationForCount:`) need no per-slot forget: those programs are non-shadowable, and the shadow is forgotten at their draw.

Completeness check (do it, and report the list in your commit message):

```
grep -n "_currentRenderEncoder set\(Vertex\|Fragment\)\(Buffer\|Bytes\|BufferOffset\)" src/MGLRenderer.m
```

Every hit must be:
- inside a sender;
- in a non-shadowable path (geometry/tess/mesh);
- or followed by `forgetBufferSlot`.

Any other hit → stop and report.

### 3h. Invariants

1. For each stage s and slot i: `_slotShadow[s][i].kind != UNKNOWN` ⇒ the encoder's slot i holds exactly what the entry says.
2. `object` is unretained. This is safe because a render encoder's command buffer retains every buffer bound on it (command buffers here are made with `commandBuffer`, retained references). While the encoder lives, the pointer cannot be reused by another object.
   - Check `grep -n "UnretainedReferences" src/MGLRenderer.m` is empty. If not → stop.
3. A skipped inline slot never has `DIRTY_BUFFER_DATA`/`DIRTY_BUFFER_ADDR` pending (the `holds:` test).
4. S0's must-hold 1 still holds: `DIRTY_BUFFER_DATA` is cleared only by an inline send/consume or the table fill.

### 3i. Tests for item 3

All tests go in **existing** files, inside the existing suites; never create a test file. Helpers: `stat()`, `pixel()`, `IS()`, `mgl_fullscreen_quad`, `mgl_build_program`, `mgl_target_create`/`_bind`/`_destroy`, `mgl_drain_errors`.

`tests/gpu/test_perf.c`, modelled on `GPU_TEST(perf, a_mapped_vertex_buffer_is_not_rebound_on_every_draw)`:

1. **`GPU_TEST(perf, same_state_draws_send_no_buffers)`**
   - Setup: `VS` + a fragment shader with `uniform vec4 colour;` writing it.
   - Do: set colour, warm-up draw, read `MGL_STAT_BUFFER_SETS`, then 20 × `glDrawArrays`.
   - Assert: +0; pixel is the colour.
2. **`GPU_TEST(perf, a_uniform_change_sends_only_its_slot)`**
   - Do: same program; warm-up draw; then 10 × (`glUniform4f` new colour, draw).
   - Assert: `MGL_STAT_BUFFER_SETS` +10 exactly; final pixel is the last colour.
3. **`GPU_TEST(perf, a_ubo_range_moved_on_one_buffer_sends_only_the_offset)`**
   - Setup: one 64 KiB UBO, colour at offset 0 (red) and at offset `GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT` (green); `FS_UBO`.
   - Do: `glBindBufferRange(…, 0, align)`, draw; read both counters; `glBindBufferRange(…, align, align)`, draw.
   - Assert: `MGL_STAT_BUFFER_OFFSET_SETS` +1, `MGL_STAT_BUFFER_SETS` +1, pixel green.
4. **`GPU_TEST(perf, a_vao_switch_with_one_program_sends_only_its_vertex_buffers)`**
   - Setup: two VAOs, each with its own VBO (one attribute).
   - Do: warm up both (draw A, draw B, draw A); read `MGL_STAT_BUFFER_SETS`; bind B, draw.
   - Assert: +1.

Stale-shadow behaviour tests (pixel-verified, no `glFinish` between the draws unless stated):

`tests/gpu/test_buffer_uniform.c`, modelled on `GPU_TEST(buffer_uniform, irises_four_blocks_each_read_their_own_buffer)`:

5. **`GPU_TEST(buffer_uniform, a_ubo_range_moved_between_draws_reads_the_new_range)`** — both a 64 KiB buffer (Metal-buffer route) and a 1 KiB buffer (inline route, offsets 0 and 256). Each:
   - Do: scissor the left half, draw with range 0 (red); scissor the right half, draw with range 256 (green).
   - Assert: left red, right green.
6. **`GPU_TEST(buffer_uniform, a_ubo_orphaned_between_draws_reads_the_new_contents)`**
   - Do: draw left half with a red UBO; `glBufferData(NULL)` + `glBufferSubData(green)` on the same buffer; draw right half.
   - Assert: left red, right green.
   - Do it for 64 KiB and 1 KiB.
7. **`GPU_TEST(buffer_uniform, a_ubo_deleted_and_regenerated_reads_the_new_one)`**
   - Do: 1 KiB UBO red at binding 0, draw left; `glDeleteBuffers`; `glGenBuffers` (record whether the name repeats, don't require it); fill green, bind at binding 0, draw right.
   - Assert: left red, right green.
8. **`GPU_TEST(buffer_uniform, one_small_ubo_read_by_both_stages_updates_both)`**
   - Setup: a 1 KiB UBO with `vec4 offset; vec4 colour;`. The VS reads `offset.x` to shift the quad; the FS reads `colour`.
   - Do: draw; `glBufferSubData` both fields; draw.
   - Assert: the quad moved and has the new colour. (One stage's consume must not hide the change from the other.)

`tests/gpu/test_draw.c`, near `GPU_TEST(uniform, a_program_bound_mid_pass_reads_its_own)`:

9. **`GPU_TEST(uniform, a_vao_switch_with_one_program_keeps_the_uniforms)`**
   - Setup: VAO A = left quad, VAO B = right quad; FS with `uniform vec4 colour`.
   - Do: colour red, draw A; colour green, bind B, draw B; bind A, draw A (no uniform call).
   - Assert: left green, right green.
10. **`GPU_TEST(uniform, a_relinked_program_reads_its_reset_uniform)`**
    - Do: colour green, draw left; `glLinkProgram` the same program again, draw right without setting colour.
    - (No assertion on the value right after relink: this backend does not reset uniforms on link, a pre-existing bug outside S5a.)
    - Then `glUniform4f` blue, draw right; assert right is blue.
11. **`GPU_TEST(draw, a_scissored_clear_between_draws_keeps_the_draw_uniforms)`**
    - Setup: FS with a UBO at binding 0 (the slot `drawScissoredClear:` overwrites); colour green.
    - Do: draw; enable scissor on the left half, `glClear(GL_COLOR_BUFFER_BIT)` red; disable scissor, draw the right half.
    - Assert: left red, right green.

`tests/gpu/test_vertex_binding_stride.c`, modelled on `GPU_TEST(vertex_binding_stride, a_zero_stride_binding_repeats_one_element)`:

12. **`GPU_TEST(vertex_binding_stride, a_new_offset_on_the_bound_vertex_buffer_moves_the_quad)`**
    - Setup: one 64 KiB VBO holding a left quad at 0 and a right quad at 32 KiB.
    - Do: `glBindVertexBuffer(0, vbo, 0, stride)`, draw red; `glBindVertexBuffer(0, vbo, 32768, stride)`, draw green.
    - Assert: left red, right green.
    - Repeat with a 2 KiB VBO (inline route) and offsets 0/1024.

Run after this item: `test_perf`, `test_buffer_uniform`, `test_draw`, `test_vertex_binding_stride`, `test_plain_uniforms`, `test_program_uniform`, `test_uniform_*`, `test_compat_profile`, `test_compat`, `test_transform_feedback`, `test_cull_distance`, `test_bindless`, `test_layered_rendering`, `test_multisample`, `test_geometry_shader`, `test_tessellation`, `test_mesh_shader`.
- Command: `make tests && build/mgl_tests --filter <name>`.
- Then the full suite.

Commit: "Send only the buffer slots that changed".

---

## Item 4 — uniform arena and incremental plain table

### 4a. Arena (`src/MGLRenderer.m`)

Ivars (same block as 3a):

```objc
    // plain uniform copies for the current command buffer, bump allocated
    id<MTLBuffer>              _arenaChunk;
    NSUInteger                 _arenaUsed;
    id<MTLCommandBuffer>       _arenaCommandBuffer;   // strong: identity must not be reused
```

```objc
#define MGL_UNIFORM_CHUNK ((NSUInteger)256 << 10)

// len bytes, 16-aligned, valid until the current command buffer completes
- (uint8_t *) arenaTake: (size_t) len buffer: (id<MTLBuffer> *) out offset: (NSUInteger *) at
{
    id<MTLCommandBuffer> cb = _currentCommandBuffer;
    NSUInteger n = ((NSUInteger)len + 15) & ~(NSUInteger)15;

    if (n == 0)
        n = 16;

    if (_arenaChunk == nil || _arenaCommandBuffer != cb || _arenaUsed + n > _arenaChunk.length)
    {
        // the old chunk goes back to the pool when the command buffer it was
        // taken for completes; nothing else to do with it here
        _arenaChunk = [_scratchPool bufferOfLength: MAX(MGL_UNIFORM_CHUNK, n) forCommandBuffer: cb];
        _arenaCommandBuffer = cb;
        _arenaUsed = 0;

        if (_arenaChunk == nil)
            return NULL;

        ctx->stats.uniform_chunks++;
    }

    *out = _arenaChunk;
    *at = _arenaUsed;
    _arenaUsed += n;
    return (uint8_t *)_arenaChunk.contents + *at;
}
```

Wherever the code drops `_currentCommandBuffer` for good (teardown / `dealloc`, `emergencyResetMetalState`), also nil `_arenaChunk` and `_arenaCommandBuffer`.

### 4b. Table shadow

```objc
typedef struct {
    const Buffer *src;
    uint64_t      serial;
    GLintptr      offset;
    uint32_t      length;
    uint8_t       laid;
    uint64_t      addr;        // GPU address of the copy
} MGLTableShadow;

#define MGL_TABLE_SHADOW_MAX 256
    MGLTableShadow             _tableShadow[2][MGL_TABLE_SHADOW_MAX];   // ivar
    GLuint                     _tableShadowEntries[2];                 // ivar
```

`forgetTableShadow` zeroes `_tableShadowEntries[0..1]`.

### 4c. `fillPlainTable:setBytes:use:` → `fillPlainTable:stage:setBytes:use:`

Add a `stage:` argument:
- `0` / `1` from the vertex and fragment binders;
- `-1` from `bindMeshStageBuffers:stage:`, `bindTessBuffers:stage:toComputeEncoder:`, `bindTessBuffersToRenderEncoder` and `bindBuffersToComputeEncoder:`.

New body:
1. Compute `entries` exactly as now (max `buffer_base_index + 1` over `in_table` maps with `buf && buf->data.buffer_data`). Return if 0.
2. `bool shadow = stage >= 0 && bufferShadowable(ctx->state.program) && entries <= MGL_TABLE_SHADOW_MAX && _slotShadow[stage][MGL_PLAIN_TABLE_MSL_SLOT].kind == MGL_SLOT_TABLE && _tableShadowEntries[stage] == entries;`
3. `uint64_t table[entries]` zeroed (heap if `entries > 256`). `bool changed = !shadow;` Keep a small list of distinct chunks written this call (at most a few).
4. For each `in_table` map with a buffer (idx = `buffer_base_index`):
   - `laid_len = metalUniformLayoutLength(map, ptr, 4096)`; `len = laid_len ? laid_len : (ptr->size > map->offset ? ptr->size - map->offset : 0)`.
   - If `shadow` and the entry `_tableShadow[stage][idx]` matches `src == ptr`, `offset == map->offset`, `length == len`, `laid == (laid_len != 0)`, `serial == ptr->data.bind_serial`, and `!(ptr->data.dirty_bits & (DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR))`, then `table[idx] = entry.addr; continue;`
   - Else take `dst = [self arenaTake: len …]`; on NULL return as today (draw goes ahead without the table, as now). Copy:
     - laid: `metalUniformLayout(map, ptr, dst, len)`;
     - else `memcpy(dst, (const GLubyte *)ptr->data.buffer_data + map->offset, len)`.
   - `table[idx] = chunk.gpuAddress + at;` `consumeBufferBits(ptr, DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR);`
   - When `stage >= 0` and `idx < MGL_TABLE_SHADOW_MAX`, record the entry (serial *after* the consume).
   - `changed = true`; remember `chunk`.
5. If `changed`:
   - `setBytes(table, entries * 8, MGL_PLAIN_TABLE_MSL_SLOT)`; `ctx->stats.buffer_sets++`;
   - `use(chunk)` for each distinct chunk written this call;
   - when `stage >= 0`: set `_slotShadow[stage][MGL_PLAIN_TABLE_MSL_SLOT].kind = MGL_SLOT_TABLE` (other fields 0) and `_tableShadowEntries[stage] = entries`.
6. If not changed: nothing is sent. Every chunk the unchanged entries point into was made resident with `useResource` on this encoder when it was written, because the table shadow is reset with the encoder.

Remove the `_scratchPool bufferOfLength:` call and the per-entry `+ 4096` over-reservation.
Remove item 3e's temporary `forgetBufferSlot … MGL_PLAIN_TABLE_MSL_SLOT` before the call.

`tableNeedsRebind:list:` (used by 3f) returns true when the stage's table shadow is valid and an `in_table` entry's `serial != buf->data.bind_serial`. Otherwise it returns false: pending bits are already caught by `checkForDirtyBufferData`.

Why an arena chunk survives: it was taken with `bufferOfLength:forCommandBuffer:` for the command buffer the encoder records into. It returns to the pool only from that command buffer's completion handler. `_arenaCommandBuffer` is strong, so a new command buffer at a recycled address cannot be mistaken for the old one.

### 4d. Tests for item 4

`tests/gpu/test_perf.c`:

13. **`GPU_TEST(perf, a_plain_uniform_table_change_takes_one_arena_chunk)`**
    - Setup: FS with 17 `uniform float u0..u16;` (more than 8 plain and more than 16 in all → `plain_table`), output `vec4(sum/17, 0, 0, 1)`.
    - Do: one warm-up draw, then `glFinish`, then a second warm-up draw (it opens the new encoder and sends every slot once). Read `MGL_STAT_UNIFORM_CHUNKS` and `MGL_STAT_BUFFER_SETS`. Then 50 × (`glUniform1f(u[k % 17], …)`, draw) with no flush.
    - Assert: chunks rose by 0 (the second warm-up took this command buffer's chunk).
    - Assert: buffer sets rose by exactly 50 (the table slot only).
    - Assert: pixel red channel matches the final sum (±2).

`tests/gpu/test_program_uniform.c`, next to `GPU_TEST(program_uniform, more_plain_uniforms_than_buffer_slots)` (reuse its shader shape):

14. **`GPU_TEST(program_uniform, a_table_uniform_changed_between_draws_is_seen_by_each_draw)`**
    - Do: four draws into four quarters (scissor), each preceded by changing one table uniform.
    - Do: then `glFlush` (new command buffer), change one, draw a fifth area.
    - Do: then bind a second VAO with the same program, change one, draw a sixth area.
    - Assert: each area shows the value at its draw.

Run: as item 3, plus `test_scratch`, `test_memory`.
Commit: "Copy only changed plain uniforms, into a per-command-buffer arena".

---

## Item 5 — VAO-only change re-maps only the vertex attributes

### 5a. Split `mapGLBuffersToMTLBufferMap:stage:`

Move the body of `if (stage == _VERTEX_SHADER) { int vao_buffer_start; … }` (the attribute mapping) into:

```objc
// The vertex stage's attribute slots, after its first `first` entries (the
// uniform and storage slots, which this leaves alone)
- (bool) mapVertexAttributes: (BufferMapList *) buffer_map from: (GLuint) first
```

- It begins with `buffer_map->count = first;` and clears `converted` for entries `[first, MAX_MAPPED_BUFFERS)`.
- Then it runs the moved code with `vao_buffer_start = first`, including the `attrib_slot` scan over `[0, first)`.
- `mapGLBuffersToMTLBufferMap` calls it with `buffer_map->count` at that point.
- In `mapGLBuffersToMTLBufferMap`, the loop `for (int b = 0; b < MAX_MAPPED_BUFFERS; b++) buffer_map->buffers[b].converted = 0;` stays.

Ivars:
```objc
    // the vertex map's uniform part is current for this program
    Program                   *_vertexMapProgram;
    GLuint                     _vertexMapUniforms;
```

In `mapBuffersToMTL`:
- First set `_vertexMapProgram = NULL` and `ctx->stats.uniform_remaps++`.
- In the non-mesh branch, wrap the vertex mapping so that, on success, it records `_vertexMapProgram = ctx->state.program` and `_vertexMapUniforms` = the count before the attribute part. Record it inside `mapGLBuffersToMTLBufferMap` just before calling `mapVertexAttributes`, only when `stage == _VERTEX_SHADER`, into a local that `mapBuffersToMTL` stores on success.

### 5b. `processGLState:`

Current:

```objc
        if (ctx->state.dirty_bits & (DIRTY_PROGRAM | DIRTY_VAO | DIRTY_BUFFER_BASE_STATE))
        {
            // programs are now compiled before execution, we shouldn't get here
            //assert(ctx->state.program->mtl_data); //

            // figure out vertex shader uniforms / buffer mappings
            RETURN_FALSE_ON_FAILURE([self mapBuffersToMTL]);
```

Replace the `mapBuffersToMTL` line with:

```objc
            Program *mp = ctx->state.program;

            // only the arrays moved: the uniform slots of every stage stand
            if (!(ctx->state.dirty_bits & (DIRTY_PROGRAM | DIRTY_BUFFER_BASE_STATE)) &&
                mp && mp == _vertexMapProgram && !(mp->dirty_bits & DIRTY_PROGRAM) && bufferShadowable(mp))
            {
                if (![self mapVertexAttributes: &ctx->state.vertex_buffer_map_list from: _vertexMapUniforms])
                {
                    _vertexMapProgram = NULL;
                    return false;
                }
            }
            else
                RETURN_FALSE_ON_FAILURE([self mapBuffersToMTL]);
```

`_vertexMapProgram = NULL` also when:
- `mapBuffersToMTL` fails;
- a program is deleted: in the renderer's program-delete hook, if any, else compare pointers only — a deleted program's address reused by a new program arrives with `DIRTY_PROGRAM` set by `glUseProgram`.

Restricting to `bufferShadowable` keeps tess/geometry/mesh on the full path.

### 5c. Tests for item 5

`tests/gpu/test_perf.c`:

15. **`GPU_TEST(perf, a_vao_switch_does_not_remap_uniforms)`**
    - Setup: as test 4.
    - Do: after warm-up read `MGL_STAT_UNIFORM_REMAPS`; switch VAO A→B→A with draws.
    - Assert: +0.
    - Then `glUseProgram` of a second program and draw. Assert: +1.

Behaviour: test 9 (`a_vao_switch_with_one_program_keeps_the_uniforms`) covers it. Add to it:
- a VAO whose attribute is a format Metal cannot read (`GL_UNSIGNED_INT_2_10_10_10_REV` non-normalised, as `GPU_TEST(perf, a_converted_attribute_is_converted_once_per_change)` uses), drawn after switching from a plain float VAO;
- assert its pixel. This checks `converted` is reset for the tail.

Run: as item 3 plus `test_vertex_array_dsa`, `test_vertex_attrib_*`, `test_compat_profile` (client arrays switch VAOs constantly).
Commit: "Re-map only the attributes on a vertex array switch".

---

## Item 6 — `renameBuffer:keepContents:` stops forcing a re-map

Current last line:

```objc
    ctx->state.dirty_bits |= DIRTY_BUFFER | DIRTY_BUFFER_BASE_STATE;
```

Replace with:

```objc
    // the map holds the GL buffer, not the Metal one, so only the binders need
    // to look again; the new Metal buffer differs from the one each slot holds
    ptr->data.dirty_bits |= DIRTY_BUFFER_ADDR;
    ctx->state.dirty_bits |= DIRTY_BUFFER;
```

Check before committing:
- Every reader of a renamed buffer's storage reads `ptr->data.mtl_data` at use time. Grep the callers of `mtlRenameBuffer` in `src/buffers.c` and the users in `MGLRenderer.m`: index (`resolveIndices`), indirect, xfb, buffer textures (`texture_view`).
  - If a buffer texture keeps its own reference to the old `MTLBuffer` and relied on `DIRTY_BUFFER_BASE_STATE` to refresh, **stop and report**.
- The compute path re-maps on every dispatch, so it needs no bit.

Test, `tests/gpu/test_perf.c`:

16. **`GPU_TEST(perf, a_busy_buffer_rewrite_rebinds_one_slot_and_remaps_nothing)`**
    - Model on `GPU_TEST(perf, a_partial_buffer_update_after_a_draw_does_not_wait)`, which forces the rename path.
    - Assert: `MGL_STAT_UNIFORM_REMAPS` +0 and `MGL_STAT_BUFFER_SETS` +1 across the `glBufferSubData` + draw.
    - Assert: the pixel shows the new data.

S0's `GPU_TEST(buffer, an_orphan_between_two_draws_leaves_the_first_draw_alone)` must still pass.
Commit: "Rename a busy buffer without re-mapping the stages".

---

## Benchmark

Run `make bench && build/mgl_bench --filter <names> --save before.txt` on the parent commit and `--save after.txt` after each item. Compare with the tool's compare mode. Expected counter outcomes, per frame:

| Scenario | Before | After |
|---|---|---|
| `draws_same_state` | `buffer_sets` ≈ 0 already | 0 |
| `draws_uniforms` (1500 draws, 4 plain uniforms) | `buffer_rebinds` 3000; every slot of both stages per draw | `buffer_rebinds` still 3000 (binder visits); `buffer_sets` ≤ 4 × 1500 (only changed uniforms); `cpu_ms` toward `draws_same_state` |
| `program_switch_every` | all slots per switch | `buffer_sets`/draw drops by the VBO slots + constants + sample mask (unchanged across programs); `uniform_remaps` unchanged |
| `program_switch_30` | — | same as above, smaller |
| `sprite_batch_ring` | — | `buffer_offset_sets` > 0 if batches reuse a buffer at new offsets; `uniform_remaps`/frame drops (renames no longer re-map) |
| `game_frame` | 1963 rebinds | `buffer_sets` well below today's; `uniform_remaps` ≈ program switches + UBO binds only |

Two new scenarios in `tests/bench/bench_draws.c`, registered in `kScenarios[]` in `tests/bench/mgl_bench.c`. Model them on `bench_draws_uniforms`.
- **`draws_uniform_table`**: "1500 draws, fragment shader with 17 plain float uniforms (plain table), one uniform changed per draw". Verify: a pixel shows the final sum. Expected: `uniform_chunks` ≤ 2/frame (today every rebind takes a 128 KB scratch buffer); `buffer_sets` ≈ 1500 + vertex sends.
- **`vao_switch_same_program`**: "1500 draws alternating 2 VAOs (separate VBOs) with one program and 4 plain uniforms unchanged". Verify: tiles from both VAOs drawn. Expected: `uniform_remaps` = 0/frame after warm-up (today 1500); `buffer_sets` ≈ 1500.

---

## GL conformance risks

1. **Missed writer of a slot.** If any path writes a vertex/fragment buffer slot without a forget, the next draw can skip a slot that is now wrong: wrong uniforms, wrong vertices. Mitigation:
   - the grep check in 3g;
   - non-shadowable programs forget everything;
   - test 11 (scissored clear tramples slot 0).
2. **Inline data written without a dirty bit.** Today any rebind re-copied inline bytes, so a write that forgot `DIRTY_BUFFER_DATA` was often rescued by an unrelated rebind. Now it is not.
   - Known writers all set it: `programUniformWrite` paths, `initBufferData`, `glBufferSubData`, clears, compat streams.
   - Mapped and copied buffers get a Metal buffer (S0), so they are not inline.
   - A writer found without the bit is a bug to fix at the writer.
3. **`setVertexBufferOffset` after `setVertexBytes`.** Metal requires a buffer to have been set at that slot with `set*Buffer`. Guarded by `kind == MGL_SLOT_BUFFER`.
4. **Shared contexts on two threads.** `bind_serial` is written without synchronization, as are the bits today. GL already requires the app to synchronise writes to shared objects.
5. **Relink.** Uniform buffers survive a relink with their bytes, so skipping is correct; a resize goes through `initBufferData`. Covered by test 10. (GL's reset of uniforms on link is not implemented here; pre-existing, outside S5a.)
6. **VAO-only re-map.** It relies on the uniform part depending only on the program and buffer bindings (bits `DIRTY_PROGRAM`, `DIRTY_BUFFER_BASE_STATE`, program `DIRTY_PROGRAM`).
   - `glUniformBlockBinding` sets `DIRTY_BUFFER_BASE_STATE` (uniforms.c), so it is covered.
   - Stop and report if you find another input to the uniform part.
7. **Rename without re-map.** Any consumer that cached the old `MTLBuffer` outside the map would go stale (item 6 check).
8. **Arena residency.** `useResource` must be issued on the encoder for every chunk a table entry points into. Correct because the table shadow is per encoder. A stale table after an encoder change would be a GPU fault, not a wrong pixel — run with `MTL_DEBUG_LAYER=1` once.

## Stop and report instead of improvising if

- any quoted anchor is missing;
- `grep UnretainedReferences` hits;
- a `set*Buffer/Bytes` writer can't be classified (3g);
- a buffer-bit clear exists in a `.c` file that you can't route through the helper;
- an existing test changes result;
- `MTL_DEBUG_LAYER=1 build/mgl_tests --filter perf,buffer,uniform` reports a validation error that the parent commit does not.

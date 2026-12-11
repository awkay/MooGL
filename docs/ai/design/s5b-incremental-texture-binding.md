> Design note written before implementation, during the performance pass that ended at commit `bba61f7`. Line numbers and quoted code are those of the tree at the time.
> The code and its tests are the authority now; `README.md` in this directory says what later changes superseded.

# S5b — incremental texture binding (renderer side)

Depends on: S0 and S5a applied first. It does not use their code, but apply in order S0, S5a, S5b, S5c. The C-side early return in `glBindTexture` for the same texture is the state-layer reviewer's spec; do not do it here.
Touches only `src/MGLRenderer.m`, plus a counter in `include/MGLContext.h`, `include/glm_context.h` and `src/glm_context.c`. Locate code by the quotes below.

## Goal

Every texture change (`DIRTY_TEX*`, about once per draw in PZ) does all of this today:
1. `bindActiveTexturesToMTL` runs `bindMTLTexture` on every unit in `active_texture_mask`, including units the program never reads.
2. `bindTexturesForStage` runs `bindMTLTexture` *again* on every sampled texture of both stages.
3. Every slot is re-sent with `set*Texture` / `set*SamplerState`, plus the params bytes.
4. A texture whose `DIRTY_TEXTURE_PARAM` or `DIRTY_TEXTURE_ACCESS` was set after its Metal texture existed keeps that bit forever, because `bindMTLTexture`'s non-view path never clears it. So every later bind releases its sampler and looks it up again in the sampler cache (an `NSData` allocation plus a hash). The same stuck bit also makes `refreshBindless` re-realise the handle on every draw.

Fix:
- realise each texture once per bind pass;
- skip units the program does not read;
- keep a per-stage, per-slot shadow and send only slots that changed;
- clear the sticky bits.

**Benchmarks:** `draws_texture_switch` and `game_frame`.
**Counters:**
- new `MGL_STAT_TEXTURE_SETS`: slots sent to the encoder;
- `MGL_STAT_SAMPLERS_BUILT` and sampler-cache lookups do not grow while textures are rebound.

## Changes

### 1. `bindMTLTexture:`: clear the sampler bits once the sampler is rebuilt

Current, at the end of the non-view path:

```objc
    if (tex->params.mtl_data == NULL)
    {
        tex->params.mtl_data = (void *)CFBridgingRetain([self createMTLSamplerForTexParam:&tex->params target:tex->target]);
```

…closing with `return true; }`.

Immediately before that final `return true;`, add:

```objc
    // the sampler now matches the parameters; leaving the bits set remade it
    // on every later bind
    tex->dirty_bits &= ~(DIRTY_TEXTURE_PARAM | DIRTY_TEXTURE_ACCESS);
```

Do not clear `DIRTY_TEXTURE_DATA` / `DIRTY_TEXTURE_LEVEL` here. They are cleared by `createMTLTextureFromGLTexture`, and only a storage remake may clear them.

### 2. `bindActiveTexturesToMTL`: drop the sampled-unit loop

Delete the whole first loop. It begins:

```objc
    // search through active_texture_mask for enabled bits
    // a bit per unit, 32 to a word
    for(int i=0; i<TEXTURE_UNITS / 32; i++)
```

and ends after the `// early out` block. Keep the image-unit loop below it (`// Images too. ...`) unchanged.

`bindTexturesForStage` already realises every texture a stage samples, before any `set*` call. A texture bound to a unit no stage reads is never realised.

### 3. `bindTexturesForStage:setTexture:setSampler:setParams:setTable:`: realise once per pass

Add an ivar `uint32_t _texBindPass;` and a field `uint32_t bound_pass;` to `Texture` (`include/glm_context.h`, in the `Texture` struct next to `dirty_bits`).

In `bindTexturesToCurrentRenderEncoder` (and `bindTexturesForStage:toCompute:`), increment `_texBindPass` once at entry.

In the sampler loop, replace:

```objc
            if (ptr && [self bindMTLTexture: ptr] && ptr->mtl_data)
```

with:

```objc
            if (ptr && (ptr->bound_pass == _texBindPass && ptr->mtl_data && ptr->dirty_bits == 0 ?
                        true : [self bindMTLTexture: ptr]) && ptr->mtl_data)
            {
                ptr->bound_pass = _texBindPass;
            }
            if (ptr && ptr->mtl_data && ptr->bound_pass == _texBindPass)
```

Rather than nesting that inside the existing condition, restructure it as:

```objc
            bool ready = false;

            if (ptr)
            {
                if (ptr->bound_pass != _texBindPass || ptr->dirty_bits || ptr->mtl_data == NULL)
                    ready = [self bindMTLTexture: ptr];
                else
                    ready = true;
                if (ready && ptr->mtl_data)
                    ptr->bound_pass = _texBindPass;
            }

            if (ready && ptr->mtl_data)
                texture = [self samplingTexture: ptr from: (__bridge id<MTLTexture>)(ptr->mtl_data)];
```

### 4. Per-stage per-slot shadow

**Data.** Ivars, sized 2 stages × 128 slots. Slot index = Metal slot (`msl_index + e`), which must be < `MGL_TEX_PARAM_SLOTS` (128); a slot ≥ 128 is never shadowed.
- `__unsafe_unretained id _shadowTex[2][128]`
- `__unsafe_unretained id _shadowSmp[2][128]`
- `uint64_t _shadowTexValid[2][2]`: a 128-bit mask per stage.
- `NSData`-free param copy: `MGLTexParam _shadowParams[2][MGL_TEX_PARAM_SLOTS]`, `GLuint _shadowParamCount[2]`, `bool _shadowParamsValid[2]`.

Stage index: 0 = `_VERTEX_SHADER`, 1 = `_FRAGMENT_SHADER`. Mesh, task and compute are not shadowed: they always send.

`__unsafe_unretained` is safe here only because every shadowed object is retained elsewhere for as long as the shadow is valid: by its `Texture` (`mtl_data` / `mtl_sample_view`), the sampler cache, or the dummy/incomplete ivars. The shadow is invalidated whenever any of those can drop it (see *Must still hold*).

**Reset.** `_shadowTexValid[s][*] = 0` and `_shadowParamsValid[s] = false` for both stages when:
- (a) `newRenderEncoder` creates an encoder (right after `_currentRenderEncoder = [...]`);
- (b) `endRenderEncoding`;
- (c) `ctx->state.program` changes, or the program is relinked (`DIRTY_PROGRAM` seen in `processGLState`);
- (d) `mtlDeleteMTLObj` is called with a texture or sampler;
- (e) `bindMTLTexture` creates or releases `tex->mtl_data`, `tex->mtl_sample_view` or `tex->params.mtl_data` (a remake);
- (f) `samplingTexture:from:` makes a new view;
- (g) `samplerForUnit:texture:` re-creates `gl_sampler->mtl_data`;
- (h) the sampler cache is cleared (`_samplerCache removeAllObjects`).

Implement (d)–(h) as one call, `[self forgetTextureShadow]`, that clears both stages.

**Send.** In the vertex and fragment wrappers of `bindTexturesForStage:` (the two final `return [self bindTexturesForStage: stage setTexture: ^... setVertexTexture...` and `setFragmentTexture` blocks), wrap the texture and sampler blocks so that a slot is skipped when it is valid and equal:

```objc
int s = stage == _VERTEX_SHADER ? 0 : 1;
setTexture: ^(id<MTLTexture> t, NSUInteger i) {
    if (i < 128 && (self->_shadowTexValid[s][i >> 6] >> (i & 63) & 1) && self->_shadowTex[s][i] == t) return;
    if (i < 128) { self->_shadowTex[s][i] = t; self->_shadowTexValid[s][i >> 6] |= 1ull << (i & 63); }
    self->ctx->stats.texture_sets++;
    [self->_currentRenderEncoder setFragmentTexture: t atIndex: i];
}
```

- Samplers: the same, with `_shadowSmp` and their own valid mask, `uint64_t _shadowSmpValid[2][2]`.
- Params: in `setParams`, skip when `_shadowParamsValid[s] && n == _shadowParamCount[s] * sizeof(MGLTexParam) && memcmp(p, _shadowParams[s], n) == 0`. Otherwise copy (only when `n <= sizeof _shadowParams[s]`) and send.
- Leave the table path (`setTable`) unshadowed.

### 5. Counter `MGL_STAT_TEXTURE_SETS`

Add it after `MGL_STAT_BUFFERS_MADE` (from S0) in all three places, exactly as S0 change 7 did: the enum, `stats.texture_sets`, and the `MGLget` case. It increments only in the shadowed send blocks above.

## Must still hold

1. A texture rebound to a unit, with the same `Texture*` but its storage remade by `glTexImage2D` of a new size, samples the new image at the next draw. Reset (e).
2. `glTexParameteri(MIN_FILTER)` changing a texture between two draws changes the second draw's sampling. Change 1 must not clear the bits before the sampler is rebuilt.
3. A swizzle or `GL_TEXTURE_BASE_LEVEL` change produces a new sample view. Reset (f).
4. Binding a sampler object to a unit, changing its parameters, or unbinding it takes effect at the next draw. Reset (g), plus `DIRTY_SAMPLER` still reaching the bind pass.
5. A texture deleted and its name reused never leaves a dangling shadow pointer. Reset (d).
6. A texture bound to a unit that no stage samples is never realised. A storage-image unit is still realised before an encoder opens: the image loop in `bindActiveTexturesToMTL` is unchanged.
7. Program switch, relink, new pass, or `endRenderEncoding`: every slot is re-sent. Resets (a)–(c).
8. Mesh, task and compute stages behave exactly as before.

## Tests to add

`tests/gpu/test_perf.c`, modelled on `GPU_TEST(perf, a_sampler_unit_change_reaches_the_next_draw)`:

1. **`GPU_TEST(perf, rebinding_the_same_texture_sends_no_texture)`**
   - Setup: program `FS_TEX`, one texture bound on unit 0.
   - Warm-up draw, read `MGL_STAT_TEXTURE_SETS`, then 10 × (`glBindTexture(GL_TEXTURE_2D, tex)`; `glDrawArrays`).
   - Assert: `MGL_STAT_TEXTURE_SETS` +0.
   - Assert: pixel red.
2. **`GPU_TEST(perf, a_texture_parameter_change_after_first_use_builds_one_sampler)`**
   - Draw once.
   - `glTexParameteri(MIN_FILTER, GL_LINEAR)`, then 10 draws.
   - Assert: `MGL_STAT_SAMPLERS_BUILT` rose by at most 1 over those 10 draws.
3. **`GPU_TEST(perf, unread_texture_units_are_not_realised)`**
   - Setup: bind 8 textures created with `glTexImage2D` but never drawn, on units 1–8; program reads unit 0 only.
   - Draw.
   - Assert: a later `glTexSubImage2D` on unit 3's texture plus a draw that samples it (switch the uniform to 3) shows the sub-image. This checks laziness did not lose an upload.

`tests/gpu/test_tex_sampler_params.c`, modelled on `GPU_TEST(tex_sampler_params, swizzle_set_after_first_use_takes_effect)`. These fail if a shadow is stale:

4. **`GPU_TEST(tex_sampler_params, respecifying_a_bound_texture_reaches_the_next_draw)`**
   - Draw red 2×2.
   - `glTexImage2D` the same texture as blue 4×4, without rebinding it.
   - Draw and read.
   - Assert: blue.
5. **`GPU_TEST(tex_sampler_params, a_sampler_object_change_between_draws_is_seen)`**
   - Setup: texture with a left half black and a right half white, `GL_NEAREST`, sampled at the boundary.
   - Bind a sampler object set to `GL_NEAREST`, draw, read.
   - `glSamplerParameteri(GL_LINEAR)`, draw, read.
   - Assert: the second read is grey (between 64 and 192).
6. **`GPU_TEST(tex_sampler_params, a_texture_deleted_and_name_reused_samples_the_new_one)`**
   - Draw with texture A (red).
   - Delete A. Gen a new name (often the same), make it green, bind it on the same unit.
   - Draw and read.
   - Assert: green.

## Order of work and stop conditions

1. Change 1 alone, then test 2. Then change 2 and test 3. Then change 3. Then changes 4 and 5, and tests 1, 4, 5 and 6.
2. After each step, run `test_perf.c`, `test_tex_sampler_params.c`, `test_texture_channels.c`, `test_texture_view.c`, `test_bindless.c`, `test_vertex_texture.c` and `test_sparse_texture.c`.
3. **Stop and report** instead of improvising if any of these happens:
   - a Metal slot index of 128 or more appears for a sampled texture in a test;
   - `bindlessSamplerSlot` or `realizeBindless:` depends on the sticky dirty bits;
   - any image-unit test changes result after change 2.

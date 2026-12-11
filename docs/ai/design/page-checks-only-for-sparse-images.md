# Sparse-page checks only where an image unit needs them

## Problem

Every translated stage that loads or stores a storage image carries MooGL's page check: SPIRV-Cross's
`sparse_image_guard` (the fork in `submodules/SPIRV-Cross`, switched on for every stage in
`parseSPIRVShaderToMetal`, `program.c`, with `SPVC_COMPILER_OPTION_MSL_SPARSE_IMAGE_GUARDS`) emits

    static inline bool spvPageMissing(constant spvTexParam& p, int4 c) { if (p.pad.y == 0u) return false; ... }

and wraps every image access in it: `if (!spvPageMissing(..)) img.write(..)` around a store and
`spvPageMissing(..) ? T(0) : v` around a load. The check is what the binding code relies on for two
kinds of image unit:

- **a sparse texture.** `bindTexturesForStage` sends the unit's page map (`mglSparseUnitPages`) after
  the texture parameters, and `pad.y` points at it. A load from an uncommitted page reads zero, and a
  store to one is dropped. ARB_sparse_texture, "Additions to Section 8.20": reads from uncommitted
  regions "produce undefined data", writes "are ignored", and atomics complete with an undefined
  return value and a discarded result. ARB_sparse_texture2 tightens this: loads and atomics "behave
  as though zero were fetched". A writable sparse unit is a plain shadow copy (`sparseShadowFor:`),
  which the check keeps from receiving stores to uncommitted pages.
- **a unit with nothing valid bound (a stand-in).** The unit gets a page map with every page missing,
  so loads read zero and stores do nothing. GL 4.6 core section 8.26 requires this: "Invalid image
  loads will return zero. Invalid image stores will have no effect." The stand-in texture is shared
  (`dummyTextureForGLType:`), so a store that got through would change what other stand-ins read.

On any other unit `pad.y` is 0 and the check answers false, but the code is still in the loop.
Measured in plain Metal on a quiet machine, with MooGL's own MSL for
`KHR-GL46.texture_cube_map_array.image_op_vertex_sh` at 32x32x6 (median of 12 draws):

| MSL | GPU time |
| --- | --- |
| as generated | 5.8-6.0 ms |
| the check's early test hoisted to function entry | 5.8 ms |
| integer divisions in the check replaced by shifts | 6.0 ms |
| the check's slow part moved out of line (`noinline`) | 5.7 ms |
| read guards removed, write guards kept | 4.2 ms |
| write guards removed, read guards kept | 3.7 ms |
| write guard folded into an out-of-range coordinate | 4.9 ms |
| the whole function unswitched once at entry | 2.2 ms |
| **the helper fenced as below, compiled with the fence at 0** | **2.2 ms** |
| checks removed by hand | 1.7-2.1 ms |
| hand-written equivalent | 2.3 ms |

There is no cheap form of the check: the guarded access itself costs, not what the check computes.
So a stage must be compiled without it, and that form must be chosen only when no image unit the
stage uses needs it.

## Design

The same pattern as the old `clipVariant:` (a macro in the MSL, a second compile kept per context) and as the
coverage lane's fragment variant (`docs/ai/design/coverage-variant.md` on `wt/gpu-coverage`). No
change to the SPIRV-Cross fork.

### 1. Fence the check in the MSL text (`program.c`)

Right after `spvc_compiler_compile` in `parseSPIRVShaderToMetal`, before the MSL is cached,
`fencePageChecks` replaces the helper's line with:

    #ifndef gl_MGLPageChecks
    #define gl_MGLPageChecks 0
    #endif
    #if gl_MGLPageChecks
    <the helper as SPIRV-Cross wrote it>
    #else
    static inline bool spvPageMissing(constant spvTexParam&, int4) { return false; }
    #endif

The call sites are left untouched. With the fence at 0 the compiler folds every guard away; the
probe above shows the same time as removing the checks by hand. `scanMsl` sets a new
`MGL_MSL_PAGE_CHECKS` flag on a `Spirv` whose MSL has the fence. A shader whose helper line does not
match exactly is left unfenced: always checked, correct, without the saving. `mslCacheKey` hashes a
scheme tag and the fenced macro names (`MGL_FN_MACRO_NAMES`), so MSL cached by a build that fenced
fewer macros is never read as fenced. Derived MSL
(`bothBuffersMsl`, the cull and wide-line twins, the sample-rate retranslation) is made from the
fenced text or through `parseSPIRVShaderToMetal`, so it carries the fence too.

The macro names start with `gl_MGL` (`gl_MGLPageChecks`, and `gl_MGLClipZeroToOne`, to which
`mglFenceMsl` renames SPIRV-Cross's own `#ifndef SPV_CLIP_ZERO_TO_ONE` fence lines). The MSL keeps
the application's identifiers under their own names, so with the first names (`MGL_PAGE_CHECKS`,
`SPV_CLIP_ZERO_TO_ONE`) a uniform, function or local spelled the same became the macro's value: a
program with an image and such a name did not link at all, since the plain MSL defines the page
macro as 0, and the clip variant failed to compile. GLSL 4.60 section 3.7 makes declaring an
identifier that starts with `gl_` a compile-time error; names containing `__` are only reserved and
may still be declared, so they would not do. SPIRV-Cross's own `gl_` names are fixed built-in names,
none starting `gl_MGL`. Tests: `sparse_texture.application_names_do_not_collide_with_the_page_check_macro`
and `misc_core.application_names_do_not_collide_with_the_clip_depth_macro` (the old spellings link
and draw; the new ones are refused by the compiler).

### 2. Default compile without checks; the checked function compiled lazily

`buildStageFunction:` and the link compile are unchanged: they see `gl_MGLPageChecks` as 0, so
`sp->mtl_function` is the unchecked function, and an ordinary program costs nothing more to link.
The checked function is compiled the first time a draw or dispatch needs it, with
`preprocessorMacros = { gl_MGLPageChecks: 1 }`. It is kept per context in the same weak-keyed map as
the zero-to-one clip variant.

Clip and page checks combine: one helper, `functionFor:macros:`, replaces `clipVariant:`. Its
contract (what a variant is, when it is compiled, who owns it, relink and deletion, a second context
of a share group) is the comment above it in `MGLRenderer.m`. In short:

- A macro set is a bit set (`MGL_FN_*` in `glm_context.h`, names in `MGL_FN_MACRO_NAMES`). Each
  macro has an `msl_flags` bit, `MGL_MSL_FENCES(m)`, which `scanMsl` sets when the MSL fences
  anything under it; the set asked of a stage is cut to those, so an empty set is the plain function.
- One cache per context, hung on the plain function itself: an associated object (`MGLFnVariants`,
  set to variant) under a key unique to the context, so the variants are released the moment the
  plain function is. Nothing is written to the shared `Program` or `Spirv`. A failed compile is
  stored as `NSNull` and not tried again, and a draw or dispatch that needs it is left out (no
  GL error), never run with the plain function: that would drop the page checks for a sparse unit
  or draw at the wrong clip depth. The failure is reported once per function and macro set, on
  stderr and as a KHR_debug message (shader compiler, error, high, id `MGL_FN_VARIANT_FAILED`). A deleted program's plain function itself outlives it
  while the context's library cache or pipeline cache holds it, and its variants with it.
  Counted in `MGL_STAT_FN_VARIANT_COMPILES` and `MGL_STAT_FN_VARIANTS_LIVE`; the test switch
  `MGL_TEST_FAIL_FN_VARIANTS` fails every variant compile.
- `fnMacros(ctx, last_raster, selected)` is the one place a set is put together for the first two
  kinds of macro: turned on outright by GL state (clip depth), or selected per stage. (The third
  kind, per draw and outside the key, is below.) A selected macro is one
  `kFnSelectors` entry: its dirty set, its scan of the program and units, and the dirty bits to
  raise when a selection flips (for per-draw work keyed off it, such as the texture-parameter
  records of the measure lane's wrapper). `selectForDraw:` and `selectForCompute:` keep a draw's
  and a dispatch's selections and the stale note each leaves the other; the per-link mask of
  stages that fence the macro comes from `msl_flags`. Page checks are the only entry here; the
  texture wrapper is the second, on its branch. The mesh and task stages always take every
  selected macro.
  `drawMacroWord` packs those sets, four bits a stage, into `MGLPipelineInputs.fn_macros`, which
  replaces `page_checks`.
- On disk: one MSL per function, holding every fence; the cache key hashes the fenced names.

The coverage variant is the third kind of macro in the contract: per draw, outside the key
(`MGL_FN_COVERAGE`, bit 0x8, `gl_MGLCoverageVariant`, reserved in `glm_context.h`). It is in the
fragment function's ask, through `fragmentDrawMacros(ctx)` at the fragment call sites, and never in
`fnMacros`, `fn_macros` or the selectors. As a key bit each alpha-test state became its own memo
entry, +76 to +98% CPU in toggle shapes; the memo entry instead holds both pipelines. What the
owners of the other keys owe is in the contract at `functionFor:macros:`.

### 3. Which stages need the checked function: `pageCheckStages:`

A bit per GL stage. A stage's bit is set when its `Spirv` has `MGL_MSL_PAGE_CHECKS` and any of its
storage-image resources (`spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_IMAGE]`, every
array element, through `mglResourceUnit`) is on a unit where:

- `iu->tex` is NULL, or `mglImageUnitValid(iu->tex, iu->level)` fails (a stand-in); or
- `mglTexIsSparse(iu->tex)`: the texture is sparse, or a view whose root (`view_of`) is.
  ARB_sparse_texture, section 8.18: "Texture views may be created that reference sparse textures
  ..., and in such cases, the view is considered to be sparse." A view gets its root's page map
  from its first level and layer on, and a writable view works through the plain copy as the root
  does (see "Views of sparse textures" below).

This is the condition under which `bindTexturesForStage` sends a page map, made conservative:
- a sparse texture with every page committed still gets the checked function;
- the one case it cannot predict is `imageTexture:` failing (a view that could not be made) after
  the unit looked valid. That is an allocation failure, and it is logged.

Commitment does not enter the choice, so `glTexPageCommitmentARB` between two draws with the same
program needs no new pipeline: the page map is sent with every draw, as today.

The program keeps `page_check_stages`, the stages whose MSL is fenced, worked out where its
functions are built. A program without storage images has 0, and the per-draw cost for it is that
one test.

### 4. Where the choice is made

- **Ordinary draws** (`generatePipelineDescriptor`, `fillPipelineInputs`, the pipeline block of the
  draw path): the checked stages are worked out before the fast paths, as `_drawPageChecks`.
  - `MGLPipelineInputs` gains `page_checks`, so `reuseLastPipeline` sees the difference.
  - The layout-only fast path also compares it with `_pipelinePageChecks`.
  - When it differs from what the current pipeline was built with, the pipeline is rebuilt even
    with no dirty bit set. A unit rebound from a plain texture to a sparse one, and back, with the
    same program and no other change, therefore switches functions.
  - `cachedPipelineFor:` keys on the function objects, so the two forms are two cache entries.
  - This also covers the tessellation evaluation stage's vertex function and the raster-on and
    raster-off vertex stages.
- **Compute dispatch:** the compute pipeline of the unchecked function stays on the `Spirv`
  (`mtl_compute_pipeline`). The checked one is made on first need and kept with the checked function
  in the per-context map.
- **The geometry-shader emulation and the tessellation kernels** (`buildGeometryPipelines:`,
  `buildTessComputePipelines:`, which run the vertex, control and geometry stages as compute): each
  takes the draw selection (`selectForDraw:`, worked out again only on the selector's dirty bits)
  and adds the selected macros to its string pipeline key, so a change of unit rebuilds them. They
  run on every draw of such a program, but scan nothing per draw. Measured (`draws_geometry`,
  `draws_geometry_images`: 300 draws a frame through the emulation, five interleaved rounds against
  the integration tip before the join): CPU +0.2% without and -0.1% with a storage image in the
  geometry stage, ranges overlapping. The storage image itself costs about 2.3% (1.3 us an
  emulated draw) on both builds. A first version always took the checked function here. That left
  `KHR-GL46.texture_cube_map_array.image_op_tessellation_evaluation_sh`, an evaluation stage under
  the tessellator with no storage image ever sparse, at the slow, hang-prone cost.
- **Mesh and task stages** always take the checked function. Their pipelines are keyed by function,
  but no draw-time selection exists there yet; they are rare with storage images.
- **Pointer comparisons** with a program's functions (`fs_both` in the blend setup, `_builtVS`,
  `_seenVS`) compare the plain functions, as before, together with the page-check bits.

### 5. Correctness cases

| Case | What happens |
| --- | --- |
| Pages committed or decommitted between draws, same program | Same function (checked); the page map sent with each draw changes. |
| A unit rebound from a sparse texture to a plain one and back, same program | The page-check bits change, so the pipeline is rebuilt with the other function each time. |
| A unit left unbound, or bound to an incomplete level, then bound | Stand-in, so checked; then unchecked once valid. |
| A view of a sparse texture | Checked, with the root's page map from the view's level and layer. |
| The same program in two contexts | Each context keeps its own selection, checked function and pipelines; the program's unchecked function and compute pipeline are shared, as today (rule 9). Test `shared_contexts.one_program_takes_page_checks_in_one_context_and_not_in_another`. |
| A separable program pipeline | Goes through the merged program and the same draw path. |
| Reads of uncommitted pages | Zero through the page map with the checked function: allowed by ARB_sparse_texture (undefined) and required by ARB_sparse_texture2 (zero). Nothing faults: a sparse texture is never written by a shader directly (shadow copy), and Metal reads of unmapped sparse pages do not fault. |

## Tests

- **`tests/gpu/test_sparse_texture.c`**, all with one program and storage-image stores and loads:
  - a store to an uncommitted page is dropped and a load from one reads zero, after the same program
    has drawn with a plain texture on the unit (a draw and a dispatch);
  - commit, draw, decommit, draw: the second draw's store is dropped;
  - plain, then sparse, then plain on the same unit: each read back is right.
- **`tests/gpu/test_image_store.c`:**
  - the same program drawn with a valid unit, then with the unit unbound, then bound again, all in
    one pass with one readback. Readbacks between draws dirty every bit and would hide a missing
    rebuild; this layout fails when the page-check bits are left out of the rebuild condition.
  - the same in the geometry stage, the vertex stage under a geometry stage, the evaluation stage
    (point mode and triangles), the evaluation stage under a geometry stage, and the control stage.
- The sparse draw tests cannot catch a missing rebuild trigger: the shadow copy of a sparse texture
  dirties the bind state on every draw. The image-store tests do.
- **Seen failing:** each is run against a deliberately wrong choice (`pageCheckStages:` forced to 0)
  and must fail there. The later-stage test also fails with the page-check bits left out of the
  geometry and tessellation keys.

## Measures

- **`gpu_ms` scenario:** a compute dispatch and a fragment pass, each loading and storing an RGBA8
  image at 2560x1600 through `imageLoad`/`imageStore`, with at least 4 ms of work. Before and after,
  five interleaved rounds under `exclusive`.
- **The per-draw CPU check from the brief**, on ordinary programs (no images) and on a program with
  one image unit.
- **Under `exclusive`, in chunks of three minutes:** the two hang cases of
  `KHR-GL46.texture_cube_map_array`, looped, for the hang rate with the cheaper shader.

## Views of sparse textures (a gap found while writing this, fixed in its own commit)

Before the fix a view of a sparse texture was not treated as sparse anywhere but in the choice of
the checked function. Probe (`sparse_texture.a_view_of_a_sparse_texture_keeps_missing_pages_missing`,
a kernel with atomics and a store through a 2D view of a half-committed sparse R32UI texture):

- under Metal validation the dispatch asserts: "A sparse texture is being bound at index 0 to a
  shader argument with write access enabled. Sparse textures do not support writes from shaders on
  this platform unless they are placement sparse textures with a sparseTextureTier equal to
  MTLTextureSparseTier1." The view's Metal texture is a view of the sparse one and went to the
  shader writable, not through the plain copy the root uses;
- without validation the atomic on a committed texel was lost (3, want 10) and an atomic returned
  141870948; `GL_TEXTURE_SPARSE_ARB` on the view answered `GL_FALSE`.

ARB_sparse_texture 8.20.1 allows undefined values from reads of uncommitted regions ("Reads from
such regions produce undefined data, but otherwise have no adverse effect"), and makes writes
there "ignored" and "benign", and atomics there return undefined values with their result
discarded. A lost atomic on a committed texel, and a shader write Metal does not support on that
texture, are neither. No GPU error or hang was seen in the probe runs.

The fix: `mglTexIsSparse` (`glm_context.h`) is used where an image unit decides on the plain copy
(`prepareImageShadows` and `imageTexture:`), on the page map (built from the root, with
the view's `view_min_level` and `view_min_layer` added) and in the `GL_TEXTURE_SPARSE_ARB` query.
`sparse_texture.a_view_of_a_later_layer_takes_that_layers_pages` covers the layer offset.

Commitment through a view (ARB_sparse_texture 8.20.2: "Modifications to commitment of a texture
via a view of it affect the parent texture") failed with `GL_INVALID_OPERATION`. `pageCommitment`
(`sparse_texture.c`) now checks the region against the view (its level and layer counts and level
sizes, the root's page size) and applies it to the root: the view's level n is the root's
`view_min_level + n`, its layer k the root's `view_min_layer + k`. A level in the root's tail takes
the whole tail, on every layer, also outside the view, as the extension says.

`NUM_SPARSE_LEVELS_ARB` on a view answered 0. It now counts from the view's first level: the
root's count less `view_min_level`, at least 0 (a view that starts in the tail has no sparse
levels, issue 2) and at most the view's level count. `VIRTUAL_PAGE_SIZE_INDEX_ARB` on a view
answers 0, which is right as it stands: each format has one page size here
(`NUM_VIRTUAL_PAGE_SIZES_ARB` is 1, and `TexStorage` refuses a sparse texture with an index of 1 or
more), so every sparse root has index 0.
`sparse_texture.a_view_commits_its_roots_pages_and_counts_its_own_levels` covers both.

## What the first draw with a sparse or empty unit costs

Measured once (not a benchmark: a temporary probe that logged each Metal compile and timed the
first dispatches). A kernel of n `imageStore` + `imageLoad` pairs on one R32UI unit, with a unique
constant in each GLSL so that neither MooGL's shader cache (`MGL_SHADER_CACHE=0`) nor Metal's
compiler cache could answer. Five runs per size, medians, in ms:

| pairs | plain compile (at link) | checked compile | first dispatch, plain unit | first dispatch, sparse unit | later dispatches |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 121 | 123 | 4.7 | 129 | 0.3 to 0.6 |
| 16 | 124 | 151 | 7.6 | 209 | 0.3 to 0.6 |
| 64 | 138 | 380 | 21 | 687 | 0.3 to 0.6 |

So the first draw or dispatch of a program with a sparse or empty unit pays the checked compile
plus a new pipeline, once per context: about the cost of the plain compile for a small shader,
and about five times it at 64 image accesses. The compile is on the GL thread, as the plain one is
at link. Later draws with any unit pay nothing.

### Compiling the checked form ahead of first use (not done)

Two-thirds of a second for a 64-pair kernel bound to a sparse texture mid-game is a visible
hitch. The checked form can be predicted in two cases, and compiled before it is asked for:

- **A program linked while the context has a sparse texture.** Any stage whose MSL fences the
  checks (`programFencedStages`) may meet it. Compiling the checked form of those stages at link,
  next to the plain one, doubles their compile at link and is wasted if no sparse texture is ever
  bound to them. Done off the GL thread, it costs no frame time.
- **The first sparse texture made in the context** (`TexStorage` with `TEXTURE_SPARSE_ARB`).
  From then on every linked program with fenced stages could need its checked form. Compiling
  them all at that moment is a burst proportional to the program count.

Either works best as a background compile with Metal's asynchronous
`newLibraryWithSource:options:completionHandler:`, whose result goes into the variant cache. It
needs the cache to take an entry from another thread, and a draw that arrives first to either wait
for it or compile its own copy. An empty unit (nothing valid bound) also selects the checked form
and cannot be predicted, so the first-use cost stays possible there. None of this is done; the
measured cost is what it buys.


## Known limits (for the README's list)

Both need page checks the translator does not make today. They are work in the SPIRV-Cross fork,
which every tree shares through one checkout, and are left until that work is scheduled.

- **A storage image buffer with nothing valid on its unit sees its own stores.** The conditions:
  an `imageBuffer` (`iimageBuffer`, `uimageBuffer`) whose unit is empty or holds a buffer texture
  with no buffer attached. GL says loads through it read zero and stores do nothing (GL 4.6
  8.26). The fork makes page checks for no buffer image (its page-check and texture-parameter
  code skip `DimBuffer`), so the unit gets a stand-in texture buffer that takes the stores. Each
  bind pass gets a zeroed stand-in no recorded work uses (`imageBufferStandIn:`: the oldest of up to
  16 a context keeps per kind, reused once the command buffer it was bound in is done and zeroed
  again, or a new one, which past 16 goes with its command buffer; a bind costs the same however
  much is in flight), so no
  other bind pass, program or context sees the stores. Within one bind pass loads through the unit
  read back what was stored through it: one dispatch (each dispatch binds anew, so every dispatch
  starts at zero), or the draws of one render pass between two texture binds (a program, texture
  or image-unit change, or a new pass, binds anew).
  Fix: buffer-image page checks in the fork, reading the same all-missing map the other stand-ins
  get.
- **Image handles (ARB_bindless_texture) of a sparse texture, or a view of one, are not
  page-checked.** The conditions: a resident image handle of a texture with `TEXTURE_SPARSE_ARB`
  (or a view of one), accessed where a page is not committed. Handles are reached through the
  bindless tables, not through an image unit, so no `spvTexParam` and no page map is sent; the
  access goes to Metal's sparse texture unguarded, where ARB_sparse_texture wants a load to read
  zero (or an undefined value, as the extension allows) and a store to do nothing. Fix: a page map
  per handle in the bindless tables, and page checks in the fork for handle-based accesses.
  (Handles of a level or layer that does not exist, or of an incomplete texture, are refused at
  `glGetImageHandleARB` as the extension requires, so those cannot reach a shader.)

## A relinked program's Program struct (note for the lane fixing draw-during-relink)

Another lane is making a relink swap in a new `Program` struct instead of rewriting it in place,
with references taken at bind time. This helper's state touches the Program in one place:
`Program.fn_stages`, the per-link word of fenced stages, keyed by `link_serial + 1` and written
atomically (`programFencedStages`). A new struct starts with the word zero and works it out
again on first use; nothing else of the helper lives in the Program. The variants hang on the
plain `MTLFunction` (see the lifetime paragraph in `MGLRenderer.m`, at `functionFor:macros:`), so
they follow the function, not the struct. Whichever lane joins second checks that
`ctx->state.program` (read by the selectors on entry to the draw and dispatch blocks) is the
struct the draw binds, and that the selections are worked out again when it changes
(`DIRTY_PROGRAM` is in every selector's dirty set).

One more for that join: `functionFor:macros:` compiles a variant from `sp->msl_str`, read twice
(the compile options, then `newLibraryWithSource:`) with no copy, and a relink in another context
of the share group frees that string meanwhile (found by the coverage lane). A copy alone does not
close it, since the read races the free. A Program struct swapped in by the relink, with the
reference taken at bind time, does: the draw's `Spirv` and its MSL then live as long as the draw
holds the struct. Whoever joins second checks that `functionFor:` is only reached through such a
reference.

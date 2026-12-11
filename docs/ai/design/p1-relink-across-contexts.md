# A program relinked while another context draws with it

Status: built (branch `wt/fix-relink-race`). The code and its tests are the authority; find code by the function names given here.

## The bug

One context drawing with a program while another context of the same share group relinked it crashed (SIGSEGV), on every library back to the baseline.

`adoptLink` (src/program.c) made the relink by copying a freshly linked twin's whole struct into the `Program` every context points at (`*p = *twin`, minus a keep-list). It then freed the old link with the twin. That ran under the share group's lock, which no drawing context takes.

The drawing context was reading or writing the very fields being swapped:
- uniform storage (the reported crash: `mglWriteAlphaTest` → `driverUniformWrite` → `initBufferData`'s memmove into storage freed with the twin);
- the reflection lists;
- the Metal functions;
- the uniform slots.

Under Guard Malloc, with one thread drawing and one relinking, the old library died within a second in 10 of 10 runs (`shared_contexts.a_relink_while_another_context_draws_frees_nothing_it_draws_with`).

## What GL requires (GL 4.6 core)

- 7.3: "If LinkProgram or ProgramBinary successfully re-links a program object that is active for any shader stage, then the newly generated executable code will be installed as part of the current rendering state for all shader stages where the program is active. Additionally, the newly generated executable code is made part of the state of any program pipeline for all stages where the program is attached."
- 5.3.2: current programs are "directly attached"; "re-binding C to the current context re-attaches C and its hierarchy of contained objects."
- 5.3.3, Rule 1: "If the contents of an object T are changed in the current context while T is directly or indirectly attached, then all operations on T will use the new contents in the current context."
- Rule 3: "Changes to the contents of shared objects are not automatically propagated between contexts. If the contents of a shared object T are changed in a context other than the current context, and T is already directly or indirectly attached to the current context, any operations on the current context involving T via those attachments are not guaranteed to use its new contents."
- Rule 4: "If the contents of an object T are changed in a context other than the current context, T must be attached or re-attached to at least one binding point in the current context, or at least one attachment point of a currently bound container object C, in order to guarantee that the new contents of T are visible in the current context."
- 5.1.3: "A program object is in use while it is attached to any program pipeline object or is a current program in any context." "The underlying object state and data for such a deleted, but still in use object may still be read and written by the GL".

So:
- The relinking context draws with the new executable at once.
- Another context may draw with the old one OR the new one until it binds the program (or its pipeline) again, and with the new one after.
- The old executable is allowed, not required.

No sentence covers a race with another context's relink. 5.1.3 and Rule 3 together make a crash plainly wrong.

## The mechanism: a link another context may draw with is never changed in place

In a share group of two or more contexts, every application `glLinkProgram` links on a twin (`mglLinkProgram` → `relinkInUse` → `relinkInUseLocked`), under the share group's lock.

**On success (`publishRelink`)** the twin becomes the program:
- it takes the name (so the object label, which is keyed by name, too) and `delete_status`;
- the relinking context's `ctx->state.program`, and its own pipelines' stages and active program, move to it;
- the old struct is marked `superseded` and `delete_status`. No name finds it any more.

**On failure**, a program in use (current in any context, or attached to a pipeline: `programInUse`) keeps its executable and takes the status and log. A program nothing uses is replaced by the failed twin, so its previous link is freed at once, as a lone context's in-place link leaves it. Every query of a program whose last link failed answers from the link status, so keeping the old link would not be visible; the test for it is a guard.

GL 4.6 7.3 has both rules:
- "If a program object that is active for any shader stage is re-linked unsuccessfully, the link status will be set to FALSE, but any existing executables and associated state will remain part of the current rendering state until a subsequent call to UseProgram, UseProgramStages, or BindProgramPipeline removes them from use."
- "A program which has not been linked successfully may not be made part of the current rendering state by UseProgram or added to program pipeline objects by UseProgramStages until it is re-linked successfully."
- For any program: "If LinkProgram failed, any information about a previous link of that program object is lost."

A context that has the program current keeps drawing its old executable, also past its flushes; the program is not superseded, so nothing moves it. Its glUseProgram of the name is refused. Tests: `a_failed_link_of_a_program_nothing_uses_loses_the_previous_link` and `a_failed_relink_elsewhere_leaves_a_context_drawing_and_refuses_the_program`.

**A context on its own links in place as before.** The single-context path and its cost are unchanged. The test is the share group's `context_count` under its lock.

`mglLinkOwnProgram` is the in-place link, used for:
- MGL's own programs: the wide-line and cull twins (wide_lines.c), the pipeline programs (pipeline_draw.c), and the fixed-function and raster programs (compat_ff.c, compat_raster.c), which no other context can find;
- the twin's own link.

Linking even a program nobody uses on a twin is deliberate. A program not current anywhere could otherwise be rebuilt in place while another context binds it by name and draws, halfway through. That shape crashed 4 of 5 runs on the first version of this fix, which twinned only programs in use, and the threaded test catches it.

**The old struct lives on as long as anything holds it.** Holders:
- a context's current program (glUseProgram);
- a pipeline stage (glUseProgramStages);
- a pipeline's active program (glActiveShaderProgram, which now holds a reference too).

All of these are taken at the GL call, never per draw. It goes through the existing `freeDeletedProgram` path when the last of them lets go.

It holds a reference on the struct that now carries the name (`successor`). So a program relinked and then deleted elsewhere keeps its name, as 5.1.3 requires, while a context still draws with an old executable. Its name goes when that context lets go.

**Every superseded struct's successor is the newest struct.** Each relink moves the references of the structs the old one had replaced to the new one (`publishRelink`, through `Program.replaced`), so a struct in between goes as soon as no context draws with it. Before, each held only its immediate successor, so a context that never flushed, swapped or bound again kept every executable since its own alive: 300 relinks cost about 39 MB (the review). Now it keeps two, whatever the count (test: `relinks_while_another_context_never_moves_keep_two_executables_alive`, 25.3 MB over 200 relinks before).

**The order of a reference move.** Every holder that moves from one struct to another takes the new reference before letting go of the old one (`moveProgramRef`, stated once in program.c). Letting go can free the old struct, and with it the successor reference it held. glUseProgram did it the other way round. A program relinked and then deleted in another context and bound again by name in a context still holding the old struct was freed and then made current (the review's use-after-free; test `a_program_relinked_and_deleted_elsewhere_can_be_bound_again`, in a child under Guard Malloc, signal 11 before).

**A draw with no program draws nothing.** With no current program and no pipeline object, GL leaves a draw's results undefined, but it is not an error (GL 4.6 7.3). The renderer drew it with the last program's Metal pipeline and the buffers mapped for that program, which include the program's own uniform storage. Unbinding does not remap (there is nothing to map for), so after the last program was freed the next draw with none bound freed buffers.
- With one context this was the application deleting the program and then unbinding it, since before this series (test `a_draw_with_no_program_after_the_last_was_deleted_draws_nothing`, test_draw.c).
- With two, another context's relink is enough: the old struct goes when this context lets go of it (test `a_draw_with_no_program_after_letting_go_of_one_relinked_elsewhere_draws_nothing`).
- Both died of signal 11 under Guard Malloc before.

Such a draw now returns before the renderer (`mglNoProgramToDrawWith`, in the per-draw skip every draw entry already calls, and in glDrawTransformFeedback). Render encoders open only for draws, and for clears, which bind nothing from the maps, so the stale entries are never read; the next program bound remaps them. Emptying the maps at unbind instead would leave the cached pipeline drawing with no buffers, and a program bound again in the same pass skips the remap (the renderer's rebind shortcut), so it would draw with empty maps. The compatibility profile's draws put the fixed-function program in place first, and mesh draws already refuse to run without a mesh program.

**A context with an old executable moves to the new one:**
- at glUseProgram of the name (a same-name call compares structs, not names);
- at glUseProgramStages;
- at any glUseProgram or glBindProgramPipeline, all of its holders at once: its current program and its bound pipeline's stages and active program (`mglFollowRelinks`). Rule 4 makes a re-attachment at one binding point the guarantee for the current context, so binding anything moves everything (test: `binding_a_pipeline_moves_the_current_program_to_a_relink_too`);
- and, MooGL's choice, at its own glFlush, glFinish or swap (`mglFollowRelinks`, called from `mglFlush`, `mglFinish` and `MGLswapBuffers`).

The last one is so that an application that sets its program once while a loader context hot-reloads it is not kept on the old shader for ever. Rule 3 allows either executable before a rebind.

Not done while transform feedback is active, paused or not: a paused recording resumes with the executable it began with. Before, a flush while paused moved the context and the resumed recording used the new executable (`1 1 1 | 2 2 2`; test `paused_feedback_keeps_its_program_through_a_flush_after_a_relink_elsewhere`). GL 4.6 13.3.2 makes the relink itself an error, which the next commit raises. A uniform set on the old struct between the relink and the flush is not carried over; a relink resets uniforms anyway.

**Reference counts.** `refcount` and `pipeline_refs` change, and the free at zero happens, under the program table's lock:
- `programsLock` in `mglUseProgram`, `mglDeleteProgram`, `setPipelineStage`, `setPipelineActive` and `mglFollowRelinks`;
- the lock exists from the group's second context on, and glUseProgram's lookup already took it. Each call reads the lock pointer once and unlocks the lock it took, so a call that began while the context was alone does not unlock the lock a joining context set;
- a lone context takes nothing new.

Before, these were changed unlocked from several threads.

**Context teardown.** Teardown now releases its pipelines' stages and active programs (`mglReleasePipelineStages`, via `setPipelineStage`) for the last context too, before the group's tables go. Before, they only dropped `pipeline_refs`, so a deleted program held only by a dying context's pipeline was never freed, and an old struct held that way would have leaked.

**Per-draw cost: none.**
- The draw path is unchanged: it reads `ctx->state.program` as before, and the struct it points at is never rewritten by another context.
- `mglFollowRelinks` is one test per flush or swap when nothing was relinked.

## Measured (M1 Pro, against 408862c)

**Per draw, one context:** exclusive, five interleaved rounds of `tools/perf/bench-ab.sh`, cpu_ms:

| Scenario | Change |
| --- | --- |
| draws_same_state | -0.0% |
| program_switch_every | -0.6% |
| program_switch_30 | +0.5% |
| game_frame | -0.0% |
| game_frame_ranged | -1.4% |
| draws_uniform_table | -0.6% |
| program_relink_every_frame (new: one context recompiles and relinks its current program every frame, then draws 200 times) | -5.4% |

The first measurement had `superseded` and `successor` after `refcount`, in the middle of `Program`. Every scenario was then 0.3–4.9% slower in every round (draws_same_state +4.6%), from the fields a draw reads moving. They are at the end of the struct for that reason.

**Link cost with company.** One context links 200 programs with unique fragment shaders, then relinks them all, with a second idle context in the share group or without (`linkcost.c` in the lane's evidence; three rounds each).
- Per link: 1.37–1.49 ms with or without company, before or after.
- Per relink: 1.29–1.34 ms.
- The process footprint after 200 links with company is within about 1 MB of the old library's.
- The twin of a fresh program is the struct the link fills anyway; the empty original is freed when the twin is published.

## Who owns each field

Every field of `Program` (include/glm_context.h) carries a mark. `shared_contexts.every_program_field_says_whose_it_is` reads the header and fails on a field without one.

- **@program**: the program object's own; the struct that replaces it has them:
  - `name`, `delete_status`;
  - `shader_slots`, `also_attached` (the twin holds its own shader references);
  - `link_status`, `validate_status`, `log` (the relink's own result);
  - `separable`, `binary_retrievable_hint`;
  - `xfb_varyings`, `xfb_varying_count`, `xfb_buffer_mode`;
  - `attrib_binds`, `frag_binds`, `attrib_bind_count`, `frag_bind_count`;
  - `wide_line_gs`.

  `relinkInUseLocked` makes the twin with all of these; `publishRelink` gives it the name and deletion flag.
- **@link**: what one link made. Stays with the struct it was made for, for as long as a context draws with it:
  - the glslang program and copies;
  - `executable`;
  - the shader-cache key;
  - every `Spirv` (Metal libraries and functions, and the variants built from them);
  - reflection, bindless and opaque-view tables;
  - uniform storage (`uniform_constants`) and its slots;
  - the driver-uniform locations and `driver_cache`;
  - subroutines;
  - the linked feedback varyings;
  - `xfb`, `tess`, `mesh`, `geom` and `cull` info;
  - `geom_shader`, `synthetic_gs` and `gs_passthrough`;
  - `mtl_data` and `compat_cache`;
  - the captured sources;
  - `link_serial` and `maps_serial`;
  - the per-context `twins` (made from that link).
- **@struct**: each struct's bookkeeping:
  - `dirty_bits`, `refcount`, `pipeline_refs`;
  - `superseded`, `successor`.

**The old struct keeps its own shader references.** Its lazily made variants (`spirvToMetal` for the sample-rate, both-buffer and no-raster stages) read `shader_slots` and `geom_shader`. The cost is that a shader deleted and detached after a relink keeps its name (`glIsShader` true) until the last context drawing with the old executable lets go, which is at most its next flush or swap.

## Who else holds a Program pointer

| Holder | Kind | With this mechanism |
| --- | --- | --- |
| share group name table | lookup | the twin replaces the entry; the old struct is unreachable by name |
| `ctx->state.program` | reference (`refcount`) | the relinking context moves; others keep the old struct until rebind, flush or swap |
| `ProgramPipeline.stage_programs[]` | reference (`refcount`, `pipeline_refs`) | the relinking context's pipelines move; others at glBindProgramPipeline, glUseProgramStages, flush or swap (bound pipeline) |
| `ProgramPipeline.active` | now a reference | as stages |
| `ProgramPipeline.merged` | MGL's own program, built from the stages' links (`merged_from` serials) | dropped when a stage moves (`mglDropPipelineProgram`) |
| `MglTwinSet` (wide lines, cull) | per program, per context | @link: stays with the old struct and is freed with it |
| `ctx->twin_in_hand`, `pipeline_in_hand`, `MglWideDraw.was`, `MglCullDraw.was` | inside one draw on the context's own thread | unaffected |
| renderer memos `_seenProgram`, `_vertexMapProgram`, `_pipeMemo->last.program` | pointer plus `link_serial` | `link_serial` is unique in the process (an atomic counter), so a freed struct's reused address never matches |
| pipeline cache (`cachedPipelineFor:`) | keyed by function pointers; the entry retains the functions | a key's address cannot be reused while the entry lives |
| geometry, tessellation and mesh pipeline keys | `name:link_serial` strings | as the memos |
| transform feedback objects | no program pointer | a relink of the program this context's feedback is recording with is refused, as before; another context recording keeps its old struct and is not moved at flush. Pre-existing and not changed: GL 4.6 13.3.2 refuses LinkProgram for a program "being used by one or more transform feedback objects, even if the objects are not currently bound or are paused", and MooGL checks only the calling context's active feedback |
| fixed-function programs (compat_ff.c) | MGL's own, per context, linked in place | unaffected |
| labels (KHR_debug) | keyed by name | follow the name |
| compatibility built-ins (`mglCompatWriteBuiltins`) | wrote by the program's **name** at draw time | a context drawing an old executable wrote its matrices into the new struct, at the old link's locations, and drew with stale ones; fixed: written through the struct the context draws with (`mglWriteProgramUniformFloats`). Test: `a_context_drawing_an_old_executable_writes_its_matrices_into_it`, failing before the fix. The by-name writes left are to MGL's own fixed-function programs, which are per context and never twinned |

Anything that reaches a program by its name at draw time reaches the struct that replaced it, not the one the context draws with: a draw-time write must go through the struct. The review found one more: the subroutine selectors (`mglWriteSubroutineSelectors`, from glUniformSubroutinesuiv, glUseProgram, the pipeline binds and the follow) looked their location up by name, so a context drawing an old executable had its choice dropped, or written at the new link's location (test `a_subroutine_choice_on_an_old_executable_reaches_it`). They, and the link-time uniform initializers, now look up through the struct (`mglUniformLocationOf`). `no_internal_call_finds_a_program_by_a_structs_name` reads the sources and fails on any internal call of a by-name uniform or resource entry point with a struct's `->name`, outside an allow-list of the driver's own programs (fixed-function, a pipeline's merged program). An old struct's address is not reused while anything keys on it as a live object, because it is not freed while any reference remains. Caches keyed by pointer are also keyed by `link_serial` or retain what they key on. This is why the coverage lane's retain of the plain function (`Spirv.mtl_coverage` tagged by `plain`) and its compare-and-swap become unnecessary for relinks (see below).

## Also fixed: attaching, detaching or rebinding a block rebuilt the Metal functions

`mglAttachShader`, `mglDetachShader` and `mglShaderStorageBlockBinding` set `DIRTY_PROGRAM` on the program. The next context to bind it then released and rebuilt the program's Metal functions (`bindMTLProgram`) from the same MSL, while other contexts could be drawing with them.

None of the three changes an executable:
- attach and detach: GL 4.6 7.3, "These operations do not affect the link status or executable code";
- a storage block's binding is read at draw time through `maps_serial`, as `glUniformBlockBinding`'s already was.

So they no longer mark the program. Test: `shared_contexts.attaching_detaching_or_rebinding_a_block_rebuilds_nothing_others_draw_with` (one rebuild before, none now, and the new binding is drawn).

What depended on the mark, checked:
- `bindMTLProgram`'s rebuild compiles the MSL the link left (`msl_str`) again. It never translates a stage again, so it never read the attached shaders. The mark also turned away the cheap paths for one draw (the pipeline memo, the buffer-shadow paths).
- Same-context block bindings take effect at the next draw: the call sets the context's `DIRTY_BUFFER_BASE_STATE`, and `maps_serial` moves. Covered by `ssbo.a_block_binding_change_between_draws_reaches_the_next_draw` and `buffer_uniform.a_block_binding_change_between_draws_reaches_the_next_draw`.
- The variants built lazily at a draw (`mglBuildSampleRateFragment`, `mglBuildBothBuffersFragment`) translate on a scratch copy of the program. Their reflection reads the attached shaders' sources for explicit locations and bindings, whether or not the mark is set. That is pre-existing and unchanged.
  - The test harness detaches and deletes every shader after linking (`link_program` in tests/harness.c). So `multisample.sample_shading_gives_each_sample_its_own_value` already builds the per-sample variant with nothing attached.
  - The vertex variants are built at link time.
- The in-place link of a lone context sets the mark itself (`linkProgram`), as before.

## Other entry points on a just-published struct

- glGetProgramBinary and glProgramBinary: MooGL exposes no binary formats. The first always fails, and the second marks the program unlinked and fails, on whatever struct the name finds.
- glValidateProgram looks only at the struct the name finds now (are stages linked), and sets that struct's `validate_status` and log. Both are @program, made fresh by every link, as before.

## Not fixed here: per-context state written into a shared program

Drawing contexts write into the program they draw with:
- the driver uniforms on every draw (alpha test, depth range, gl_NumSamples, indexed draw, sample-mask, NV mesh first), into its uniform storage and `driver_cache`;
- `compat_cache` (MGL_COMPAT_CONTEXTS), built lazily with no lock.

Two contexts drawing ONE struct therefore get each other's values. They race on creating the storage lazily (both see NULL), and a rename under another thread's memcpy can crash.

This is independent of relinks: the reviewer's probe without relinks drew a wrong column. With relinks it crashes there more often, because every context converges on a fresh struct, whose storage is empty, at once. It is the next commit: driver uniforms as per-context state.

Two contexts calling glUniform* on one program at once, without synchronisation, is the application's race on the program's state. It is the same storage, though, and is taken up with that commit.

The lazy variants (`mglBuildSampleRateFragment`, `mglBuildBothBuffersFragment`, `buildStageFunction`) already lock or compare-and-swap.

## For the variant lanes joining after this

The surveyed tips: `wip/sparse-guards` 6c52153, `wt/gpu-texparams` 949652e, `wt/gpu-coverage` 0747686. None of them changes `adoptLink`, `relinkInUse` or `mglFreeProgram`'s structure.

**Sparse guards and texture parameters** both add `uint64_t fn_stages[MGL_FN_MACRO_COUNT]` to `Program`.
- Mark it `@link`: it is worked out per link and tagged with `link_serial + 1`. The field test fails until it is marked.
- Its atomic loads and stores stay. Two contexts drawing one struct can still work it out at once.
- Their function variants hang on the plain `MTLFunction` as associated objects (`MGLFnVariants`, `_fnVariantKey`), owned per context. That needs nothing for relinks now: the plain function lives as long as the struct whose `Spirv` holds it, and that struct lives until the last context drawing with it lets go.
- In the "Lifetime" paragraph of `functionFor:macros:`, "a relink or deletion releases the Spirv's reference" now happens when the last context lets go of the old struct, not under a drawing context.

Done on rebasing onto main (da0a6ff): `fn_stages` is marked `@link`, the "Lifetime" paragraph of `functionFor:macros:` says when the Spirv now goes, and `a_variant_of_an_old_executable_compiles_after_a_relink_and_delete_elsewhere` compiles an old struct's first variant (the zero-to-one clip depth) after another context relinked and deleted the program, under Guard Malloc. A guard: the drawing context's reference keeps the struct, and nothing lets go of it inside a draw (the debug callback a failed compile reports through may not call GL, GL 4.6 20.2).

**Coverage** keeps its variant in `Spirv.mtl_coverage` (@link, inside `spirv[]`), stored by compare-and-swap and tagged with the plain function (`plain`, CFRetain'd).
- Two comments are now out of date: "another context of the share group may relink the program while this compiles, which frees the Spirv's strings", and "adoptLink swaps the Program's contents without atomics". A relink in a share group no longer touches the struct a context draws with.
- The `plain` tag and the retain are no longer needed for relinks. The compare-and-swap is still needed for two contexts building the same variant at once.
- `link_before` around `generatePipelineDescriptor` (a pipeline built during another context's relink is not filed into the memo) becomes unnecessary for the same reason. It is harmless if kept.
- `mglReleaseCoverageVariant` in `mglFreeProgram` stays: it runs when the old struct goes.
- `_coverageTwins` keys cached pipelines, not programs, and is unaffected.

**For all three:**
- A new `Program` field needs its mark.
- Anything a draw hangs on the program is @link and needs no relink handling of its own.
- Anything a draw writes into the program is the per-context-state problem above, and must be atomic or per context.

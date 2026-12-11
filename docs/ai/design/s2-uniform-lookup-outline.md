> Design note written before implementation, during the performance pass that ended at commit `bba61f7`. Line numbers and quoted code are those of the tree at the time.
> The code and its tests are the authority now; `README.md` in this directory says what later changes superseded.

# S2 uniform lookup — outline from the state audit (not a verified spec; verify every anchor against source)

Problem: each glUniform* write scans all of a program's uniforms 4-6 times (src/uniforms.c: programUniformWrite,
mglOpaqueUniformByLocation/opaqueAt, plainUniformByLocation, uniformByLocation, mglWriteAlphaTest); the renderer also
writes several driver uniforms on every draw (MGLRenderer.m processGLState area: alpha func/ref, num_samples, depth range,
indexed-draw flag, sample mask); src/compat_ff.c mglCompatWriteBuiltins recomputes built-ins on every draw.

1. Location table, built at both link sites in src/program.c (after mglBuildOpaqueViews, two call sites) and freed in mglFreeProgram:
   - one entry per location 0..highest assigned: {SpirvResource *plain; GLint element; SpirvResource *opaque}
   - replaces the scans in plainUniformByLocation, mglOpaqueUniformByLocation and uniformByLocation.
   - WATCH OUT: spirvToMetal reallocates the resource lists; rebuild the table whenever those lists are rebuilt after link, or store indices instead of pointers.
2. mglUniformFixed calls writeOpaqueUniform twice; remove the duplicate call.
3. programUniformWrite: write partial updates in place when offset+n is within buffer_size (memcpy, then set DIRTY_BUFFER_DATA) instead of calloc/merge/free.
4. Cache the last value of each per-draw driver uniform on the Program (alpha func/ref, num_samples, depth range, indexed draw, sample mask off); skip the write when unchanged. Clear the cache at link and on any user write to those locations.
5. mglCompatWriteBuiltins: skip unless matrix_serial, values_serial, point_size or the bound program changed; store those in MGLBuiltinCache_t. First check that texture-matrix changes bump matrix_serial.
6. Tests (existing files only): uniform written after relink lands in the right place (tests/gpu/test_program_uniform.c); alpha test and glDepthRange changes between draws with the same program take effect; a compat matrix change after a no-change draw takes effect (tests/gpu/test_compat_profile.c, model on matrix_stack_places_geometry).
Bench scenarios: draws_uniforms, uniform_location_lookup, client_arrays_alpha_test, game_frame.

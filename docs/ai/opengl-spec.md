# Using the OpenGL and GLSL specifications

MooGL's behaviour is defined by the Khronos specifications, not by what a driver happens to do and not by memory. Most correctness bugs found in review were a rule half-remembered: which error a command raises, what survives a failed relink, which buffer a draw writes.

## Get the text

```bash
tools/fetch_specs.sh            # into build/specs/ (ignored by git)
GLSL_VERSIONS='1.40 3.30 4.60' tools/fetch_specs.sh   # older GLSL specs too
```

It downloads from https://registry.khronos.org/OpenGL/specs/gl/ and converts each PDF with `pdftotext -layout` (Poppler; `brew install poppler`). Never commit spec text or PDFs.

- `glspec46.core.txt`: OpenGL 4.6 core profile.
- `glspec46.compatibility.txt`: OpenGL 4.6 compatibility profile, a superset with the deprecated features (`glBegin`, matrix stacks, `GL_ACCUM`, fixed function).
- `GLSLangSpec.<version>.txt`: the GLSL specification for that `#version`.
- Extension specs are plain text in the registry: https://registry.khronos.org/OpenGL/extensions/ARB/ARB_shader_draw_parameters.txt and so on, by vendor prefix (`ARB`, `EXT`, `KHR`, `NV`).

## Never answer a GL question from memory

Grep the text, read the section, then decide.

```bash
grep -n '^8\.17 ' build/specs/glspec46.core.txt                 # a section heading (contents lines are indented, so only the heading matches)
grep -n 'void CopyTexSubImage2D' build/specs/glspec46.core.txt  # a command's definition; its "Errors" block follows
grep -n -i 're-linked unsuccess' build/specs/glspec46.core.txt  # a rule by its wording (PDF text breaks words at line ends)
```

Commands are written without the `gl` prefix in the spec (`CopyTexSubImage2D`, `GetProgramResourceLocation`). Many entry points are defined as equivalent to another (`GetUniformLocation` is `GetProgramResourceLocation(program, UNIFORM, name)`); follow that link, because the errors are listed under the target.

**Cite the section** in the code comment at the check, in the test, and in the commit message: "GL 4.6 section 8.19" or "GL 4.6 8.19", as the code already does. A reviewer can then check the claim in one grep.

## Which specification applies

- **Core contexts** (`GL_CONTEXT_CORE_PROFILE_BIT`): the core spec.
- **Compatibility contexts** (`GL_CONTEXT_COMPATIBILITY_PROFILE_BIT`, the default for old programs): the compatibility spec. For features present in both, the two agree; the reviews of this work used the compatibility spec because the target game ran in a compatibility context.
- **ES contexts** (built with `OGL_ES=1`): the OpenGL ES 3.1 specification, which `tools/fetch_specs.sh` does not fetch.
- **Section numbers can differ between the two GL specs.** Blitting is §18.3.1 in core and §18.3.2 in compatibility. Say which spec a number is from when it is not core.
- **The GLSL spec of the shader's `#version`.** Behaviour differs across versions 1.10 to 4.60, mostly in which built-ins exist and which need an `#extension` directive. Example: `gl_DrawID` is a built-in of GLSL 4.60, while `gl_DrawIDARB`, `gl_BaseVertexARB` and `gl_BaseInstanceARB` need `#extension GL_ARB_shader_draw_parameters` at every version; a check that missed GLSL 4.40 to 4.60 had to be fixed. Old GLSL (1.10 to 1.30) in compatibility contexts reads `gl_ModelViewMatrix` and the other fixed-function built-ins.
- **Extension specs** for `ARB_*`, `EXT_*`, `KHR_*` and `NV_*` names: the extension text says what it adds and in which GLSL versions, and how it interacts with the core spec.

## Resolving ambiguity, or a conflict between the spec and drivers

1. Read the error list of the specific command.
2. Read the general section the command belongs to, and §2.3.1 (Errors) for the general rules.
3. Look at what Mesa does (its source is the most-used reference implementation), and what the Khronos CTS tests.
4. Decide. If MooGL departs from the letter of the spec, put a comment at the check citing the section and the reason, and an entry in the README's "Known limits".

**Worked example: follow Mesa.** `glCopyTexImage*` / `glCopyTexSubImage*` with read buffer `GL_NONE`. GL 4.6 §8.6 says INVALID_OPERATION "if the read buffer is NONE", for every format. Mesa raises it only for colour copies, because the copy is defined as a `ReadPixels`, and `ReadPixels` raises that error only when the format selects a colour buffer (§18.2.3). MooGL follows Mesa, so a depth-only framebuffer (read buffer `GL_NONE`) stays usable as a copy source. The comment is at `copySourceExists` in `src/textures.c`; the README lists it under Known limits.

**Worked example: follow the letter.** `glGetUniformLocation` on a program whose last link failed. It is `GetProgramResourceLocation`, whose error list (§7.3.1) includes INVALID_OPERATION "if program has not been linked successfully". Tests in the suite had relied on it working; the tests were wrong, and the call is refused. The neighbouring `GetProgramResourceIndex` (and so `glGetSubroutineIndex`, §7.10) has no such error and returns `GL_INVALID_INDEX` without one; a fix that raised it there was a regression. Read each command's own list.

## Rules that bit repeatedly

Each section number below was checked against the GL 4.6 core text.

- **Failed relink of a program in use (§7.3).** The link status becomes FALSE, but the existing executable and its state stay in use until `glUseProgram`, `glUseProgramStages` or `glBindProgramPipeline` removes them. A program whose last link failed may not be made current. Do not reset uniform values or block bindings before the link is known to succeed; the driver's own copies of the program (pipeline merges, cull and wide-line twins) keep the kept executable's state too.
- **State set for the next link (§11.1.2.1).** `glTransformFeedbackVaryings` has no effect until the program is linked again. Queries and draws use what the last successful link captured.
- **Default framebuffer buffers (§17.4.1) and swaps.** `glDrawBuffer(GL_FRONT_AND_BACK)` or `GL_LEFT` on a double-buffered window writes both FRONT and BACK; `GL_NONE` writes no colour. A swap shows BACK and its contents become FRONT. The swap itself is defined by the window-system binding, not the GL spec; the GL spec defines what each buffer selection reads and writes.
- **Incomplete textures and mismatched levels (§8.17).** A texture whose levels do not form a consistent chain is incomplete, and sampling it returns (0, 0, 0, 1), or 0 for a shadow sampler (§11.1.3.5); it is not an error at specification time. (MooGL departs here for a level of a different internal format; see the README's Known limits.) Separately, immutable storage (`glTexStorage*`, §8.19) with more levels than the size has is INVALID_OPERATION, and that error must stay even though mutable textures keep odd-sized levels.
- **Short or unbound blocks: undefined results, not a dropped draw (§6.4, §7.6.3).** A uniform block bound to a buffer smaller than the block gives undefined results. MooGL draws with a stand-in rather than dropping the draw or letting Metal read out of bounds. §6.4 allows termination without robust access; the choice to draw is MooGL's, for the applications and the CTS.
- **Primitive restart applies to every mode (§10.3.6).** The rule is stated for every `*DrawElements*` command, whatever the primitive type, including lists. Metal restarts strips only, so lists with restart are handled by the driver. Restart is compared before `basevertex` is added.
- **Transform feedback records before culling.** Vertices are fed back "before flatshading and clipping" (§13.3); culling against cull distances happens in primitive clipping (§13.7). A culled primitive is still captured.
- **Blits between different depth/stencil formats (§18.3.1).** `glBlitFramebuffer` of depth or stencil is INVALID_OPERATION when the two buffers' depth and stencil formats do not match. This is why two CTS cases fail under the default config (`docs/ai/conformance.md`).
- **Buffers out of bounds (§6.4).** Commands that can detect an out-of-range access raise an error; shader accesses cannot, and are undefined.

## When the spec and a test disagree

A test, including a CTS case, is evidence, not authority. When a test expects something the spec does not say, find the spec text first. If the CTS and the spec disagree, the CTS usually wins in practice (applications are tested against drivers that pass it), but record the reasoning at the check.

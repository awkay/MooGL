# What a core context accepts that GL 4.6 core removed

GL 4.6 core appendix E.2 lists what the core profile removed. Removed commands raise `INVALID_OPERATION` in a core context. Removed values raise the error any unknown value gets, usually `INVALID_ENUM`. MooGL's core contexts refuse most of it: `glBegin`, the matrix stacks, display lists, lighting, fog and the rest answer only in a compatibility context.

The rows below are the exceptions. A core context accepts them, and the acceptance is deliberate. Old programs that make a core context call these, and other drivers let them. The Khronos conformance baseline (`tests/conformance/khr-gl46-baseline.tsv`) passes with all of them accepted, so refusing them would gain no conformance result. Refusing them would cost those programs a texture, a binding or a shader.

Each row has a guard test in `tests/gpu/test_compat_profile.c` that samples today's behaviour; a guard checks representative calls of its row, not every value the row covers. Changing a row is a product decision. Make it deliberately, then update this table and its guard together.

Sections are GL 4.6 core unless marked otherwise. "Default build" is the normal desktop build. "Core-only" is `make MGL_NO_COMPAT=1`.

| Accepted in a core context | Core spec | What a core context does | Why it is accepted | Guard test |
| --- | --- | --- | --- | --- |
| `glEnable`/`glDisable(GL_ALPHA_TEST)`, `glIsEnabled`, `glAlphaFunc`, `glGet(GL_ALPHA_TEST_FUNC/REF)` | E.2.2 "Alpha test": INVALID_ENUM for the enable, INVALID_OPERATION for `AlphaFunc` | Works, as in a compatibility context: the shader is rewritten and the test applied. Core-only build: refused. | Shipped games use it in core contexts. `include/mgl_compat.h` records the choice. | `core_context_keeps_alpha_test_and_texture_enables` |
| `glEnable`/`glDisable(GL_TEXTURE_2D, GL_TEXTURE_3D, GL_TEXTURE_CUBE_MAP)` | E.2.2 "Texture enables": INVALID_ENUM | Does nothing. `glIsEnabled` and `glGet` read it back as off. | virglrenderer and old code call it unconditionally. | same |
| `glGet` of removed state: `MATRIX_MODE`, the matrices, `CURRENT_*`, `LIST_BASE`, `*_STACK_DEPTH`, `*_BITS`, `ACCUM_*_BITS`, `AUX_BUFFERS`, `SHADE_MODEL`, `RENDER_MODE`, `GENERATE_MIPMAP_HINT`, `ALIASED_POINT_SIZE_RANGE` and the rest (93 names in `tools/spec_parser/gl.xml`'s `<remove profile="core">` that `get.c` answers) | E.2.2 "Token names and queries": INVALID_ENUM | No error. `RED/GREEN/BLUE/ALPHA/DEPTH/STENCIL_BITS` give the bound draw framebuffer's sizes. The rest give 0. A name that has several values writes only the first (see below). | Old window-system code reads `RED_BITS` and `DEPTH_BITS`. | `core_context_answers_removed_queries` |
| `glLineWidth` above 1 | E.2.1: INVALID_VALUE in a forward-compatible context, which every MooGL core context is | Stored with no error. Lines draw 1 pixel wide, as the README's Known limits says. | Apple's core contexts took it the same way. | `core_context_takes_wide_lines_and_clamp` |
| `GL_CLAMP` as a wrap mode, in `glTexParameter*` and `glSamplerParameter*` | E.2.2 "Clamp wrap mode": INVALID_ENUM | Stored as `CLAMP_TO_BORDER`. Core-only build: refused by `glSamplerParameter`, still taken by `glTexParameter`. | Shipped games. `include/mgl_compat.h` records it. | same |
| Internal formats `ALPHA`, `LUMINANCE`, `LUMINANCE_ALPHA`, `INTENSITY` and their sized forms, in `glTexImage*`, `glTexStorage*`, `glCopyTexImage*`, `glRenderbufferStorage`, `glTex*Multisample` | E.2.2 "Legacy pixel formats": INVALID_VALUE for `TexImage` (8.5), INVALID_ENUM for the others | Taken. Samples as the compatibility profile defines (table 16.1, compatibility). A `LUMINANCE8` attachment completes a framebuffer, though such formats are not colour-renderable even in compatibility. | Old texture loaders. | `core_context_takes_legacy_pixel_formats` |
| External formats `ALPHA`, `LUMINANCE`, `LUMINANCE_ALPHA` in `glTexImage*`, `glTexSubImage*`, `glClearTexImage`, `glReadPixels` | E.2.2: INVALID_ENUM | Taken. Uploads expand as compatibility 8.4.4.4 says. `glReadPixels` reads `LUMINANCE` as R, not R+G+B (see below). `glGetTexImage` refuses them in core. | Same. | same |
| Binding a name no `Gen*` returned: `glBindTexture`, `glBindFramebuffer`, `glBindRenderbuffer`, `glBindBufferBase`/`Range` | E.2.2 "Application-generated object names", and each command's errors (8.1, 9.2, 9.2.4, 6.1.1): INVALID_OPERATION | Makes the object. `glBindBuffer`, `glBindSampler`, `glBindVertexArray`, `glBindProgramPipeline`, `glBindTransformFeedback` and `glBeginQuery` refuse such a name, as core says. | Old code picks texture names itself. `glBindFramebufferEXT` and `glBindRenderbufferEXT` share the core entry points, and `EXT_framebuffer_object` takes any name. `glBindBufferBase` taking one is not a recorded choice; it is listed here so it changes only on purpose. | `core_context_binds_some_names_it_never_generated` |
| GLSL 1.10 and 1.20, and a shader with no `#version` (1.10) | E.2.2 "Shading language 1.10 and 1.20": the version is not supported, so the compile fails | Compiled as GLSL 3.30 core. What 1.10 and 1.20 share with it works (`attribute`, `varying`, `gl_FragColor`, `gl_FragData`). The fixed-function built-ins (`gl_Vertex`, `ftransform`, `gl_ModelViewMatrix`) fail to compile, and the log names them. `#version 150 compatibility` is treated the same way. | Shader code in old programs that asked for a core context. | `core_context_compiles_old_glsl_it_can` |

## Where the acceptance only half works

Fixed with the guards:
- The `*_BITS` queries read 0 in a core context. They now give the bound framebuffer's sizes, as a compatibility context does.
- `glEnable(GL_TEXTURE_2D)` was taken, then `glIsEnabled(GL_TEXTURE_2D)` raised INVALID_ENUM. Both now agree that the capability is off.
- A `LUMINANCE` or `LUMINANCE_ALPHA` upload into an RGBA texture stored (L, 0, 0) rather than (L, L, L), in both kinds of context (compatibility 8.4.4.4).

Not fixed:
- Removed queries with several values (`MODELVIEW_MATRIX` and the other matrices, `CURRENT_COLOR`, `CURRENT_NORMAL`, `CURRENT_RASTER_POSITION`, `CURRENT_TEXTURE_COORDS`, and so on) write one value, 0, in a core context. The rest of the caller's array is left as it was. There is no such state in a core context to report. A fix would need a count for each name.
- `glReadPixels` with `GL_LUMINANCE` or `GL_LUMINANCE_ALPHA` returns R as the luminance, in both kinds of context. Compatibility 18.2.7 says L = R + G + B, clamped. `glGetTexImage`, which takes L = R, shares the packing code, so a fix has to tell the two callers apart.
- `glLineWidth` above 1 is taken and has no effect in a core context. This is documented in the README.
- `ALIASED_POINT_SIZE_RANGE` reads 1 to 511 in a core context and 1 to 64 in a compatibility one.
- In the core-only build, `glTexParameter` takes `GL_CLAMP` and `glSamplerParameter` refuses it.

## Making a core context strict

The patch kept outside the tree as `strict-core.patch` makes a core context refuse every row above. It was written against 8dab8ef and needs rebasing before use. It was built and probed, but never run through the suite or the CTS. Its size:
- one profile test, `mglCoreProfile(ctx)` in `glm_context.h`;
- the checks: a 93-entry switch at the top of `mglGet`, version parsing in `compileShaderSource`, a format list in `mgl_format_table.c`, and one test each at `glEnable`, `glAlphaFunc`, `glLineWidth`, the wrap-mode checks, the texture and renderbuffer format checks, and the miss path of the three `Bind` calls;
- about 360 source lines in all, nearly half of them the query switch and the version parser.

Every check sits at API entry. Nothing is added per draw. A bind checks the name only when the hash lookup misses.

An opt-in strict mode would add a flag set when the context is made, for example from an environment variable, and `mglCoreProfile` would read that flag instead of the profile. That is about ten more lines. The guards in `test_compat_profile.c` would then run with the flag off, and the patch's refusal tests with it on.

## Compatibility contexts and names they never generated

The compatibility profile keeps application-chosen names for buffers, textures and queries, and refuses them for the newer objects. What a compatibility context does:

| Command | GL 4.6 compatibility | Compatibility context |
| --- | --- | --- |
| `glBindBuffer` | 6.1: any unused name makes a buffer | Takes it |
| `glBindTexture` | 8.1: any unused name makes a texture | Takes it |
| `glBeginQuery`, `glQueryCounter` | 4.2.2: an unused name makes a query | Takes it |
| `glBindFramebuffer`, `glBindRenderbuffer` | 9.2, 9.2.4: INVALID_OPERATION | Takes it: the `EXT_framebuffer_object` entry points are the same functions, and that extension allows any name |
| `glBindSampler`, `glBindVertexArray`, `glBindProgramPipeline`, `glBindTransformFeedback` | INVALID_OPERATION | INVALID_OPERATION |
| `glBindVertexBuffer` | 10.3.2 lists no error for the name | INVALID_OPERATION: names must come from `glGenBuffers`. Not changed. |

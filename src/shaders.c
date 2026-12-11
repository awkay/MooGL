/*
 * Copyright (C) Michael Larson on 1/6/2022
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * shaders.c
 * MGL
 *
 */

#include <stdio.h>
#include <string.h>
#include <glslang_c_interface.h>
#include <glslang_c_shader_types.h>

#include "shaders.h"
#include "spirv_cross_c.h"
#include <ctype.h>
#include "mgl_reflect.h"
#include "glm_context.h"
#include "mgl_log.h"
#include "shader_cache.h"
#include "mgl_es.h"

const glslang_resource_t* glslang_default_resource(void);

const char *getShaderTypeStr(GLuint type)
{
    static const char *types[] = {"VERTEX_SHADER", "TESS_CONTROL_SHADER", "TESS_EVALUATION_SHADER",
        "GEOMETRY_SHADER", "FRAGMENT_SHADER", "COMPUTE_SHADER", "TASK_SHADER", "MESH_SHADER", NULL};

    if (type < 0 || type >= _MAX_SHADER_TYPES)
        return "UNKNOWN_SHADER_TYPE";

    return types[type];
};

GLuint glShaderTypeToGLMType(GLuint type)
{
    switch(type) {
        case GL_VERTEX_SHADER: return _VERTEX_SHADER;
        case GL_FRAGMENT_SHADER: return _FRAGMENT_SHADER;
        case GL_GEOMETRY_SHADER: return _GEOMETRY_SHADER;
        case GL_TESS_CONTROL_SHADER: return _TESS_CONTROL_SHADER;
        case GL_TESS_EVALUATION_SHADER: return _TESS_EVALUATION_SHADER;
        case GL_COMPUTE_SHADER: return _COMPUTE_SHADER;
        case GL_TASK_SHADER_EXT: return _TASK_SHADER;
        case GL_MESH_SHADER_EXT: return _MESH_SHADER;
        default:
            // CRITICAL FIX: Handle unknown shader types gracefully instead of crashing
            MGL_ERR("MGL ERROR: Unknown shader type 0x%x, defaulting to vertex shader\n", type);
            return _VERTEX_SHADER;
    }
}

glslang_stage_t getGLSLStage(GLuint type)
{
    switch(type) {
        case GL_VERTEX_SHADER: return GLSLANG_STAGE_VERTEX;
        case GL_FRAGMENT_SHADER: return GLSLANG_STAGE_FRAGMENT;
        case GL_GEOMETRY_SHADER: return GLSLANG_STAGE_GEOMETRY;
        case GL_TESS_CONTROL_SHADER: return GLSLANG_STAGE_TESSCONTROL;
        case GL_TESS_EVALUATION_SHADER: return GLSLANG_STAGE_TESSEVALUATION;
        case GL_COMPUTE_SHADER: return GLSLANG_STAGE_COMPUTE;
        case GL_TASK_SHADER_EXT: return GLSLANG_STAGE_TASK;
        case GL_MESH_SHADER_EXT: return GLSLANG_STAGE_MESH;
        default:
            // CRITICAL FIX: Handle unknown shader types gracefully instead of crashing
            MGL_ERR("MGL ERROR: Unknown GLSL shader type 0x%x, defaulting to vertex\n", type);
            return GLSLANG_STAGE_VERTEX;
    }

    return 0;
}

void initGLSLInput(GLMContext ctx, GLuint type, const char *src, glslang_input_t *input)
{
    // the fields set below are not all of them, and glslang reads the rest
    memset(input, 0, sizeof(*input));

    // a UTF-8 byte order mark, as Windows editors save, is no token of GLSL's;
    // drivers skip it, and glslang would refuse the #version after it
    if (!strncmp(src, "\xEF\xBB\xBF", 3))
        src += 3;

    input->language = GLSLANG_SOURCE_GLSL;
    input->stage = getGLSLStage(type);
    input->client = GLSLANG_CLIENT_OPENGL;
    input->target_language = GLSLANG_TARGET_SPV;
    input->target_language_version = GLSLANG_TARGET_SPV_1_0;

    // glslang only makes subgroup operations for SPIR-V 1.3
    if (strstr(src, "GL_KHR_shader_subgroup"))
        input->target_language_version = GLSLANG_TARGET_SPV_1_3;

    // and mesh and task shaders, and what they feed, for 1.4
    if (type == GL_MESH_SHADER_EXT || type == GL_TASK_SHADER_EXT || strstr(src, "GL_EXT_mesh_shader"))
        input->target_language_version = GLSLANG_TARGET_SPV_1_4;

    /* Detect and upgrade GLSL version from source
     * GLSL 1.40 (OpenGL 3.1) shaders from virglrenderer need upgrading to 3.30
     * for glslang's SPIR-V compatibility with desktop OpenGL
     *
     * Default to 330 (minimum for SPIR-V) instead of 460 to be more permissive
     */
    int glsl_version = 330; /* Default to GLSL 3.30 - minimum for SPIR-V */
    int original_version = 330;
    /* GL_ARB_ES3_1_compatibility lets an ES shader be compiled by a desktop
     * context. Forcing it to the core profile makes the front end reject it. */
    bool es_profile = false;
    const char *version_str = strstr(src, "#version");
    if (version_str) {
        int scanned_version;
        if (sscanf(version_str, "#version %d", &scanned_version) == 1) {
            const char *eol = strchr(version_str, '\n');

            original_version = scanned_version;
            glsl_version = scanned_version;

            if (eol && memmem(version_str, (size_t)(eol - version_str), " es", 3))
                es_profile = true;

            /* Upgrade legacy GLSL versions to 330 minimum for SPIR-V */
            if (!es_profile && glsl_version < 330) {
                glsl_version = 330;
            }
        }
    }

    /* Set client_version to match GLSL version for SPIR-V targeting
     * This prevents "forced to be (450, core)" error when using GLSL 330 shaders
     * Must be set AFTER version detection above
     *
     * Note: glslang only exposes GLSLANG_TARGET_OPENGL_450, so we use that
     * as the SPIR-V target for all modern GLSL versions
     */
    if (glsl_version < 330) {
        /* Legacy GLSL - still target 450 for SPIR-V but shader will be upgraded */
        input->client_version = GLSLANG_TARGET_OPENGL_450;
    } else if (glsl_version == 330) {
        /* GLSL 3.30 shaders - target OpenGL 3.30 for SPIR-V */
        input->client_version = 330;  /* Use numeric value directly */
    } else {
        /* GLSL 4.00+ - target OpenGL 4.50 for SPIR-V */
        input->client_version = GLSLANG_TARGET_OPENGL_450;
    }

    /* For legacy GLSL versions, replace #version directive in source copy */
    static char *modified_src = NULL;
    static size_t modified_src_size = 0;

    if (original_version < 330 && !es_profile) {
        MGL_INFO("[MGL] Upgrading GLSL shader from version %d to %d\n",
                original_version, glsl_version);

        size_t src_len = strlen(src);
        if (src_len + 100 > modified_src_size) {
            modified_src_size = src_len + 100;
            free(modified_src);
            modified_src = (char *)malloc(modified_src_size);
        }

        if (modified_src) {
            strcpy(modified_src, src);

            /* Find and replace #version line */
            char *version_line = strstr(modified_src, "#version");
            if (!version_line) {
                MGL_INFO("[MGL] WARNING: #version not found in source\n");
                input->code = src;
            } else {
                char *newline = strchr(version_line, '\n');
                if (!newline) {
                    MGL_INFO("[MGL] WARNING: newline not found after #version\n");
                    input->code = src;
                } else {
                    char version_buf[64];
                    snprintf(version_buf, sizeof(version_buf), "#version %d core", glsl_version);
                    size_t old_len = newline - version_line;
                    size_t new_len = strlen(version_buf);

                    MGL_INFO("[MGL] Old version line length: %zu, new: %zu\n", old_len, new_len);
                    MGL_INFO("[MGL] Old line: %.*s\n", (int)old_len, version_line);

                    if (new_len <= old_len) {
                        /* Simple in-place replacement with space padding */
                        memset(version_line, ' ', old_len);
                        memcpy(version_line, version_buf, new_len);
                        MGL_INFO("[MGL] Replaced version line in source (in-place)\n");
                    } else {
                        /* Need to shift the rest of the source */
                        size_t rest_of_src = strlen(newline);
                        memmove(version_line + new_len, newline, rest_of_src + 1); /* +1 for null terminator */
                        memcpy(version_line, version_buf, new_len);
                        MGL_INFO("[MGL] Replaced version line with shift\n");
                        MGL_INFO("[MGL] New line: %.*s\n", (int)new_len, version_line);
                    }
                }
            }
            input->code = modified_src;
        } else {
            MGL_INFO("[MGL] ERROR: Failed to allocate modified_src\n");
            input->code = src;
        }
    } else {
        input->code = src;
    }

    input->default_version = glsl_version;
    input->default_profile = es_profile ? GLSLANG_ES_PROFILE : GLSLANG_CORE_PROFILE;
    //input->messages = 0xFFFF & ~GLSLANG_MSG_RELAXED_ERRORS_BIT;
    input->messages = GLSLANG_MSG_DEFAULT_BIT | GLSLANG_MSG_DEBUG_INFO_BIT | GLSLANG_MSG_RELAXED_ERRORS_BIT;
    input->resource = (const glslang_resource_t *)mglGlslangResource(ctx);

    input->force_default_version_and_profile = 1;
}

const char *mglShaderPreprocessed(Shader *sh)
{
    if (sh == NULL)
        return NULL;

    return sh->compiled_glsl_shader ? glslang_shader_get_preprocessed_code(sh->compiled_glsl_shader) : sh->pp_text;
}

bool mglShaderCompiled(Shader *sh)
{
    return sh && sh->log == NULL && (sh->compiled_glsl_shader || sh->pp_text);
}

static glslang_shader_t *parseText(GLMContext ctx, GLenum type, const char *text);

// The shader's tree, made from its preprocessed text when the compile came
// from the shader cache
glslang_shader_t *mglShaderTree(GLMContext ctx, Shader *sh)
{
    if (sh == NULL || sh->log)
        return NULL;

    if (sh->compiled_glsl_shader == NULL && sh->pp_text && ctx)
        sh->compiled_glsl_shader = parseText(ctx, sh->type, sh->pp_text);

    return sh->compiled_glsl_shader;
}

// A copy of a compiled shader for one link to map: parsed again from the text
// glCompileShader settled on, with the same options
glslang_shader_t *mglCopyShaderForLink(GLMContext ctx, Shader *ptr)
{
    return parseText(ctx, ptr->type, mglShaderPreprocessed(ptr));
}

static glslang_shader_t *parseText(GLMContext ctx, GLenum type, const char *text)
{
    glslang_input_t input;
    glslang_shader_t *copy;

    if (text == NULL)
        return NULL;

    initGLSLInput(ctx, type, text, &input);
    copy = glslang_shader_create(&input);

    if (copy == NULL)
        return NULL;

    glslang_shader_set_options(copy, GLSLANG_SHADER_VULKAN_RULES_RELAXED | GLSLANG_SHADER_AUTO_MAP_LOCATIONS |
                                     GLSLANG_SHADER_AUTO_MAP_BINDINGS);
    glslang_shader_set_preprocessed_code(copy, text);

    if (!glslang_shader_parse(copy, &input))
    {
        // the integer mix() warning compile lets through
        const char *warn = glslang_shader_get_info_log(copy);

        if (!(warn && strstr(warn, "extension GL_EXT_shader_integer_mix is being used")))
        {
            glslang_shader_delete(copy);
            return NULL;
        }
    }

    return copy;
}

Shader *newShader(GLMContext ctx, GLenum type, GLuint shader)
{
    Shader *ptr;
    char shader_type_name[128];

    ptr = (Shader *)malloc(sizeof(Shader));
    // CRITICAL SECURITY FIX: Check malloc result instead of using assert()
    if (!ptr) {
        MGL_ERR("MGL SECURITY ERROR: Failed to allocate memory for shader\n");
        STATE(error) = GL_OUT_OF_MEMORY;
        return NULL;
    }

    bzero(ptr, sizeof(Shader));

    ptr->name = shader;
    ptr->type = type;
    ptr->glm_type = glShaderTypeToGLMType(type);

    snprintf(shader_type_name, sizeof(shader_type_name), "%s_%d", getShaderTypeStr(ptr->glm_type), shader);
    ptr->mtl_shader_type_name = strdup(shader_type_name);

    return ptr;
}

Shader *getShader(GLMContext ctx, GLenum type, GLuint shader)
{
    Shader *ptr;

    ptr = (Shader *)searchHashTable(&SHARED(shader_table), shader);

    if (!ptr)
    {
        ptr = newShader(ctx, type, shader);

        insertHashElement(&SHARED(shader_table), shader, ptr);
    }

    return ptr;
}

int isShader(GLMContext ctx, GLuint shader)
{
    Shader *ptr;

    ptr = (Shader *)searchHashTable(&SHARED(shader_table), shader);

    if (ptr)
        return 1;

    return 0;
}

// Shaders take their names from the programs' table (mglCreateShader), so
// that is where a name goes back to; the shaders' own table never hands one
// out.
void mglRemoveShaderName(GLMContext ctx, GLuint shader)
{
    removeHashElement(&SHARED(shader_table), shader);
    releaseHashName(&SHARED(program_table), shader);
}

Shader *findShader(GLMContext ctx, GLuint shader)
{
    Shader *ptr;

    ptr = (Shader *)searchHashTable(&SHARED(shader_table), shader);

    return ptr;
}

GLuint mglCreateShader(GLMContext ctx, GLenum type)
{
    GLuint shader;

    switch(type)
    {
        case GL_VERTEX_SHADER:
        case GL_FRAGMENT_SHADER:
        case GL_GEOMETRY_SHADER:
        case GL_COMPUTE_SHADER:
        case GL_TESS_CONTROL_SHADER:
        case GL_TESS_EVALUATION_SHADER:
        case GL_TASK_SHADER_EXT:
        case GL_MESH_SHADER_EXT:
            break;

        default:
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, 0);
    }

    // shaders and programs share one set of names, so a shader's name never
    // also names a program
    shader = getNewName(&SHARED(program_table));

    getShader(ctx, type, shader);

    return shader;
}

void mglFreeShader(GLMContext ctx, Shader *ptr)
{
    if (ptr->compiled_glsl_shader)
    {
        glslang_shader_delete(ptr->compiled_glsl_shader);
    }

    free(ptr->pp_text);

    if (ptr->mtl_data.library)
    {
        ctx->mtl_funcs.mtlDeleteMTLObj(ctx, ptr->mtl_data.function);
        ctx->mtl_funcs.mtlDeleteMTLObj(ctx, ptr->mtl_data.library);
    }

    free((void *)ptr->mtl_shader_type_name);
    free((void *)ptr->src);
    free(ptr->app_src);
    free(ptr->pp_src);
    free(ptr->compiled_src);
    free((void *)ptr->entry_point);
    free(ptr->spirv_binary);
    mglFreeSubroutineInfo(&ptr->subroutines);
    if (ptr->log) free(ptr->log);

    free(ptr);
}

void mglDeleteShader(GLMContext ctx, GLuint shader)
{
    Shader *ptr;

    /* OpenGL spec: A value of 0 for shader will be silently ignored. */
    if (shader == 0) {
        return;
    }

    ptr = findShader(ctx, shader);

    ERROR_CHECK_RETURN(ptr, mglShaderNameError(ctx, shader));

    ptr->delete_status = GL_TRUE;

    // A shader still attached to a program is only flagged: glIsShader keeps
    // saying yes and glShaderSource still works on it, until it is detached.
    if (ptr->refcount == 0)
    {
        mglRemoveShaderName(ctx, shader);
        mglForgetObjectLabel(ctx, GL_SHADER, shader, NULL);
        mglFreeShader(ctx, ptr);
    }
}

GLboolean mglIsShader(GLMContext ctx, GLuint shader)
{
    return isShader(ctx, shader);
}

void mglShaderSource(GLMContext ctx, GLuint shader, GLsizei count, const GLchar *const*string, const GLint *length)
{
    size_t len = 0, at = 0;
    GLchar *src, *given;
    Shader *ptr;

    ptr = findShader(ctx, shader);

    ERROR_CHECK_RETURN(ptr, mglShaderNameError(ctx, shader));
    ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(count == 0 || string, GL_INVALID_VALUE);

    // GL 4.6 7.1: a part with no length, or a negative one, ends at its null;
    // any other part is exactly that many bytes and need not end in one at all
    for (GLsizei i = 0; i < count; i++)
    {
        ERROR_CHECK_RETURN(string[i] || (length && length[i] == 0), GL_INVALID_VALUE);
        len += (length && length[i] >= 0) ? (size_t)length[i] : strlen(string[i]);
    }

    src = (GLchar *)malloc(len + 1);
    ERROR_CHECK_RETURN(src, GL_OUT_OF_MEMORY);

    for (GLsizei i = 0; i < count; i++)
    {
        size_t n = (length && length[i] >= 0) ? (size_t)length[i] : strlen(string[i]);

        if (n)
            memcpy(src + at, string[i], n);

        at += n;
    }

    src[len] = 0;

    // GL 4.6 7.14: the source queries give back the strings as given, not the
    // text the compatibility rewrite below makes of them
    given = (GLchar *)malloc(len + 1);

    if (given == NULL)
    {
        free(src);
        ERROR_RETURN(GL_OUT_OF_MEMORY);
    }

    memcpy(given, src, len + 1);
    free(ptr->app_src);
    ptr->app_src = given;
    ptr->app_src_len = len;

#ifdef MGL_COMPAT_CONTEXTS
    // the old built-ins only mean something in a compatibility context; the
    // linker reads layouts from the source, so the source is what changes
#ifdef MGL_OGL_ES
    if (ctx->compat && ctx->es == NULL)
#else
    if (ctx->compat)
#endif
    {
        char *modern = mglCompatRewriteGLSL(src, ptr->type);

        if (modern)
        {
            free(src);
            src = modern;
        }
    }
#endif

    free((void *)ptr->src);
    ptr->src = src;
    ptr->dirty_bits |= DIRTY_SHADER;

    // ARB_gl_spirv: giving a shader source breaks any association it had with
    // a SPIR-V module, and SPIR_V_BINARY goes back to FALSE.
    free(ptr->spirv_binary);
    ptr->spirv_binary = NULL;
    ptr->spirv_binary_length = 0;
    ptr->specialized = GL_FALSE;
}

static bool isWord(const char *p, const char *start, const char *word)
{
    size_t n = strlen(word);

    return !strncmp(p, word, n) &&
           (p == start || (!isalnum((unsigned char)p[-1]) && p[-1] != '_')) &&
           !isalnum((unsigned char)p[n]) && p[n] != '_';
}

// Does the block after a layout(...) ask for offset or align? Those only
// work with std140 and std430, so a packed or shared block using them has to
// stay as written and fail.
static bool blockPlacesMembers(const char *layout, const char *after)
{
    for (const char *p = layout; p < after; p++)
        if (isWord(p, layout, "align"))
            return true;

    const char *p = after;

    while (*p && *p != '{' && *p != ';')
        p++;

    if (*p != '{')
        return false;

    const char *open = p;
    int depth = 0;

    for (; *p; p++)
    {
        if (*p == '{') depth++;
        else if (*p == '}' && --depth == 0) break;
        else if (isWord(p, open, "offset") || isWord(p, open, "align")) return true;
    }

    return false;
}

// A uniform or buffer block that is shared by default -- it names neither
// std140 nor std430, and no "layout(std430) buffer;" before it does -- cannot
// place its members with offset or align. glslang gives such a block std430
// and takes them, so it is caught here.
// GLSL 4.60 section 4.4.6.3: an atomic counter needs a binding, sits at a
// multiple of four, may not overlap another in its binding, and must fit in
// the largest buffer GL allows. glslang checks none of it as MGL runs it.
// "layout(binding = b, offset = o) uniform atomic_uint;" sets where the next
// counter of that binding goes.
static const char *atomicLayoutProblem(const char *src, GLint max_size)
{
    enum { BINDINGS = 32, RANGES = 64 };
    long next[BINDINGS] = { 0 };
    struct { long binding, from, to; } used[RANGES];
    int nused = 0;

    for (const char *p = src; *p; p++)
    {
        if (!isWord(p, src, "atomic_uint"))
            continue;

        const char *stmt = p;
        long binding = -1, offset = -1;
        bool is_uniform = false;

        while (stmt > src && stmt[-1] != ';' && stmt[-1] != '}' && stmt[-1] != '{')
            stmt--;

        for (const char *q = stmt; q < p; q++)
        {
            if (isWord(q, src, "uniform"))
                is_uniform = true;

            bool b = isWord(q, src, "binding"), o = isWord(q, src, "offset");

            if (!b && !o)
                continue;

            const char *v = q + (b ? 7 : 6);

            while (*v == ' ' || *v == '\t')
                v++;

            if (*v == '=')
            {
                if (b)
                    binding = strtol(v + 1, NULL, 0);
                else
                    offset = strtol(v + 1, NULL, 0);
            }
        }

        if (!is_uniform)
            continue;

        if (binding < 0)
            return "ERROR: an atomic counter needs a binding\n";

        if (binding >= BINDINGS)
            continue;

        if (offset >= 0 && (offset % 4) != 0)
            return "ERROR: an atomic counter's offset must be a multiple of 4\n";

        const char *q = p + 11;

        while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')
            q++;

        // no name: this only sets where the binding's next counter goes
        if (*q == ';')
        {
            if (offset >= 0)
                next[binding] = offset;

            continue;
        }

        // each name in the declaration, "a, b[2]"
        long at = offset >= 0 ? offset : next[binding];
        const char *end = strchr(q, ';');

        while (q && end && q < end)
        {
            long count = 1;
            const char *comma = memchr(q, ',', (size_t)(end - q));
            const char *stop = comma ? comma : end;
            const char *open = memchr(q, '[', (size_t)(stop - q));

            if (open)
                count = strtol(open + 1, NULL, 0);

            if (count < 1)
                count = 1;

            for (int r = 0; r < nused; r++)
                if (used[r].binding == binding && at < used[r].to && at + 4 * count > used[r].from)
                    return "ERROR: two atomic counters share space in one binding\n";

            if (at + 4 * count > max_size)
                return "ERROR: an atomic counter's offset is past GL_MAX_ATOMIC_COUNTER_BUFFER_SIZE\n";

            if (nused < RANGES)
            {
                used[nused].binding = binding;
                used[nused].from = at;
                used[nused].to = at + 4 * count;
                nused++;
            }

            at += 4 * count;
            q = comma ? comma + 1 : NULL;
        }

        next[binding] = at;
    }

    return NULL;
}

// Rules glslang lets through when it targets SPIR-V: std430 is for buffer
// blocks only, and imageSize came with GLSL 4.30
static const char *glslRuleProblem(const char *src)
{
    int version = 0;
    char profile[8] = "";
    const char *v = strstr(src, "#version");

    if (v)
        sscanf(v, "#version %d %7s", &version, profile);

    // GLSL ES has imageSize from 3.10, which glslang checks itself
    if (!strcmp(profile, "es"))
        version = 0;

    for (const char *p = src; *p; p++)
    {
        if (isWord(p, src, "layout"))
        {
            const char *open = strchr(p, '('), *close = open ? strchr(open, ')') : NULL;
            bool std430 = false;

            if (!open || !close)
                continue;

            for (const char *q = open; q < close; q++)
                if (isWord(q, src, "std430"))
                    std430 = true;

            const char *after = close + 1;

            while (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r')
                after++;

            if (std430 && isWord(after, src, "uniform"))
                return "ERROR: std430 may only be used with buffer blocks\n";
        }

        if (version && version < 430 && isWord(p, src, "imageSize") &&
            !strstr(src, "GL_ARB_shader_image_size"))
            return "ERROR: imageSize needs GLSL 4.30 or GL_ARB_shader_image_size\n";
    }

    return NULL;
}

// GL_ARB_shader_draw_parameters' three names need its #extension at every
// desktop version: below 4.60 they exist only through it, and 4.60 core has
// only the unsuffixed names (the glslang MGL carries declares them from 1.40).
// glslang only warns about a missing directive, since MGL compiles with
// relaxed errors, which every other extension still relies on; these three
// are refused here instead. Directives apply in order, a later one
// overriding an earlier (GLSL 4.60 3.3): the last one before the first use
// that names the extension, or names "all" with warn or disable, decides.
// pp is the preprocessed text: no comments, no #if'd-out code, macros
// expanded. ES is left to glslang.
static const char *drawParametersProblem(const char *pp)
{
    static const char *const names[] = { "gl_DrawIDARB", "gl_BaseVertexARB", "gl_BaseInstanceARB" };
    int version = 0;
    char profile[8] = "";
    const char *v = strstr(pp, "#version");
    const char *used = NULL, *at = NULL;
    bool enabled = false;

    if (v)
        sscanf(v, "#version %d %7s", &version, profile);

    if (version < 140 || !strcmp(profile, "es"))
        return NULL;

    for (const char *p = pp; *p && used == NULL; p++)
        if (*p == 'g')
            for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
                if (isWord(p, pp, names[i]))
                {
                    used = names[i];
                    at = p;
                }

    if (used == NULL)
        return NULL;

    for (const char *e = pp; e < at && (e = strchr(e, '#')) != NULL && e < at; e++)
    {
        const char *d = e + 1;
        char name[64] = "", behavior[16] = "";

        // a directive starts its line
        for (const char *b = e; b > pp && b[-1] != '\n'; b--)
            if (b[-1] != ' ' && b[-1] != '\t')
                goto next;

        while (*d == ' ' || *d == '\t')
            d++;
        if (strncmp(d, "extension", 9) != 0 ||
            sscanf(d + 9, " %63[A-Za-z0-9_] : %15[a-z]", name, behavior) != 2)
            continue;

        if (!strcmp(name, "GL_ARB_shader_draw_parameters"))
            enabled = strcmp(behavior, "disable") != 0;
        else if (!strcmp(name, "all") && (!strcmp(behavior, "warn") || !strcmp(behavior, "disable")))
            enabled = !strcmp(behavior, "warn");
    next:;
    }

    if (enabled)
        return NULL;

    return !strcmp(used, "gl_DrawIDARB")
        ? "ERROR: gl_DrawIDARB needs #extension GL_ARB_shader_draw_parameters\n"
        : !strcmp(used, "gl_BaseVertexARB")
        ? "ERROR: gl_BaseVertexARB needs #extension GL_ARB_shader_draw_parameters\n"
        : "ERROR: gl_BaseInstanceARB needs #extension GL_ARB_shader_draw_parameters\n";
}

static bool sharedBlockPlacesMembers(const char *src)
{
    bool std_default[2] = { false, false };   // uniform, buffer
    const char *p = src;

    while (*p)
    {
        const char *storage_word = NULL;
        int which = -1;

        if (isWord(p, src, "uniform")) { which = 0; storage_word = p; }
        else if (isWord(p, src, "buffer")) { which = 1; storage_word = p; }

        if (which < 0)
        {
            p++;
            continue;
        }

        // the layout(...) in front of it, if any, up to the previous statement
        const char *stmt = storage_word;
        bool has_std = false;

        while (stmt > src && stmt[-1] != ';' && stmt[-1] != '}' && stmt[-1] != '{')
            stmt--;

        for (const char *q = stmt; q < storage_word; q++)
            if (isWord(q, src, "std140") || isWord(q, src, "std430"))
                has_std = true;

        const char *after = storage_word + (which ? 6 : 7);
        const char *q = after;

        while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')
            q++;

        // "layout(std430) buffer;" sets the default for what follows
        if (*q == ';')
        {
            if (has_std)
                std_default[which] = true;

            p = q;
            continue;
        }

        if (!has_std && !std_default[which] && stmt < storage_word &&
            strstr(stmt, "layout") && strstr(stmt, "layout") < storage_word)
        {
            // a layout that names packed or shared is handled elsewhere
            bool named = false;

            for (const char *r = stmt; r < storage_word; r++)
                if (isWord(r, src, "shared") || isWord(r, src, "packed"))
                    named = true;

            if (!named && blockPlacesMembers(stmt, after))
                return true;
        }
        else if (!has_std && !std_default[which] && blockPlacesMembers(after, after))
        {
            return true;
        }

        p = after;
    }

    return false;
}

// SPIR-V has no notion of the shared or packed block layouts, so glslang
// refuses them outright. They are legal GLSL, and an app using them is meant
// to ask the API where each member sits -- which MGL answers -- so treat them
// as std140. All three words are six letters, so this rewrites in place.
static void rewriteBlockLayouts(char *src)
{
    char *p = src;

    while ((p = strstr(p, "layout")) != NULL)
    {
        char *q = p + 6;

        if (p != src && (isalnum((unsigned char)p[-1]) || p[-1] == '_'))
        {
            p = q;
            continue;
        }

        while (*q == ' ' || *q == '\t' || *q == '\n' || *q == '\r')
            q++;

        if (*q != '(')
        {
            p = q;
            continue;
        }

        char *open = q;
        int depth = 0;

        for (; *q; q++)
        {
            if (*q == '(') { depth++; continue; }
            if (*q == ')') { if (--depth == 0) { q++; break; } continue; }
        }

        if (!blockPlacesMembers(open, q))
            for (char *w = open; w < q; w++)
                if (isWord(w, src, "shared") || isWord(w, src, "packed"))
                    memcpy(w, "std140", 6);

        p = q;
    }
}

// Things glslang refuses that GL accepts, straightened out before it sees them.
// Returns NULL when there is nothing to change.
static char *normalizeFrontEnd(const char *src, GLenum type)
{
    size_t n = strlen(src);
    char *out = (char *)malloc(n + 1);
    bool changed = false;
    size_t o = 0;

    if (out == NULL)
        return NULL;

    // a line continuation written with a DOS line ending is still one
    for (size_t i = 0; i < n; i++)
    {
        if (src[i] == '\\' && src[i + 1] == '\r' && src[i + 2] == '\n')
        {
            out[o++] = '\\';
            i++;
            changed = true;
            continue;
        }
        out[o++] = src[i];
    }
    out[o] = 0;

    // Extensions core in 4.6 that glslang does not know by name. Subroutines
    // MGL rewrites away itself; the others are plain core GLSL by now.
    bool wants_430 = false;
    static const char *core_names[] = {
        "GL_ARB_shader_subroutine",
        "GL_ARB_arrays_of_arrays",
        "GL_ARB_texture_query_levels",
    };

    for (char *p = out; (p = strstr(p, "#extension")) != NULL; )
    {
        char *e = strchr(p, '\n');

        if (e == NULL)
            e = p + strlen(p);

        for (size_t k = 0; k < sizeof(core_names) / sizeof(core_names[0]); k++)
            if (memmem(p, (size_t)(e - p), core_names[k], strlen(core_names[k])))
            {
                // arrays of arrays and textureQueryLevels are only in
                // glslang's core from 4.30
                if (k == 1 || k == 2)
                    wants_430 = true;

                memset(p, ' ', (size_t)(e - p));
                changed = true;
                break;
            }

        p = e;
    }

    // glslang only has textureQueryLevels from 4.30, where it became core
    if (wants_430)
    {
        char *v = strstr(out, "#version");

        if (v)
        {
            char *num = v + 8;

            while (*num == ' ' || *num == '\t')
                num++;

            if (isdigit((unsigned char)num[0]) && isdigit((unsigned char)num[1]) &&
                isdigit((unsigned char)num[2]) && !isdigit((unsigned char)num[3]) &&
                atoi(num) < 430)
            {
                memcpy(num, "430", 3);
                changed = true;
            }
        }
    }

    // Below 4.10 a gl_PerVertex redeclaration needs separate shader objects,
    // and below 4.20 a binding on a counter, image or storage block comes with
    // the extension that added it. glslang wants those named; drivers do not.
    {
        int ver = 0;
        char *v = strstr(out, "#version");
        const char *add[2] = { NULL, NULL };
        int na = 0;

        if (v)
            sscanf(v, "#version %d", &ver);

        if (ver && ver < 410 && strstr(out, "gl_PerVertex") && !strstr(out, "GL_ARB_separate_shader_objects"))
            add[na++] = "#extension GL_ARB_separate_shader_objects : enable\n";

        if (ver && ver < 420 && !strstr(out, "GL_ARB_shading_language_420pack") &&
            (strstr(out, "GL_ARB_shader_atomic_counters") || strstr(out, "GL_ARB_shader_image_load_store") ||
             strstr(out, "GL_ARB_shader_storage_buffer_object")))
            add[na++] = "#extension GL_ARB_shading_language_420pack : enable\n";

        char *nl = v ? strchr(v, '\n') : NULL;

        if (na && nl)
        {
            size_t head = (size_t)(nl + 1 - out), extra = 0;

            for (int k = 0; k < na; k++)
                extra += strlen(add[k]);

            char *grown = (char *)malloc(strlen(out) + extra + 1);

            if (grown)
            {
                memcpy(grown, out, head);
                grown[head] = 0;
                for (int k = 0; k < na; k++)
                    strcat(grown, add[k]);
                strcat(grown, out + head);
                free(out);
                out = grown;
                changed = true;
            }
        }
    }

    // Metal numbers patches across every instance of a draw, but GL starts
    // gl_PrimitiveID over for each instance. The tessellation stages take the
    // patch number modulo a count MGL writes at draw time.
    if ((type == GL_TESS_CONTROL_SHADER || type == GL_TESS_EVALUATION_SHADER) && strstr(out, "gl_PrimitiveID"))
    {
        static const char repl[] = "(mglPatchesU > 0 ? gl_PrimitiveID % mglPatchesU : gl_PrimitiveID)";
        static const char decl[] = "uniform int mglPatchesU;\n";
        size_t hits = 0;

        for (const char *p = out; (p = strstr(p, "gl_PrimitiveID")) != NULL; p += 14)
            hits++;

        char *fixed = (char *)malloc(strlen(out) + hits * sizeof(repl) + sizeof(decl) + 1);

        if (fixed)
        {
            // the declaration goes in after any # lines at the top
            const char *at = out;

            for (;;)
            {
                while (*at == ' ' || *at == '\t' || *at == '\r' || *at == '\n')
                    at++;

                if (*at != '#')
                    break;

                while (*at && *at != '\n')
                    at++;
            }

            size_t f = (size_t)(at - out);

            memcpy(fixed, out, f);
            memcpy(fixed + f, decl, sizeof(decl) - 1);
            f += sizeof(decl) - 1;

            for (const char *p = at; *p;)
            {
                if (!strncmp(p, "gl_PrimitiveID", 14) &&
                    !isalnum((unsigned char)p[14]) && p[14] != '_' &&
                    (p == out || (!isalnum((unsigned char)p[-1]) && p[-1] != '_')))
                {
                    memcpy(fixed + f, repl, sizeof(repl) - 1);
                    f += sizeof(repl) - 1;
                    p += 14;
                }
                else
                    fixed[f++] = *p++;
            }

            fixed[f] = 0;
            free(out);
            out = fixed;
            changed = true;
        }
    }

    // "invariant" on an input changes nothing, and GL lets any stage but the
    // vertex stage write it. glslang refuses it from 4.20 on, so it goes.
    if (type != GL_VERTEX_SHADER && strstr(out, "invariant"))
    {
        bool in_block = false;
        char *stmt = out;

        for (char *p = out; *p; p++)
        {
            if (*p != ';' && *p != '{' && *p != '}')
                continue;

            // the statement is [stmt, p)
            bool is_in = false;

            for (char *q = stmt; q < p; q++)
            {
                if ((q == out || !isalnum((unsigned char)q[-1])) && q[0] == 'i' && q[1] == 'n' &&
                    !isalnum((unsigned char)q[2]) && q[2] != '_' && (q == out || q[-1] != '_'))
                {
                    is_in = true;
                    break;
                }
            }

            if (*p == '{')
                in_block = is_in;

            if (in_block || is_in)
            {
                for (char *q = stmt; q + 9 <= p; q++)
                {
                    // only as a qualifier, with a word after it; a variable
                    // that takes the name must stay for glslang to refuse
                    const char *after = q + 9;

                    while (*after == ' ' || *after == '\t' || *after == '\n' || *after == '\r')
                        after++;

                    if (!strncmp(q, "invariant", 9) &&
                        (q == out || !(isalnum((unsigned char)q[-1]) || q[-1] == '_')) &&
                        !(isalnum((unsigned char)q[9]) || q[9] == '_') &&
                        (isalpha((unsigned char)*after) || *after == '_'))
                    {
                        memset(q, ' ', 9);
                        changed = true;
                    }
                }
            }

            if (*p == '}')
                in_block = false;

            stmt = p + 1;
        }
    }

    if (!changed)
    {
        free(out);
        return NULL;
    }

    return out;
}

// glslang does not carry GL_ARB_cull_distance, so a shader that asks for it by
// extension is raised to the version that has cull distance in core. The name
// itself becomes one of ours, because GLSL will not let anyone define a macro
// that starts with GL_.
static char *rewriteCullExtension(const char *src)
{
    static const char *want = "GL_ARB_cull_distance";
    const char *ver, *nl, *body;
    char *out;
    size_t len;

    if (strstr(src, want) == NULL)
        return NULL;

    ver = strstr(src, "#version");

    if (ver == NULL)
        return NULL;

    nl = strchr(ver, '\n');

    if (nl == NULL)
        return NULL;

    body = nl + 1;
    len = strlen(src) + 128;
    out = (char *)malloc(len);

    if (out == NULL)
        return NULL;

    snprintf(out, len, "%.*s#version 450 core\n#define MG_ARB_cull_distance 1\n%s",
             (int)(ver - src), src, body);

    // the extension is core at this version, so asking for it again is an error
    for (char *p = out; (p = strstr(p, "#extension")) != NULL; )
    {
        char *e = strchr(p, '\n');

        if (e == NULL)
            e = p + strlen(p);

        if (memmem(p, (size_t)(e - p), want, strlen(want)))
            memset(p, ' ', (size_t)(e - p));

        p = e;
    }

    // whatever is left is the shader testing for the name, so point it at ours
    for (char *p = out; (p = strstr(p, want)) != NULL; p += strlen(want))
    {
        p[0] = 'M';
        p[1] = 'G';
    }

    return out;
}

// glslang's relaxed rules pass an atomic counter to a function by value, so
// the function counts on a copy. A void function whose parameters are all
// atomic counters becomes a macro, which works on the counters themselves.
// Returns a new string when something changed, NULL when nothing did.
static char *macroAtomicFunctions(const char *src)
{
    char *out = NULL;
    size_t len = 0, cap = 0;
    const char *copied = src;

    if (strstr(src, "atomic_uint") == NULL)
        return NULL;

    for (const char *p = src; *p; p++)
    {
        if (!isWord(p, src, "void"))
            continue;

        // void NAME ( PARAMS ) { BODY }
        const char *q = p + 4, *name, *open, *close, *body, *end;
        char params[512] = "";
        bool atomic_only = true;
        int depth = 0;

        while (isspace((unsigned char)*q)) q++;
        name = q;
        while (isalnum((unsigned char)*q) || *q == '_') q++;
        if (q == name) continue;

        open = q;
        while (isspace((unsigned char)*open)) open++;
        if (*open != '(') continue;

        close = strchr(open, ')');
        if (close == NULL) continue;

        // every parameter an atomic counter, and kept by its name
        for (const char *a = open + 1; a < close && atomic_only;)
        {
            const char *comma = memchr(a, ',', (size_t)(close - a)), *e = comma ? comma : close, *n = e;
            bool has = false;

            // the name is the last word before any [size]
            while (n > a && (n[-1] == ']' || isspace((unsigned char)n[-1])))
                if (n[-1] == ']') { while (n > a && *--n != '['); } else n--;

            const char *b = n;
            while (b > a && (isalnum((unsigned char)b[-1]) || b[-1] == '_')) b--;

            // the type, not the name, has to be atomic_uint
            for (const char *k = a; k < b; k++)
                has |= isWord(k, src, "atomic_uint");

            if (!has || b == n || strlen(params) + (size_t)(n - b) + 2 >= sizeof params)
                atomic_only = false;
            else
                snprintf(params + strlen(params), sizeof params - strlen(params), "%s%.*s",
                         params[0] ? ", " : "", (int)(n - b), b);

            a = e + 1;
        }

        if (!atomic_only || params[0] == 0)
            continue;

        body = close + 1;
        while (isspace((unsigned char)*body)) body++;

        if (*body == ';')
        {
            // a declaration of one: drop it
            end = body + 1;
        }
        else if (*body == '{')
        {
            for (end = body; *end; end++)
            {
                if (*end == '{') depth++;
                if (*end == '}' && --depth == 0) break;
                if (*end == '#' || isWord(end, src, "return")) break;
            }

            if (*end != '}')
                continue;

            end++;
        }
        else
            continue;

        size_t need = len + (size_t)(p - copied) + (size_t)(end - p) + strlen(params) + 64;

        if (need > cap)
        {
            char *grown = (char *)realloc(out, need * 2);

            if (grown == NULL)
            {
                free(out);
                return NULL;
            }

            out = grown;
            cap = need * 2;
        }

        memcpy(out + len, copied, (size_t)(p - copied));
        len += (size_t)(p - copied);

        if (*body == '{')
        {
            int lines = 0;

            len += (size_t)sprintf(out + len, "\n#define %.*s(%s) ", (int)(open - name), name, params);

            // one line, with comments gone and the line count kept after it
            for (const char *k = body; k < end; k++)
            {
                if (k[0] == '/' && k[1] == '/')
                    while (k + 1 < end && k[1] != '\n') k++;
                else if (k[0] == '/' && k[1] == '*')
                {
                    for (k += 2; k + 1 < end && !(k[0] == '*' && k[1] == '/'); k++)
                        lines += *k == '\n';
                    k++;
                }
                else if (*k == '\n')
                {
                    out[len++] = ' ';
                    lines++;
                }
                else
                    out[len++] = *k;
            }

            out[len++] = '\n';

            while (lines-- > 0)
                out[len++] = '\n';
        }

        copied = end;
        p = end - 1;
    }

    if (out == NULL)
        return NULL;

    {
        size_t rest = strlen(copied);
        char *grown = (char *)realloc(out, len + rest + 1);

        if (grown == NULL)
        {
            free(out);
            return NULL;
        }

        out = grown;
        memcpy(out + len, copied, rest + 1);
    }

    return out;
}

// glslang drops gl_NumSamples when it is generating SPIR-V, because Vulkan has
// no such built-in -- but it is core GLSL and the CTS leans on it. Rename it to
// a plain uniform of the same length, which MGL writes at draw time.
// Returns a new string when something changed, NULL when nothing did.

static char *rewriteNumSamples(const char *src)
{
    static const char gl_name[] = "gl_NumSamples";
    static const char my_name[] = MGL_NUM_SAMPLES_NAME;
    static const char decl[] = "\nuniform int " MGL_NUM_SAMPLES_NAME ";\n";
    const size_t n = sizeof(gl_name) - 1;
    const char *p;
    char *out, *q;
    size_t hits = 0;

    for (p = strstr(src, gl_name); p; p = strstr(p + n, gl_name))
    {
        char before = (p == src) ? ' ' : p[-1];

        if (!isalnum((unsigned char)before) && before != '_' &&
            !isalnum((unsigned char)p[n]) && p[n] != '_')
            hits++;
    }

    if (hits == 0)
        return NULL;

    out = (char *)malloc(strlen(src) + sizeof(decl) + 1);

    if (out == NULL)
        return NULL;

    strcpy(out, src);

    for (q = strstr(out, gl_name); q; q = strstr(q + n, gl_name))
    {
        char before = (q == out) ? ' ' : q[-1];

        if (!isalnum((unsigned char)before) && before != '_' &&
            !isalnum((unsigned char)q[n]) && q[n] != '_')
            memcpy(q, my_name, n);
    }

    // the declaration goes after #version, which the preprocessor keeps first
    {
        char *ins = strstr(out, "#version");

        if (ins)
        {
            ins = strchr(ins, '\n');
            ins = ins ? ins + 1 : out;
        }
        else
        {
            ins = out;
        }

        memmove(ins + sizeof(decl) - 1, ins, strlen(ins) + 1);
        memcpy(ins, decl, sizeof(decl) - 1);
    }

    return out;
}

// gl_DepthRange is left out of SPIR-V for GL too, so its fields become a
// vec3 uniform MGL writes at draw time: near, far, diff.
// Returns a new string when something changed, NULL when nothing did.
static char *rewriteDepthRange(const char *src)
{
    static const char gl_name[] = "gl_DepthRange";
    static const char decl[] = "\nuniform highp vec3 " MGL_DEPTH_RANGE_NAME ";\n";
    const size_t n = sizeof(gl_name) - 1;
    char *out, *ins;
    size_t len = 0, cap;
    const char *p = src, *hit;

    if (strstr(src, gl_name) == NULL)
        return NULL;

    cap = strlen(src) * 2 + sizeof(decl) + 64;
    out = (char *)malloc(cap);

    if (out == NULL)
        return NULL;

    while ((hit = strstr(p, gl_name)) != NULL)
    {
        const char *q = hit + n, *field;

        memcpy(out + len, p, (size_t)(hit - p));
        len += (size_t)(hit - p);

        while (*q == ' ' || *q == '\t')
            q++;

        field = *q == '.' ? q + 1 : NULL;

        while (field && (*field == ' ' || *field == '\t'))
            field++;

        if (field && !strncmp(field, "near", 4) && !isalnum((unsigned char)field[4]))
            len += (size_t)sprintf(out + len, MGL_DEPTH_RANGE_NAME ".x"), p = field + 4;
        else if (field && !strncmp(field, "far", 3) && !isalnum((unsigned char)field[3]))
            len += (size_t)sprintf(out + len, MGL_DEPTH_RANGE_NAME ".y"), p = field + 3;
        else if (field && !strncmp(field, "diff", 4) && !isalnum((unsigned char)field[4]))
            len += (size_t)sprintf(out + len, MGL_DEPTH_RANGE_NAME ".z"), p = field + 4;
        else
        {
            memcpy(out + len, hit, n);
            len += n;
            p = hit + n;
        }
    }

    strcpy(out + len, p);

    // the declaration goes after #version, which the preprocessor keeps first
    ins = strstr(out, "#version");
    ins = ins && strchr(ins, '\n') ? strchr(ins, '\n') + 1 : out;
    memmove(ins + sizeof(decl) - 1, ins, strlen(ins) + 1);
    memcpy(ins, decl, sizeof(decl) - 1);

    return out;
}

// GL's gl_BaseVertex is the draw's base vertex, and zero for a draw that has
// none, such as glDrawArrays. Metal's base vertex for an array draw is its
// first vertex instead, so every read is multiplied by a driver uniform that
// is 1 for an element draw and 0 for an array draw.
// Returns a new string when something changed, NULL when nothing did.
// The text rewriters read array sizes like "[gl_MaxTessEvaluationOutputComponents / 4]".
static char *rewriteLimitNames(const char *src, const glslang_resource_t *r)
{
    static const struct { const char *name; size_t at; } names[] = {
        { "gl_MaxVertexOutputComponents", offsetof(glslang_resource_t, max_vertex_output_components) },
        { "gl_MaxTessControlInputComponents", offsetof(glslang_resource_t, max_tess_control_input_components) },
        { "gl_MaxTessControlOutputComponents", offsetof(glslang_resource_t, max_tess_control_output_components) },
        { "gl_MaxTessEvaluationInputComponents", offsetof(glslang_resource_t, max_tess_evaluation_input_components) },
        { "gl_MaxTessEvaluationOutputComponents", offsetof(glslang_resource_t, max_tess_evaluation_output_components) },
        { "gl_MaxTessPatchComponents", offsetof(glslang_resource_t, max_tess_patch_components) },
        { "gl_MaxGeometryInputComponents", offsetof(glslang_resource_t, max_geometry_input_components) },
        { "gl_MaxGeometryOutputComponents", offsetof(glslang_resource_t, max_geometry_output_components) },
        { "gl_MaxFragmentInputComponents", offsetof(glslang_resource_t, max_fragment_input_components) },
        { "gl_MaxPatchVertices", offsetof(glslang_resource_t, max_patch_vertices) },
    };
    size_t cap = strlen(src) + 1, n = 0;
    char *out = NULL;
    bool hit = false;

    if (r == NULL || strstr(src, "gl_Max") == NULL)
        return NULL;

    out = malloc(cap);

    if (out == NULL)
        return NULL;

    for (const char *p = src; *p;)
    {
        size_t k = 0;

        if (p == src || !(isalnum((unsigned char)p[-1]) || p[-1] == '_'))
        {
            for (k = 0; k < sizeof(names) / sizeof(names[0]); k++)
            {
                size_t len = strlen(names[k].name);

                if (!strncmp(p, names[k].name, len) && !(isalnum((unsigned char)p[len]) || p[len] == '_'))
                    break;
            }
        }
        else
            k = sizeof(names) / sizeof(names[0]);

        if (k == sizeof(names) / sizeof(names[0]))
        {
            out[n++] = *p++;
            continue;
        }

        // a number is never longer than the name it replaces
        n += sprintf(out + n, "%d", *(const int *)((const char *)r + names[k].at));
        p += strlen(names[k].name);
        hit = true;
    }

    out[n] = 0;

    if (!hit)
    {
        free(out);
        return NULL;
    }

    return out;
}

// GLSL 4.60 section 7.1.1 lets a stage redeclare gl_PerVertex with only the
// members it uses, and the stage on the other side of the boundary need not
// do the same. glslang links the stages of a program together and refuses
// two blocks that do not list the same members, so a redeclaration is put
// back to the built-in block wherever that says the same thing:
//   - one that only names members goes, as if it were never written;
//   - an output block (no instance name) whose members only carry a size
//     or invariant becomes "out float gl_ClipDistance[2];" and
//     "invariant gl_Position;", which GLSL allows outside the block;
//   - anything else (an input array sized for variable indexing, a layout)
//     is filled out to the four members glslang's own block shows, in its
//     order, what the shader wrote for each member kept.
// Core profiles only; a compatibility block carries the legacy members too.
static char *rewritePerVertex(const char *src)
{
    static const struct { const char *name, *decl; } members[] = {
        { "gl_Position", "vec4 gl_Position" },
        { "gl_PointSize", "float gl_PointSize" },
        { "gl_ClipDistance", "float gl_ClipDistance[]" },
        { "gl_CullDistance", "float gl_CullDistance[]" },
    };
    enum { MEMBERS = sizeof members / sizeof members[0] };
    const char *v = strstr(src, "#version");
    char *out = NULL;
    size_t len = 0, cap = 0;
    const char *p = src;
    bool hit = false;

    if (v == NULL || strstr(src, "gl_PerVertex") == NULL)
        return NULL;

    {
        const char *eol = strchr(v, '\n');
        size_t n = eol ? (size_t)(eol - v) : strlen(v);
        char line[128];

        snprintf(line, sizeof line, "%.*s", (int)(n < sizeof line - 1 ? n : sizeof line - 1), v);
        if (atoi(line + 8) < 150 || strstr(line, "compatibility") || strstr(line, " es"))
            return NULL;
    }

#define PV_PUT(_s_, _n_) do { \
        size_t _len_ = (_n_); \
        if (len + _len_ + 1 > cap) { \
            size_t _cap_ = (len + _len_ + 1) * 2; \
            char *_grown_ = realloc(out, _cap_); \
            if (_grown_ == NULL) { free(out); return NULL; } \
            out = _grown_; cap = _cap_; \
        } \
        memcpy(out + len, (_s_), _len_); len += _len_; out[len] = 0; \
    } while (0)
#define PV_IDENT(_c_) (isalnum((unsigned char)(_c_)) || (_c_) == '_')

    for (const char *at = strstr(p, "gl_PerVertex"); at; at = strstr(p, "gl_PerVertex"))
    {
        const char *b = at, *w, *open, *close, *semi, *before;
        bool is_out;

        // the storage word right before it: in or out
        while (b > src && isspace((unsigned char)b[-1]))
            b--;
        w = b;
        while (w > src && PV_IDENT(w[-1]))
            w--;
        before = w;
        while (before > src && isspace((unsigned char)before[-1]))
            before--;

        open = at + 12;
        while (isspace((unsigned char)*open))
            open++;

        close = *open == '{' ? strchr(open, '}') : NULL;
        semi = close ? strchr(close, ';') : NULL;
        is_out = b - w == 3 && !strncmp(w, "out", 3);

        if ((at > src && PV_IDENT(at[-1])) || PV_IDENT(at[12]) || semi == NULL ||
            !(is_out || (b - w == 2 && !strncmp(w, "in", 2))))
        {
            PV_PUT(p, (size_t)(at + 12 - p));
            p = at + 12;
            continue;
        }

        // the members as written, by name
        const char *mine[MEMBERS] = { NULL };
        size_t mine_len[MEMBERS] = { 0 };
        const char *extra[16];
        size_t extra_len[16], extras = 0;
        bool sized = false, qualified = false, laid = false, named = false;

        for (const char *m = open + 1; m < close; )
        {
            const char *end = memchr(m, ';', (size_t)(close - m));
            const char *e = end ? end : close, *t = m;
            int k;

            while (t < e && isspace((unsigned char)*t))
                t++;

            if (t < e)
            {
                for (k = 0; k < MEMBERS; k++)
                {
                    const char *f = t;
                    size_t nl = strlen(members[k].name);

                    for (; f + nl <= e; f++)
                        if (!strncmp(f, members[k].name, nl) && !PV_IDENT(f[nl]) && (f == t || !PV_IDENT(f[-1])))
                            break;

                    if (f + nl <= e)
                        break;
                }

                if (k < MEMBERS)
                {
                    const char *open_sq = memchr(t, '[', (size_t)(e - t));

                    mine[k] = t;
                    mine_len[k] = (size_t)(e - t);
                    laid |= memchr(t, '(', (size_t)(e - t)) != NULL;

                    if (open_sq)
                    {
                        const char *q = open_sq + 1;

                        while (q < e && isspace((unsigned char)*q))
                            q++;
                        sized |= q < e && *q != ']';
                    }

                    // a type and a name is all a plain member says
                    {
                        const char *q = t;
                        int words = 0;

                        while (q < e)
                        {
                            while (q < e && isspace((unsigned char)*q))
                                q++;
                            if (q < e && PV_IDENT(*q))
                            {
                                words++;
                                while (q < e && PV_IDENT(*q))
                                    q++;
                            }
                            else if (q < e)
                            {
                                if (*q == '[')
                                    break;
                                q++;
                                words += 10;
                            }
                        }

                        if (words > 2)
                            qualified = true;
                    }
                }
                else if (extras < 16)
                {
                    extra[extras] = t;
                    extra_len[extras++] = (size_t)(e - t);
                }
            }

            m = end ? end + 1 : close;
        }

        for (const char *q = close + 1; q < semi; q++)
            named |= PV_IDENT(*q);

        // a qualifier on the block itself (a layout, a stream) stays with it
        bool block_qualified = before > src && before[-1] != ';' && before[-1] != '}' && before[-1] != '\n' &&
                               before[-1] != '{';

        PV_PUT(p, (size_t)(w - p));

        size_t from = len;

        if (extras == 0 && !block_qualified && !sized && !qualified)
        {
            // nothing the built-in block does not already say
        }
        else if (extras == 0 && !block_qualified && !laid && is_out && !named)
        {
            // an output's sizes and invariance, said outside the block
            for (int k = 0; k < MEMBERS; k++)
            {
                if (mine[k] == NULL)
                    continue;

                if (memchr(mine[k], '[', mine_len[k]) && k >= 2)
                {
                    PV_PUT("out ", 4);
                    PV_PUT(mine[k], mine_len[k]);
                    PV_PUT("; ", 2);
                }

                for (const char *q = mine[k]; q + 9 <= mine[k] + mine_len[k]; q++)
                    if (!strncmp(q, "invariant", 9) && !PV_IDENT(q[9]) && (q == mine[k] || !PV_IDENT(q[-1])))
                    {
                        PV_PUT("invariant ", 10);
                        PV_PUT(members[k].name, strlen(members[k].name));
                        PV_PUT("; ", 2);
                        break;
                    }
            }
        }
        else
        {
            PV_PUT(w, (size_t)(open + 1 - w));

            for (int k = 0; k < MEMBERS; k++)
            {
                PV_PUT(" ", 1);
                if (mine[k])
                    PV_PUT(mine[k], mine_len[k]);
                else
                    PV_PUT(members[k].decl, strlen(members[k].decl));
                PV_PUT(";", 1);
            }

            for (size_t k = 0; k < extras; k++)
            {
                PV_PUT(" ", 1);
                PV_PUT(extra[k], extra_len[k]);
                PV_PUT(";", 1);
            }

            PV_PUT(" ", 1);
            PV_PUT(close, (size_t)(semi + 1 - close));
        }

        // as many lines as the block took, so the log's line numbers after
        // it are the application's
        {
            size_t had = 0, has = 0;

            for (const char *q = w; q <= semi; q++)
                had += *q == '\n';
            for (size_t q = from; q < len; q++)
                has += out[q] == '\n';
            for (; has < had; has++)
                PV_PUT("\n", 1);
        }

        p = semi + 1;
        hit = true;
    }

    PV_PUT(p, strlen(p));
#undef PV_PUT
#undef PV_IDENT

    if (!hit)
    {
        free(out);
        return NULL;
    }

    return out;
}

static char *rewriteBaseVertex(const char *src)
{
    // each name is kept, since the ARB one may be the only one declared
    static const char *names[] = { "gl_BaseVertexARB", "gl_BaseVertex" };
    static const char tail[] = " * " MGL_INDEXED_DRAW_NAME ")";
    static const char decl[] = "uniform int " MGL_INDEXED_DRAW_NAME ";\n";
    size_t hits = 0, cap;
    char *out, *q;
    const char *p = src, *ins;

    for (const char *s = src; *s; s++)
        if (!strncmp(s, "gl_BaseVertex", 13))
            hits++;

    if (hits == 0)
        return NULL;

    cap = strlen(src) + hits * (sizeof(tail) + 1) + sizeof(decl) + 1;
    out = (char *)malloc(cap);

    if (out == NULL)
        return NULL;

    // the declaration goes after the #version and #extension lines
    ins = src;
    for (const char *line = src; *line; )
    {
        const char *nl = strchr(line, '\n');
        const char *t = line;

        while (*t == ' ' || *t == '\t')
            t++;

        if (!strncmp(t, "#version", 8) || !strncmp(t, "#extension", 10))
            ins = nl ? nl + 1 : line + strlen(line);

        if (nl == NULL)
            break;
        line = nl + 1;
    }

    q = out;
    memcpy(q, src, (size_t)(ins - src));
    q += ins - src;
    memcpy(q, decl, sizeof(decl) - 1);
    q += sizeof(decl) - 1;

    for (p = ins; *p; )
    {
        bool replaced = false;
        char before = (p == src) ? ' ' : p[-1];

        for (int k = 0; k < 2 && !isalnum((unsigned char)before) && before != '_'; k++)
        {
            size_t n = strlen(names[k]);

            if (!strncmp(p, names[k], n) && !isalnum((unsigned char)p[n]) && p[n] != '_')
            {
                *q++ = '(';
                memcpy(q, p, n);
                q += n;
                memcpy(q, tail, sizeof(tail) - 1);
                q += sizeof(tail) - 1;
                p += n;
                replaced = true;
                break;
            }
        }

        if (!replaced)
            *q++ = *p++;
    }

    *q = 0;
    return out;
}

// A fragment shader's gl_SampleMask only counts when the target is
// multisampled; GL ignores it otherwise. Metal always applies it, so a shader
// that masks a sample off threw the fragment away on a single-sampled target
// when GL says to keep it.
//
// The write goes into a copy instead, and a new main hands that to the real
// builtin -- or all ones when the driver says the target has one sample. Only
// shaders that actually assign gl_SampleMask are touched.
static bool assignsSampleMask(const char *src)
{
    static const char name[] = "gl_SampleMask";
    const size_t n = sizeof(name) - 1;

    for (const char *p = strstr(src, name); p; p = strstr(p + n, name))
    {
        char before = (p == src) ? ' ' : p[-1];
        const char *q = p + n;

        if (isalnum((unsigned char)before) || before == '_')
            continue;

        // gl_SampleMaskIn reads; only a subscript that is assigned to writes
        if (isalnum((unsigned char)*q) || *q == '_')
            continue;

        while (*q == ' ' || *q == '\t') q++;

        if (*q == '[')
        {
            int depth = 0;

            while (*q)
            {
                if (*q == '[') depth++;
                else if (*q == ']' && --depth == 0) { q++; break; }
                q++;
            }
        }

        while (*q == ' ' || *q == '\t') q++;

        if (*q == '=' && q[1] != '=')
            return true;
    }

    return false;
}

static char *rewriteSampleMask(const char *src)
{
    static const char gl_name[] = "gl_SampleMask";
    static const char my_name[] = MGL_SAMPLE_MASK_TMP;
    static const char decl[] =
        "\nuniform int " MGL_SAMPLE_MASK_FORCE ";\nint " MGL_SAMPLE_MASK_TMP "[1];\n";
    static const char tail[] =
        "\nvoid main()\n{\n"
        "    " MGL_SAMPLE_MASK_TMP "[0] = -1;\n"
        "    " MGL_SAMPLE_MASK_BODY "();\n"
        "    gl_SampleMask[0] = (" MGL_SAMPLE_MASK_FORCE " != 0) ? -1 : " MGL_SAMPLE_MASK_TMP "[0];\n"
        "}\n";
    const size_t n = sizeof(gl_name) - 1;
    char *out, *q;

    if (!assignsSampleMask(src))
        return NULL;

    // the copy's name is the same length, so the swap is in place
    out = (char *)malloc(strlen(src) + sizeof(decl) + sizeof(tail) + 64);

    if (out == NULL)
        return NULL;

    strcpy(out, src);

    for (q = strstr(out, gl_name); q; q = strstr(q + n, gl_name))
    {
        char before = (q == out) ? ' ' : q[-1];

        if (isalnum((unsigned char)before) || before == '_')
            continue;

        // leave gl_SampleMaskIn alone, it is an input
        if (isalnum((unsigned char)q[n]) || q[n] == '_')
            continue;

        memcpy(q, my_name, n);
    }

    bool renamed = false;

    // main becomes the body the new one calls
    for (char *m = strstr(out, "main"); m; m = strstr(m + 4, "main"))
    {
        char before = (m == out) ? ' ' : m[-1];
        char *after = m + 4;

        if (isalnum((unsigned char)before) || before == '_')
            continue;

        while (*after == ' ' || *after == '\t') after++;

        if (*after != '(')
            continue;

        {
            size_t body_len = sizeof(MGL_SAMPLE_MASK_BODY) - 1;

            memmove(m + body_len, m + 4, strlen(m + 4) + 1);
            memcpy(m, MGL_SAMPLE_MASK_BODY, body_len);
            renamed = true;
        }
        break;
    }

    // with no main to wrap, adding one would make a shader that has none link
    if (!renamed)
    {
        free(out);
        return NULL;
    }

    strcat(out, tail);

    {
        char *ins = strstr(out, "#version");

        if (ins)
        {
            ins = strchr(ins, '\n');
            ins = ins ? ins + 1 : out;
        }
        else
        {
            ins = out;
        }

        memmove(ins + sizeof(decl) - 1, ins, strlen(ins) + 1);
        memcpy(ins, decl, sizeof(decl) - 1);
    }

    return out;
}

#ifdef MGL_COMPAT_PROFILE
// ---------------------------------------------------------------------------
// The alpha test
//
// glAlphaFunc discards a fragment on its own alpha, and Metal has no such
// stage, so the shader does it. The compare and the reference arrive as two
// uniforms the driver writes per draw, which keeps one compiled shader good
// for every alpha state the application sets.
// ---------------------------------------------------------------------------

// Walk back over "name" or "name[3]" and copy the identifier out.
static bool trailingIdent(const char *start, const char *end, char *name, size_t cap)
{
    const char *p = end - 1;

    while (p > start && isspace((unsigned char)*p))
        p--;

    if (*p == ']')
    {
        while (p > start && *p != '[')
            p--;

        p--;

        while (p > start && isspace((unsigned char)*p))
            p--;
    }

    const char *last = p;

    while (p >= start && (isalnum((unsigned char)*p) || *p == '_'))
        p--;

    p++;

    if (p > last || !(isalpha((unsigned char)*p) || *p == '_'))
        return false;

    size_t n = (size_t)(last - p) + 1;

    if (n >= cap)
        return false;

    memcpy(name, p, n);
    name[n] = 0;

    return true;
}

// The output the test reads. GL tests colour number zero, so an explicit
// location zero wins and otherwise the first vec4 output stands in.
static bool fragmentOutputName(const char *src, char *name, size_t cap)
{
    int depth = 0;
    int paren = 0;
    bool found = false;

    for (const char *p = src; *p; p++)
    {
        if (*p == '{') { depth++; continue; }
        if (*p == '}') { depth--; continue; }
        if (*p == '(') { paren++; continue; }
        if (*p == ')') { paren--; continue; }

        // a parameter list has its own "out", and it is not an output
        if (depth != 0 || paren != 0 || !isWord(p, src, "out"))
            continue;

        const char *end = strchr(p, ';');

        if (end == NULL)
            break;

        // an interface block is not a plain output declaration
        if (memchr(p, '{', (size_t)(end - p)) != NULL)
            continue;

        // back up to whatever ended the statement before this one
        const char *begin = p;

        while (begin > src && begin[-1] != ';' && begin[-1] != '}' && begin[-1] != '{')
            begin--;

        bool is_vec4 = false;
        bool at_zero = false;

        for (const char *q = begin; q < end; q++)
        {
            if (isWord(q, begin, "vec4"))
                is_vec4 = true;

            if (isWord(q, begin, "location"))
            {
                const char *v = strchr(q, '=');

                if (v && v < end)
                {
                    v++;

                    while (v < end && isspace((unsigned char)*v))
                        v++;

                    at_zero = (*v == '0' && !isdigit((unsigned char)v[1]));
                }
            }
        }

        if (!is_vec4)
        {
            p = end;
            continue;
        }

        if (trailingIdent(begin, end, name, cap))
        {
            // an output array is tested through its first element
            if (memchr(begin, '[', (size_t)(end - begin)) && strlen(name) + 4 <= cap)
                strcat(name, "[0]");

            if (at_zero)
                return true;

            found = true;
        }

        p = end;
    }

    return found;
}

static char *rewriteAlphaTest(const char *src)
{
    static const char decl[] =
        "\nuniform int " MGL_ALPHA_FUNC_NAME ";\nuniform float " MGL_ALPHA_REF_NAME ";\n";
    char out_name[128];
    char tail[1024];
    char *out;

    // a shader with no colour output has no alpha to test
    if (!fragmentOutputName(src, out_name, sizeof out_name))
        return NULL;

    // glslang only takes the interlock calls inside main itself
    if (strstr(src, "InvocationInterlock"))
        return NULL;

    // zero is the test off; the rest are GL's compare functions in order
    snprintf(tail, sizeof tail,
             "\nvoid main()\n{\n"
             "    " MGL_ALPHA_BODY "();\n"
             "    if (" MGL_ALPHA_FUNC_NAME " != 0)\n"
             "    {\n"
             "        float mglA = %s.a;\n"
             "        float mglR = " MGL_ALPHA_REF_NAME ";\n"
             "        bool mglPass = true;\n"
             "        if (" MGL_ALPHA_FUNC_NAME " == 512) mglPass = false;\n"
             "        else if (" MGL_ALPHA_FUNC_NAME " == 513) mglPass = (mglA <  mglR);\n"
             "        else if (" MGL_ALPHA_FUNC_NAME " == 514) mglPass = (mglA == mglR);\n"
             "        else if (" MGL_ALPHA_FUNC_NAME " == 515) mglPass = (mglA <= mglR);\n"
             "        else if (" MGL_ALPHA_FUNC_NAME " == 516) mglPass = (mglA >  mglR);\n"
             "        else if (" MGL_ALPHA_FUNC_NAME " == 517) mglPass = (mglA != mglR);\n"
             "        else if (" MGL_ALPHA_FUNC_NAME " == 518) mglPass = (mglA >= mglR);\n"
             "        if (!mglPass) discard;\n"
             "    }\n"
             "}\n", out_name);

    out = (char *)malloc(strlen(src) + sizeof(decl) + sizeof(tail) + 64);

    if (out == NULL)
        return NULL;

    strcpy(out, src);

    bool renamed = false;

    // main becomes the body the new one calls
    for (char *m = strstr(out, "main"); m; m = strstr(m + 4, "main"))
    {
        char before = (m == out) ? ' ' : m[-1];
        char *after = m + 4;

        if (isalnum((unsigned char)before) || before == '_')
            continue;

        while (*after == ' ' || *after == '\t') after++;

        if (*after != '(')
            continue;

        {
            size_t body_len = sizeof(MGL_ALPHA_BODY) - 1;

            memmove(m + body_len, m + 4, strlen(m + 4) + 1);
            memcpy(m, MGL_ALPHA_BODY, body_len);
            renamed = true;
        }
        break;
    }

    // with no main to wrap, adding one would make a shader that has none link
    if (!renamed)
    {
        free(out);
        return NULL;
    }

    strcat(out, tail);

    {
        char *ins = strstr(out, "#version");

        if (ins)
        {
            ins = strchr(ins, '\n');
            ins = ins ? ins + 1 : out;
        }
        else
        {
            ins = out;
        }

        memmove(ins + sizeof(decl) - 1, ins, strlen(ins) + 1);
        memcpy(ins, decl, sizeof(decl) - 1);
    }

    return out;
}
#endif /* MGL_COMPAT_PROFILE */

// ---------------------------------------------------------------------------
// Preprocessor rules glslang lets slide
//
// glslang only warns about a handful of things the GLSL specification calls
// errors, and a conformant compiler has to refuse them. These are checked on
// the source exactly as the application gave it.
// ---------------------------------------------------------------------------

static bool ppIdentStart(char c) { return isalpha((unsigned char)c) || c == '_'; }
static bool ppIdentChar(char c)  { return isalnum((unsigned char)c) || c == '_'; }

// The expression after #if or #elif has to be one expression. "1 foobar" is two.
// Parentheses are not balanced here: a macro may open one that the line closes.
static bool ppExpressionIsWellFormed(const char *p)
{
    bool want_operand = true;

    for (;;)
    {
        while (*p == ' ' || *p == '\t') p++;

        if (*p == 0)
            break;

        if (ppIdentStart(*p))
        {
            const char *start = p;

            while (ppIdentChar(*p)) p++;

            if (!want_operand)
                return false;

            if (p - start == 7 && !strncmp(start, "defined", 7))
            {
                while (*p == ' ' || *p == '\t') p++;

                bool paren = (*p == '(');

                if (paren) p++;
                while (*p == ' ' || *p == '\t') p++;
                if (!ppIdentStart(*p)) return false;
                while (ppIdentChar(*p)) p++;
                while (*p == ' ' || *p == '\t') p++;
                if (paren && *p++ != ')') return false;
            }
            else
            {
                // a function-like macro call is one operand, arguments and all
                const char *q = p;

                while (*q == ' ' || *q == '\t') q++;

                if (*q == '(')
                {
                    int d = 0;

                    for (p = q; *p; p++)
                    {
                        if (*p == '(') d++;
                        else if (*p == ')' && --d == 0) { p++; break; }
                    }
                }
            }

            want_operand = false;
            continue;
        }

        if (isdigit((unsigned char)*p))
        {
            if (!want_operand)
                return false;

            while (ppIdentChar(*p) || *p == '.') p++;
            want_operand = false;
            continue;
        }

        if (*p == '(')
        {
            if (!want_operand) return false;
            p++;
            continue;
        }

        if (*p == ')')
        {
            if (want_operand) return false;
            p++;
            continue;
        }

        // the unary operators may start an operand
        if (want_operand && (*p == '!' || *p == '~' || *p == '-' || *p == '+'))
        {
            p++;
            continue;
        }

        if (strchr("+-*/%<>=!&|^?:", *p))
        {
            if (want_operand)
                return false;

            p++;
            while (*p && strchr("<>=&|", *p)) p++;
            want_operand = true;
            continue;
        }

        // anything else is left for glslang to judge
        p++;
    }

    return !want_operand;
}

static bool ppKnownVersion(int v, bool es)
{
    static const int desktop[] = { 110, 120, 130, 140, 150, 330, 400, 410, 420, 430, 440, 450, 460 };

    if (es || v == 100)
        return v == 100 || v == 300 || v == 310 || v == 320;

    for (size_t i = 0; i < sizeof(desktop) / sizeof(desktop[0]); i++)
        if (desktop[i] == v)
            return true;

    return false;
}

// NULL when the source is fine, otherwise the reason it is not.
static const char *ppStrictError(const char *src)
{
    static const char *const kVersionFirst = "#version must come before anything else in the shader";
    static const char *const kVersionBad   = "#version names a GLSL version that does not exist";
    static const char *const kStringify    = "GLSL has no # stringification operator";
    static const char *const kExtraTokens  = "unexpected tokens after a preprocessor directive";
    static const char *const kBadExpr      = "malformed #if or #elif expression";

    size_t n = strlen(src);
    char *buf = (char *)malloc(n + 1);
    const char *err = NULL;
    bool seen = false;

    if (buf == NULL)
        return NULL;

    // comments become spaces, and a backslash-newline joins the lines
    size_t o = 0;

    for (size_t i = 0; i < n; i++)
    {
        if (src[i] == '/' && src[i + 1] == '/')
        {
            while (i < n && src[i] != '\n') i++;
            if (i < n) buf[o++] = '\n';
        }
        else if (src[i] == '/' && src[i + 1] == '*')
        {
            i += 2;
            while (i < n && !(src[i] == '*' && src[i + 1] == '/'))
            {
                if (src[i] == '\n') buf[o++] = '\n';
                i++;
            }
            i++;
            buf[o++] = ' ';
        }
        else if (src[i] == '\\' && src[i + 1] == '\n')
        {
            i++;
        }
        else
        {
            buf[o++] = src[i];
        }
    }
    buf[o] = 0;

    for (char *line = buf; line && *line && !err;)
    {
        char *next = strchr(line, '\n');

        if (next) *next++ = 0;

        char *p = line;

        while (*p == ' ' || *p == '\t' || *p == '\r') p++;

        if (*p == 0)
        {
            line = next;
            continue;
        }

        if (*p != '#')
        {
            seen = true;
            line = next;
            continue;
        }

        p++;
        while (*p == ' ' || *p == '\t') p++;

        char name[16] = "";
        size_t k = 0;

        while (ppIdentChar(*p) && k < sizeof(name) - 1) name[k++] = *p++;
        name[k] = 0;

        char *rest = p;
        while (*rest == ' ' || *rest == '\t' || *rest == '\r') rest++;

        if (!strcmp(name, "version"))
        {
            if (seen)
                err = kVersionFirst;
            else
            {
                int v = atoi(rest);
                bool es = strstr(rest, "es") != NULL;

                if (!isdigit((unsigned char)*rest) || !ppKnownVersion(v, es))
                    err = kVersionBad;
            }
        }
        else if (!strcmp(name, "define"))
        {
            char *q = rest;

            while (ppIdentChar(*q)) q++;

            if (*q == '(')
                while (*q && *q != ')') q++;

            for (; *q && !err; q++)
                if (*q == '#' && q[1] != '#' && (q == rest || q[-1] != '#'))
                    err = kStringify;
        }
        else if (!strcmp(name, "else") || !strcmp(name, "endif"))
        {
            if (*rest && *rest != '\r')
                err = kExtraTokens;
        }
        else if (!strcmp(name, "if") || !strcmp(name, "elif"))
        {
            if (!ppExpressionIsWellFormed(rest))
                err = kBadExpr;
        }

        seen = true;
        line = next;
    }

    free(buf);

    return err;
}

static void compileShaderObject(GLMContext ctx, Shader *ptr);

void mglCompileShader(GLMContext ctx, GLuint shader)
{
    Shader *ptr;

    ptr = findShader(ctx, shader);

    ERROR_CHECK_RETURN(ptr, mglShaderNameError(ctx, shader));

    // ARB_gl_spirv 7.1: a shader carrying a SPIR-V module is finalized with
    // SpecializeShader, never CompileShader.
    ERROR_CHECK_RETURN(ptr->spirv_binary == NULL, GL_INVALID_OPERATION);

    compileShaderObject(ctx, ptr);
}

static void compileShaderSource(GLMContext ctx, Shader *ptr);

static void compileShaderObject(GLMContext ctx, Shader *ptr)
{
    unsigned long long start = mglBuildTimeStart();

    compileShaderSource(ctx, ptr);
    mglBuildTimeAdd(MGL_BUILD_GLSL_COMPILE, start);
}

// What glslang is handed, with every limit the compile checks against
static bool compileCacheKey(GLMContext ctx, Shader *ptr, const glslang_input_t *in, char hex[65])
{
    MglHash h;
    GLuint limits[] = {
        ctx->state.var.max_vertex_output_components, ctx->state.var.max_tess_control_input_components,
        ctx->state.var.max_tess_control_output_components, ctx->state.var.max_tess_evaluation_input_components,
        ctx->state.var.max_tess_evaluation_output_components, ctx->state.var.max_geometry_input_components,
        ctx->state.var.max_geometry_output_components, ctx->state.var.max_fragment_input_components,
        ctx->state.var.max_uniform_buffer_bindings, ctx->state.var.max_shader_storage_buffer_bindings,
        ctx->state.var.max_image_units,
    };

    if (!mglShaderCacheOn())
        return false;

    mglHashBegin(&h, "compile");
    mglHashU32(&h, ptr->type);
    mglHashU32(&h, ptr->glm_type);
    mglHashStr(&h, in->code);
    mglHashU32(&h, in->stage);
    mglHashU32(&h, in->client_version);
    mglHashU32(&h, in->target_language_version);
    mglHashU32(&h, (uint32_t)in->default_version);
    mglHashU32(&h, in->default_profile);
    mglHashU32(&h, (uint32_t)in->force_default_version_and_profile);
    mglHashU32(&h, (uint32_t)in->forward_compatible);
    mglHashU32(&h, in->messages);
    mglHashResource(&h, in->resource);
    mglHashBytes(&h, limits, sizeof limits);
    mglHashEnd(&h, hex);
    return true;
}

static void compileShaderSource(GLMContext ctx, Shader *ptr)
{
    glslang_input_t glsl_input;
    glslang_shader_t *glsl_shader;
    int err;

    // no source was ever accepted for this shader, so there is nothing to compile
    if (ptr->src == NULL)
    {
        if (ptr->log) free(ptr->log);
        ptr->log = strdup("shader has no source");
        return;
    }

    free(ptr->compiled_src);
    ptr->compiled_src = strdup(ptr->src);

    // GL 4.6 section 7.1: a shader that will not compile sets COMPILE_STATUS
    // false and fills the info log. It does not raise a GL error.
    {
        const char *strict = ppStrictError(ptr->src);

        if (strict)
        {
            free(ptr->log);
            ptr->log = strdup(strict);
            return;
        }
    }

    const char *src = ptr->src;
    char *es_src = NULL;

#ifdef MGL_OGL_ES
    if (ctx->es)
    {
        char *problem = mglESShaderSource(ctx, ptr->src, ptr->type, &es_src);

        if (problem)
        {
            free(ptr->log);
            ptr->log = problem;
            return;
        }

        if (es_src)
            src = es_src;
    }
#endif

    ctx->error_suppress++;

    // A source may end in a // comment with no newline, or in a line
    // continuation; either would swallow the first line of anything added
    // after it. Two newlines end both, and change nothing for glslang.
    size_t src_len = strlen(src);
    char *ended = (char *)malloc(src_len + 3);

    if (ended == NULL)
    {
        free(es_src);
        ctx->error_suppress--;
        return;
    }

    memcpy(ended, src, src_len);
    free(es_src);
    memcpy(ended + src_len, "\n\n", 3);


    char *normal = normalizeFrontEnd(ended, ptr->type);
    char *raised = rewriteCullExtension(normal ? normal : ended);

    if (normal && raised == NULL)
    {
        raised = normal;
        normal = NULL;
    }

    free(normal);
    const char *front = raised ? raised : ended;

    // samplers inside uniform structs come out into uniforms of their own
    {
        char *flat = mglFlattenOpaqueStructs(front);

        if (flat)
        {
            free(raised);
            raised = flat;
            front = raised;
        }
    }

    {
        char *inlined = macroAtomicFunctions(front);

        if (inlined)
        {
            free(raised);
            raised = inlined;
            front = raised;
        }
    }

    if (atomicLayoutProblem(front, STATE_VAR(max_atomic_counter_buffer_size)))
    {
        free(ptr->log);
        ptr->log = strdup(atomicLayoutProblem(front, STATE_VAR(max_atomic_counter_buffer_size)));
        free(raised);
        free(ended);
        ctx->error_suppress--;
        return;
    }

    if (glslRuleProblem(front))
    {
        free(ptr->log);
        ptr->log = strdup(glslRuleProblem(front));
        free(raised);
        free(ended);
        ctx->error_suppress--;
        return;
    }

    if (sharedBlockPlacesMembers(front))
    {
        free(ptr->log);
        ptr->log = strdup("ERROR: offset and align need a std140 or std430 block; this one is shared\n");
        free(raised);
        free(ended);
        ctx->error_suppress--;
        return;
    }

    // glslang will not take the subroutine keyword when it targets SPIR-V, so
    // the source is rewritten into plain GLSL before it ever sees it.
    char *desub = mglRewriteSubroutines(front, &ptr->subroutines, (int)ptr->glm_type);

    if (ptr->subroutines.error)
    {
        free(ptr->log);
        ptr->log = strdup(ptr->subroutines.error);
        free(desub);
        free(raised);
        free(ended);
        ctx->error_suppress--;
        return;
    }

    if (desub)
    {
        free(raised);
        raised = NULL;
        front = desub;
    }

    initGLSLInput(ctx, ptr->type, front, &glsl_input);

    // A compile that worked before is taken from the shader cache without
    // parsing; the tree is made from the text if something needs it.
    char compile_key[65];
    bool keyed = compileCacheKey(ctx, ptr, &glsl_input, compile_key);
    MglBlob cached = { 0 };
    bool hit = keyed && mglShaderCacheGet("compile", compile_key, &cached);

    if (hit && !mglShaderCacheVerify())
    {
        char *pp_src = mglBlobGetStr(&cached);
        char *text = mglBlobGetStr(&cached);

        if (text && !cached.bad)
        {
            if (ptr->compiled_glsl_shader || ptr->pp_text)
                ptr->dirty_bits |= DIRTY_SHADER;
            if (ptr->compiled_glsl_shader)
                glslang_shader_delete(ptr->compiled_glsl_shader);

            ptr->compiled_glsl_shader = NULL;
            free(ptr->pp_text);
            ptr->pp_text = text;
            free(ptr->pp_src);
            ptr->pp_src = pp_src;
            free(ptr->log);
            ptr->log = NULL;

            mglBlobFree(&cached);
            free(desub);
            free(raised);
            free(ended);
            ctx->error_suppress--;
            return;
        }

        free(pp_src);
        free(text);
        hit = false;
    }

    glsl_shader = glslang_shader_create(&glsl_input);
    if (glsl_shader == NULL)
    {
        // CRITICAL FIX: Handle shader creation failure gracefully instead of crashing
        MGL_ERR("MGL ERROR: Failed to create GLSL shader for type 0x%x\n", ptr->type);

        // Set error state for the shader - only set log message
        if (!ptr->log) {
            ptr->log = strdup("GLSL shader creation failed - insufficient memory or unsupported shader type");
        }
        free(desub);
        free(raised);
        free(ended);
        ctx->error_suppress--;
        return;
    }

    if (ptr->log)
    {
        free(ptr->log);
        ptr->log = NULL;
    }

    /* SPIR-V wants every varying to carry an explicit location, but GL never
     * required that at any version, so let glslang hand out the missing ones.
     * Locations the shader does declare are left alone. */
    int options = GLSLANG_SHADER_VULKAN_RULES_RELAXED | GLSLANG_SHADER_AUTO_MAP_LOCATIONS |
                  GLSLANG_SHADER_AUTO_MAP_BINDINGS;

    glslang_shader_set_options(glsl_shader, options);

    err = glslang_shader_preprocess(glsl_shader, &glsl_input);

    if (err && drawParametersProblem(glslang_shader_get_preprocessed_code(glsl_shader)))
    {
        free(ptr->log);
        ptr->log = strdup(drawParametersProblem(glslang_shader_get_preprocessed_code(glsl_shader)));
        glslang_shader_delete(glsl_shader);
        free(desub);
        free(raised);
        free(ended);
        ctx->error_suppress--;
        return;
    }

    if (err)
    {
        const char *pp = glslang_shader_get_preprocessed_code(glsl_shader);

        if (pp)
        {
            char *fixed = strdup(pp);

            if (fixed)
            {
                rewriteBlockLayouts(fixed);

                char *limited = rewriteLimitNames(fixed, glsl_input.resource);

                if (limited)
                {
                    free(fixed);
                    fixed = limited;
                }

                {
                    char *ranged = rewriteDepthRange(fixed);

                    if (ranged)
                    {
                        free(fixed);
                        fixed = ranged;
                    }
                }

                if (ptr->glm_type == _FRAGMENT_SHADER)
                {
                    char *numbered = rewriteNumSamples(fixed);

                    if (numbered)
                    {
                        free(fixed);
                        fixed = numbered;
                    }

                    char *masked = rewriteSampleMask(fixed);

                    if (masked)
                    {
                        free(fixed);
                        fixed = masked;
                    }

#ifdef MGL_COMPAT_PROFILE
                    char *tested = rewriteAlphaTest(fixed);

                    if (tested)
                    {
                        free(fixed);
                        fixed = tested;
                    }
#endif
                }

                if (ptr->glm_type == _TASK_SHADER || ptr->glm_type == _MESH_SHADER)
                {
                    char *nv = mglRewriteNvMesh(fixed, ptr->glm_type == _TASK_SHADER);

                    if (nv)
                    {
                        free(fixed);
                        fixed = nv;
                    }
                }

                if (ptr->glm_type == _VERTEX_SHADER)
                {
                    char *based = rewriteBaseVertex(fixed);

                    if (based)
                    {
                        free(fixed);
                        fixed = based;
                    }
                }

                // glslang links what has its gl_PerVertex put back; the
                // source MGL reads keeps the redeclarations as written, for
                // the link to hold two stages that both redeclare to the same
                // members and for the stages MGL generates from it
                char *filled = ptr->glm_type == _VERTEX_SHADER || ptr->glm_type == _TESS_CONTROL_SHADER ||
                               ptr->glm_type == _TESS_EVALUATION_SHADER || ptr->glm_type == _GEOMETRY_SHADER
                               ? rewritePerVertex(fixed) : NULL;

                glslang_shader_set_preprocessed_code(glsl_shader, filled ? filled : fixed);
                free(filled);

                free(ptr->pp_src);
                ptr->pp_src = fixed;
                fixed = NULL;
            }
        }
    }

    if (!err)
    {
        // PROPER FIX: Enhanced error logging with proper formatting
        const char *preprocessed = glslang_shader_get_preprocessed_code(glsl_shader);
        const char *info_log = glslang_shader_get_info_log(glsl_shader);
        const char *debug_log = glslang_shader_get_info_debug_log(glsl_shader);

        MGL_INFO("MGL SHADER ERROR: glslang_shader_preprocess failed with error: %d\n", err);
        MGL_INFO("MGL SHADER ERROR: Shader type: %s\n", getShaderTypeStr(ptr->glm_type));
        MGL_INFO("MGL SHADER ERROR: Preprocessed code:\n%s\n", preprocessed ? preprocessed : "(null)");
        MGL_INFO("MGL SHADER ERROR: Info log:\n%s\n", info_log ? info_log : "(null)");
        MGL_INFO("MGL SHADER ERROR: Debug log:\n%s\n", debug_log ? debug_log : "(null)");

        size_t len;

        len = 1024;
        len += strlen(glslang_shader_get_preprocessed_code(glsl_shader));
        len += strlen(glslang_shader_get_info_log(glsl_shader));
        len += strlen(glslang_shader_get_info_debug_log(glsl_shader));

        free(ptr->log);
        ptr->log = (char *)malloc(len);

        ptr->log[0] = 0;

        snprintf(ptr->log, len,
                "glslang_shader_preprocess failed err: %d\n"
                "glslang_shader_get_preprocessed_code:\n%s\n"
                "glslang_shader_get_info_log:%s\n"
                "glslang_shader_get_info_debug_log:\n%s\n",
                err,
                glslang_shader_get_preprocessed_code(glsl_shader),
                glslang_shader_get_info_log(glsl_shader),
                glslang_shader_get_info_debug_log(glsl_shader));

        // nothing linked this one, and it holds a whole memory pool
        glslang_shader_delete(glsl_shader);
        free(desub);
        free(raised);
        free(ended);
        ctx->error_suppress--;
        return;
    }

    err = glslang_shader_parse(glsl_shader, &glsl_input);

    // glslang runs relaxed, for the preprocessor's sake, and that also turns
    // integer mix() before GLSL 4.50, without its extension, into a warning.
    // GL makes it an error.
    {
        const char *warn = glslang_shader_get_info_log(glsl_shader);

        if (err && warn && strstr(warn, "extension GL_EXT_shader_integer_mix is being used"))
            err = 0;
    }

    if (!err)
    {
        // PROPER FIX: Enhanced parse error logging
        const char *preprocessed = glslang_shader_get_preprocessed_code(glsl_shader);
        const char *info_log = glslang_shader_get_info_log(glsl_shader);
        const char *debug_log = glslang_shader_get_info_debug_log(glsl_shader);

        MGL_INFO("MGL SHADER ERROR: glslang_shader_parse failed with error: %d\n", err);
        MGL_INFO("MGL SHADER ERROR: Shader type: %s\n", getShaderTypeStr(ptr->glm_type));
        MGL_INFO("MGL SHADER ERROR: Preprocessed code:\n%s\n", preprocessed ? preprocessed : "(null)");
        MGL_INFO("MGL SHADER ERROR: Info log:\n%s\n", info_log ? info_log : "(null)");
        MGL_INFO("MGL SHADER ERROR: Debug log:\n%s\n", debug_log ? debug_log : "(null)");

        size_t len;

        len = 1024;
        len += strlen(glslang_shader_get_preprocessed_code(glsl_shader));
        len += strlen(glslang_shader_get_info_log(glsl_shader));
        len += strlen(glslang_shader_get_info_debug_log(glsl_shader));

        free(ptr->log);
        ptr->log = (char *)malloc(len);

        ptr->log[0] = 0;

        snprintf(ptr->log, len,
                "glslang_shader_preprocess failed err: %d\n"
                "glslang_shader_get_preprocessed_code:\n%s\n"
                "glslang_shader_get_info_log:%s\n"
                "glslang_shader_get_info_debug_log:\n%s\n",
                err,
                glslang_shader_get_preprocessed_code(glsl_shader),
                glslang_shader_get_info_log(glsl_shader),
                glslang_shader_get_info_debug_log(glsl_shader));

        // nothing linked this one, and it holds a whole memory pool
        glslang_shader_delete(glsl_shader);
        free(desub);
        free(raised);
        free(ended);
        ctx->error_suppress--;
        return;
    }

    int max_in = 0, max_out = 0;

    switch (ptr->glm_type)
    {
        case _VERTEX_SHADER:
            max_out = ctx->state.var.max_vertex_output_components / 4;
            break;
        case _TESS_CONTROL_SHADER:
            max_in = ctx->state.var.max_tess_control_input_components / 4;
            max_out = ctx->state.var.max_tess_control_output_components / 4;
            break;
        case _TESS_EVALUATION_SHADER:
            max_in = ctx->state.var.max_tess_evaluation_input_components / 4;
            max_out = ctx->state.var.max_tess_evaluation_output_components / 4;
            break;
        case _GEOMETRY_SHADER:
            max_in = ctx->state.var.max_geometry_input_components / 4;
            max_out = ctx->state.var.max_geometry_output_components / 4;
            break;
        case _FRAGMENT_SHADER:
            max_in = ctx->state.var.max_fragment_input_components / 4;
            break;
        default:
            break;
    }

    char where[256];

    if (!mglVaryingLocationsFit(glsl_shader, max_in, max_out, where, sizeof where) ||
        !mglBindingsFit(glsl_shader, ctx->state.var.max_uniform_buffer_bindings,
                        ctx->state.var.max_shader_storage_buffer_bindings,
                        ctx->state.var.max_image_units, where, sizeof where))
    {
        ptr->log = strdup(where);
        glslang_shader_delete(glsl_shader);
        free(desub);
        free(raised);
        free(ended);
        ctx->error_suppress--;
        return;
    }

    // A program linked from the old one never reads it again: with one shader
    // per stage glslang's program borrows the shader's tree and never frees
    // it, and MGL reads the program only to know that it linked.
    if (ptr->compiled_glsl_shader || ptr->pp_text) {
        if (ptr->compiled_glsl_shader)
            glslang_shader_delete(ptr->compiled_glsl_shader);
        ptr->dirty_bits |= DIRTY_SHADER;
    }

    ptr->compiled_glsl_shader = glsl_shader;
    free(ptr->pp_text);
    ptr->pp_text = NULL;

    if (keyed)
    {
        MglBlob b = { 0 };

        mglBlobPutStr(&b, ptr->pp_src);
        mglBlobPutStr(&b, glslang_shader_get_preprocessed_code(glsl_shader));

        if (hit)
        {
            if (b.len != cached.len - cached.at || memcmp(b.data, cached.data + cached.at, b.len))
                MGL_ERR("MGL: shader cache: shader %u compiled differently\n", ptr->name);
        }
        else
            mglShaderCachePut("compile", compile_key, &b);

        mglBlobFree(&b);
    }

    mglBlobFree(&cached);
    free(desub);
    free(raised);
    free(ended);
    ctx->error_suppress--;
}

void mglGetShaderiv(GLMContext ctx, GLuint shader, GLenum pname, GLint *params)
{
    Shader *ptr;

    ptr = findShader(ctx, shader);

    ERROR_CHECK_RETURN(ptr, mglShaderNameError(ctx, shader));

    switch(pname)
    {
        case GL_SHADER_TYPE:
            switch(ptr->glm_type)
            {
                case _VERTEX_SHADER: *params = GL_VERTEX_SHADER; break;
                case _FRAGMENT_SHADER: *params = GL_FRAGMENT_SHADER; break;
                case _GEOMETRY_SHADER: *params = GL_GEOMETRY_SHADER; break;
                case _COMPUTE_SHADER: *params = GL_COMPUTE_SHADER; break;
                case _TESS_CONTROL_SHADER: *params = GL_TESS_CONTROL_SHADER; break;
                case _TESS_EVALUATION_SHADER: *params = GL_TESS_EVALUATION_SHADER; break;
                case _TASK_SHADER: *params = GL_TASK_SHADER_EXT; break;
                case _MESH_SHADER: *params = GL_MESH_SHADER_EXT; break;
                default:
                    // CRITICAL FIX: Handle unknown shader types gracefully instead of crashing
                    MGL_ERR("MGL ERROR: Unknown internal shader type %d, defaulting to vertex\n", ptr->glm_type);
                    *params = GL_VERTEX_SHADER;
            }
            break;

        case GL_DELETE_STATUS:
            *params = ptr->delete_status;
            break;

        case GL_COMPLETION_STATUS_KHR:
            *params = GL_TRUE;
            break;

        // false until a compile succeeds
        case GL_COMPILE_STATUS:
            *params = mglShaderCompiled(ptr) ? GL_TRUE : GL_FALSE;
            break;

        // GL 4.6 7.14: an empty log is 0, as after glShaderBinary
        case GL_INFO_LOG_LENGTH:
            *params = ptr->log && ptr->log[0] ? (GLint)strlen(ptr->log) + 1 : 0;
            break;

        // the null at the end counts
        case GL_SHADER_SOURCE_LENGTH:
            *params = ptr->app_src ? (GLint)ptr->app_src_len + 1 : 0;
            break;

        // ARB_gl_spirv / GL 4.6: TRUE while the shader is associated with a
        // SPIR-V module from ShaderBinary. GL_SPIR_V_BINARY_ARB is the same
        // token (0x9552), so one case answers both spellings.
        case GL_SPIR_V_BINARY:
            *params = ptr->spirv_binary ? GL_TRUE : GL_FALSE;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            break;
    }
}

void mglGetShaderInfoLog(GLMContext ctx, GLuint shader, GLsizei bufSize, GLsizei *length, GLchar *infoLog)
{
    Shader *ptr;

    ptr = findShader(ctx, shader);

    ERROR_CHECK_RETURN(ptr, mglShaderNameError(ctx, shader));
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);

    // as much as fits with its terminator, and an empty string when there is
    // no log. Nothing at all was written then, or when the log was too long,
    // and the caller read whatever its buffer already held.
    const char *src = ptr->log ? ptr->log : "";
    GLsizei n = 0;

    if (infoLog && bufSize > 0)
    {
        while (n < bufSize - 1 && src[n])
        {
            infoLog[n] = src[n];
            n++;
        }

        infoLog[n] = 0;
    }

    if (length)
        *length = n;
}

void mglGetShaderSource(GLMContext ctx, GLuint shader, GLsizei bufSize, GLsizei *length, GLchar *source)
{
    Shader *ptr;

    ptr = findShader(ctx, shader);

    ERROR_CHECK_RETURN(ptr, mglShaderNameError(ctx, shader));
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);

    // GL 4.6 section 7.1: at most bufSize characters are written, terminator
    // included, and length is what was written without it. A shader that was
    // never given source has none, which is an empty string and not a crash --
    // this used to size the copy with strlen(ptr->log), and a shader with no
    // log at all is the common case.
    GLsizei n = 0;

    if (ptr->app_src && bufSize > 0)
    {
        n = (GLsizei)ptr->app_src_len;

        if (n > bufSize - 1)
            n = bufSize - 1;
    }

    if (source && bufSize > 0)
    {
        if (n)
            memcpy(source, ptr->app_src, (size_t)n);

        source[n] = '\0';
    }

    if (length)
        *length = n;
}

/* ---------- ARB_gl_spirv ---------- */

void mglShaderBinary(GLMContext ctx, GLsizei count, const GLuint *shaders, GLenum binaryFormat, const void *binary, GLsizei length)
{
    GLuint magic;

    ERROR_CHECK_RETURN(binaryFormat == GL_SHADER_BINARY_FORMAT_SPIR_V, GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(count >= 0 && length >= 0, GL_INVALID_VALUE);

    if (count == 0)
        return;

    ERROR_CHECK_RETURN(shaders, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(binary, GL_INVALID_VALUE);

    // a SPIR-V module is a stream of 32 bit words starting with a magic number
    ERROR_CHECK_RETURN(length >= 4 && (length % 4) == 0, GL_INVALID_VALUE);

    memcpy(&magic, binary, sizeof magic);
    ERROR_CHECK_RETURN(magic == 0x07230203u || magic == 0x03022307u, GL_INVALID_VALUE);

    // check every name before touching any of them
    for (GLsizei i = 0; i < count; i++)
        ERROR_CHECK_RETURN(findShader(ctx, shaders[i]), mglShaderNameError(ctx, shaders[i]));

    for (GLsizei i = 0; i < count; i++)
    {
        Shader *ptr = findShader(ctx, shaders[i]);
        void *copy = malloc((size_t)length);

        ERROR_CHECK_RETURN(copy, GL_OUT_OF_MEMORY);

        memcpy(copy, binary, (size_t)length);

        free(ptr->spirv_binary);
        ptr->spirv_binary = copy;
        ptr->spirv_binary_length = length;
        ptr->specialized = GL_FALSE;

        // GL 4.6 7.2: any existing source string is removed, so the source
        // queries give 0 and an empty string from here on
        free(ptr->app_src);
        ptr->app_src = NULL;
        ptr->app_src_len = 0;

        // GL 4.6 7.2: COMPILE_STATUS becomes FALSE and any information about
        // a previous compile is lost. An empty log is how a shader says its
        // last compile did not succeed with nothing to report: the status
        // reads FALSE, a link refuses the shader as it does any shader that
        // did not compile, and only glCompileShader or glSpecializeShader
        // clears it (a later glShaderSource leaves the status alone, 7.1).
        free(ptr->log);
        ptr->log = strdup("");
    }
}

Program *findProgram(GLMContext ctx, GLuint program);

// The SPIR-V execution model a GL shader type runs as
static int spirvModelFor(GLenum type)
{
    switch (type)
    {
        case GL_VERTEX_SHADER:          return 0;
        case GL_TESS_CONTROL_SHADER:    return 1;
        case GL_TESS_EVALUATION_SHADER: return 2;
        case GL_GEOMETRY_SHADER:        return 3;
        case GL_FRAGMENT_SHADER:        return 4;
        case GL_COMPUTE_SHADER:         return 5;
        case GL_TASK_SHADER_EXT:        return 5364;    // SpvExecutionModelTaskEXT
        case GL_MESH_SHADER_EXT:        return 5365;    // SpvExecutionModelMeshEXT
    }
    return -1;
}

// Walks a SPIR-V module one instruction at a time. Returns false at the end
// or on a malformed length.
static bool spirvNext(const uint32_t *w, size_t n, size_t *at, uint32_t *op, uint32_t *len)
{
    if (*at >= n)
        return false;

    *op = w[*at] & 0xffff;
    *len = w[*at] >> 16;

    return *len > 0 && *at + *len <= n;
}

// does the module have an entry point of this name for this stage
static bool spirvHasEntryPoint(const uint32_t *w, size_t n, const char *name, int model)
{
    uint32_t op, len;

    for (size_t at = 5; spirvNext(w, n, &at, &op, &len); at += len)
    {
        // OpEntryPoint: model, function id, then the name
        if (op == 15 && len > 3 && (int)w[at + 1] == model &&
            strncmp((const char *)&w[at + 3], name, (len - 3) * 4) == 0 &&
            strlen(name) < (len - 3) * 4)
            return true;
    }

    return false;
}

// the id a SpecId decoration names, or 0 for none
static uint32_t spirvSpecConstant(const uint32_t *w, size_t n, GLuint spec_id)
{
    uint32_t op, len;

    for (size_t at = 5; spirvNext(w, n, &at, &op, &len); at += len)
        if (op == 71 && len >= 4 && w[at + 2] == 1 && w[at + 3] == spec_id)   // OpDecorate SpecId
            return w[at + 1];

    return 0;
}

// gives the specialization constant with this id a new default
static void spirvSetSpecConstant(uint32_t *w, size_t n, uint32_t id, GLuint value)
{
    uint32_t op, len;

    for (size_t at = 5; spirvNext(w, n, &at, &op, &len); at += len)
    {
        if ((op == 48 || op == 49) && len >= 3 && w[at + 2] == id)           // OpSpecConstantTrue / False
            w[at] = (len << 16) | (value ? 48u : 49u);
        else if (op == 50 && len >= 4 && w[at + 2] == id)                    // OpSpecConstant
            w[at + 3] = value;
    }
}

// A SPIR-V module back as GLSL, so it goes down the same road as source and
// the rewrites that work on source (geometry, tessellation) apply to it too
static char *spirvToGlsl(const uint32_t *w, size_t n, const char *entry, int model)
{
    spvc_context c = NULL;
    spvc_parsed_ir ir = NULL;
    spvc_compiler comp = NULL;
    spvc_compiler_options o = NULL;
    const char *out = NULL;
    char *ret = NULL;

    if (spvc_context_create(&c) != SPVC_SUCCESS)
        return NULL;

    if (spvc_context_parse_spirv(c, w, n, &ir) == SPVC_SUCCESS &&
        spvc_context_create_compiler(c, SPVC_BACKEND_GLSL, ir, SPVC_CAPTURE_MODE_TAKE_OWNERSHIP, &comp) == SPVC_SUCCESS &&
        spvc_compiler_set_entry_point(comp, entry, (SpvExecutionModel)model) == SPVC_SUCCESS &&
        spvc_compiler_create_compiler_options(comp, &o) == SPVC_SUCCESS)
    {
        spvc_compiler_options_set_uint(o, SPVC_COMPILER_OPTION_GLSL_VERSION, 460);
        spvc_compiler_options_set_bool(o, SPVC_COMPILER_OPTION_GLSL_ES, SPVC_FALSE);
        spvc_compiler_options_set_bool(o, SPVC_COMPILER_OPTION_GLSL_VULKAN_SEMANTICS, SPVC_FALSE);
        spvc_compiler_install_compiler_options(comp, o);

        if (spvc_compiler_compile(comp, &out) == SPVC_SUCCESS && out)
            ret = strdup(out);
        else
            MGL_ERR("MGL Error: SPIR-V to GLSL failed: %s\n", spvc_context_get_last_error_string(c));
    }

    spvc_context_destroy(c);

    return ret;
}

void mglSpecializeShader(GLMContext ctx, GLuint shader, const GLchar *pEntryPoint, GLuint numSpecializationConstants, const GLuint *pConstantIndex, const GLuint *pConstantValue)
{
    Shader *ptr = findShader(ctx, shader);
    char *ep;

    ERROR_CHECK_RETURN(ptr, mglShaderNameError(ctx, shader));
    ERROR_CHECK_RETURN(ptr->spirv_binary, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(ptr->specialized == GL_FALSE, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(numSpecializationConstants == 0 ||
                       (pConstantIndex && pConstantValue), GL_INVALID_VALUE);

    uint32_t *words = (uint32_t *)ptr->spirv_binary;
    size_t n = (size_t)ptr->spirv_binary_length / 4;
    const char *name = pEntryPoint ? pEntryPoint : "main";

    ERROR_CHECK_RETURN(spirvHasEntryPoint(words, n, name, spirvModelFor(ptr->type)), GL_INVALID_VALUE);

    for (GLuint i = 0; i < numSpecializationConstants; i++)
        ERROR_CHECK_RETURN(spirvSpecConstant(words, n, pConstantIndex[i]) != 0, GL_INVALID_VALUE);

    for (GLuint i = 0; i < numSpecializationConstants; i++)
        spirvSetSpecConstant(words, n, spirvSpecConstant(words, n, pConstantIndex[i]), pConstantValue[i]);

    ep = strdup(name);
    ERROR_CHECK_RETURN(ep, GL_OUT_OF_MEMORY);

    free((void *)ptr->entry_point);
    ptr->entry_point = ep;
    ptr->specialized = GL_TRUE;

    free(ptr->log);
    ptr->log = NULL;

    // the module becomes GLSL source and is compiled like any other
    char *glsl = spirvToGlsl(words, n, name, spirvModelFor(ptr->type));

    if (glsl == NULL)
    {
        ptr->log = strdup("the SPIR-V module could not be translated");
        return;
    }

    // compiled only: the queries keep saying no source is defined (GL 4.6 7.14)
    free((void *)ptr->src);
    ptr->src = glsl;

    compileShaderObject(ctx, ptr);
}

#ifdef MGL_GL_CORE
extern __thread GLMContext _ctx;
extern void mgl_lazy_init(void);

void glMaxShaderCompilerThreadsKHR(GLuint count)
{
    mgl_lazy_init();
    (mgl_lazy_init(), _ctx)->max_shader_compiler_threads = (GLint)count;
}

void glMaxShaderCompilerThreadsARB(GLuint count)
{
    glMaxShaderCompilerThreadsKHR(count);
}
#endif

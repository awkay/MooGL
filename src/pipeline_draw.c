/*
 * Copyright (C) The MooGL Project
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
 * pipeline_draw.c
 * MGL
 *
 * Drawing with a program pipeline. Metal wants every stage in one pipeline
 * built together, so the stages the pipeline names are linked into one hidden
 * program, which stands in as the current program for the length of each draw.
 * Its uniforms and block bindings are copied over from the stage programs
 * before every draw, since those are what the application sets.
 */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "glm_context.h"
#include "mgl_log.h"
#include "programs.h"

GLuint mglCreateProgram(GLMContext ctx);
void mglDeleteProgram(GLMContext ctx, GLuint program);
void mglLinkOwnProgram(GLMContext ctx, GLuint program);
void mglAttachShader(GLMContext ctx, GLuint program, GLuint shader);
GLuint mglCreateShader(GLMContext ctx, GLenum type);
void mglDeleteShader(GLMContext ctx, GLuint shader);
void mglShaderSource(GLMContext ctx, GLuint shader, GLsizei count, const GLchar *const*string, const GLint *length);
void mglCompileShader(GLMContext ctx, GLuint shader);
void mglTransformFeedbackVaryings(GLMContext ctx, GLuint program, GLsizei count, const GLchar *const*varyings, GLenum bufferMode);
void mglBindAttribLocation(GLMContext ctx, GLuint program, GLuint index, const GLchar *name);
void mglBindFragDataLocationIndexed(GLMContext ctx, GLuint program, GLuint colorNumber, GLuint index, const GLchar *name);
void mglUniformBlockBinding(GLMContext ctx, GLuint program, GLuint uniformBlockIndex, GLuint uniformBlockBinding);
void mglShaderStorageBlockBinding(GLMContext ctx, GLuint program, GLuint storageBlockIndex, GLuint storageBlockBinding);
GLuint mglGetProgramResourceIndex(GLMContext ctx, GLuint program, GLenum programInterface, const GLchar *name);
void mglReadUniform(GLMContext ctx, Program *pp, GLint location, void *params, GLenum as);
GLint mglUniformBlockBindingOf(Program *ptr, GLuint index);
void mglProgramUniform1fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value);
void mglProgramUniform2fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value);
void mglProgramUniform3fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value);
void mglProgramUniform4fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value);
void mglProgramUniform1iv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint *value);
void mglProgramUniform2iv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint *value);
void mglProgramUniform3iv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint *value);
void mglProgramUniform4iv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint *value);
void mglProgramUniform1uiv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint *value);
void mglProgramUniform2uiv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint *value);
void mglProgramUniform3uiv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint *value);
void mglProgramUniform4uiv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint *value);
void mglProgramUniform1dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLdouble *value);
void mglProgramUniform2dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLdouble *value);
void mglProgramUniform3dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLdouble *value);
void mglProgramUniform4dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLdouble *value);
void mglProgramUniformMatrix2fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
void mglProgramUniformMatrix3fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
void mglProgramUniformMatrix4fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
void mglProgramUniformMatrix2x3fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
void mglProgramUniformMatrix3x2fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
void mglProgramUniformMatrix2x4fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
void mglProgramUniformMatrix4x2fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
void mglProgramUniformMatrix3x4fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
void mglProgramUniformMatrix4x3fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value);
void mglProgramUniformMatrix2dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value);
void mglProgramUniformMatrix3dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value);
void mglProgramUniformMatrix4dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value);
void mglProgramUniformMatrix2x3dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value);
void mglProgramUniformMatrix3x2dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value);
void mglProgramUniformMatrix2x4dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value);
void mglProgramUniformMatrix4x2dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value);
void mglProgramUniformMatrix3x4dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value);
void mglProgramUniformMatrix4x3dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value);

extern Program *findProgram(GLMContext ctx, GLuint program);

// What GL's pipeline validation would object to, or NULL when nothing.
const char *mglPipelineProblem(const ProgramPipeline *pp)
{
    bool any = false;

    for (int st = 0; st < _MAX_SHADER_TYPES; st++)
    {
        const Program *p = pp->stage_programs[st];

        if (p == NULL)
            continue;

        any = true;

        // a failed relink keeps the executable a program already had
        if (!p->executable)
            return "a stage's program did not link";

        if (!p->linked_separable)
            return "a stage's program is not separable";

        // in use for every stage it was linked with, or for none of them
        for (int other = 0; other < _MAX_SHADER_TYPES; other++)
            if (p->stage_src[other] && pp->stage_programs[other] != p)
                return "a program is in use for only some of its stages";
    }

    return any ? NULL : "no stage has a program";
}

void mglDropPipelineProgram(GLMContext ctx, ProgramPipeline *pp)
{
    // MGL's own, in no table: freed here, never through a name
    if (pp->merged)
    {
        Program *merged = pp->merged;

        if (ctx->pipeline_in_hand == merged)
            ctx->pipeline_in_hand = NULL;
        pp->merged = NULL;
        mglFreeProgram(ctx, merged);
    }

    pp->merged = NULL;
    memset(pp->merged_from, 0, sizeof(pp->merged_from));
}

#ifdef MGL_GL_CORE

static const int graphics_stages[] = {
    _VERTEX_SHADER, _TESS_CONTROL_SHADER, _TESS_EVALUATION_SHADER, _GEOMETRY_SHADER, _FRAGMENT_SHADER
};

static GLenum glStage(int stage)
{
    switch (stage)
    {
        case _VERTEX_SHADER:          return GL_VERTEX_SHADER;
        case _TESS_CONTROL_SHADER:    return GL_TESS_CONTROL_SHADER;
        case _TESS_EVALUATION_SHADER: return GL_TESS_EVALUATION_SHADER;
        case _GEOMETRY_SHADER:        return GL_GEOMETRY_SHADER;
        case _FRAGMENT_SHADER:        return GL_FRAGMENT_SHADER;
        default:                      return GL_COMPUTE_SHADER;
    }
}

// The program that writes the vertices the rasteriser sees: its recorded
// feedback varyings are the ones that apply.
static Program *lastVertexStage(ProgramPipeline *pp)
{
    static const int order[] = { _GEOMETRY_SHADER, _TESS_EVALUATION_SHADER, _VERTEX_SHADER };

    for (unsigned i = 0; i < sizeof(order) / sizeof(order[0]); i++)
        if (pp->stage_programs[order[i]])
            return pp->stage_programs[order[i]];

    return NULL;
}

static const int named_kinds[] = { SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT, SPVC_RESOURCE_TYPE_SAMPLED_IMAGE,
                                   SPVC_RESOURCE_TYPE_STORAGE_IMAGE, SPVC_RESOURCE_TYPE_SEPARATE_IMAGE };

static size_t baseLength(const char *name)
{
    return strcspn(name, ".[");
}

static bool declares(Program *p, int s, const char *base, size_t len)
{
    for (unsigned k = 0; k < sizeof(named_kinds) / sizeof(named_kinds[0]); k++)
    {
        SpirvResourceList *list = &p->spirv_resources_list[s][named_kinds[k]];

        for (GLuint i = 0; i < list->count; i++)
        {
            const char *n = list->list[i].name;

            if (n && baseLength(n) == len && !strncmp(n, base, len))
                return true;
        }
    }

    return false;
}

// Separate programs keep separate uniforms, but in the merged program two
// stages naming the same uniform would share it, so the later stage's copy
// gets renamed.
static bool clashes(ProgramPipeline *pp, int s, const char *base, size_t len)
{
    Program *p = pp->stage_programs[s];

    for (unsigned i = 0; i < sizeof(graphics_stages) / sizeof(graphics_stages[0]) && graphics_stages[i] != s; i++)
    {
        int e = graphics_stages[i];
        Program *q = pp->stage_programs[e];

        if (q && q != p && declares(q, e, base, len))
            return true;
    }

    return false;
}

static void stageName(ProgramPipeline *pp, int s, const char *name, char *out, size_t size)
{
    size_t len = baseLength(name);

    if (clashes(pp, s, name, len))
        snprintf(out, size, "%.*s_mgls%d%s", (int)len, name, s, name + len);
    else
        snprintf(out, size, "%s", name);
}

static bool identChar(char c)
{
    return isalnum((unsigned char)c) || c == '_';
}

static bool swizzle(const char *s, size_t len)
{
    if (len > 4)
        return false;

    for (size_t i = 0; i < len; i++)
        if (!strchr("xyzwrgbastpq", s[i]))
            return false;

    return true;
}

static char *renameIdent(const char *src, const char *from, const char *to)
{
    size_t flen = strlen(from), tlen = strlen(to), n = 0;

    for (const char *c = strstr(src, from); c; c = strstr(c + flen, from))
        n++;

    char *out = malloc(strlen(src) + n * tlen + 1);
    char *o = out;
    const char *c = src;

    for (const char *hit = strstr(c, from); hit; hit = strstr(c, from))
    {
        bool whole = (hit == src || !identChar(hit[-1])) && !identChar(hit[flen]);

        if (whole && hit > src && hit[-1] == '.' && swizzle(from, flen))
            whole = false;

        memcpy(o, c, (size_t)(hit - c));
        o += hit - c;

        if (whole)
        {
            memcpy(o, to, tlen);
            o += tlen;
        }
        else
        {
            memcpy(o, from, flen);
            o += flen;
        }

        c = hit + flen;
    }

    strcpy(o, c);
    return out;
}

// The stage's source with its clashing uniforms renamed; the caller frees it.
static char *stageSource(ProgramPipeline *pp, int s)
{
    Program *p = pp->stage_programs[s];
    char *src = strdup(p->stage_src[s]);

    for (unsigned k = 0; k < sizeof(named_kinds) / sizeof(named_kinds[0]); k++)
    {
        SpirvResourceList *list = &p->spirv_resources_list[s][named_kinds[k]];

        for (GLuint i = 0; i < list->count; i++)
        {
            const char *n = list->list[i].name;
            char base[256], renamed[300];
            size_t len;

            if (n == NULL || (len = baseLength(n)) >= sizeof(base) || !clashes(pp, s, n, len))
                continue;

            snprintf(base, sizeof(base), "%.*s", (int)len, n);
            snprintf(renamed, sizeof(renamed), "%s_mgls%d", base, s);

            // already done for an earlier member of the same struct
            if (strstr(src, renamed))
                continue;

            char *next = renameIdent(src, base, renamed);
            free(src);
            src = next;
        }
    }

    return src;
}

static Program *linkMergedLocked(GLMContext ctx, ProgramPipeline *pp);

// The stages linked as one program, which is MGL's own: once linked it leaves
// the share group's tables (mglHideProgram), so no application call finds it
// by the name it borrowed. The share group's lock is held from that name's
// first use to its last, so no other context sees it either.
static Program *linkMerged(GLMContext ctx, ProgramPipeline *pp)
{
    MGLShareGroup *g = ctx->state.share;
    Program *merged;

    if (g)
        pthread_mutex_lock(&g->lock);
    merged = linkMergedLocked(ctx, pp);
    if (g)
        pthread_mutex_unlock(&g->lock);

    return merged;
}

static Program *linkMergedLocked(GLMContext ctx, ProgramPipeline *pp)
{
    GLuint name = mglCreateProgram(ctx);
    Program *merged = findProgram(ctx, name);
    GLuint shaders[_MAX_SHADER_TYPES] = { 0 };

    if (merged == NULL)
        return NULL;

    for (unsigned i = 0; i < sizeof(graphics_stages) / sizeof(graphics_stages[0]); i++)
    {
        int s = graphics_stages[i];
        Program *from = pp->stage_programs[s];

        if (from == NULL || from->stage_src[s] == NULL)
            continue;

        char *text = stageSource(pp, s);
        const GLchar *src = text;

        shaders[s] = mglCreateShader(ctx, glStage(s));
        mglShaderSource(ctx, shaders[s], 1, &src, NULL);
        free(text);
        mglCompileShader(ctx, shaders[s]);
        mglAttachShader(ctx, name, shaders[s]);
    }

    Program *last = lastVertexStage(pp);

    // the varyings its last link took, like the stage sources above
    if (last && last->linked_xfb_count > 0)
        mglTransformFeedbackVaryings(ctx, name, last->linked_xfb_count,
                                     (const GLchar *const *)last->linked_xfb_varyings, last->linked_xfb_mode);

    Program *vs = pp->stage_programs[_VERTEX_SHADER];
    Program *fs = pp->stage_programs[_FRAGMENT_SHADER];

    for (GLint i = 0; vs && i < vs->attrib_bind_count; i++)
        mglBindAttribLocation(ctx, name, vs->attrib_binds[i].location, vs->attrib_binds[i].name);

    for (GLint i = 0; fs && i < fs->frag_bind_count; i++)
        mglBindFragDataLocationIndexed(ctx, name, fs->frag_binds[i].location, fs->frag_binds[i].index,
                                       fs->frag_binds[i].name);

    mglLinkOwnProgram(ctx, name);

    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
        if (shaders[s])
            mglDeleteShader(ctx, shaders[s]);

    mglHideProgram(ctx, merged);

    if (merged->link_status != GL_TRUE)
    {
        MGL_ERR("MGL Error: program pipeline %u does not link as one program:\n%s\n",
                pp->name, merged->log ? merged->log : "");
        mglFreeProgram(ctx, merged);
        return NULL;
    }

    return merged;
}

static SpirvResource *sameUniform(Program *p, const char *name)
{
    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
    {
        SpirvResourceList *list = &p->spirv_resources_list[s][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];

        for (GLuint i = 0; i < list->count; i++)
            if (list->list[i].name && list->list[i].location != MGL_NO_LOCATION &&
                !strcmp(list->list[i].name, name))
                return &list->list[i];
    }

    return NULL;
}

// One uniform value from one program to the other, whatever its type.
static void copyUniform(GLMContext ctx, Program *from, GLint src, Program *to, GLint dst, GLenum type)
{
    GLfloat f[16];
    GLint i[4];
    GLuint u[4];
    GLdouble d[16];
    GLuint b = to->name;

    switch (type)
    {
        case GL_FLOAT:        mglReadUniform(ctx, from, src, f, GL_FLOAT); mglProgramUniform1fv(ctx, b, dst, 1, f); return;
        case GL_FLOAT_VEC2:   mglReadUniform(ctx, from, src, f, GL_FLOAT); mglProgramUniform2fv(ctx, b, dst, 1, f); return;
        case GL_FLOAT_VEC3:   mglReadUniform(ctx, from, src, f, GL_FLOAT); mglProgramUniform3fv(ctx, b, dst, 1, f); return;
        case GL_FLOAT_VEC4:   mglReadUniform(ctx, from, src, f, GL_FLOAT); mglProgramUniform4fv(ctx, b, dst, 1, f); return;
        case GL_INT_VEC2:
        case GL_BOOL_VEC2:    mglReadUniform(ctx, from, src, i, GL_INT); mglProgramUniform2iv(ctx, b, dst, 1, i); return;
        case GL_INT_VEC3:
        case GL_BOOL_VEC3:    mglReadUniform(ctx, from, src, i, GL_INT); mglProgramUniform3iv(ctx, b, dst, 1, i); return;
        case GL_INT_VEC4:
        case GL_BOOL_VEC4:    mglReadUniform(ctx, from, src, i, GL_INT); mglProgramUniform4iv(ctx, b, dst, 1, i); return;
        case GL_UNSIGNED_INT: mglReadUniform(ctx, from, src, u, GL_UNSIGNED_INT); mglProgramUniform1uiv(ctx, b, dst, 1, u); return;
        case GL_UNSIGNED_INT_VEC2: mglReadUniform(ctx, from, src, u, GL_UNSIGNED_INT); mglProgramUniform2uiv(ctx, b, dst, 1, u); return;
        case GL_UNSIGNED_INT_VEC3: mglReadUniform(ctx, from, src, u, GL_UNSIGNED_INT); mglProgramUniform3uiv(ctx, b, dst, 1, u); return;
        case GL_UNSIGNED_INT_VEC4: mglReadUniform(ctx, from, src, u, GL_UNSIGNED_INT); mglProgramUniform4uiv(ctx, b, dst, 1, u); return;
        case GL_DOUBLE:       mglReadUniform(ctx, from, src, d, GL_DOUBLE); mglProgramUniform1dv(ctx, b, dst, 1, d); return;
        case GL_DOUBLE_VEC2:  mglReadUniform(ctx, from, src, d, GL_DOUBLE); mglProgramUniform2dv(ctx, b, dst, 1, d); return;
        case GL_DOUBLE_VEC3:  mglReadUniform(ctx, from, src, d, GL_DOUBLE); mglProgramUniform3dv(ctx, b, dst, 1, d); return;
        case GL_DOUBLE_VEC4:  mglReadUniform(ctx, from, src, d, GL_DOUBLE); mglProgramUniform4dv(ctx, b, dst, 1, d); return;
        case GL_FLOAT_MAT2:   mglReadUniform(ctx, from, src, f, GL_FLOAT); mglProgramUniformMatrix2fv(ctx, b, dst, 1, GL_FALSE, f); return;
        case GL_FLOAT_MAT3:   mglReadUniform(ctx, from, src, f, GL_FLOAT); mglProgramUniformMatrix3fv(ctx, b, dst, 1, GL_FALSE, f); return;
        case GL_FLOAT_MAT4:   mglReadUniform(ctx, from, src, f, GL_FLOAT); mglProgramUniformMatrix4fv(ctx, b, dst, 1, GL_FALSE, f); return;
        case GL_FLOAT_MAT2x3: mglReadUniform(ctx, from, src, f, GL_FLOAT); mglProgramUniformMatrix2x3fv(ctx, b, dst, 1, GL_FALSE, f); return;
        case GL_FLOAT_MAT3x2: mglReadUniform(ctx, from, src, f, GL_FLOAT); mglProgramUniformMatrix3x2fv(ctx, b, dst, 1, GL_FALSE, f); return;
        case GL_FLOAT_MAT2x4: mglReadUniform(ctx, from, src, f, GL_FLOAT); mglProgramUniformMatrix2x4fv(ctx, b, dst, 1, GL_FALSE, f); return;
        case GL_FLOAT_MAT4x2: mglReadUniform(ctx, from, src, f, GL_FLOAT); mglProgramUniformMatrix4x2fv(ctx, b, dst, 1, GL_FALSE, f); return;
        case GL_FLOAT_MAT3x4: mglReadUniform(ctx, from, src, f, GL_FLOAT); mglProgramUniformMatrix3x4fv(ctx, b, dst, 1, GL_FALSE, f); return;
        case GL_FLOAT_MAT4x3: mglReadUniform(ctx, from, src, f, GL_FLOAT); mglProgramUniformMatrix4x3fv(ctx, b, dst, 1, GL_FALSE, f); return;
        case GL_DOUBLE_MAT2:   mglReadUniform(ctx, from, src, d, GL_DOUBLE); mglProgramUniformMatrix2dv(ctx, b, dst, 1, GL_FALSE, d); return;
        case GL_DOUBLE_MAT3:   mglReadUniform(ctx, from, src, d, GL_DOUBLE); mglProgramUniformMatrix3dv(ctx, b, dst, 1, GL_FALSE, d); return;
        case GL_DOUBLE_MAT4:   mglReadUniform(ctx, from, src, d, GL_DOUBLE); mglProgramUniformMatrix4dv(ctx, b, dst, 1, GL_FALSE, d); return;
        case GL_DOUBLE_MAT2x3: mglReadUniform(ctx, from, src, d, GL_DOUBLE); mglProgramUniformMatrix2x3dv(ctx, b, dst, 1, GL_FALSE, d); return;
        case GL_DOUBLE_MAT3x2: mglReadUniform(ctx, from, src, d, GL_DOUBLE); mglProgramUniformMatrix3x2dv(ctx, b, dst, 1, GL_FALSE, d); return;
        case GL_DOUBLE_MAT2x4: mglReadUniform(ctx, from, src, d, GL_DOUBLE); mglProgramUniformMatrix2x4dv(ctx, b, dst, 1, GL_FALSE, d); return;
        case GL_DOUBLE_MAT4x2: mglReadUniform(ctx, from, src, d, GL_DOUBLE); mglProgramUniformMatrix4x2dv(ctx, b, dst, 1, GL_FALSE, d); return;
        case GL_DOUBLE_MAT3x4: mglReadUniform(ctx, from, src, d, GL_DOUBLE); mglProgramUniformMatrix3x4dv(ctx, b, dst, 1, GL_FALSE, d); return;
        case GL_DOUBLE_MAT4x3: mglReadUniform(ctx, from, src, d, GL_DOUBLE); mglProgramUniformMatrix4x3dv(ctx, b, dst, 1, GL_FALSE, d); return;
        case GL_UNSIGNED_INT_ATOMIC_COUNTER: return;
        default:
            // int, bool, and every sampler and image, which hold a unit
            mglReadUniform(ctx, from, src, i, GL_INT);
            mglProgramUniform1iv(ctx, b, dst, 1, i);
            return;
    }
}

// What the application set on one stage of a program, onto a stand-in for it.
// pp is the pipeline the stand-in merges, or NULL when names are the same.
static void copyStage(GLMContext ctx, ProgramPipeline *pp, int s, Program *from, Program *merged)
{
    {
        SpirvResourceList *list = &from->spirv_resources_list[s][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];

        for (GLuint i = 0; i < list->count; i++)
        {
            SpirvResource *r = &list->list[i];
            SpirvResource *to;

            if (r->name == NULL || r->gl_type == 0 || r->location == MGL_NO_LOCATION)
                continue;

            char name[300];

            if (pp)
                stageName(pp, s, r->name, name, sizeof(name));
            else
                snprintf(name, sizeof(name), "%s", r->name);
            to = sameUniform(merged, name);

            if (to == NULL)
                continue;

            for (GLint e = 0; e < (r->array_size > 0 ? r->array_size : 1); e++)
                copyUniform(ctx, from, (GLint)(r->location + e), merged, (GLint)(to->location + e), r->gl_type);
        }

        // texture and image units, element by element
        static const int opaque[] = { SPVC_RESOURCE_TYPE_SAMPLED_IMAGE, SPVC_RESOURCE_TYPE_STORAGE_IMAGE,
                                      SPVC_RESOURCE_TYPE_SEPARATE_IMAGE };

        for (unsigned t = 0; t < sizeof(opaque) / sizeof(opaque[0]); t++)
        {
            SpirvResourceList *src = &from->spirv_resources_list[s][opaque[t]];
            SpirvResourceList *dst = &merged->spirv_resources_list[s][opaque[t]];

            for (GLuint i = 0; i < src->count; i++)
                for (GLuint j = 0; j < dst->count; j++)
                {
                    SpirvResource *a = &src->list[i], *b = &dst->list[j];
                    char name[300];

                    if (!a->name || !b->name)
                        continue;

                    if (pp)
                        stageName(pp, s, a->name, name, sizeof(name));
                    else
                        snprintf(name, sizeof(name), "%s", a->name);
                    if (strcmp(name, b->name))
                        continue;

                    b->tex_unit = a->tex_unit;
                    if (a->element_unit && b->element_unit)
                        for (GLint e = 0; e < a->array_size && e < b->array_size; e++)
                            b->element_unit[e] = a->element_unit[e];
                }
        }

        // the stage's subroutine choices, which a program holding only a
        // geometry stage keeps without any selector of its own to put them in
        if (from->subroutine_values[s] && from->subroutines[s].uniform_count)
        {
            GLuint n = 0;

            for (GLuint u = 0; u < from->subroutines[s].uniform_count; u++)
                n += from->subroutines[s].uniform_array_size[u] ? from->subroutines[s].uniform_array_size[u] : 1;

            mglWriteSubroutineSelectors(ctx, merged, &from->subroutines[s], s, from->subroutine_values[s], n);
        }

        // block bindings, by name, for the blocks this stage uses
        static const GLenum ifaces[2] = { GL_UNIFORM_BLOCK, GL_SHADER_STORAGE_BLOCK };
        static const MglResourceKind kinds[2] = { MGL_RES_UNIFORM_BLOCK, MGL_RES_STORAGE_BLOCK };

        for (int t = 0; t < 2; t++)
            for (GLint b = 0; b < from->resources.count[kinds[t]]; b++)
            {
                MglResource *res = &from->resources.list[kinds[t]][b];
                GLint binding = t == 0 ? mglUniformBlockBindingOf(from, (GLuint)b) : res->binding;
                GLuint idx;

                if (!(res->stages & (1u << s)))
                    continue;

                idx = mglGetProgramResourceIndex(ctx, merged->name, ifaces[t], res->name);

                if (binding < 0 || idx == GL_INVALID_INDEX)
                    continue;

                if (t == 0)
                    mglUniformBlockBinding(ctx, merged->name, idx, (GLuint)binding);
                else
                    mglShaderStorageBlockBinding(ctx, merged->name, idx, (GLuint)binding);
            }
    }
}

// Everything the application set on the stage programs, onto the stand-in.
static void copyStageState(GLMContext ctx, ProgramPipeline *pp, Program *merged)
{
    for (unsigned k = 0; k < sizeof(graphics_stages) / sizeof(graphics_stages[0]); k++)
    {
        int s = graphics_stages[k];
        Program *from = pp->stage_programs[s];

        if (from && from != merged)
            copyStage(ctx, pp, s, from, merged);
    }
}

void mglCopyProgramState(GLMContext ctx, Program *from, Program *to)
{
    for (unsigned k = 0; k < sizeof(graphics_stages) / sizeof(graphics_stages[0]); k++)
        copyStage(ctx, NULL, graphics_stages[k], from, to);
}

// The program a draw with this pipeline runs, or NULL when there is none.
static Program *pipelineProgram(GLMContext ctx, ProgramPipeline *pp)
{
    Program *only = NULL;
    bool one = true;

    for (unsigned i = 0; i < sizeof(graphics_stages) / sizeof(graphics_stages[0]); i++)
    {
        Program *p = pp->stage_programs[graphics_stages[i]];

        if (p == NULL)
            continue;

        if (only && p != only)
            one = false;

        only = p;
    }

    if (only == NULL)
        return NULL;

    // one program for every stage is simply that program
    if (one)
        return only->executable ? only : NULL;

    bool fresh = pp->merged != NULL;

    for (unsigned i = 0; fresh && i < sizeof(graphics_stages) / sizeof(graphics_stages[0]); i++)
    {
        int s = graphics_stages[i];
        GLuint serial = pp->stage_programs[s] ? pp->stage_programs[s]->link_serial : 0;

        if (pp->merged_from[s] != serial)
            fresh = false;
    }

    if (!fresh)
    {
        mglDropPipelineProgram(ctx, pp);
        pp->merged = linkMerged(ctx, pp);

        for (unsigned i = 0; i < sizeof(graphics_stages) / sizeof(graphics_stages[0]); i++)
        {
            int s = graphics_stages[i];

            pp->merged_from[s] = pp->stage_programs[s] ? pp->stage_programs[s]->link_serial : 0;
        }
    }

    // its state is written through its name, which only this finds it by
    if (pp->merged)
    {
        Program *was = ctx->pipeline_in_hand;

        ctx->pipeline_in_hand = pp->merged;
        copyStageState(ctx, pp, pp->merged);
        ctx->pipeline_in_hand = was;
    }

    return pp->merged;
}

bool mglPipelineLinks(GLMContext ctx, ProgramPipeline *pp)
{
    return pipelineProgram(ctx, pp) != NULL;
}

enum { RUN, RUN_SWAPPED, SKIP };

// Puts the pipeline's program in place for one draw. RUN_SWAPPED means leave()
// has to follow the draw; SKIP means there is nothing GL would draw with.
static int enter(GLMContext ctx, bool compute)
{
    ProgramPipeline *pp = STATE(program_pipeline);
    Program *p;

    if (STATE(program) || pp == NULL)
        return RUN;

    // a pipeline GL would not validate is an error to draw with, except that
    // one with nothing in it just draws nothing
    const char *problem = mglPipelineProblem(pp);

    if (problem && strcmp(problem, "no stage has a program"))
    {
        STATE(error) = GL_INVALID_OPERATION;
        return SKIP;
    }

    // later stages with no vertex stage to feed them are an error
    if (!compute && pp->stage_programs[_VERTEX_SHADER] == NULL &&
        (pp->stage_programs[_GEOMETRY_SHADER] || pp->stage_programs[_TESS_CONTROL_SHADER] ||
         pp->stage_programs[_TESS_EVALUATION_SHADER]))
    {
        STATE(error) = GL_INVALID_OPERATION;
        return SKIP;
    }

    // GL leaves a draw without a vertex stage undefined, but raising an error
    // for it is not allowed. One without a fragment stage still runs the
    // stages it has; only what reaches the framebuffer is undefined.
    if (!compute && pp->stage_programs[_VERTEX_SHADER] == NULL)
        return SKIP;

    GLenum err = STATE(error);

    ctx->error_suppress++;
    p = compute ? pp->stage_programs[_COMPUTE_SHADER] : pipelineProgram(ctx, pp);
    ctx->error_suppress--;
    STATE(error) = err;

    if (p == NULL || !p->executable)
    {
        // stages that will not link together, a control stage with no
        // evaluation stage say, make a pipeline GL refuses to draw with
        if (!compute)
            STATE(error) = GL_INVALID_OPERATION;

        return compute ? RUN : SKIP;
    }

    STATE(program) = p;
    STATE(dirty_bits) |= DIRTY_PROGRAM;

    // the draw finds the merged program by its name too
    if (p == pp->merged)
        ctx->pipeline_in_hand = p;

    return RUN_SWAPPED;
}

static void leave(GLMContext ctx)
{
    STATE(program) = NULL;
    STATE(dirty_bits) |= DIRTY_PROGRAM;
    ctx->pipeline_in_hand = NULL;
}

#define WRAP(fn, params, args, compute)               \
    void fn params;                                   \
    static void pipe_##fn params                      \
    {                                                 \
        int how = enter(ctx, compute);                \
        if (how == SKIP)                              \
            return;                                   \
        MglWideDraw wide;                             \
        MglCullDraw cull = { NULL };                  \
        mglWideLinesEnter(ctx, (compute) ? 0 : DRAW_MODE, &wide); \
        if (!(compute))                               \
            mglCullTwinEnter(ctx, DRAW_MODE, &cull);  \
        fn args;                                      \
        mglCullTwinLeave(ctx, &cull);                 \
        mglWideLinesLeave(ctx, &wide);                \
        if (how == RUN_SWAPPED)                       \
            leave(ctx);                               \
    }

// every draw entry names its primitive mode "mode"; compute has none
#define DRAW_MODE mode

WRAP(mglDrawArrays, (GLMContext ctx, GLenum mode, GLint first, GLsizei count), (ctx, mode, first, count), false)
WRAP(mglDrawElements, (GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices), (ctx, mode, count, type, indices), false)
WRAP(mglDrawRangeElements, (GLMContext ctx, GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const void *indices), (ctx, mode, start, end, count, type, indices), false)
WRAP(mglMultiDrawArrays, (GLMContext ctx, GLenum mode, const GLint *first, const GLsizei *count, GLsizei drawcount), (ctx, mode, first, count, drawcount), false)
WRAP(mglMultiDrawElements, (GLMContext ctx, GLenum mode, const GLsizei *count, GLenum type, const void *const*indices, GLsizei drawcount), (ctx, mode, count, type, indices, drawcount), false)
WRAP(mglDrawArraysInstanced, (GLMContext ctx, GLenum mode, GLint first, GLsizei count, GLsizei instancecount), (ctx, mode, first, count, instancecount), false)
WRAP(mglDrawElementsInstanced, (GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount), (ctx, mode, count, type, indices, instancecount), false)
WRAP(mglDrawElementsBaseVertex, (GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLint basevertex), (ctx, mode, count, type, indices, basevertex), false)
WRAP(mglDrawRangeElementsBaseVertex, (GLMContext ctx, GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const void *indices, GLint basevertex), (ctx, mode, start, end, count, type, indices, basevertex), false)
WRAP(mglDrawElementsInstancedBaseVertex, (GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLint basevertex), (ctx, mode, count, type, indices, instancecount, basevertex), false)
WRAP(mglMultiDrawElementsBaseVertex, (GLMContext ctx, GLenum mode, const GLsizei *count, GLenum type, const void *const*indices, GLsizei drawcount, const GLint *basevertex), (ctx, mode, count, type, indices, drawcount, basevertex), false)
WRAP(mglDrawArraysIndirect, (GLMContext ctx, GLenum mode, const void *indirect), (ctx, mode, indirect), false)
WRAP(mglDrawElementsIndirect, (GLMContext ctx, GLenum mode, GLenum type, const void *indirect), (ctx, mode, type, indirect), false)
WRAP(mglDrawTransformFeedback, (GLMContext ctx, GLenum mode, GLuint id), (ctx, mode, id), false)
WRAP(mglDrawTransformFeedbackStream, (GLMContext ctx, GLenum mode, GLuint id, GLuint stream), (ctx, mode, id, stream), false)
WRAP(mglDrawArraysInstancedBaseInstance, (GLMContext ctx, GLenum mode, GLint first, GLsizei count, GLsizei instancecount, GLuint baseinstance), (ctx, mode, first, count, instancecount, baseinstance), false)
WRAP(mglDrawElementsInstancedBaseInstance, (GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLuint baseinstance), (ctx, mode, count, type, indices, instancecount, baseinstance), false)
WRAP(mglDrawElementsInstancedBaseVertexBaseInstance, (GLMContext ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLint basevertex, GLuint baseinstance), (ctx, mode, count, type, indices, instancecount, basevertex, baseinstance), false)
WRAP(mglDrawTransformFeedbackInstanced, (GLMContext ctx, GLenum mode, GLuint id, GLsizei instancecount), (ctx, mode, id, instancecount), false)
WRAP(mglDrawTransformFeedbackStreamInstanced, (GLMContext ctx, GLenum mode, GLuint id, GLuint stream, GLsizei instancecount), (ctx, mode, id, stream, instancecount), false)
WRAP(mglMultiDrawArraysIndirect, (GLMContext ctx, GLenum mode, const void *indirect, GLsizei drawcount, GLsizei stride), (ctx, mode, indirect, drawcount, stride), false)
WRAP(mglMultiDrawElementsIndirect, (GLMContext ctx, GLenum mode, GLenum type, const void *indirect, GLsizei drawcount, GLsizei stride), (ctx, mode, type, indirect, drawcount, stride), false)
WRAP(mglMultiDrawArraysIndirectCount, (GLMContext ctx, GLenum mode, const void *indirect, GLintptr drawcount, GLsizei maxdrawcount, GLsizei stride), (ctx, mode, indirect, drawcount, maxdrawcount, stride), false)
WRAP(mglMultiDrawElementsIndirectCount, (GLMContext ctx, GLenum mode, GLenum type, const void *indirect, GLintptr drawcount, GLsizei maxdrawcount, GLsizei stride), (ctx, mode, type, indirect, drawcount, maxdrawcount, stride), false)
#undef DRAW_MODE
#define DRAW_MODE 0
WRAP(mglDispatchCompute, (GLMContext ctx, GLuint num_groups_x, GLuint num_groups_y, GLuint num_groups_z), (ctx, num_groups_x, num_groups_y, num_groups_z), true)
WRAP(mglDispatchComputeIndirect, (GLMContext ctx, GLintptr indirect), (ctx, indirect), true)

// Points the draw and dispatch entries at the pipeline-aware versions. Runs
// after the dispatch table is filled in; an entry this API does not have stays
// empty.
#endif

void mglWrapPipelineDraws(GLMContext ctx)
{
#ifdef MGL_GL_CORE
#define SWAP(field, fn) if (ctx->dispatch.field == fn) ctx->dispatch.field = pipe_##fn

    SWAP(draw_arrays, mglDrawArrays);
    SWAP(draw_elements, mglDrawElements);
    SWAP(draw_range_elements, mglDrawRangeElements);
    SWAP(multi_draw_arrays, mglMultiDrawArrays);
    SWAP(multi_draw_elements, mglMultiDrawElements);
    SWAP(draw_arrays_instanced, mglDrawArraysInstanced);
    SWAP(draw_elements_instanced, mglDrawElementsInstanced);
    SWAP(draw_elements_base_vertex, mglDrawElementsBaseVertex);
    SWAP(draw_range_elements_base_vertex, mglDrawRangeElementsBaseVertex);
    SWAP(draw_elements_instanced_base_vertex, mglDrawElementsInstancedBaseVertex);
    SWAP(multi_draw_elements_base_vertex, mglMultiDrawElementsBaseVertex);
    SWAP(draw_arrays_indirect, mglDrawArraysIndirect);
    SWAP(draw_elements_indirect, mglDrawElementsIndirect);
    SWAP(draw_transform_feedback, mglDrawTransformFeedback);
    SWAP(draw_transform_feedback_stream, mglDrawTransformFeedbackStream);
    SWAP(draw_arrays_instanced_base_instance, mglDrawArraysInstancedBaseInstance);
    SWAP(draw_elements_instanced_base_instance, mglDrawElementsInstancedBaseInstance);
    SWAP(draw_elements_instanced_base_vertex_base_instance, mglDrawElementsInstancedBaseVertexBaseInstance);
    SWAP(draw_transform_feedback_instanced, mglDrawTransformFeedbackInstanced);
    SWAP(draw_transform_feedback_stream_instanced, mglDrawTransformFeedbackStreamInstanced);
    SWAP(multi_draw_arrays_indirect, mglMultiDrawArraysIndirect);
    SWAP(multi_draw_elements_indirect, mglMultiDrawElementsIndirect);
    SWAP(multi_draw_arrays_indirect_count, mglMultiDrawArraysIndirectCount);
    SWAP(multi_draw_elements_indirect_count, mglMultiDrawElementsIndirectCount);
    SWAP(dispatch_compute, mglDispatchCompute);
    SWAP(dispatch_compute_indirect, mglDispatchComputeIndirect);

#undef SWAP
#else
    (void)ctx;
#endif
}

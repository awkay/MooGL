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
 * wide_lines.c
 * MGL
 *
 * Metal draws lines one pixel wide. In a compatibility context a line drawn
 * wider, or a triangle drawn as lines with glPolygonMode, runs on a copy of
 * its program with a geometry stage added, which turns each line into the
 * quad GL says it covers.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "glm_context.h"
#include "compat.h"
#include "mgl_log.h"

GLuint mglCreateProgram(GLMContext ctx);
void mglDeleteProgram(GLMContext ctx, GLuint program);
void mglLinkProgram(GLMContext ctx, GLuint program);
void mglTransformFeedbackVaryings(GLMContext ctx, GLuint program, GLsizei count, const GLchar *const*varyings,
                                  GLenum bufferMode);
void mglAttachShader(GLMContext ctx, GLuint program, GLuint shader);
GLuint mglCreateShader(GLMContext ctx, GLenum type);
void mglDeleteShader(GLMContext ctx, GLuint shader);
void mglShaderSource(GLMContext ctx, GLuint shader, GLsizei count, const GLchar *const*string, const GLint *length);
void mglCompileShader(GLMContext ctx, GLuint shader);
void mglBindAttribLocation(GLMContext ctx, GLuint program, GLuint index, const GLchar *name);
void mglBindFragDataLocationIndexed(GLMContext ctx, GLuint program, GLuint colorNumber, GLuint index, const GLchar *name);
GLint mglGetUniformLocation(GLMContext ctx, GLuint program, const GLchar *name);
void mglProgramUniform4fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value);
void mglProgramUniform1i(GLMContext ctx, GLuint program, GLint location, GLint v0);
void mglEnable(GLMContext ctx, GLenum cap);
void mglDisable(GLMContext ctx, GLenum cap);
void mglFrontFace(GLMContext ctx, GLenum mode);
void mglPolygonMode(GLMContext ctx, GLenum face, GLenum mode);
extern Program *findProgram(GLMContext ctx, GLuint program);
extern Shader *findShader(GLMContext ctx, GLuint shader);
void mglFreeProgram(GLMContext ctx, Program *ptr);
void programUniformWrite(GLMContext ctx, Program *pptr, GLint location, const void *ptr, GLsizei size);

#define MGL_MAX_LINE_WIDTH 16.0f

static void addShader(GLMContext ctx, GLuint prog, GLenum type, const char *src, GLuint *made)
{
    *made = mglCreateShader(ctx, type);
    mglShaderSource(ctx, *made, 1, &src, NULL);
    mglCompileShader(ctx, *made);
    mglAttachShader(ctx, prog, *made);
}

// A twin is MGL's own: once linked it leaves the share group's tables, so no
// application call finds it and the name it borrowed for the link is free
// again. The same for the shaders MGL compiled for it, which stay attached.
static void hideTwin(GLMContext ctx, Program *twin)
{
    if (findProgram(ctx, twin->name) == twin)
        deleteHashElement(&SHARED(program_table), twin->name);

    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
        for (int k = -1; k < MGL_STAGE_EXTRA_UNITS; k++)
        {
            Shader *sh = k < 0 ? twin->shader_slots[s] : twin->also_attached[s][k];

            // the application's own are left where they are
            if (sh && sh->delete_status && sh->refcount == 1 && findShader(ctx, sh->name) == sh)
            {
                // shaders take their names from the programs' table
                deleteHashElement(&SHARED(shader_table), sh->name);
                releaseHashName(&SHARED(program_table), sh->name);
            }
        }
}

static Program *makeTwin(GLMContext ctx, Program *p, char *gs);

// The program again with the geometry stage gs, which the twin takes; NULL
// when it will not link. Shared with cull_distance.c. The share group's lock
// is held from the twin's first name to its last, so no other context sees
// the names it borrows on the way.
Program *mglMakeGeometryTwin(GLMContext ctx, Program *p, char *gs)
{
    MGLShareGroup *g = ctx->state.share;
    Program *twin;

    if (gs == NULL)
        return NULL;

    if (g)
        pthread_mutex_lock(&g->lock);
    twin = makeTwin(ctx, p, gs);
    if (g)
        pthread_mutex_unlock(&g->lock);

    return twin;
}

static Program *makeTwin(GLMContext ctx, Program *p, char *gs)
{
    GLuint name, shaders[2][1 + MGL_STAGE_EXTRA_UNITS] = { { 0 } };
    Program *twin;

    name = mglCreateProgram(ctx);
    twin = findProgram(ctx, name);

    if (twin == NULL)
    {
        free(gs);
        return NULL;
    }

    // its inputs and outputs share names, so only the link's rewrite can take it
    twin->wide_line_gs = gs;

    // what each stage was linked from, every shader of it, compiled into
    // shaders of the twin's own: the application's may have changed or gone
    static const int stages[2] = { _VERTEX_SHADER, _FRAGMENT_SHADER };

    for (int i = 0; i < 2; i++)
    {
        int s = stages[i];
        GLenum type = s == _VERTEX_SHADER ? GL_VERTEX_SHADER : GL_FRAGMENT_SHADER;

        if (p->stage_src[s] == NULL)
            continue;

        for (int k = 0; k < 1 + MGL_STAGE_EXTRA_UNITS; k++)
        {
            const char *src = k == 0 ? p->stage_src[s] : p->unit_src[s][k - 1];

            if (src == NULL)
                break;

            // the layer and viewport a vertex stage picks reach the geometry stage
            char *routed = s == _VERTEX_SHADER ? mglTwinVertexSource(src) : NULL;

            addShader(ctx, name, type, routed ? routed : src, &shaders[i][k]);
            free(routed);
        }
    }

    // the same attribute and output locations, wherever they came from
    SpirvResourceList *in = &p->spirv_resources_list[_VERTEX_SHADER][SPVC_RESOURCE_TYPE_STAGE_INPUT];
    SpirvResourceList *out = &p->spirv_resources_list[_FRAGMENT_SHADER][SPVC_RESOURCE_TYPE_STAGE_OUTPUT];

    for (GLuint i = 0; i < in->count; i++)
    {
        const char *n = in->list[i].name;
        GLint loc = n ? mglAttribLocationOf(p, n) : -1;

        if (loc >= 0)
            mglBindAttribLocation(ctx, name, (GLuint)loc, n);
    }

    for (GLuint i = 0; i < out->count; i++)
    {
        const char *n = out->list[i].name;
        GLint loc = n ? mglFragDataLocationOf(p, n) : -1;

        if (loc >= 0)
            mglBindFragDataLocationIndexed(ctx, name, (GLuint)loc, (GLuint)mglFragDataIndexOf(p, n), n);
    }

    // what it records, should feedback be on
    if (p->linked_xfb_count > 0)
        mglTransformFeedbackVaryings(ctx, name, p->linked_xfb_count,
                                     (const GLchar *const *)p->linked_xfb_varyings, p->linked_xfb_mode);

    mglLinkProgram(ctx, name);

    for (int i = 0; i < 2; i++)
        for (int k = 0; k < 1 + MGL_STAGE_EXTRA_UNITS; k++)
            if (shaders[i][k])
                mglDeleteShader(ctx, shaders[i][k]);

    hideTwin(ctx, twin);

    if (twin->link_status != GL_TRUE)
    {
        MGL_DEBUG("program %u did not link with a geometry stage MGL made:\n%s\n", p->name,
                  twin->log ? twin->log : "");
        mglFreeProgram(ctx, twin);
        return NULL;
    }

    return twin;
}

void mglDropGeometryTwin(GLMContext ctx, Program **twin, GLuint *serial)
{
    // never in a table, so never found by name
    if (*twin)
        mglFreeProgram(ctx, *twin);

    *twin = NULL;
    *serial = 0;
}

// Where ctx keeps its twin of p of this kind, and the serial of the link it
// was made from; NULL when out of memory. The set is ctx's alone, so only
// adding one to the program's list takes the share group's lock, and a set
// is never taken off the list while the program lives: a context that goes
// leaves its set empty, for the next context to take.
Program **mglTwinSlot(GLMContext ctx, Program *p, int kind, GLuint **serial)
{
    MglTwinSet *set;

    for (set = __atomic_load_n(&p->twins, __ATOMIC_ACQUIRE); set; set = set->next)
        if (__atomic_load_n(&set->ctx, __ATOMIC_ACQUIRE) == ctx)
            break;

    if (set == NULL)
    {
        MGLShareGroup *g = ctx->state.share;

        if (g)
            pthread_mutex_lock(&g->lock);

        for (set = p->twins; set; set = set->next)
            if (__atomic_load_n(&set->ctx, __ATOMIC_ACQUIRE) == NULL)
            {
                __atomic_store_n(&set->ctx, ctx, __ATOMIC_RELEASE);
                break;
            }

        if (set == NULL && (set = (MglTwinSet *)calloc(1, sizeof(MglTwinSet))) != NULL)
        {
            set->ctx = ctx;
            set->next = p->twins;
            __atomic_store_n(&p->twins, set, __ATOMIC_RELEASE);
        }

        if (g)
            pthread_mutex_unlock(&g->lock);

        if (set == NULL)
            return NULL;
    }

    *serial = &set->serial[kind];
    return &set->twin[kind];
}

static void emptyTwinSet(GLMContext ctx, MglTwinSet *set)
{
    for (int k = 0; k < MGL_TWIN_KINDS; k++)
        mglDropGeometryTwin(ctx, &set->twin[k], &set->serial[k]);
}

// The program is being freed, so no context is drawing with it
void mglDropTwins(GLMContext ctx, Program *p)
{
    MglTwinSet *set = p->twins;

    while (set)
    {
        MglTwinSet *next = set->next;

        emptyTwinSet(ctx, set);
        free(set);
        set = next;
    }

    p->twins = NULL;
}

// ctx is going: its twins go with it, from every program of the share group
void mglDropContextTwins(GLMContext ctx)
{
    MGLShareGroup *g = ctx->state.share;

    if (g == NULL)
        return;

    pthread_mutex_lock(&g->lock);

    for (size_t k = 0; k < g->program_table.size; k++)
    {
        Program *p = (Program *)g->program_table.keys[k].data;

        for (MglTwinSet *set = p ? p->twins : NULL; set; set = set->next)
            if (set->ctx == ctx)
            {
                emptyTwinSet(ctx, set);
                __atomic_store_n(&set->ctx, NULL, __ATOMIC_RELEASE);
            }
    }

    pthread_mutex_unlock(&g->lock);
}

void mglWideLinesEnter(GLMContext ctx, GLenum mode, MglWideDraw *wd)
{
    wd->was = NULL;

#ifdef MGL_COMPAT_CONTEXTS
    Program *p = STATE(program);
    TransformFeedback *tf = STATE(transform_feedback);
    float width = fminf(roundf(STATE_VAR(line_width)), MGL_MAX_LINE_WIDTH);

    if (ctx->compat == NULL)
        return;

    GLintptr hide_at = 0;
    Buffer *hide = mglCompatEdgeMasks(ctx, &hide_at);
    bool lines = mode == GL_LINES || mode == GL_LINE_STRIP || mode == GL_LINE_LOOP;
    bool triangles = (mode == GL_TRIANGLES || mode == GL_TRIANGLE_STRIP || mode == GL_TRIANGLE_FAN) &&
                     STATE_VAR(polygon_mode) == GL_LINE;

    // a wireframe with edges left out goes this way even 1 pixel wide
    if (!(lines && width > 1.0f) && !(triangles && (width > 1.0f || hide)))
        return;

    // a stage of its own already decides what is drawn, and feedback records lines
    if (p == NULL || !p->executable || p->stage_src[_VERTEX_SHADER] == NULL || mglProgramHasGeometry(p) ||
        p->tess.active || mglProgramIsMesh(p) || (tf && tf->active))
        return;

    GLenum err = STATE(error);

    ctx->error_suppress++;

    GLuint *serial;
    Program **slot = mglTwinSlot(ctx, p, triangles ? MGL_TWIN_WIDE_TRI : MGL_TWIN_WIDE, &serial);

    if (slot && *serial != p->link_serial)
    {
        char *gs = mglWideLineGeometry(p->stage_pp_src[_VERTEX_SHADER] ? p->stage_pp_src[_VERTEX_SHADER]
                                                                        : p->stage_src[_VERTEX_SHADER],
                                       triangles);

        mglDropGeometryTwin(ctx, slot, serial);
        *slot = gs ? mglMakeGeometryTwin(ctx, p, gs) : NULL;
        *serial = p->link_serial;
    }

    Program *twin = slot ? *slot : NULL;

    if (twin)
    {
        ViewportRect *vp = &STATE(viewport[0]);
        GLfloat line[4] = { vp->w > 0 ? vp->w : 1, vp->h > 0 ? vp->h : 1, width,
                            STATE_VAR(front_face) == GL_CW ? 1.0f : 0.0f };

        // until the draw is done, the twin's name finds the twin
        wd->in_hand = ctx->twin_in_hand;
        ctx->twin_in_hand = twin;
        mglCopyProgramState(ctx, p, twin);
        mglCompatWriteBuiltins(ctx, twin);
        ctx->uniform_setter = 0;
        programUniformWrite(ctx, twin, mglFindUniformByName(twin, "mglWideLine"), line, sizeof line);

        if (triangles)
        {
            BufferBaseTarget *binding = &STATE(buffer_base[_SHADER_STORAGE_BUFFER]).buffers[MGL_WIDE_HIDE_BINDING];
            // with no masks the buffer is not read, but one is bound all the same
            Buffer *bound = hide ? hide : mglCompatStreamBuffer(ctx);

            mglWriteProgramUniform(ctx, twin, mglFindUniformByName(twin, "mglWideMasked"), hide ? 1 : 0);
            wd->hide = *binding;
            *binding = (BufferBaseTarget){ .buffer = bound ? bound->name : 0, .offset = hide ? hide_at : 0,
                                        .size = bound ? bound->size - (hide ? hide_at : 0) : 0, .buf = bound };
            STATE(dirty_bits) |= DIRTY_BUFFER | DIRTY_BUFFER_BASE_STATE;
        }

        // Lines are never culled and face the front. A triangle's edges are
        // wound as it faces, against a front face of counter-clockwise.
        wd->was = p;
        wd->cull = STATE(caps.cull_face);
        wd->offset_fill = STATE(caps.polygon_offset_fill);
        wd->front_face = STATE_VAR(front_face);
        wd->polygon_mode = STATE_VAR(polygon_mode);
        wd->triangles = triangles;

        if (lines)
            mglDisable(ctx, GL_CULL_FACE);
        (STATE(caps.polygon_offset_line) ? mglEnable : mglDisable)(ctx, GL_POLYGON_OFFSET_FILL);
        mglFrontFace(ctx, GL_CCW);
        mglPolygonMode(ctx, GL_FRONT_AND_BACK, GL_FILL);

        STATE(program) = twin;
        STATE(dirty_bits) |= DIRTY_PROGRAM;
    }

    ctx->error_suppress--;
    STATE(error) = err;
#else
    (void)mode;
#endif
}

void mglWideLinesLeave(GLMContext ctx, MglWideDraw *wd)
{
    if (wd->was == NULL)
        return;

    GLenum err = STATE(error);

    STATE(program) = wd->was;
    STATE(dirty_bits) |= DIRTY_PROGRAM;
    ctx->twin_in_hand = wd->in_hand;

    if (wd->triangles)
    {
        STATE(buffer_base[_SHADER_STORAGE_BUFFER]).buffers[MGL_WIDE_HIDE_BINDING] = wd->hide;
        STATE(dirty_bits) |= DIRTY_BUFFER | DIRTY_BUFFER_BASE_STATE;
    }

    (wd->cull ? mglEnable : mglDisable)(ctx, GL_CULL_FACE);
    (wd->offset_fill ? mglEnable : mglDisable)(ctx, GL_POLYGON_OFFSET_FILL);
    mglFrontFace(ctx, wd->front_face);
    mglPolygonMode(ctx, GL_FRONT_AND_BACK, wd->polygon_mode);

    STATE(error) = err;
}

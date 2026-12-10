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
 * cull_distance.c
 * MGL
 *
 * gl_CullDistance throws away a whole primitive when every one of its vertices
 * agrees. Metal clips, it does not cull. A geometry stage is where MGL already
 * applies the distances: its compute pass drops a culled primitive before the
 * draw. So a program whose vertex stage writes them draws through a copy of
 * itself with a pass-through geometry stage added, made at its first culled
 * draw of each primitive class.
 *
 * Through that path the vertex stage runs once per vertex the draw names, per
 * instance, and its outputs are what is drawn; restarts, instances, base
 * instances and divisors are the geometry path's to handle.
 */

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "glm_context.h"
#include "compat.h"
#include "mgl_log.h"

static bool identChar(char c)
{
    return isalnum((unsigned char)c) || c == '_';
}

static bool wordAt(const char *src, size_t at, const char *word)
{
    size_t n = strlen(word);

    if (strncmp(src + at, word, n))
        return false;

    if (at > 0 && identChar(src[at - 1]))
        return false;

    return !identChar(src[at + n]);
}

static size_t skipSpace(const char *s, size_t i)
{
    while (s[i] && isspace((unsigned char)s[i]))
        i++;

    return i;
}

// Is this mention of the array its declaration, as in "out float gl_Cull..."?
static bool isDeclaration(const char *src, size_t at)
{
    size_t i = at;

    while (i > 0 && isspace((unsigned char)src[i - 1]))
        i--;

    return i >= 5 && !strncmp(src + i - 5, "float", 5);
}

// How many cull distances the shader uses: the size it redeclared the array
// with, or one past the highest constant index it writes.

GLint mglCullDistanceSize(const char *src)
{
    GLint declared = 0;
    GLint by_index = 0;
    bool mentioned = false;
    bool dynamic = false;

    if (src == NULL)
        return 0;

    for (size_t i = 0; src[i]; i++)
    {
        if (!wordAt(src, i, "gl_CullDistance"))
            continue;

        mentioned = true;

        size_t k = skipSpace(src, i + strlen("gl_CullDistance"));

        if (src[k] != '[')
            continue;

        k = skipSpace(src, k + 1);

        if (!isdigit((unsigned char)src[k]))
        {
            dynamic = true;
            continue;
        }

        GLint n = atoi(src + k);

        if (isDeclaration(src, i))
        {
            if (n > declared)
                declared = n;
        }
        else if (n + 1 > by_index)
        {
            by_index = n + 1;
        }
    }

    GLint best = declared ? declared : by_index;

    // a dynamic index says nothing about the size, so the array has to be
    // whatever the shader declared, or the whole thing
    if (best == 0 && (dynamic || mentioned))
        best = MAX_CLIP_DISTANCES;

    if (best > MAX_CLIP_DISTANCES)
        best = MAX_CLIP_DISTANCES;

    return best;
}

// The geometry stage's input for a draw mode, as mglCullGeometry numbers it;
// -1 for one no vertex stage alone may draw
static int inputFor(GLenum mode)
{
    switch (mode)
    {
        case GL_POINTS:                                         return 0;
        case GL_LINES: case GL_LINE_STRIP: case GL_LINE_LOOP:   return 1;
        case GL_TRIANGLES: case GL_TRIANGLE_STRIP: case GL_TRIANGLE_FAN: return 2;
        case GL_LINES_ADJACENCY: case GL_LINE_STRIP_ADJACENCY:  return 3;
        case GL_TRIANGLES_ADJACENCY: case GL_TRIANGLE_STRIP_ADJACENCY: return 4;
        default:                                                return -1;
    }
}

void mglCullTwinEnter(GLMContext ctx, GLenum mode, MglCullDraw *cd)
{
    Program *p = STATE(program);
    int input = inputFor(mode);

    cd->was = NULL;

    if (!mglProgramCulls(p) || !p->executable || p->stage_src[_VERTEX_SHADER] == NULL || input < 0)
        return;

    GLenum err = STATE(error);

    ctx->error_suppress++;

    GLuint *serial;
    Program **slot = mglTwinSlot(ctx, p, MGL_TWIN_CULL + input, &serial);

    if (slot && *serial != p->link_serial)
    {
        // what the stages declare once the preprocessor has had them
        const char *vs = p->stage_pp_src[_VERTEX_SHADER] ? p->stage_pp_src[_VERTEX_SHADER]
                                                          : p->stage_src[_VERTEX_SHADER];
        const char *fs = p->stage_pp_src[_FRAGMENT_SHADER] ? p->stage_pp_src[_FRAGMENT_SHADER]
                                                            : p->stage_src[_FRAGMENT_SHADER];
        char *gs = mglCullGeometry(vs, input, fs && strstr(fs, "gl_PrimitiveID"));

        mglDropGeometryTwin(ctx, slot, serial);
        *slot = gs ? mglMakeGeometryTwin(ctx, p, gs) : NULL;
        *serial = p->link_serial;

        if (*slot == NULL)
            MGL_ERR("MGL Error: program %u's cull distances could not be applied; it draws unculled\n", p->name);
    }

    Program *twin = slot ? *slot : NULL;

    if (twin)
    {
        // until the draw is done, the twin's name finds the twin
        cd->in_hand = ctx->twin_in_hand;
        ctx->twin_in_hand = twin;
        mglCopyProgramState(ctx, p, twin);
#ifdef MGL_COMPAT_CONTEXTS
        if (ctx->compat)
            mglCompatWriteBuiltins(ctx, twin);
#endif
        cd->was = p;
        STATE(program) = twin;
        STATE(dirty_bits) |= DIRTY_PROGRAM;
    }

    ctx->error_suppress--;
    STATE(error) = err;
}

void mglCullTwinLeave(GLMContext ctx, MglCullDraw *cd)
{
    if (cd->was == NULL)
        return;

    STATE(program) = cd->was;
    STATE(dirty_bits) |= DIRTY_PROGRAM;
    ctx->twin_in_hand = cd->in_hand;
    cd->was = NULL;
}



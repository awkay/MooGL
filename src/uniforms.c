/*
 * Copyright (C) Michael Larson on on 1/6/25.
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
 * uniforms.c
 * MGL
 *
 */

#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <pthread.h>
#include "spirv_cross_c.h"

#include "shaders.h"
#include "programs.h"
#include "buffers.h"
#include "glm_context.h"
#include "mgl_log.h"


#pragma mark uniforms

static int opaqueCount(Program *ptr);
static SpirvResource *opaqueAt(Program *ptr, GLuint index);
// "u[0]" and "u" name the same uniform
static bool mglUniformBaseNameIs(const char *stored, const char *base)
{
    size_t sl;

    if (!stored || !base)
        return false;

    sl = strlen(stored);

    if (sl >= 3 && !strcmp(stored + sl - 3, "[0]"))
        sl -= 3;

    return sl == strlen(base) && !strncmp(stored, base, sl);
}



// The element "[i][j]..." names in an array of arrays, counted with the last
// subscript fastest; -1 when the text is not subscripts or one is out of range
GLint mglArrayOfArraysElement(const char *subs, const GLint *dims, GLint dim_count)
{
    GLint flat = 0;
    GLint d = 0;

    while (*subs == '[' && d < dim_count)
    {
        char *end;
        long v = strtol(subs + 1, &end, 10);

        if (end == subs + 1 || *end != ']' || v < 0 || v >= dims[d])
            return -1;

        flat = flat * dims[d] + (GLint)v;
        subs = end + 1;
        d++;
    }

    if (*subs != 0)
        return -1;

    // subscripts left off name the first element of what is left
    for (; d < dim_count; d++)
        flat *= dims[d];

    return flat;
}

GLint mglUniformLocationOf(Program *ptr, const GLchar *name);

GLint  mglGetUniformLocation(GLMContext ctx, GLuint program, const GLchar *name)
{
    if (isProgram(ctx, program) == GL_FALSE)
    {
        ERROR_RETURN_VALUE(mglProgramNameError(ctx, program), -1);

        return -1;
    }

    Program *ptr;

    ptr = getProgram(ctx, program);

    // this used to assert on the name and then dereference the pointer
    ERROR_CHECK_RETURN_VALUE(ptr, GL_INVALID_OPERATION, -1);

    // a link that failed assigns no locations (GL 4.6 7.3.1), even while an
    // executable from before runs on where it is in use
    if (ptr->link_status != GL_TRUE)
    {
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, -1);

        return -1;
    }

    return mglUniformLocationOf(ptr, name);
}

// A uniform's location in the executable the program runs: after a failed
// relink, the one it kept. For MGL's own copies of a program's state, which
// a failed link does not take from it (GL 4.6 7.3); glGetUniformLocation
// refuses then.
GLint mglUniformLocationOf(Program *ptr, const GLchar *name)
{

    {
        // "u[3]" names the fourth element of an array uniform, whose location
        // is the array's plus three
        char base[256];
        GLint element = 0;
        size_t len = strlen(name);
        const char *open = (len && name[len - 1] == ']') ? strrchr(name, '[') : NULL;

        snprintf(base, sizeof base, "%s", name);

        if (open && open != name)
        {
            element = (GLint)strtol(open + 1, NULL, 10);
            snprintf(base, sizeof base, "%.*s", (int)(open - name), name);
        }

        for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
        {
            SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];

            for (GLuint i = 0; i < list->count; i++)
            {
                SpirvResource *r = &list->list[i];
                GLint n;

                // a struct is not a uniform; only the leaves inside it are,
                // and MGL's own are not the application's to find
                if (r->gl_type == 0 || r->name == NULL || r->location == MGL_NO_LOCATION ||
                    mglIsDriverUniform(r->name))
                    continue;

                // a uniform given layout(location) stays in the SPIR-V even
                // when nothing reads it, but it is not active and has none
                if (r->explicit_location && !mglUniformIsActive(ptr, name))
                    continue;

                // "u[1][2]" in an array of arrays: every subscript counts,
                // and any left off are 0
                if (r->dim_count > 1)
                {
                    size_t rl = strlen(r->name);
                    GLint flat = (GLint)mglArrayOfArraysElement(name + rl, r->dims, r->dim_count);

                    if (!strncmp(name, r->name, rl) && flat >= 0)
                        return (GLint)r->location + flat;

                    continue;
                }

                if (!strcmp(r->name, name))
                    return (GLint)r->location;

                n = r->array_size > 1 ? r->array_size : 1;

                if (element >= 0 && element < n && mglUniformBaseNameIs(r->name, base))
                    return (GLint)r->location + element;
            }
        }
    }

    // samplers and images are uniforms too, and the app needs a location to
    // point them at a texture unit with glUniform1i
    {
        char base[256];
        GLint element = 0;
        size_t len = strlen(name);
        const char *open = (len && name[len - 1] == ']') ? strrchr(name, '[') : NULL;
        int n = opaqueCount(ptr);

        snprintf(base, sizeof base, "%s", name);

        if (open && open != name)
        {
            element = (GLint)strtol(open + 1, NULL, 10);
            snprintf(base, sizeof base, "%.*s", (int)(open - name), name);
        }

        for (int i = 0; i < n; i++)
        {
            SpirvResource *res = opaqueAt(ptr, (GLuint)i);
            GLint size;

            if (res == NULL || res->name == NULL || res->location == MGL_NO_LOCATION)
                continue;

            // an array of arrays of samplers: every subscript counts
            if (res->dim_count > 1)
            {
                size_t rl = strlen(res->name);
                GLint flat = (GLint)mglArrayOfArraysElement(name + rl, res->dims, res->dim_count);

                if (!strncmp(name, res->name, rl) && flat >= 0)
                    return (GLint)res->location + flat;

                continue;
            }

            if (!strcmp(res->name, name))
                return (GLint)res->location;

            size = res->array_size > 1 ? res->array_size : 1;

            if (element >= 0 && element < size && mglUniformBaseNameIs(res->name, base))
                return (GLint)res->location + element;
        }
    }

    // a sampler a uniform struct held was moved out to a uniform of its own
    {
        char flat[256];

        if (strncmp(name, "mglS_", 5) && mglOpaqueStructUniformName(name, flat, sizeof flat))
            return mglUniformLocationOf(ptr, flat);
    }

    return -1;
}

Program *findProgram(GLMContext ctx, GLuint program);

// GL exposes samplers and images as ordinary uniforms whose value names a
// texture unit. SPIRV-Cross files them under the opaque resource types, so
// they need their own pass over the reflection.
static const int mgl_opaque_res_types[] = {
    SPVC_RESOURCE_TYPE_SAMPLED_IMAGE,
    SPVC_RESOURCE_TYPE_SEPARATE_IMAGE,
    SPVC_RESOURCE_TYPE_STORAGE_IMAGE,
    SPVC_RESOURCE_TYPE_SEPARATE_SAMPLERS,
};
#define MGL_OPAQUE_RES_COUNT (int)(sizeof(mgl_opaque_res_types)/sizeof(mgl_opaque_res_types[0]))

// A uniform two stages use is one uniform: the later stage's copy is skipped
static bool namedInEarlierStage(Program *ptr, const int *types, int ntypes, int stage, const char *name)
{
    for (int st = _VERTEX_SHADER; st < stage && name; st++)
        for (int t = 0; t < ntypes; t++)
        {
            SpirvResourceList *list = &ptr->spirv_resources_list[st][types[t]];

            for (GLuint i = 0; i < list->count; i++)
                if (list->list[i].name && !strcmp(list->list[i].name, name))
                    return true;
        }

    return false;
}

void mglFreeOpaqueViews(Program *ptr)
{
    for (GLuint i = 0; i < ptr->opaque_view_count; i++)
        free((void *)ptr->opaque_views[i].name);

    free(ptr->opaque_views);
    ptr->opaque_views = NULL;
    ptr->opaque_view_count = 0;
}

static bool addView(Program *ptr, GLuint *cap, const SpirvResource *res, const char *name)
{
    if (ptr->opaque_view_count == *cap)
    {
        GLuint want = *cap ? *cap * 2 : 16;
        SpirvResource *grown = (SpirvResource *)realloc(ptr->opaque_views, want * sizeof(SpirvResource));

        if (grown == NULL)
            return false;

        ptr->opaque_views = grown;
        *cap = want;
    }

    SpirvResource *v = &ptr->opaque_views[ptr->opaque_view_count++];

    *v = *res;
    v->name = strdup(name);
    v->element_unit = NULL;
    return v->name != NULL;
}

// Called after a link: the samplers and images glGetActiveUniform lists. One
// two stages use is listed once, and a sampler in an array of structs, which
// MGL keeps as one flat array, is listed per struct element as GL names it.
void mglBuildOpaqueViews(Program *ptr)
{
    GLuint cap = 0;

    mglFreeOpaqueViews(ptr);
    // a link has just rebuilt the resource lists
    mglForgetUniformSlots(ptr);

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
        for (int t = 0; t < MGL_OPAQUE_RES_COUNT; t++)
        {
            SpirvResourceList *list = &ptr->spirv_resources_list[stage][mgl_opaque_res_types[t]];

            for (GLuint i = 0; i < list->count; i++)
            {
                SpirvResource *res = &list->list[i];
                GLint dims[8], nd = 0, outer = 1, leaf = 1;
                char name[288];
                int levels;

                if (res->name == NULL ||
                    namedInEarlierStage(ptr, mgl_opaque_res_types, MGL_OPAQUE_RES_COUNT, stage, res->name))
                    continue;

                levels = mglOpaqueStructGLNameAt(res->name, NULL, name, sizeof name);

                if (res->dim_count > 1)
                    for (GLint d = 0; d < res->dim_count && nd < 8; d++)
                        dims[nd++] = res->dims[d];
                else if (res->is_array)
                    dims[nd++] = res->array_size;

                if (levels <= 0 || levels > nd)
                {
                    addView(ptr, &cap, res, res->name);
                    continue;
                }

                for (int d = 0; d < nd; d++)
                    *(d < levels ? &outer : &leaf) *= dims[d];

                for (GLint o = 0; o < outer; o++)
                {
                    int idx[8];
                    GLint rest = o;

                    for (int d = levels - 1; d >= 0; d--)
                    {
                        idx[d] = rest % dims[d];
                        rest /= dims[d];
                    }

                    mglOpaqueStructGLNameAt(res->name, idx, name, sizeof name);

                    if (!addView(ptr, &cap, res, name))
                        return;

                    SpirvResource *v = &ptr->opaque_views[ptr->opaque_view_count - 1];

                    v->is_array = nd > levels;
                    v->array_size = leaf;
                    v->dim_count = 0;
                    v->location = res->location == MGL_NO_LOCATION ? MGL_NO_LOCATION : res->location + (GLuint)(o * leaf);
                }
            }
        }
}

// the samplers and images glGetActiveUniform lists
static int queryOpaqueCount(Program *ptr)
{
    return (int)ptr->opaque_view_count;
}

static SpirvResource *queryOpaqueAt(Program *ptr, GLuint index)
{
    return index < ptr->opaque_view_count ? &ptr->opaque_views[index] : NULL;
}

static int opaqueCount(Program *ptr)
{
    int n = 0;

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
        for (int t = 0; t < MGL_OPAQUE_RES_COUNT; t++)
            n += ptr->spirv_resources_list[stage][mgl_opaque_res_types[t]].count;

    return n;
}

static SpirvResource *opaqueAt(Program *ptr, GLuint index)
{
    GLuint seen = 0;

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
        for (int t = 0; t < MGL_OPAQUE_RES_COUNT; t++)
        {
            SpirvResourceList *list = &ptr->spirv_resources_list[stage][mgl_opaque_res_types[t]];

            if (index < seen + list->count)
                return &list->list[index - seen];

            seen += list->count;
        }

    return NULL;
}

// Where one location's uniform sits in the resource lists, by index so a list
// that is reallocated cannot leave a stale pointer behind. stage is -1 for none.
typedef struct {
    GLshort stage, type;
    GLuint index;
} MglResRef;

typedef struct MglUniformSlot_t {
    MglResRef exact;    // the first UNIFORM_CONSTANT entry declared at exactly this location
    MglResRef plain;    // the plain uniform (not a struct owner) whose elements cover it
    MglResRef opaque;   // the sampler or image whose elements cover it
    GLint element;      // which element of plain
} MglUniformSlot;

static const MglUniformSlot *uniformSlot(Program *ptr, GLint location, bool *usable);
static SpirvResource *slotResource(Program *ptr, MglResRef r);

static SpirvResource *opaqueUniformScan(Program *ptr, GLint location)
{
    int n = opaqueCount(ptr);

    for (int i = 0; i < n; i++)
    {
        SpirvResource *res = opaqueAt(ptr, (GLuint)i);
        GLint size;

        if (res == NULL || res->location == MGL_NO_LOCATION)
            continue;

        size = res->array_size > 1 ? res->array_size : 1;

        if (location >= (GLint)res->location && location < (GLint)res->location + size)
            return res;
    }

    return NULL;
}

SpirvResource *mglOpaqueUniformByLocation(Program *ptr, GLint location)
{
    bool usable;
    const MglUniformSlot *slot = uniformSlot(ptr, location, &usable);

    if (!usable)
        return opaqueUniformScan(ptr, location);

    return slot ? slotResource(ptr, slot->opaque) : NULL;
}



// Walks every plain uniform the linker saw, across all stages, in a stable order.
// index is what glGetUniformIndices and friends hand back.
// A plain uniform of struct type is not itself a GL uniform -- its leaves are,
// and they sit in the same list.
static bool uniformIsStructOwner(const SpirvResource *r)
{
    return r->gl_type == 0 && r->offset < 0;
}

static const int mgl_plain_res_type[1] = { SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT };

static GLuint plainUniformCount(Program *ptr, int stage)
{
    SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];
    GLuint n = 0;

    for (GLuint i = 0; i < list->count; i++)
        if (!uniformIsStructOwner(&list->list[i]) && !mglIsDriverUniform(list->list[i].name) &&
            !namedInEarlierStage(ptr, mgl_plain_res_type, 1, stage, list->list[i].name))
            n++;

    return n;
}

static SpirvResource *plainUniformAt(Program *ptr, int stage, GLuint index)
{
    SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];
    GLuint n = 0;

    for (GLuint i = 0; i < list->count; i++)
    {
        if (uniformIsStructOwner(&list->list[i]) || mglIsDriverUniform(list->list[i].name) ||
            namedInEarlierStage(ptr, mgl_plain_res_type, 1, stage, list->list[i].name))
            continue;

        if (n == index)
            return &list->list[i];

        n++;
    }

    return NULL;
}

static int uniformCount(Program *ptr);

// what GL_ACTIVE_UNIFORMS reports, the same set glGetActiveUniform walks
int mglActiveUniformCount(Program *ptr)
{
    return uniformCount(ptr);
}

// These walk what the application may query. A failed link leaves nothing
// to report (GL 4.6 7.3: "any information about a previous link ... is
// lost"), even when the program in use keeps running its old executable.
static int uniformCount(Program *ptr)
{
    int n = 0;

    if (ptr->link_status != GL_TRUE)
        return 0;

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
        n += plainUniformCount(ptr, stage);

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
        n += ptr->block_uniforms[stage].count;

    return n + queryOpaqueCount(ptr) + (int)ptr->atomic_uniforms.count;
}

static SpirvResource *uniformAt(Program *ptr, GLuint index)
{
    GLuint seen = 0;

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        GLuint n = plainUniformCount(ptr, stage);

        if (index < seen + n)
            return plainUniformAt(ptr, stage, index - seen);

        seen += n;
    }

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &ptr->block_uniforms[stage];

        if (index < seen + list->count)
            return &list->list[index - seen];

        seen += list->count;
    }

    if (index - seen < (GLuint)queryOpaqueCount(ptr))
        return queryOpaqueAt(ptr, index - seen);

    seen += queryOpaqueCount(ptr);

    return index - seen < ptr->atomic_uniforms.count ? &ptr->atomic_uniforms.list[index - seen] : NULL;
}

// The name GL reports for a uniform: a sampler or image array ends in "[0]"
static const char *activeName(const SpirvResource *r, char *buf, size_t size)
{
    size_t n = strlen(r->name);

    if (!r->is_array || (n && r->name[n - 1] == ']'))
        return r->name;

    snprintf(buf, size, "%s[0]", r->name);
    return buf;
}

// what GL_ACTIVE_UNIFORM_MAX_LENGTH reports, over the names glGetActiveUniform hands out
int mglActiveUniformMaxLength(Program *ptr)
{
    int longest = 0;

    for (int i = 0; i < uniformCount(ptr); i++)
    {
        SpirvResource *r = uniformAt(ptr, (GLuint)i);
        char buf[288];
        int len = r && r->name ? (int)strlen(activeName(r, buf, sizeof buf)) + 1 : 0;

        if (len > longest)
            longest = len;
    }

    return longest;
}

// GL 4.6 section 7.3.1: an array uniform is named with "[0]" on the end, and
// either spelling finds it. Compare with the suffix ignored on both sides.
static bool uniformNameMatches(const char *stored, const char *want)
{
    size_t sl, wl;

    if (!stored || !want)
        return false;

    sl = strlen(stored);
    wl = strlen(want);

    if (sl >= 3 && !strcmp(stored + sl - 3, "[0]")) sl -= 3;
    if (wl >= 3 && !strcmp(want + wl - 3, "[0]"))   wl -= 3;

    return sl == wl && !strncmp(stored, want, sl);
}

static int uniformIndexByName(Program *ptr, const char *name)
{
    GLuint seen = 0;

    if (ptr->link_status != GL_TRUE)
        return -1;

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        GLuint n = plainUniformCount(ptr, stage);

        for (GLuint i = 0; i < n; i++)
        {
            SpirvResource *r = plainUniformAt(ptr, stage, i);

            if (r && uniformNameMatches(r->name, name))
                return (int)(seen + i);
        }

        seen += n;
    }

    // a name may also be a member of a uniform block
    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &ptr->block_uniforms[stage];

        for (GLuint i = 0; i < list->count; i++)
            if (uniformNameMatches(list->list[i].name, name))
                return (int)(seen + i);

        seen += list->count;
    }

    {
        int n = queryOpaqueCount(ptr);

        for (int i = 0; i < n; i++)
        {
            SpirvResource *res = queryOpaqueAt(ptr, (GLuint)i);

            if (res && uniformNameMatches(res->name, name))
                return (int)(seen + i);
        }

        seen += n;
    }

    for (GLuint i = 0; i < ptr->atomic_uniforms.count; i++)
        if (uniformNameMatches(ptr->atomic_uniforms.list[i].name, name))
            return (int)(seen + i);

    // a sampler an array of structs held keeps its flattened name
    {
        char flat[256];

        if (strncmp(name, "mglS_", 5) && mglOpaqueStructUniformName(name, flat, sizeof flat))
            return uniformIndexByName(ptr, flat);
    }

    return -1;
}

// A block declared in two stages is one block to GL, not two. Counting it
// twice made every later block's index disagree with its own name.
static bool blockSeenEarlier(Program *ptr, int stage, GLuint b)
{
    const char *name = ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_BUFFER].list[b].name;

    if (!name)
        return false;

    for (int prev = _VERTEX_SHADER; prev <= stage; prev++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[prev][SPVC_RESOURCE_TYPE_UNIFORM_BUFFER];
        GLuint limit = (prev == stage) ? b : list->count;

        for (GLuint k = 0; k < limit; k++)
            if (list->list[k].name && !strcmp(list->list[k].name, name))
                return true;
    }

    return false;
}

// "uniform Block { ... } b[3];" is three blocks to GL, one per element.
// A block declared as an array is several GL blocks, even when the array has
// one element -- GL names that one "Block[0]".
static GLint blockInstances(const SpirvResource *r)
{
    if (!r->element_binding)
        return 1;

    return r->array_size > 1 ? r->array_size : 1;
}

// every uniform block of the executable the program runs, the one kept
// after a failed relink
static int keptUniformBlockCount(Program *ptr)
{
    int n = 0;

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_BUFFER];

        for (GLuint b = 0; b < list->count; b++)
            if (!blockSeenEarlier(ptr, stage, b))
                n += blockInstances(&list->list[b]);
    }

    return n;
}

// what the application may query: nothing after a failed link
static int uniformBlockCount(Program *ptr)
{
    return ptr->link_status == GL_TRUE ? keptUniformBlockCount(ptr) : 0;
}

// The resource holding block `index`, and which element of an instance array
// it is. element is -1 when the block is not an array.
static SpirvResource *uniformBlockAtElement(Program *ptr, GLuint index, GLint *element)
{
    GLuint seen = 0;

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_BUFFER];

        for (GLuint b = 0; b < list->count; b++)
        {
            GLint n;

            if (blockSeenEarlier(ptr, stage, b))
                continue;

            n = blockInstances(&list->list[b]);

            if (index < seen + (GLuint)n)
            {
                if (element)
                    *element = list->list[b].element_binding ? (GLint)(index - seen) : -1;

                return &list->list[b];
            }

            seen += (GLuint)n;
        }
    }

    return NULL;
}

static SpirvResource *uniformBlockAt(Program *ptr, GLuint index)
{
    return uniformBlockAtElement(ptr, index, NULL);
}

// The name GL answers with: "Block" on its own, or "Block[n]" for an element.
static void blockNameAt(Program *ptr, GLuint index, char *out, size_t size)
{
    GLint element = -1;
    SpirvResource *blk = uniformBlockAtElement(ptr, index, &element);

    if (!blk || !blk->name)
    {
        if (size) out[0] = 0;
        return;
    }

    if (element >= 0)
        snprintf(out, size, "%s[%d]", blk->name, element);
    else
        snprintf(out, size, "%s", blk->name);
}

static void copyName(const char *src, GLsizei bufSize, GLsizei *length, GLchar *dst)
{
    GLsizei n = 0;

    if (dst && bufSize > 0)
    {
        while (n < bufSize - 1 && src[n])
        {
            dst[n] = src[n];
            n++;
        }

        dst[n] = 0;
    }

    if (length)
        *length = n;
}

static void getUniformTyped(GLMContext ctx, GLuint program, GLint location,
                            GLsizei bufSize, void *params, GLenum dst_type);
GLboolean isShader(GLMContext ctx, GLuint shader);

// a shader's name in place of a program's is the wrong kind of object
#define GET_UNIFORM_PROGRAM(ptr) \
    do { \
        ERROR_CHECK_RETURN((ptr), mglProgramNameError(ctx, program)); \
    } while (0)
static SpirvResource *plainUniformByLocation(Program *ptr, GLint location, GLint *element);
static SpirvResource *uniformByLocation(Program *ptr, GLint location);
static GLsizei glTypeSizeBytes(GLenum type);
static size_t storedElementSize(Program *pp, SpirvResource *res);
static GLuint boolComponentsFor(GLenum gl_type);

void mglGetUniformfv(GLMContext ctx, GLuint program, GLint location, GLfloat *params)
{
    Program *ptr = findProgram(ctx, program);

    GET_UNIFORM_PROGRAM(ptr);
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(location >= 0 && location < MAX_UNIFORM_LOCATIONS, GL_INVALID_OPERATION);

    // a sampler or image reads back as the unit it points at
    {
        SpirvResource *res = mglOpaqueUniformByLocation(ptr, location);

        if (res)
        {
            params[0] = mglResourceUnit(res, location - (GLint)res->location);
            return;
        }
    }

    getUniformTyped(ctx, program, location, -1, params, GL_FLOAT);
}

void mglGetUniformiv(GLMContext ctx, GLuint program, GLint location, GLint *params)
{
    Program *ptr = findProgram(ctx, program);

    GET_UNIFORM_PROGRAM(ptr);
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(location >= 0 && location < MAX_UNIFORM_LOCATIONS, GL_INVALID_OPERATION);

    // a sampler or image reads back as the unit it points at
    {
        SpirvResource *res = mglOpaqueUniformByLocation(ptr, location);

        if (res)
        {
            params[0] = mglResourceUnit(res, location - (GLint)res->location);
            return;
        }
    }

    getUniformTyped(ctx, program, location, -1, params, GL_INT);
}


void mglGetUniformIndices(GLMContext ctx, GLuint program, GLsizei uniformCountArg, const GLchar *const*uniformNames, GLuint *uniformIndices)
{
    Program *ptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN(ptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(uniformCountArg >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(uniformNames && uniformIndices, GL_INVALID_VALUE);

    for (GLsizei i = 0; i < uniformCountArg; i++)
    {
        int idx = uniformNames[i] ? uniformIndexByName(ptr, uniformNames[i]) : -1;

        uniformIndices[i] = (idx < 0) ? GL_INVALID_INDEX : (GLuint)idx;
    }
}

void mglGetActiveUniformsiv(GLMContext ctx, GLuint program, GLsizei uniformCountArg, const GLuint *uniformIndices, GLenum pname, GLint *params)
{
    Program *ptr = findProgram(ctx, program);
    int total;

    ERROR_CHECK_RETURN(ptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(uniformCountArg >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(uniformIndices && params, GL_INVALID_VALUE);

    total = uniformCount(ptr);

    for (GLsizei i = 0; i < uniformCountArg; i++)
    {
        SpirvResource *res;

        ERROR_CHECK_RETURN(uniformIndices[i] < (GLuint)total, GL_INVALID_VALUE);

        res = uniformAt(ptr, uniformIndices[i]);

        switch(pname)
        {
            case GL_UNIFORM_NAME_LENGTH:
            {
                char buf[288];

                params[i] = (GLint)strlen(activeName(res, buf, sizeof buf)) + 1;
                break;
            }

            case GL_UNIFORM_SIZE:
                params[i] = res->array_size ? res->array_size : 1;
                break;

            case GL_UNIFORM_BLOCK_INDEX:
                params[i] = res->block_index;
                break;

            case GL_UNIFORM_OFFSET:
                params[i] = res->offset;
                break;

            case GL_UNIFORM_ARRAY_STRIDE:
                params[i] = res->array_stride;
                break;

            case GL_UNIFORM_MATRIX_STRIDE:
                params[i] = res->matrix_stride;
                break;

            case GL_UNIFORM_IS_ROW_MAJOR:
                params[i] = res->is_row_major;
                break;

            case GL_UNIFORM_TYPE:
                params[i] = (GLint)res->gl_type;
                break;

            case GL_UNIFORM_ATOMIC_COUNTER_BUFFER_INDEX:
                params[i] = res->gl_type == GL_UNSIGNED_INT_ATOMIC_COUNTER ? res->atomic_buffer : -1;
                break;

            default:
                ERROR_RETURN(GL_INVALID_ENUM);
        }
    }
}

void mglGetActiveUniformName(GLMContext ctx, GLuint program, GLuint uniformIndex, GLsizei bufSize, GLsizei *length, GLchar *uniformName)
{
    Program *ptr = findProgram(ctx, program);
    SpirvResource *res;

    ERROR_CHECK_RETURN(ptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(uniformIndex < (GLuint)uniformCount(ptr), GL_INVALID_VALUE);

    res = uniformAt(ptr, uniformIndex);

    {
        char buf[288];

        copyName(activeName(res, buf, sizeof buf), bufSize, length, uniformName);
    }
}

void mglGetActiveUniform(GLMContext ctx, GLuint program, GLuint index, GLsizei bufSize, GLsizei *length, GLint *size, GLenum *type, GLchar *name)
{
    Program *ptr = findProgram(ctx, program);
    SpirvResource *res;

    ERROR_CHECK_RETURN(ptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(index < (GLuint)uniformCount(ptr), GL_INVALID_VALUE);

    res = uniformAt(ptr, index);

    ERROR_CHECK_RETURN(res, GL_INVALID_VALUE);

    if (size) *size = res->array_size ? res->array_size : 1;
    if (type) *type = res->gl_type;

    if (name)
    {
        char buf[288];

        copyName(activeName(res, buf, sizeof buf), bufSize, length, name);
    }
    else if (length) *length = 0;
}

GLuint  mglGetUniformBlockIndex(GLMContext ctx, GLuint program, const GLchar *uniformBlockName)
{
    if (isProgram(ctx, program) == GL_FALSE)
    {
        ERROR_RETURN_VALUE(GL_INVALID_VALUE, GL_INVALID_INDEX);
    }

    Program *ptr;

    ptr = getProgram(ctx, program);

    ERROR_CHECK_RETURN_VALUE(ptr, GL_INVALID_VALUE, GL_INVALID_INDEX);
    ERROR_CHECK_RETURN_VALUE(ptr->executable, GL_INVALID_OPERATION, GL_INVALID_INDEX);

    // GL wants the block's index, which is what the block queries take
    for (GLuint i = 0; i < (GLuint)uniformBlockCount(ptr); i++)
    {
        char nm[256];

        blockNameAt(ptr, i, nm, sizeof nm);

        if (nm[0] && !strcmp(nm, uniformBlockName))
            return i;
    }

    return GL_INVALID_INDEX;
}

// A block is referenced by a stage if that stage's reflection lists it.
static GLint uniformBlockInStage(Program *ptr, SpirvResource *blk, int stage)
{
    SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_BUFFER];

    for (GLuint i = 0; i < list->count; i++)
        if (list->list[i].name && blk->name && !strcmp(list->list[i].name, blk->name))
            return GL_TRUE;

    return GL_FALSE;
}

// what ACTIVE_UNIFORMS and ACTIVE_UNIFORM_INDICES must agree on
static GLint blockMemberCount(Program *ptr, GLuint block_index)
{
    GLint n = 0;

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &ptr->block_uniforms[stage];

        for (GLuint i = 0; i < list->count; i++)
            if (list->list[i].block_index == (GLint)block_index)
                n++;
    }

    return n;
}

void mglGetActiveUniformBlockiv(GLMContext ctx, GLuint program, GLuint uniformBlockIndex, GLenum pname, GLint *params)
{
    Program *ptr = findProgram(ctx, program);
    SpirvResource *blk;

    ERROR_CHECK_RETURN(ptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(uniformBlockIndex < (GLuint)uniformBlockCount(ptr), GL_INVALID_VALUE);

    blk = uniformBlockAt(ptr, uniformBlockIndex);

    switch(pname)
    {
        case GL_UNIFORM_BLOCK_BINDING:
        {
            GLint element = -1;

            uniformBlockAtElement(ptr, uniformBlockIndex, &element);

            if (element >= 0 && blk->element_binding)
                *params = (GLint)blk->element_binding[element];
            else
                *params = (GLint)blk->binding;
            break;
        }

        case GL_UNIFORM_BLOCK_NAME_LENGTH:
        {
            char nm[256];

            blockNameAt(ptr, uniformBlockIndex, nm, sizeof nm);
            *params = (GLint)strlen(nm) + 1;
            break;
        }

        case GL_UNIFORM_BLOCK_ACTIVE_UNIFORMS:
            *params = blockMemberCount(ptr, uniformBlockIndex);
            break;

        case GL_UNIFORM_BLOCK_ACTIVE_UNIFORM_INDICES:
        {
            // the caller's array is sized from ACTIVE_UNIFORMS above
            GLuint plain = 0, seen = 0, out = 0;
            GLuint room = (GLuint)blockMemberCount(ptr, uniformBlockIndex);

            // the same count uniformAt walks: hidden driver uniforms and struct
            // owners take no index, so counting them put every member two past
            // where glGetActiveUniform finds it once the alpha test added its pair
            for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
                plain += plainUniformCount(ptr, stage);

            for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
            {
                SpirvResourceList *list = &ptr->block_uniforms[stage];

                for (GLuint i = 0; i < list->count && out < room; i++)
                    if (list->list[i].block_index == (GLint)uniformBlockIndex)
                        params[out++] = (GLint)(plain + seen + i);

                seen += list->count;
            }
            break;
        }

        case GL_UNIFORM_BLOCK_DATA_SIZE:
            *params = blk->block_size;
            break;

        case GL_UNIFORM_BLOCK_REFERENCED_BY_VERTEX_SHADER:
            *params = uniformBlockInStage(ptr, blk, _VERTEX_SHADER);
            break;

        case GL_UNIFORM_BLOCK_REFERENCED_BY_FRAGMENT_SHADER:
            *params = uniformBlockInStage(ptr, blk, _FRAGMENT_SHADER);
            break;

        case GL_UNIFORM_BLOCK_REFERENCED_BY_COMPUTE_SHADER:
            *params = uniformBlockInStage(ptr, blk, _COMPUTE_SHADER);
            break;

        case GL_UNIFORM_BLOCK_REFERENCED_BY_GEOMETRY_SHADER:
            *params = uniformBlockInStage(ptr, blk, _GEOMETRY_SHADER);
            break;

        case GL_UNIFORM_BLOCK_REFERENCED_BY_TESS_CONTROL_SHADER:
            *params = uniformBlockInStage(ptr, blk, _TESS_CONTROL_SHADER);
            break;

        case GL_UNIFORM_BLOCK_REFERENCED_BY_TESS_EVALUATION_SHADER:
            *params = uniformBlockInStage(ptr, blk, _TESS_EVALUATION_SHADER);
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

void mglGetActiveUniformBlockName(GLMContext ctx, GLuint program, GLuint uniformBlockIndex, GLsizei bufSize, GLsizei *length, GLchar *uniformBlockName)
{
    Program *ptr = findProgram(ctx, program);
    SpirvResource *blk;

    ERROR_CHECK_RETURN(ptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(uniformBlockIndex < (GLuint)uniformBlockCount(ptr), GL_INVALID_VALUE);

    {
        char nm[256];

        (void)blk;
        blockNameAt(ptr, uniformBlockIndex, nm, sizeof nm);
        copyName(nm, bufSize, length, uniformBlockName);
    }
}

// The binding uniform block `index` has now, or -1.
GLint mglUniformBlockBindingOf(Program *ptr, GLuint index)
{
    GLint element = -1;
    SpirvResource *blk;

    // MGL's own copies of the program's state read this: a failed relink
    // leaves the bindings of the executable it kept (GL 4.6 7.3)
    if (index >= (GLuint)keptUniformBlockCount(ptr))
        return -1;

    blk = uniformBlockAtElement(ptr, index, &element);

    if (blk == NULL)
        return -1;

    if (element >= 0 && blk->element_binding)
        return (GLint)blk->element_binding[element];

    return (GLint)blk->binding;
}

void mglUniformBlockBinding(GLMContext ctx, GLuint program, GLuint uniformBlockIndex, GLuint uniformBlockBinding)
{
    Program *ptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN(ptr, mglProgramNameError(ctx, program));
    ERROR_CHECK_RETURN(uniformBlockIndex < (GLuint)uniformBlockCount(ptr), GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(uniformBlockBinding < MAX_UNIFORM_BUFFER_BINDINGS, GL_INVALID_VALUE);

    {
        GLint element = -1;
        SpirvResource *blk = uniformBlockAtElement(ptr, uniformBlockIndex, &element);

        // every element of an instance array is its own GL block, so writing
        // the resource's single binding made them all share one buffer. The
        // same block in another stage is the same GL block.
        for (int stage = _VERTEX_SHADER; blk && stage < _MAX_SHADER_TYPES; stage++)
        {
            SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_BUFFER];

            for (GLuint b = 0; b < list->count; b++)
            {
                SpirvResource *r = &list->list[b];

                if (r != blk && (!r->name || !blk->name || strcmp(r->name, blk->name)))
                    continue;

                if (element >= 0 && r->element_binding && element < r->array_size)
                    r->element_binding[element] = uniformBlockBinding;
                else if (element < 0)
                    r->binding = uniformBlockBinding;
            }
        }
    }

    // bindings are read at draw time, by every context using the program
    ptr->maps_serial = mglNextMapsSerial();
    ctx->state.dirty_bits |= DIRTY_BUFFER_BASE_STATE;
}

// glUniform* writes the current program, or with none, the program a bound
// pipeline was told to take them with glActiveShaderProgram
static Program *uniformTarget(GLMContext ctx)
{
    if (ctx->state.program)
        return ctx->state.program;

    return ctx->state.program_pipeline ? ctx->state.program_pipeline->active : NULL;
}

bool checkUniformParams(GLMContext ctx, GLint location)
{
    Program* ptr = uniformTarget(ctx);
    
    ERROR_CHECK_RETURN_VALUE(ptr, GL_INVALID_OPERATION, false);

    ERROR_CHECK_RETURN_VALUE(location >= 0, GL_INVALID_OPERATION, false);
        
    ERROR_CHECK_RETURN_VALUE(location < MAX_UNIFORM_LOCATIONS, GL_INVALID_OPERATION, false);

    return true;
}

// uniform values live on the program. They used to live on the context keyed
// by location, so two programs that both used location 0 overwrote each other.
Program *programForUniform(GLMContext ctx, GLuint program)
{
    Program *pptr = findProgram(ctx, program);

    ERROR_CHECK_RETURN_VALUE(pptr, mglProgramNameError(ctx, program), NULL);

    ERROR_CHECK_RETURN_VALUE((pptr->link_status == GL_TRUE || ctx->uniform_kept_write) && pptr->executable,
                             GL_INVALID_OPERATION, NULL);

    return pptr;
}

void mglUniformD(GLMContext ctx, GLint location, void *ptr, GLsizei size);

// How many bytes one element of a GL uniform type occupies.
static GLsizei glTypeSizeBytes(GLenum type)
{
    switch (type)
    {
        case GL_FLOAT: case GL_INT: case GL_UNSIGNED_INT: case GL_BOOL:     return 4;
        case GL_FLOAT_VEC2: case GL_INT_VEC2: case GL_UNSIGNED_INT_VEC2:
        case GL_BOOL_VEC2:                                                  return 8;
        case GL_FLOAT_VEC3: case GL_INT_VEC3: case GL_UNSIGNED_INT_VEC3:
        case GL_BOOL_VEC3:                                                  return 12;
        case GL_FLOAT_VEC4: case GL_INT_VEC4: case GL_UNSIGNED_INT_VEC4:
        case GL_BOOL_VEC4:                                                  return 16;
        case GL_FLOAT_MAT2:                                                 return 16;
        case GL_FLOAT_MAT2x3: case GL_FLOAT_MAT3x2:                         return 24;
        case GL_FLOAT_MAT2x4: case GL_FLOAT_MAT4x2:                         return 32;
        case GL_FLOAT_MAT3:                                                 return 36;
        case GL_FLOAT_MAT3x4: case GL_FLOAT_MAT4x3:                         return 48;
        case GL_FLOAT_MAT4:                                                 return 64;
        case GL_DOUBLE:                                                     return 8;
        case GL_DOUBLE_VEC2:                                                return 16;
        case GL_DOUBLE_VEC3:                                                return 24;
        case GL_DOUBLE_VEC4:                                                return 32;
        case GL_DOUBLE_MAT2:                                                return 32;
        case GL_DOUBLE_MAT2x3: case GL_DOUBLE_MAT3x2:                       return 48;
        case GL_DOUBLE_MAT2x4: case GL_DOUBLE_MAT4x2:                       return 64;
        case GL_DOUBLE_MAT3:                                                return 72;
        case GL_DOUBLE_MAT3x4: case GL_DOUBLE_MAT4x3:                       return 96;
        case GL_DOUBLE_MAT4:                                                return 128;
        default:                                                            return 0;   // samplers and the unknown
    }
}

static bool isDoubleType(GLenum type)
{
    switch (type)
    {
        case GL_DOUBLE: case GL_DOUBLE_VEC2: case GL_DOUBLE_VEC3: case GL_DOUBLE_VEC4:
        case GL_DOUBLE_MAT2: case GL_DOUBLE_MAT3: case GL_DOUBLE_MAT4:
        case GL_DOUBLE_MAT2x3: case GL_DOUBLE_MAT2x4: case GL_DOUBLE_MAT3x2:
        case GL_DOUBLE_MAT3x4: case GL_DOUBLE_MAT4x2: case GL_DOUBLE_MAT4x3:
            return true;
        default:
            return false;
    }
}

// Bytes one element takes where MGL keeps it. A double uniform the reflection
// typed as its float twin still holds doubles.
static size_t storedElementSize(Program *pp, SpirvResource *res)
{
    size_t size = (size_t)glTypeSizeBytes(res->gl_type);

    if (pp->uniform_constants.elem_size[res->location] == sizeof(GLdouble) && !isDoubleType(res->gl_type))
        size *= 2;

    return size;
}

// The uniform declared at this location, or NULL if the program has none.
static SpirvResource *uniformByLocationScan(Program *ptr, GLint location)
{
    if (location < 0)
        return NULL;

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];

        for (GLuint i = 0; i < list->count; i++)
            if (list->list[i].location == (GLuint)location)
                return &list->list[i];
    }

    return NULL;
}

// glUniform1f on a vec4 is GL_INVALID_OPERATION, and so is any other write whose
// width does not fit the declared type. Sampler uniforms take an int and are
// left to the existing path.
static bool uniformWriteFits(Program *ptr, GLint location, GLsizei size)
{
    SpirvResource *res = uniformByLocation(ptr, location);

    if (!res || res->gl_type == GL_NONE)
        return true;                        // nothing recorded, nothing to check

    GLsizei elem = glTypeSizeBytes(res->gl_type);

    if (elem == 0)
        return true;                        // a sampler, or a type we do not size

    // Only the too-narrow case is policed. That is the one the spec names --
    // glUniform1f on a vec4 -- and the one that silently corrupts a uniform.
    // The upper bound would need array reflection this does not have yet, and
    // guessing it wrong rejects writes that are perfectly legal.
    return size >= elem;
}

// The plain uniform that owns a location, or NULL. An array uniform owns
// array_size consecutive locations, one per element.
static SpirvResource *plainUniformByLocationScan(Program *ptr, GLint location, GLint *element)
{
    if (element)
        *element = 0;

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];

        for (GLuint i = 0; i < list->count; i++)
        {
            GLint base = (GLint)list->list[i].location;
            GLint n = list->list[i].array_size > 1 ? list->list[i].array_size : 1;

            // a struct's own entry holds no value; its members have the locations
            if (list->list[i].location == MGL_NO_LOCATION || uniformIsStructOwner(&list->list[i]))
                continue;

            if (location >= base && location < base + n)
            {
                if (element)
                    *element = location - base;

                return &list->list[i];
            }
        }
    }

    return NULL;
}

static const MglResRef mgl_no_ref = { -1, 0, 0 };

static SpirvResource *slotResource(Program *ptr, MglResRef r)
{
    SpirvResourceList *list;

    if (r.stage < 0)
        return NULL;

    list = &ptr->spirv_resources_list[r.stage][r.type];

    return r.index < list->count ? &list->list[r.index] : NULL;
}

void mglForgetUniformSlots(Program *ptr)
{
    free(ptr->uniform_slots);
    ptr->uniform_slots = NULL;
    ptr->uniform_slot_count = 0;
    ptr->uniform_slots_built = GL_FALSE;
}

// The first entry, in the order the scans walk, wins each location, so the
// table answers exactly what uniformByLocationScan, plainUniformByLocationScan
// and opaqueUniformScan would for every location below MAX_UNIFORM_LOCATIONS.
static void buildUniformSlots(Program *ptr)
{
    GLint highest = -1;

    mglForgetUniformSlots(ptr);
    ptr->uniform_slots_built = GL_TRUE;

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];

        for (GLuint i = 0; i < list->count; i++)
        {
            SpirvResource *r = &list->list[i];
            GLint n = r->array_size > 1 ? r->array_size : 1;

            if (r->location == MGL_NO_LOCATION || r->location >= MAX_UNIFORM_LOCATIONS)
                continue;

            if ((GLint)r->location > highest)
                highest = (GLint)r->location;

            if (!uniformIsStructOwner(r) && (GLint)r->location + n - 1 > highest)
                highest = (GLint)r->location + n - 1;
        }

        for (int t = 0; t < MGL_OPAQUE_RES_COUNT; t++)
        {
            SpirvResourceList *ol = &ptr->spirv_resources_list[stage][mgl_opaque_res_types[t]];

            for (GLuint i = 0; i < ol->count; i++)
            {
                SpirvResource *r = &ol->list[i];
                GLint n = r->array_size > 1 ? r->array_size : 1;

                if (r->location == MGL_NO_LOCATION || r->location >= MAX_UNIFORM_LOCATIONS)
                    continue;

                if ((GLint)r->location + n - 1 > highest)
                    highest = (GLint)r->location + n - 1;
            }
        }
    }

    if (highest >= MAX_UNIFORM_LOCATIONS)
        highest = MAX_UNIFORM_LOCATIONS - 1;

    if (highest < 0)
        return;

    MglUniformSlot *slots = (MglUniformSlot *)malloc((size_t)(highest + 1) * sizeof(MglUniformSlot));

    if (slots == NULL)
    {
        // the scans still answer
        ptr->uniform_slots_built = GL_FALSE;
        return;
    }

    for (GLint l = 0; l <= highest; l++)
    {
        slots[l].exact = slots[l].plain = slots[l].opaque = mgl_no_ref;
        slots[l].element = 0;
    }

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &ptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];

        for (GLuint i = 0; i < list->count; i++)
        {
            SpirvResource *r = &list->list[i];
            MglResRef ref = { (GLshort)stage, SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT, i };
            GLint base = (GLint)r->location;
            GLint n = r->array_size > 1 ? r->array_size : 1;

            if (r->location == MGL_NO_LOCATION || r->location >= MAX_UNIFORM_LOCATIONS)
                continue;

            if (slots[base].exact.stage < 0)
                slots[base].exact = ref;

            if (uniformIsStructOwner(r))
                continue;

            for (GLint e = 0; e < n && base + e <= highest; e++)
                if (slots[base + e].plain.stage < 0)
                {
                    slots[base + e].plain = ref;
                    slots[base + e].element = e;
                }
        }
    }

    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
        for (int t = 0; t < MGL_OPAQUE_RES_COUNT; t++)
        {
            SpirvResourceList *ol = &ptr->spirv_resources_list[stage][mgl_opaque_res_types[t]];

            for (GLuint i = 0; i < ol->count; i++)
            {
                SpirvResource *r = &ol->list[i];
                MglResRef ref = { (GLshort)stage, (GLshort)mgl_opaque_res_types[t], i };
                GLint base = (GLint)r->location;
                GLint n = r->array_size > 1 ? r->array_size : 1;

                if (r->location == MGL_NO_LOCATION || r->location >= MAX_UNIFORM_LOCATIONS)
                    continue;

                for (GLint e = 0; e < n && base + e <= highest; e++)
                    if (slots[base + e].opaque.stage < 0)
                        slots[base + e].opaque = ref;
            }
        }

    ptr->uniform_slots = slots;
    ptr->uniform_slot_count = highest + 1;
}

// the table again for lists that have just changed
void mglBuildUniformSlots(Program *ptr)
{
    buildUniformSlots(ptr);
}

// The slot for a location, or NULL when nothing is declared there. usable is
// false when the table cannot answer (a location past MAX_UNIFORM_LOCATIONS,
// or no table), and the caller then scans as it always did.
static const MglUniformSlot *uniformSlot(Program *ptr, GLint location, bool *usable)
{
    *usable = false;

    if (location < 0 || location >= MAX_UNIFORM_LOCATIONS)
        return NULL;

    // built where the lists change (link, translation), never from here: a
    // draw on another thread may be reading the program, and a build frees
    // the old table
    if (!ptr->uniform_slots_built)
        return NULL;

    *usable = true;

    return location < ptr->uniform_slot_count ? &ptr->uniform_slots[location] : NULL;
}

static SpirvResource *uniformByLocation(Program *ptr, GLint location)
{
    bool usable;
    const MglUniformSlot *slot = uniformSlot(ptr, location, &usable);

    if (!usable)
        return uniformByLocationScan(ptr, location);

    return slot ? slotResource(ptr, slot->exact) : NULL;
}

static SpirvResource *plainUniformByLocation(Program *ptr, GLint location, GLint *element)
{
    bool usable;
    const MglUniformSlot *slot = uniformSlot(ptr, location, &usable);
    SpirvResource *res;

    if (!usable)
        return plainUniformByLocationScan(ptr, location, element);

    res = slot ? slotResource(ptr, slot->plain) : NULL;

    if (element)
        *element = res ? slot->element : 0;

    return res;
}

static GLuint boolComponentsFor(GLenum gl_type)
{
    switch (gl_type)
    {
        case GL_BOOL:      return 1;
        case GL_BOOL_VEC2: return 2;
        case GL_BOOL_VEC3: return 3;
        case GL_BOOL_VEC4: return 4;
        default:           return 0;
    }
}

// GL hands a bool uniform four bytes per component; Metal's bool is one byte,
// and a bool vector is two or four. Repack, or the shader reads three zeroes
// out of the first int and every bvec compares false.
static GLsizei packBoolUniform(GLenum gl_type, const void *src, GLsizei size,
                               GLubyte *out, GLsizei out_max)
{
    GLuint comps = boolComponentsFor(gl_type);
    GLuint stride = (comps == 1) ? 1u : ((comps == 2) ? 2u : 4u);
    const GLuint *in = (const GLuint *)src;
    GLsizei elements, total;

    if (comps == 0 || size <= 0 || (size % (GLsizei)(4 * comps)) != 0)
        return 0;

    elements = size / (GLsizei)(4 * comps);
    total = elements * (GLsizei)stride;

    if (total > out_max)
        return 0;

    memset(out, 0, (size_t)total);

    for (GLsizei e = 0; e < elements; e++)
        for (GLuint c = 0; c < comps; c++)
            out[e * (GLsizei)stride + (GLsizei)c] = in[e * (GLsizei)comps + c] ? 1 : 0;

    return total;
}

// In a struct, SPIRV-Cross makes each bool a short, and a bvec3 a short4.
static GLsizei packStructBools(GLenum gl_type, const void *src, GLsizei size, GLubyte *out, GLsizei out_max)
{
    GLuint comps = boolComponentsFor(gl_type);
    GLuint stride = comps == 3 ? 4 : comps;
    const GLuint *in = (const GLuint *)src;
    GLushort *o = (GLushort *)out;
    GLsizei elements, total;

    if (comps == 0 || size <= 0 || (size % (GLsizei)(4 * comps)) != 0)
        return 0;

    elements = size / (GLsizei)(4 * comps);
    total = elements * (GLsizei)stride * 2;

    if (total > out_max)
        return 0;

    memset(out, 0, (size_t)total);

    for (GLsizei e = 0; e < elements; e++)
        for (GLuint c = 0; c < comps; c++)
            o[e * (GLsizei)stride + (GLsizei)c] = in[e * (GLsizei)comps + c] ? 1 : 0;

    return total;
}

// The uniforms the driver writes at draw time -- the alpha test, the depth
// range, gl_NumSamples, the sample-mask switch, the feedback, geometry,
// tessellation and mesh emulation, the compatibility built-ins -- carry state
// of the context that draws, not of the program. Kept in the program's
// storage, two contexts drawing one program on two threads wrote each other's
// values under each other's draws. They live in the drawing context instead:
// at link each gets an id, one per name for the process (driverIdFor), and
// mglUniformStorageSlot hands out the context's buffer for it wherever the
// program's would have been, to the writes here and to the renderer's map of
// what a draw sends. A context's buffer for a name serves every program it
// draws: each writes the value before it draws.
enum { MGL_DRIVER_FIXED_IDS = 6, MGL_DRIVER_STORE_FIRST = 64 };

static pthread_mutex_t driver_id_lock = PTHREAD_MUTEX_INITIALIZER;
static char **driver_id_names;
static GLuint driver_id_count, driver_id_room;

// The six driver_cache keeps have the first ids, fixed, so they never fail
// to get one; with the context's storage made with room for them
// (mglMakeDriverStore), it is always where they live, which is what lets a
// draw trust driver_cache without asking the program
static const char *const fixed_driver_names[MGL_DRIVER_FIXED_IDS] = {
    MGL_NUM_SAMPLES_NAME, MGL_INDEXED_DRAW_NAME, MGL_SAMPLE_MASK_FORCE, MGL_DEPTH_RANGE_NAME,
#ifdef MGL_COMPAT_PROFILE
    MGL_ALPHA_FUNC_NAME, MGL_ALPHA_REF_NAME,
#else
    // no alpha test without the compatibility profile: the two ids stay
    // reserved, under names no uniform can have
    "", "",
#endif
};

static GLushort driverIdFor(const char *name)
{
    GLuint id = 0;

    for (GLuint i = 0; i < MGL_DRIVER_FIXED_IDS; i++)
        if (!strcmp(fixed_driver_names[i], name))
            return (GLushort)(i + 1);

    pthread_mutex_lock(&driver_id_lock);

    for (GLuint i = 0; i < driver_id_count && id == 0; i++)
        if (!strcmp(driver_id_names[i], name))
            id = MGL_DRIVER_FIXED_IDS + i + 1;

    if (id == 0 && driver_id_count < 0xffff - MGL_DRIVER_FIXED_IDS)
    {
        if (driver_id_count == driver_id_room)
        {
            GLuint room = driver_id_room ? driver_id_room * 2 : 64;
            char **grown = (char **)realloc(driver_id_names, room * sizeof(char *));

            if (grown)
            {
                driver_id_names = grown;
                driver_id_room = room;
            }
        }

        if (driver_id_count < driver_id_room && (driver_id_names[driver_id_count] = strdup(name)) != NULL)
            id = MGL_DRIVER_FIXED_IDS + ++driver_id_count;
    }

    pthread_mutex_unlock(&driver_id_lock);

    return (GLushort)id;
}

// Where the value at location lives: the program's own storage, or for a
// uniform the driver writes, this context's. location is in range.
Buffer **mglUniformStorageSlot(GLMContext ctx, Program *pptr, GLint location)
{
    GLuint id = pptr->driver_ids ? pptr->driver_ids[location] : 0;

    if (id == 0)
        return &pptr->uniform_constants.buf[location];

    if (id > ctx->driver_store_count)
    {
        GLuint count = id > 32 ? id + 32 : 64;
        Buffer **grown = (Buffer **)realloc(ctx->driver_store, count * sizeof(Buffer *));

        // without room the program's own storage still works, for one
        // context; never for the fixed ids, which the store was made with
        if (grown == NULL)
            return &pptr->uniform_constants.buf[location];

        memset(grown + ctx->driver_store_count, 0, (count - ctx->driver_store_count) * sizeof(Buffer *));
        ctx->driver_store = grown;
        ctx->driver_store_count = count;
    }

    return &ctx->driver_store[id - 1];
}

// Puts made, with its storage already made, in an empty slot, or gives it up
// for the buffer another context put there first: two contexts may write a
// program's uniform, or draw it unwritten, at once (the values are then the
// application's race, but neither may lose a buffer the other is using, or
// write into storage the other is still making).
static Buffer *installStorage(GLMContext ctx, Buffer **slot, Buffer *made)
{
    Buffer *none = NULL;

    if (__atomic_compare_exchange_n(slot, &none, made, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        return made;

    mglReleaseBufferStorage(ctx, made);
    free(made);
    return none;
}

// Made with the context, with room for the fixed ids, which then never fall
// back to a program's own storage (mglUniformStorageSlot).
bool mglMakeDriverStore(GLMContext ctx)
{
    ctx->driver_store = (Buffer **)calloc(MGL_DRIVER_STORE_FIRST, sizeof(Buffer *));
    ctx->driver_store_count = ctx->driver_store ? MGL_DRIVER_STORE_FIRST : 0;

    return ctx->driver_store != NULL;
}

// The context's storage goes with the context.
void mglFreeDriverStore(GLMContext ctx)
{
    for (GLuint i = 0; i < ctx->driver_store_count; i++)
        if (ctx->driver_store[i])
        {
            mglReleaseBufferStorage(ctx, ctx->driver_store[i]);
            free(ctx->driver_store[i]);
        }

    free(ctx->driver_store);
    ctx->driver_store = NULL;
    ctx->driver_store_count = 0;
    ctx->driver_cache.valid = 0;
}

// The storage location of the uniform at location, and the name its storage
// is known by in every program: the variable's own, without an element or a
// member. A struct member lives in the buffer of the whole variable, an
// array of structs too (writeStructLeaf), whose layout is its type's, the
// same in every program (the compatibility built-ins are declared once, in
// compat_glsl.c).
static void markDriverStorage(Program *pptr, GLint location)
{
    GLint element = 0, at, count;
    SpirvResource *res;
    char key[192];
    GLushort id;

    if (location < 0 || location >= MAX_UNIFORM_LOCATIONS)
        return;

    res = plainUniformByLocation(pptr, location, &element);

    if (res == NULL || res->name == NULL)
        return;

    snprintf(key, sizeof key, "%s", res->name);
    key[strcspn(key, "[.")] = 0;

    if (res->offset >= 0)
    {
        at = (GLint)res->binding;
        count = 1;
    }
    else
    {
        at = (GLint)res->location;
        count = res->array_size > 1 ? res->array_size : 1;
    }

    if (at < 0 || at >= MAX_UNIFORM_LOCATIONS)
        return;

    if (pptr->driver_ids == NULL &&
        (pptr->driver_ids = (GLushort *)calloc(MAX_UNIFORM_LOCATIONS, sizeof(GLushort))) == NULL)
        return;

    if ((id = driverIdFor(key)) == 0)
        return;

    // an array's elements share its first element's buffer
    for (GLint k = 0; k < count && at + k < MAX_UNIFORM_LOCATIONS; k++)
        pptr->driver_ids[at + k] = id;
}

#ifdef MGL_COMPAT_CONTEXTS
void mglCompatMarkBuiltins(Program *prog, void (*mark)(Program *, GLint));
#endif

// the driver uniforms driver_cache keeps, a bit each
enum {
    MGL_DRIVER_NUM_SAMPLES = 1u << 0,
    MGL_DRIVER_INDEXED = 1u << 1,
    MGL_DRIVER_SAMPLE_MASK_OFF = 1u << 2,
    MGL_DRIVER_DEPTH_RANGE = 1u << 3,
    MGL_DRIVER_ALPHA_FUNC = 1u << 4,
    MGL_DRIVER_ALPHA_REF = 1u << 5,
};

// whether a driver_cache uniform the link found has the context's storage
static bool driverCacheStored(const Program *pptr, GLint location)
{
    return location < 0 || (location < MAX_UNIFORM_LOCATIONS && pptr->driver_ids && pptr->driver_ids[location]);
}

// At the end of a link, once every location is known: which of the program's
// uniforms the driver writes. By name, since a location field a link path did
// not set may hold anything.
void mglAssignDriverStorage(Program *pptr)
{
    static const char *const names[] = {
        MGL_NUM_SAMPLES_NAME, MGL_SAMPLE_MASK_FORCE, MGL_INDEXED_DRAW_NAME, MGL_DEPTH_RANGE_NAME,
        MGL_NV_TASK_FIRST_NAME, MGL_NV_MESH_FIRST_NAME,
#ifdef MGL_COMPAT_PROFILE
        MGL_ALPHA_FUNC_NAME, MGL_ALPHA_REF_NAME,
#endif
        "mglXfbOnU", "mglXfbBaseU", "mglXfbCountU", "mglPatchesU",
        "mglGsPrimsU", "mglGsIndexedU", "mglGsFirstU", "mglGsStrideU", "mglGsPerInstanceU",
    };

    bool any = false;

    free(pptr->driver_ids);
    pptr->driver_ids = NULL;

    if (pptr->link_status != GL_TRUE)
        return;

    // every one of them is named mgl...; most programs have none, and a look
    // up of each name (a hundred and more, with the built-ins) costs a link
    for (int stage = 0; stage < _MAX_SHADER_TYPES && !any; stage++)
    {
        SpirvResourceList *list = &pptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];

        for (GLuint i = 0; i < list->count && !any; i++)
            any = list->list[i].name && !strncmp(list->list[i].name, "mgl", 3);
    }

    if (!any)
        return;

    for (size_t i = 0; i < sizeof names / sizeof names[0]; i++)
        markDriverStorage(pptr, mglFindUniformByName(pptr, names[i]));

#ifdef MGL_COMPAT_CONTEXTS
    mglCompatMarkBuiltins(pptr, markDriverStorage);
#endif

    // A draw skips writing one of these while driver_cache says the
    // context's storage holds its value, so each must live there; only
    // memory for driver_ids can be missing, and then the link fails
    // (GL_OUT_OF_MEMORY may be generated by any command, GL 4.6 2.3.1)
    bool stored = driverCacheStored(pptr, pptr->num_samples_loc) && driverCacheStored(pptr, pptr->indexed_draw_loc) &&
                  driverCacheStored(pptr, pptr->sample_mask_off_loc) && driverCacheStored(pptr, pptr->depth_range_loc);
#ifdef MGL_COMPAT_PROFILE
    stored = stored && driverCacheStored(pptr, pptr->alpha_func_loc) && driverCacheStored(pptr, pptr->alpha_ref_loc);
#endif

    if (!stored)
    {
        pptr->link_status = GL_FALSE;
        free(pptr->log);
        pptr->log = strdup("link failed: out of memory for the driver's uniforms");
    }
}

// A uniform inside a plain struct shares one buffer with the rest of the
// struct, so it is written in place rather than replacing the whole thing.
// Metal pads each three-row column of a float matrix in a struct to 16 bytes
static GLuint paddedColumns(GLenum gl_type)
{
    switch (gl_type)
    {
        case GL_FLOAT_MAT2x3: return 2;
        case GL_FLOAT_MAT3:   return 3;
        case GL_FLOAT_MAT4x3: return 4;
    }

    return 0;
}

static bool writeStructLeaf(GLMContext ctx, Program *pptr, SpirvResource *res,
                            GLint element, const void *ptr, GLsizei size)
{
    GLint owner = (GLint)res->binding;
    Buffer *buf;
    GLubyte packed[256];
    GLsizei packed_size = 0;
    GLint offset;

    if (owner < 0 || owner >= MAX_UNIFORM_LOCATIONS || res->block_size <= 0)
        return false;

    Buffer **slot = mglUniformStorageSlot(ctx, pptr, owner);

    buf = __atomic_load_n(slot, __ATOMIC_ACQUIRE);

    if (buf == NULL)
    {
        buf = newBuffer(ctx, GL_UNIFORM_BUFFER, owner);

        if (buf == NULL)
            return false;

        // the whole struct, zeroed, before another context can write it
        initBufferData(ctx, buf, res->block_size, NULL, true);
        buf = installStorage(ctx, slot, buf);
    }

    // the whole struct has to be there before a member lands in the middle
    if (buf->data.buffer_data == 0 || buf->size < res->block_size)
        initBufferData(ctx, buf, res->block_size, NULL, true);

    if (buf->data.buffer_data == 0)
        return false;

    buf->size = res->block_size;

    // a recorded draw may still read the struct's Metal storage; the column
    // loop below writes several spots, so the whole struct is made safe
    if (buf->data.mtl_data)
        mglBufferPrepareCPUWrite(ctx, buf, 0, (size_t)res->block_size);

    if (boolComponentsFor(res->gl_type))
    {
        packed_size = packStructBools(res->gl_type, ptr, size, packed, (GLsizei)sizeof packed);

        if (packed_size)
        {
            ptr = packed;
            size = packed_size;
        }
    }

    offset = res->offset + element * res->array_stride;

    if (paddedColumns(res->gl_type))
    {
        GLuint cols = paddedColumns(res->gl_type);
        GLsizei count = size / (GLsizei)(cols * 12);

        for (GLsizei m = 0; m < count; m++)
            for (GLuint c = 0; c < cols; c++)
            {
                GLint at = offset + m * res->array_stride + (GLint)c * 16;

                if (at < 0 || at + 12 > res->block_size)
                    return false;

                memcpy((void *)(buf->data.buffer_data + at), (const GLubyte *)ptr + (m * cols + c) * 12, 12);
            }
    }
    else if (offset < 0 || offset + size > res->block_size)
        return false;
    else
        memcpy((void *)(buf->data.buffer_data + offset), ptr, (size_t)size);
    buf->data.dirty_bits |= DIRTY_BUFFER_DATA;

    if (pptr->uniform_constants.elem_size[owner] == 0)
        pptr->uniform_constants.elem_size[owner] = sizeof(GLfloat);

    return true;
}

void programUniformWrite(GLMContext ctx, Program *pptr, GLint location, const void *ptr, GLsizei size);
static bool writeOpaqueUniform(GLMContext ctx, Program *pptr, GLint location, const void *ptr, GLsizei size);

#define MGL_UNIFORM_SETTER(kind, cols, rows) ((GLuint)(kind) | ((GLuint)(cols) << 4) | ((GLuint)(rows) << 8))

// The setter a uniform of this type takes, in the form above; 0 when MGL does
// not know the type, and ~0 for one no glUniform* call may write.
static GLuint setterForType(GLenum t)
{
    switch (t)
    {
        case GL_FLOAT:             return MGL_UNIFORM_SETTER(1, 0, 1);
        case GL_FLOAT_VEC2:        return MGL_UNIFORM_SETTER(1, 0, 2);
        case GL_FLOAT_VEC3:        return MGL_UNIFORM_SETTER(1, 0, 3);
        case GL_FLOAT_VEC4:        return MGL_UNIFORM_SETTER(1, 0, 4);
        case GL_INT:               return MGL_UNIFORM_SETTER(2, 0, 1);
        case GL_INT_VEC2:          return MGL_UNIFORM_SETTER(2, 0, 2);
        case GL_INT_VEC3:          return MGL_UNIFORM_SETTER(2, 0, 3);
        case GL_INT_VEC4:          return MGL_UNIFORM_SETTER(2, 0, 4);
        case GL_UNSIGNED_INT:      return MGL_UNIFORM_SETTER(3, 0, 1);
        case GL_UNSIGNED_INT_VEC2: return MGL_UNIFORM_SETTER(3, 0, 2);
        case GL_UNSIGNED_INT_VEC3: return MGL_UNIFORM_SETTER(3, 0, 3);
        case GL_UNSIGNED_INT_VEC4: return MGL_UNIFORM_SETTER(3, 0, 4);
        case GL_DOUBLE:            return MGL_UNIFORM_SETTER(4, 0, 1);
        case GL_DOUBLE_VEC2:       return MGL_UNIFORM_SETTER(4, 0, 2);
        case GL_DOUBLE_VEC3:       return MGL_UNIFORM_SETTER(4, 0, 3);
        case GL_DOUBLE_VEC4:       return MGL_UNIFORM_SETTER(4, 0, 4);
        case GL_FLOAT_MAT2:        return MGL_UNIFORM_SETTER(1, 2, 2);
        case GL_FLOAT_MAT2x3:      return MGL_UNIFORM_SETTER(1, 2, 3);
        case GL_FLOAT_MAT2x4:      return MGL_UNIFORM_SETTER(1, 2, 4);
        case GL_FLOAT_MAT3x2:      return MGL_UNIFORM_SETTER(1, 3, 2);
        case GL_FLOAT_MAT3:        return MGL_UNIFORM_SETTER(1, 3, 3);
        case GL_FLOAT_MAT3x4:      return MGL_UNIFORM_SETTER(1, 3, 4);
        case GL_FLOAT_MAT4x2:      return MGL_UNIFORM_SETTER(1, 4, 2);
        case GL_FLOAT_MAT4x3:      return MGL_UNIFORM_SETTER(1, 4, 3);
        case GL_FLOAT_MAT4:        return MGL_UNIFORM_SETTER(1, 4, 4);
        case GL_DOUBLE_MAT2:       return MGL_UNIFORM_SETTER(4, 2, 2);
        case GL_DOUBLE_MAT2x3:     return MGL_UNIFORM_SETTER(4, 2, 3);
        case GL_DOUBLE_MAT2x4:     return MGL_UNIFORM_SETTER(4, 2, 4);
        case GL_DOUBLE_MAT3x2:     return MGL_UNIFORM_SETTER(4, 3, 2);
        case GL_DOUBLE_MAT3:       return MGL_UNIFORM_SETTER(4, 3, 3);
        case GL_DOUBLE_MAT3x4:     return MGL_UNIFORM_SETTER(4, 3, 4);
        case GL_DOUBLE_MAT4x2:     return MGL_UNIFORM_SETTER(4, 4, 2);
        case GL_DOUBLE_MAT4x3:     return MGL_UNIFORM_SETTER(4, 4, 3);
        case GL_DOUBLE_MAT4:       return MGL_UNIFORM_SETTER(4, 4, 4);
        case GL_UNSIGNED_INT_ATOMIC_COUNTER: return ~0u;
    }

    // samplers and images take one int, the unit
    if ((t >= GL_SAMPLER_1D && t <= GL_SAMPLER_2D_SHADOW) ||
        (t >= GL_SAMPLER_1D_ARRAY && t <= GL_UNSIGNED_INT_SAMPLER_BUFFER) ||
        (t >= GL_IMAGE_1D && t <= GL_UNSIGNED_INT_IMAGE_2D_MULTISAMPLE_ARRAY) ||
        t == GL_SAMPLER_2D_RECT || t == GL_SAMPLER_2D_RECT_SHADOW ||
        t == GL_SAMPLER_CUBE_MAP_ARRAY || t == GL_SAMPLER_CUBE_MAP_ARRAY_SHADOW ||
        t == GL_INT_SAMPLER_CUBE_MAP_ARRAY || t == GL_UNSIGNED_INT_SAMPLER_CUBE_MAP_ARRAY ||
        (t >= GL_SAMPLER_2D_MULTISAMPLE && t <= GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE_ARRAY))
        return MGL_UNIFORM_SETTER(2, 0, 1);

    return 0;
}

// GL 4.6 section 7.6.1: the call has to match the uniform's type and size,
// except that a bool takes a float, int or uint call of its size. Uses up the
// setter the call recorded.
static bool setterMatches(GLMContext ctx, GLenum type)
{
    GLuint got = ctx->uniform_setter;
    GLuint want = setterForType(type);
    GLuint n = boolComponentsFor(type);

    ctx->uniform_setter = 0;

    if (got == 0)
        return true;

    if (n)
        return (got & 0xF0) == 0 && (got >> 8) == n && (got & 0xF) != 4;

    if (want == 0)
        return true;

    return got == want;
}

// Where a uniform of this name ended up, across every stage. Unlike
// glGetUniformLocation this asks nothing about the program's link state, so
// the driver can find its own uniforms while the link is still going on.
GLint mglFindUniformByName(Program *pptr, const char *name)
{
    for (int stage = _VERTEX_SHADER; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &pptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];

        for (GLuint i = 0; i < list->count; i++)
        {
            SpirvResource *r = &list->list[i];

            if (r->gl_type && r->name && r->location != MGL_NO_LOCATION &&
                !strcmp(r->name, name))
                return (GLint)r->location;
        }
    }

    return -1;
}

// Look up the uniform the gl_NumSamples rewrite created. Called once per link;
// -1 means the fragment shader never mentioned it.
GLint mglFindNumSamplesLocation(Program *pptr)
{
    return mglFindUniformByName(pptr, MGL_NUM_SAMPLES_NAME);
}

// And the one the gl_SampleMask rewrite created; -1 when the shader never
// assigned a sample mask and so was left alone.
GLint mglFindSampleMaskOffLocation(Program *pptr)
{
    return mglFindUniformByName(pptr, MGL_SAMPLE_MASK_FORCE);
}

// Write one int into a program's uniform storage without going through the
// current-program checks; the driver's own uniforms are not the application's.
void mglWriteProgramUniform(GLMContext ctx, Program *pptr, GLint location, GLint value)
{
    if (pptr == NULL || location < 0)
        return;

    // a failed glUniform call can leave its setter behind
    ctx->uniform_setter = 0;
    programUniformWrite(ctx, pptr, location, &value, sizeof(GLint));
}

// Floats of a vecN (cols 0) or a cols x rows matrix, written into the program
// a context draws with: the compatibility built-ins. Through the struct and
// never by its name, which after a relink in another context names the
// struct that replaced it (publishRelink, program.c), while this context may
// still draw with the old one.
void mglWriteProgramUniformFloats(GLMContext ctx, Program *pptr, GLint location, const GLfloat *v, int cols, int rows)
{
    if (pptr == NULL || location < 0)
        return;

    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, cols, rows);
    programUniformWrite(ctx, pptr, location, v, (GLsizei)((cols ? cols : 1) * rows * (int)sizeof(GLfloat)));
}



// True when the plain uniform at location holds exactly value in its storage
// and a write of this size would pass programUniformWrite's checks, so writing
// the same value again could only end in its "same value" early return.
static bool driverUniformHolds(GLMContext ctx, Program *pptr, GLint location, const void *value, GLsizei size)
{
    GLint element = 0;
    SpirvResource *res = plainUniformByLocation(pptr, location, &element);
    Buffer *buf;

    if (res == NULL || element != 0 || res->offset >= 0 || boolComponentsFor(res->gl_type) ||
        res->location != (GLuint)location || storedElementSize(pptr, res) == 0)
        return false;

    if (res->array_size <= 1 && size > glTypeSizeBytes(res->gl_type))
        return false;

    buf = *mglUniformStorageSlot(ctx, pptr, location);

    return buf && buf->data.buffer_data && (size_t)size <= (size_t)buf->size &&
           !memcmp((const void *)buf->data.buffer_data, value, (size_t)size);
}

// The driver writes its per-draw uniforms before every draw, almost always
// with the value they already hold. They live in the context's storage
// (mglUniformStorageSlot), so the value last written is kept on the context,
// for every program it draws, and the write skipped while that storage is
// known to still hold it; noteUniformStorageWrite drops that knowledge. The
// context's storage is the only place these six live (fixed ids,
// driverIdFor), so the cache is the context's word alone.
static void driverUniformWrite(GLMContext ctx, Program *pptr, GLint location, GLuint bit,
                               void *cached, const void *value, GLsizei size)
{
    ctx->uniform_setter = 0;

    if ((ctx->driver_cache.valid & bit) && !memcmp(cached, value, (size_t)size))
        return;

    ctx->driver_cache.valid &= ~bit;
    programUniformWrite(ctx, pptr, location, value, size);

    if (driverUniformHolds(ctx, pptr, location, value, size))
    {
        memcpy(cached, value, (size_t)size);
        ctx->driver_cache.valid |= bit;
    }
}

// gl_BaseVertex is only the Metal base vertex for an element draw
void mglWriteIndexedDraw(GLMContext ctx, Program *pptr, GLint indexed)
{
    if (pptr == NULL || pptr->indexed_draw_loc < 0)
        return;

    driverUniformWrite(ctx, pptr, pptr->indexed_draw_loc, MGL_DRIVER_INDEXED,
                       &ctx->driver_cache.indexed, &indexed, sizeof(GLint));
}

// GL_NV_mesh_shader's first group goes to the first stage that runs
void mglWriteNvMeshFirst(GLMContext ctx, Program *pptr, GLuint first)
{
    bool task = pptr && pptr->spirv[_TASK_SHADER].msl_str;
    GLuint values[2] = { task ? first : 0u, task ? 0u : first };

    if (pptr == NULL)
        return;

    ctx->uniform_setter = 0;
    for (int i = 0; i < 2; i++)
        if (pptr->nv_first_loc[i] >= 0)
            programUniformWrite(ctx, pptr, pptr->nv_first_loc[i], &values[i], sizeof(GLuint));
}

// GL's gl_NumSamples is the draw framebuffer's sample count, so it is written
// at draw time rather than by the application.
void mglWriteNumSamples(GLMContext ctx, Program *pptr, GLint samples)
{
    if (pptr == NULL || pptr->num_samples_loc < 0)
        return;

    driverUniformWrite(ctx, pptr, pptr->num_samples_loc, MGL_DRIVER_NUM_SAMPLES,
                       &ctx->driver_cache.num_samples, &samples, sizeof(GLint));
}

void mglWriteDepthRange(GLMContext ctx, Program *pptr)
{
    GLfloat r[3];

    if (pptr == NULL || pptr->depth_range_loc < 0)
        return;

    r[0] = (GLfloat)ctx->state.depth_range[0].znear;
    r[1] = (GLfloat)ctx->state.depth_range[0].zfar;
    r[2] = r[1] - r[0];

    driverUniformWrite(ctx, pptr, pptr->depth_range_loc, MGL_DRIVER_DEPTH_RANGE,
                       ctx->driver_cache.depth_range, r, sizeof r);
}

// One means the draw target has a single sample, where GL ignores whatever the
// shader put in gl_SampleMask.
void mglWriteSampleMaskOff(GLMContext ctx, Program *pptr, GLint off)
{
    if (pptr == NULL || pptr->sample_mask_off_loc < 0)
        return;

    driverUniformWrite(ctx, pptr, pptr->sample_mask_off_loc, MGL_DRIVER_SAMPLE_MASK_OFF,
                       &ctx->driver_cache.sample_mask_off, &off, sizeof(GLint));
}

#ifdef MGL_COMPAT_PROFILE
// The two uniforms the alpha test rewrite left behind. Both are -1 when the
// fragment shader had no colour output to test, and the writes below then do
// nothing.
void mglFindAlphaTestLocations(Program *pptr)
{
    if (pptr == NULL)
        return;

    pptr->alpha_func_loc = mglFindUniformByName(pptr, MGL_ALPHA_FUNC_NAME);
    pptr->alpha_ref_loc = mglFindUniformByName(pptr, MGL_ALPHA_REF_NAME);
}

// The application sets the alpha test with glEnable and glAlphaFunc, so it
// reaches the shader at draw time rather than through glUniform.
void mglWriteAlphaTest(GLMContext ctx, Program *pptr, GLint func, GLfloat ref)
{
    if (pptr == NULL)
        return;

    ctx->uniform_setter = 0;

    if (pptr->alpha_func_loc >= 0)
        driverUniformWrite(ctx, pptr, pptr->alpha_func_loc, MGL_DRIVER_ALPHA_FUNC,
                           &ctx->driver_cache.alpha_func, &func, sizeof(GLint));

    if (pptr->alpha_ref_loc >= 0)
        driverUniformWrite(ctx, pptr, pptr->alpha_ref_loc, MGL_DRIVER_ALPHA_REF,
                           &ctx->driver_cache.alpha_ref, &ref, sizeof(GLfloat));
}
#endif

// A write landing on a driver uniform's storage means the values the driver
// remembers writing there no longer say what it holds.
static void noteUniformStorageWrite(GLMContext ctx, Program *pptr, GLint location)
{
    GLuint drop = 0;

    if (ctx->driver_cache.valid == 0)
        return;

    drop |= location == pptr->num_samples_loc ? MGL_DRIVER_NUM_SAMPLES : 0;
    drop |= location == pptr->indexed_draw_loc ? MGL_DRIVER_INDEXED : 0;
    drop |= location == pptr->sample_mask_off_loc ? MGL_DRIVER_SAMPLE_MASK_OFF : 0;
    drop |= location == pptr->depth_range_loc ? MGL_DRIVER_DEPTH_RANGE : 0;
#ifdef MGL_COMPAT_PROFILE
    drop |= location == pptr->alpha_func_loc ? MGL_DRIVER_ALPHA_FUNC : 0;
    drop |= location == pptr->alpha_ref_loc ? MGL_DRIVER_ALPHA_REF : 0;
#endif
    ctx->driver_cache.valid &= ~drop;
}

static void programUniformWritePlain(GLMContext ctx, Program *pptr, GLint location, const void *ptr, GLsizei size);

void programUniformWrite(GLMContext ctx, Program *pptr, GLint location, const void *ptr, GLsizei size)
{
    // GL says an unknown uniform is silently ignored
    if (location == -1)
    {
        ctx->uniform_setter = 0;
        return;
    }

    ERROR_CHECK_RETURN(location >= 0, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(location < MAX_UNIFORM_LOCATIONS, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(size > 0, GL_INVALID_VALUE);

    if (writeOpaqueUniform(ctx, pptr, location, ptr, size))
        return;

    programUniformWritePlain(ctx, pptr, location, ptr, size);
}

// programUniformWrite once the location is known not to be a sampler or image
static void programUniformWritePlain(GLMContext ctx, Program *pptr, GLint location, const void *ptr, GLsizei size)
{
    Buffer *buf;

    // GL says an unknown uniform is silently ignored
    if (location == -1)
    {
        ctx->uniform_setter = 0;
        return;
    }

    ERROR_CHECK_RETURN(location >= 0, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(location < MAX_UNIFORM_LOCATIONS, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(size > 0, GL_INVALID_VALUE);

    GLint element = 0;
    SpirvResource *res = plainUniformByLocation(pptr, location, &element);

    if (res && !setterMatches(ctx, res->gl_type))
        ERROR_RETURN(GL_INVALID_OPERATION);

    // a count past 1 is only for an array; past an array's end it is ignored
    if (res && res->array_size <= 1 && glTypeSizeBytes(res->gl_type) &&
        size > glTypeSizeBytes(res->gl_type))
        ERROR_RETURN(GL_INVALID_OPERATION);

    ctx->uniform_setter = 0;

    if (res && res->offset >= 0)
    {
        noteUniformStorageWrite(ctx, pptr, (GLint)res->binding);

        if (writeStructLeaf(ctx, pptr, res, element, ptr, size))
            return;
    }

    size_t offset = 0;

    // an array lives in its first element's buffer, packed tight, so a write
    // that starts further in lands part way along it
    if (res && storedElementSize(pptr, res) > 0)
    {
        GLuint comps = boolComponentsFor(res->gl_type);

        // bools are Metal's one-byte bools, as packBoolUniform lays them out
        offset = (size_t)element * (comps ? (comps == 1 ? 1 : comps == 2 ? 2 : 4) : storedElementSize(pptr, res));
        location = (GLint)res->location;
    }

    Buffer **slot = mglUniformStorageSlot(ctx, pptr, location);

    buf = __atomic_load_n(slot, __ATOMIC_ACQUIRE);

    {
        GLubyte packed[256];
        GLsizei packed_size = 0;

        if (res && boolComponentsFor(res->gl_type))
            packed_size = packBoolUniform(res->gl_type, ptr, size, packed, (GLsizei)sizeof packed);

        const void *data = packed_size ? (const void *)packed : ptr;
        size_t n = packed_size ? (size_t)packed_size : (size_t)size;

        // A first write: the storage is made, and zeroed up to the end of
        // this write as the write would leave it, before the buffer is put in
        // place, where another context may write it at the same moment.
        if (buf == NULL)
        {
            void *zeros = calloc(1, offset + n);

            buf = zeros ? newBuffer(ctx, GL_UNIFORM_BUFFER, location) : NULL;
            if (buf)
                initBufferData(ctx, buf, (GLsizeiptr)(offset + n), zeros, true);
            free(zeros);
            ERROR_CHECK_RETURN(buf, GL_OUT_OF_MEMORY);
            buf = installStorage(ctx, slot, buf);
        }

        size_t have = buf->data.buffer_data ? (size_t)buf->size : 0;

        // the same value again changes nothing, and rebinding costs a draw
        if (offset + n <= have && !memcmp((const GLubyte *)buf->data.buffer_data + offset, data, n))
            return;

        noteUniformStorageWrite(ctx, pptr, location);

        if (offset == 0 && n >= have)
        {
            initBufferData(ctx, buf, n, (void *)data, true);
        }
        else if (offset + n <= have)
        {
            // inside what the buffer holds: initBufferData would copy the
            // merged bytes back over this same storage, so write just these;
            // a buffer with Metal storage may still be read by a recorded draw
            if (buf->data.mtl_data)
                mglBufferPrepareCPUWrite(ctx, buf, offset, offset + n);
            memcpy((GLubyte *)buf->data.buffer_data + offset, data, n);
            buf->data.dirty_bits |= DIRTY_BUFFER_DATA;
        }
        else
        {
            // keep the elements this write does not touch
            size_t total = offset + n > have ? offset + n : have;
            GLubyte *merged = (GLubyte *)calloc(1, total);

            ERROR_CHECK_RETURN(merged, GL_OUT_OF_MEMORY);

            if (have)
                memcpy(merged, (const void *)buf->data.buffer_data, have);

            memcpy(merged + offset, data, n);
            initBufferData(ctx, buf, total, merged, true);
            free(merged);
        }
    }

    if (pptr->uniform_constants.elem_size[location] == 0)
        pptr->uniform_constants.elem_size[location] = sizeof(GLfloat);
}

// Same write, but flags the location as holding doubles.
void programUniformWriteD(GLMContext ctx, Program *pptr, GLint location, const void *ptr, GLsizei size)
{
    GLint element = 0;
    SpirvResource *res = plainUniformByLocation(pptr, location, &element);

    if (res && !setterMatches(ctx, res->gl_type))
    {
        MGL_DEBUG("MGL: double setter on %s (type 0x%x)\n", res->name ? res->name : "?", res->gl_type);
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    // the flag goes where the values go, an array's first element, and before
    // the write so it sizes the elements as doubles
    GLint base = res ? (GLint)res->location : location;

    if (base >= 0 && base < MAX_UNIFORM_LOCATIONS)
        pptr->uniform_constants.elem_size[base] = sizeof(GLdouble);

    programUniformWrite(ctx, pptr, location, ptr, size);
}

void mglUniformD(GLMContext ctx, GLint location, void *ptr, GLsizei size)
{
    Program *pptr = uniformTarget(ctx);

    ERROR_CHECK_RETURN(pptr, GL_INVALID_OPERATION);

    programUniformWriteD(ctx, pptr, location, ptr, size);
}

// The most a uniform at this location takes: a whole struct, or 64 bytes (a
// dmat2x4 or a mat4) for each element of an array.
static size_t defaultUniformBytes(Program *pptr, GLint location)
{
    size_t most = 256;

    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *list = &pptr->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT];

        for (GLuint i = 0; i < list->count; i++)
        {
            SpirvResource *r = &list->list[i];

            size_t want = 0;

            if (r->block_index == -1 && r->block_size > 0 && (GLint)r->binding == location)
                want = (size_t)r->block_size;
            else if ((GLint)r->location == location)
                want = (size_t)64 * (size_t)(r->array_size > 1 ? r->array_size : 1);

            if (want > most)
                most = want;
        }
    }

    return most;
}

// GL 4.6 §7.6: a successful link starts every default-block uniform over, at
// its GLSL initialiser or zero (the link applies the initialisers after
// this). The buffers are kept and zeroed the way a write would, so a draw
// already recorded keeps the values it was given, and an inline copy is sent
// again. Subroutine selections start over too, sized for the new link.
void mglResetProgramUniforms(GLMContext ctx, Program *pptr)
{
    for (int l = 0; l < MAX_UNIFORM_LOCATIONS; l++)
    {
        Buffer *buf = pptr->uniform_constants.buf[l];

        pptr->uniform_constants.elem_size[l] = 0;

        // an array's buffer is at its first element's location only
        if (buf == NULL || buf->data.buffer_data == 0 || buf->size <= 0)
            continue;

        void *zeros = calloc(1, (size_t)buf->size);

        if (zeros == NULL)
            continue;
        initBufferData(ctx, buf, buf->size, zeros, true);
        free(zeros);
    }

    // the driver's own uniforms live in each drawing context (driver_ids),
    // which writes them before every draw

    for (int s = 0; s < _MAX_SHADER_TYPES; s++)
    {
        free(pptr->subroutine_values[s]);
        pptr->subroutine_values[s] = NULL;
    }
}

// A uniform the app never wrote still reads as zero in GL, so hand the draw a
// zero filled buffer instead of failing it
Buffer *programUniformDefaultBuffer(GLMContext ctx, Program *pptr, GLint location)
{
    Buffer *buf;
    void *zeros;
    size_t bytes;

    if (pptr == NULL)
        return NULL;

    if (location < 0 || location >= MAX_UNIFORM_LOCATIONS)
        return NULL;

    Buffer **slot = mglUniformStorageSlot(ctx, pptr, location);

    buf = __atomic_load_n(slot, __ATOMIC_ACQUIRE);

    if (buf)
        return buf;

    buf = newBuffer(ctx, GL_UNIFORM_BUFFER, location);

    if (buf == NULL)
        return NULL;

    // filled before it is put in place, where another context may take it
    bytes = defaultUniformBytes(pptr, location);
    zeros = calloc(1, bytes);
    initBufferData(ctx, buf, bytes, zeros, true);
    free(zeros);

    return installStorage(ctx, slot, buf);
}

void mglUniform(GLMContext ctx, GLint location, void *ptr, GLsizei size)
{
    Program *pptr = uniformTarget(ctx);

    ERROR_CHECK_RETURN(pptr, GL_INVALID_OPERATION);

    programUniformWrite(ctx, pptr, location, ptr, size);
}

// The fixed width setters name their own component count, so a write narrower
// than the uniform it lands on is an error rather than a partial write --
// glUniform1f on a vec4. The v forms carry a count and may be filling an array,
// which MGL cannot size yet, so they go through mglUniform unchecked.
// Setting a sampler uniform picks a texture unit; it does not write into the
// uniform buffer the way a float or a vec4 does.
static bool writeOpaqueUniform(GLMContext ctx, Program *pptr, GLint location, const void *ptr, GLsizei size)
{
    SpirvResource *res = mglOpaqueUniformByLocation(pptr, location);

    if (!res)
        return false;

    if (!setterMatches(ctx, res->gl_type))
    {
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return true;
    }

    if (size < (GLsizei)sizeof(GLint))
    {
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return true;
    }

    const GLint *units = (const GLint *)ptr;
    GLint first = location - (GLint)res->location;
    GLint count = size / (GLsizei)sizeof(GLint);
    GLint size_of_array = res->array_size > 1 ? res->array_size : 1;

    // values past the end of the array are dropped
    if (count > size_of_array - first)
        count = size_of_array - first;

    // an image names an image unit, of which there are fewer
    bool image = res->gl_type >= GL_IMAGE_1D && res->gl_type <= GL_UNSIGNED_INT_IMAGE_2D_MULTISAMPLE_ARRAY;
    GLint limit = image ? STATE_VAR(max_image_units) : TEXTURE_UNITS;

    for (GLint k = 0; k < count; k++)
    {
        if (units[k] < 0 || units[k] >= limit)
        {
            ctx->error_func(ctx, __FUNCTION__, GL_INVALID_VALUE);
            return true;
        }
    }

    // the same sampler in another stage is the same uniform
    bool changed = false;
    {
        int n = opaqueCount(pptr);

        for (int i = 0; i < n; i++)
        {
            SpirvResource *other = opaqueAt(pptr, (GLuint)i);

            if (!other || other->location != res->location)
                continue;

            for (GLint k = 0; k < count; k++)
            {
                GLint e = first + k;

                if (e == 0 && other->tex_unit != units[k])
                    other->tex_unit = units[k], changed = true;

                if (other->element_unit && e < other->array_size && other->element_unit[e] != units[k])
                    other->element_unit[e] = units[k], changed = true;
            }
        }
    }

    // units are read at draw time, so only the bindings need redoing
    if (changed)
        ctx->state.dirty_bits |= image ? DIRTY_IMAGE_UNIT_STATE : DIRTY_TEX_BINDING;

    return true;
}

static void mglUniformFixed(GLMContext ctx, GLint location, void *ptr, GLsizei size)
{
    Program *pptr = uniformTarget(ctx);

    ERROR_CHECK_RETURN(pptr, GL_INVALID_OPERATION);

    if (writeOpaqueUniform(ctx, pptr, location, ptr, size))
        return;

    ERROR_CHECK_RETURN(uniformWriteFits(pptr, location, size), GL_INVALID_OPERATION);

    // the opaque check above already said no
    programUniformWritePlain(ctx, pptr, location, ptr, size);
}

static void mglUniformFixedD(GLMContext ctx, GLint location, void *ptr, GLsizei size)
{
    Program *pptr = uniformTarget(ctx);

    ERROR_CHECK_RETURN(pptr, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(uniformWriteFits(pptr, location, size), GL_INVALID_OPERATION);

    programUniformWriteD(ctx, pptr, location, ptr, size);
}

void mglUniform1d(GLMContext ctx, GLint location, GLdouble x)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 1);
    mglUniformFixedD(ctx, location, &x, sizeof(GLdouble));
}

void mglUniform1dv(GLMContext ctx, GLint location, GLsizei count, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 1);
    mglUniformD(ctx, location, (void *)value, count * sizeof(GLdouble));
}

void mglUniform1f(GLMContext ctx, GLint location, GLfloat v0)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 1);
    mglUniformFixed(ctx, location, &v0, sizeof(GLfloat));
}

void mglUniform1fv(GLMContext ctx, GLint location, GLsizei count, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 1);
    mglUniform(ctx, location, (void *)value, count * sizeof(GLfloat));
}

void mglUniform1i(GLMContext ctx, GLint location, GLint v0)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 1);
    mglUniformFixed(ctx, location, &v0, sizeof(GLint));
}

void mglUniform1iv(GLMContext ctx, GLint location, GLsizei count, const GLint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 1);
    mglUniform(ctx, location, (void *)value, count * sizeof(GLint));
}

void mglUniform1ui(GLMContext ctx, GLint location, GLuint v0)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 1);
    mglUniformFixed(ctx, location, &v0, sizeof(GLuint));
}

void mglUniform1uiv(GLMContext ctx, GLint location, GLsizei count, const GLuint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 1);
    mglUniform(ctx, location, (void *)value, count * sizeof(GLuint));
}

void mglUniform2d(GLMContext ctx, GLint location, volatile GLdouble x, volatile GLdouble y)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 2);
    GLdouble data[] = {x, y};
    
    mglUniformFixedD(ctx, location, data, 2 * sizeof(GLdouble));
}

void mglUniform2dv(GLMContext ctx, GLint location, GLsizei count, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 2);
    mglUniformD(ctx, location, (void *)value, 2 * count * sizeof(GLdouble));
}

void mglUniform2f(GLMContext ctx, GLint location, GLfloat v0, GLfloat v1)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 2);
    GLfloat data[] = {v0, v1};
    
    mglUniformFixed(ctx, location, data, 2 * sizeof(GLfloat));
}

void mglUniform2fv(GLMContext ctx, GLint location, GLsizei count, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 2);
    mglUniform(ctx, location, (void *)value, 2 * count * sizeof(GLfloat));
}

void mglUniform2i(GLMContext ctx, GLint location, GLint v0, GLint v1)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 2);
    GLint data[] = {v0, v1};
    
    mglUniformFixed(ctx, location, data, 2 * sizeof(GLint));
}

void mglUniform2iv(GLMContext ctx, GLint location, GLsizei count, const GLint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 2);
    mglUniform(ctx, location, (void *)value, 2 * count * sizeof(GLint));
}

void mglUniform2ui(GLMContext ctx, GLint location, GLuint v0, GLuint v1)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 2);
    GLuint data[] = {v0, v1};
    
    mglUniformFixed(ctx, location, data, 2 * sizeof(GLuint));
}

void mglUniform2uiv(GLMContext ctx, GLint location, GLsizei count, const GLuint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 2);
    mglUniform(ctx, location, (void *)value, 2 * count * sizeof(GLuint));
}

void mglUniform3d(GLMContext ctx, GLint location, GLdouble x, GLdouble y, GLdouble z)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 3);
    GLdouble data[] = {x, y, z};
    
    mglUniformFixedD(ctx, location, data, 3 * sizeof(GLdouble));
}

void mglUniform3dv(GLMContext ctx, GLint location, GLsizei count, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 3);
    mglUniformD(ctx, location, (void *)value, 3 * count * sizeof(GLdouble));
}

void mglUniform3f(GLMContext ctx, GLint location, GLfloat v0, GLfloat v1, GLfloat v2)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 3);
    GLfloat data[] = {v0, v1, v2};
    
    mglUniformFixed(ctx, location, data, 3 * sizeof(GLfloat));
}

void mglUniform3fv(GLMContext ctx, GLint location, GLsizei count, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 3);
    mglUniform(ctx, location, (void *)value, 3 * count * sizeof(GLfloat));
}

void mglUniform3i(GLMContext ctx, GLint location, GLint v0, GLint v1, GLint v2)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 3);
    GLint data[] = {v0, v1, v2};
    
    mglUniformFixed(ctx, location, data, 3 * sizeof(GLint));
}

void mglUniform3iv(GLMContext ctx, GLint location, GLsizei count, const GLint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 3);
    mglUniform(ctx, location, (void *)value, 3 * count * sizeof(GLint));
}

void mglUniform3ui(GLMContext ctx, GLint location, GLuint v0, GLuint v1, GLuint v2)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 3);
    GLuint data[] = {v0, v1, v2};
    
    mglUniformFixed(ctx, location, (void *)data, 3 * sizeof(GLuint));
}

void mglUniform3uiv(GLMContext ctx, GLint location, GLsizei count, const GLuint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 3);
    mglUniform(ctx, location, (void *)value, 3 * count * sizeof(GLuint));
}

void mglUniform4d(GLMContext ctx, GLint location, GLdouble x, GLdouble y, GLdouble z, GLdouble w)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 4);
    GLdouble data[] = {x, y, z, w};
    
    mglUniformFixedD(ctx, location, data, 4 * sizeof(GLdouble));
}

void mglUniform4dv(GLMContext ctx, GLint location, GLsizei count, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 4);
    mglUniformD(ctx, location, (void *)value, 4 * count * sizeof(GLdouble));
}

void mglUniform4f(GLMContext ctx, GLint location, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 4);
    GLfloat data[] = {v0, v1, v2, v3};
    
    mglUniformFixed(ctx, location, (void *)data, 4 * sizeof(GLfloat));
}

void mglUniform4fv(GLMContext ctx, GLint location, GLsizei count, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 4);
    mglUniform(ctx, location, (void *)value, 4 * count * sizeof(GLfloat));
}

void mglUniform4i(GLMContext ctx, GLint location, GLint v0, GLint v1, GLint v2, GLint v3)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 4);
    GLint data[] = {v0, v1, v2, v3};
    
    mglUniformFixed(ctx, location, data, 4 * sizeof(GLint));
}

void mglUniform4iv(GLMContext ctx, GLint location, GLsizei count, const GLint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 4);
    mglUniform(ctx, location, (void *)value, 4 * count * sizeof(GLint));
}

void mglUniform4ui(GLMContext ctx, GLint location, GLuint v0, GLuint v1, GLuint v2, GLuint v3)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 4);
    GLuint data[] = {v0, v1, v2, v3};
    
    mglUniformFixed(ctx, location, data, 4 * sizeof(GLuint));
}

void mglUniform4uiv(GLMContext ctx, GLint location, GLsizei count, const GLuint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 4);
    mglUniform(ctx, location, (void *)value, 4 * count * sizeof(GLuint));
}


// Macro to define matrix types
#define DEFINE_MATRIX_TYPE(_type_, _rows_, _cols_, _name_) \
typedef struct { \
    _type_ d[_rows_][_cols_]; \
} _name_;

// Macro to define transpose functions
// MatCxR: C columns of R rows. The source is row major (R rows of C), the
// result column major (C columns of R).
#define DEFINE_TRANSPOSE_FUNC(_type_, _rows_, _cols_, _name_, _transposed_name_) \
void _name_##Transpose (const _name_ *matrix, _transposed_name_ *result) { \
    const _type_ *s = &matrix->d[0][0]; \
    _type_ *t = &result->d[0][0]; \
    for (int c = 0; c < _rows_; c++) { \
        for (int r = 0; r < _cols_; r++) { \
            t[c * _cols_ + r] = s[r * _rows_ + c]; \
        } \
    } \
}

// Generalized function for uniform matrix upload
#define HANDLE_MATRIX_TRANSPOSE(_type_, _src_type_, _dst_type_, _transpose_func_) \
    /* a negative count is a bad argument, ahead of any state check */ \
    ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE); \
    if (count == 0) return; \
    ERROR_CHECK_RETURN(value, GL_INVALID_VALUE); \
    /* double matrices must be flagged as such or readback reads them as floats */ \
    void (*_wr_)(GLMContext, GLint, void *, GLsizei) = \
        (sizeof(_type_) == sizeof(GLdouble)) ? mglUniformD : mglUniform; \
    if (transpose) { \
        const _src_type_ *src = (const _src_type_ *)value; \
        /* CRITICAL SECURITY FIX: Prevent integer overflow in uniform matrix allocation */ \
        if (count > SIZE_MAX / sizeof(_dst_type_)) { \
            MGL_ERR("MGL SECURITY ERROR: Uniform matrix count %d would cause allocation overflow\n", count); \
            STATE(error) = GL_OUT_OF_MEMORY; \
            return; \
        } \
        size_t alloc_size = count * sizeof(_dst_type_); \
        _dst_type_ *dst = (_dst_type_ *)malloc(alloc_size); \
        if (!dst) { \
            MGL_ERR("MGL SECURITY ERROR: Failed to allocate %zu bytes for uniform matrix\n", alloc_size); \
            STATE(error) = GL_OUT_OF_MEMORY; \
            return; \
        } \
        for (int i = 0; i < count; i++) { \
            _transpose_func_(&src[i], &dst[i]); \
        } \
        _wr_(ctx, location, (void *)dst, count * sizeof(_dst_type_)); \
        free(dst); \
    } else { \
        _wr_(ctx, location, (void *)value, count * sizeof(_src_type_)); \
    }

DEFINE_MATRIX_TYPE(GLdouble, 2, 2, Mat2x2dv)       // 2x2 matrix type
DEFINE_MATRIX_TYPE(GLdouble, 2, 2, Mat2x2dvTrans) // Transposed matrix type (same dimensions for 2x2)
DEFINE_TRANSPOSE_FUNC(GLdouble, 2, 2, Mat2x2dv, Mat2x2dvTrans)

void mglUniformMatrix2dv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 2, 2);
    HANDLE_MATRIX_TRANSPOSE(
                            GLdouble,        // Element type
                            Mat2x2dv,          // Source matrix type
                            Mat2x2dvTrans,     // Destination matrix type
                            Mat2x2dvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLfloat, 2, 2, Mat2x2fv)       // 2x2 matrix type
DEFINE_MATRIX_TYPE(GLfloat, 2, 2, Mat2x2fvTrans) // Transposed matrix type (same dimensions for 2x2)
DEFINE_TRANSPOSE_FUNC(GLfloat, 2, 2, Mat2x2fv, Mat2x2fvTrans)

void mglUniformMatrix2fv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 2, 2);
    HANDLE_MATRIX_TRANSPOSE(
                            GLfloat,        // Element type
                            Mat2x2fv,          // Source matrix type
                            Mat2x2fvTrans,     // Destination matrix type
                            Mat2x2fvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLdouble, 2, 3, Mat2x3dv)       // 2x3 matrix type
DEFINE_MATRIX_TYPE(GLdouble, 2, 3, Mat2x3dvTrans) // Transposed matrix type (same dimensions for 2x3)
DEFINE_TRANSPOSE_FUNC(GLdouble, 2, 3, Mat2x3dv, Mat2x3dvTrans)

void mglUniformMatrix2x3dv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 2, 3);
    HANDLE_MATRIX_TRANSPOSE(
                            GLdouble,         // Element type
                            Mat2x3dv,          // Source matrix type
                            Mat2x3dvTrans,     // Destination matrix type
                            Mat2x3dvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLfloat, 2, 3, Mat2x3fv)       // 2x3 matrix type
DEFINE_MATRIX_TYPE(GLfloat, 2, 3, Mat2x3fvTrans) // Transposed matrix type (same dimensions for 2x3)
DEFINE_TRANSPOSE_FUNC(GLfloat, 2, 3, Mat2x3fv, Mat2x3fvTrans)

void mglUniformMatrix2x3fv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 2, 3);
    HANDLE_MATRIX_TRANSPOSE(
                            GLfloat,        // Element type
                            Mat2x3fv,          // Source matrix type
                            Mat2x3fvTrans,     // Destination matrix type
                            Mat2x3fvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLdouble, 2, 4, Mat2x4dv)       // 2x4 matrix type
DEFINE_MATRIX_TYPE(GLdouble, 2, 4, Mat2x4dvTrans) // Transposed matrix type (same dimensions for 2x4)
DEFINE_TRANSPOSE_FUNC(GLdouble, 2, 4, Mat2x4dv, Mat2x4dvTrans)

void mglUniformMatrix2x4dv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 2, 4);
    HANDLE_MATRIX_TRANSPOSE(
                            GLdouble,        // Element type
                            Mat2x4dv,          // Source matrix type
                            Mat2x4dvTrans,     // Destination matrix type
                            Mat2x4dvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLfloat, 2, 4, Mat2x4fv)       // 2x4 matrix type
DEFINE_MATRIX_TYPE(GLfloat, 2, 4, Mat2x4fvTrans) // Transposed matrix type (same dimensions for 2x4)
DEFINE_TRANSPOSE_FUNC(GLfloat, 2, 4, Mat2x4fv, Mat2x4fvTrans)

void mglUniformMatrix2x4fv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 2, 4);
    HANDLE_MATRIX_TRANSPOSE(
                            GLfloat,        // Element type
                            Mat2x4fv,          // Source matrix type
                            Mat2x4fvTrans,     // Destination matrix type
                            Mat2x4fvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLdouble, 3, 3, Mat3x3dv)       // 3x3 matrix type
DEFINE_MATRIX_TYPE(GLdouble, 3, 3, Mat3x3dvTrans) // Transposed matrix type (same dimensions for 3x3)
DEFINE_TRANSPOSE_FUNC(GLdouble, 3, 3, Mat3x3dv, Mat3x3dvTrans)

void mglUniformMatrix3dv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 3, 3);
    HANDLE_MATRIX_TRANSPOSE(
                            GLdouble,        // Element type
                            Mat3x3dv,          // Source matrix type
                            Mat3x3dvTrans,     // Destination matrix type
                            Mat3x3dvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLfloat, 3, 3, Mat3x3fv)       // 3x3 matrix type
DEFINE_MATRIX_TYPE(GLfloat, 3, 3, Mat3x3fvTrans) // Transposed matrix type (same dimensions for 3x3)
DEFINE_TRANSPOSE_FUNC(GLfloat, 3, 3, Mat3x3fv, Mat3x3fvTrans)

void mglUniformMatrix3fv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 3, 3);
    HANDLE_MATRIX_TRANSPOSE(
                            GLfloat,        // Element type
                            Mat3x3fv,          // Source matrix type
                            Mat3x3fvTrans,     // Destination matrix type
                            Mat3x3fvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLdouble, 3, 2, Mat3x2dv)       // 3x3 matrix type
DEFINE_MATRIX_TYPE(GLdouble, 3, 2, Mat3x2dvTrans) // Transposed matrix type (same dimensions for 3x3)
DEFINE_TRANSPOSE_FUNC(GLdouble, 3, 2, Mat3x2dv, Mat3x2dvTrans)

void mglUniformMatrix3x2dv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 3, 2);
    HANDLE_MATRIX_TRANSPOSE(
                            GLdouble,        // Element type
                            Mat3x2dv,          // Source matrix type
                            Mat3x2dvTrans,     // Destination matrix type
                            Mat3x2dvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLfloat, 3, 2, Mat3x2fv)       // 3x3 matrix type
DEFINE_MATRIX_TYPE(GLfloat, 3, 2, Mat3x2fvTrans) // Transposed matrix type (same dimensions for 3x3)
DEFINE_TRANSPOSE_FUNC(GLfloat, 3, 2, Mat3x2fv, Mat3x2fvTrans)

void mglUniformMatrix3x2fv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 3, 2);
    HANDLE_MATRIX_TRANSPOSE(
                            GLfloat,        // Element type
                            Mat3x2fv,          // Source matrix type
                            Mat3x2fvTrans,     // Destination matrix type
                            Mat3x2fvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLdouble, 3, 4, Mat3x4dv)       // 3x3 matrix type
DEFINE_MATRIX_TYPE(GLdouble, 3, 4, Mat3x4dvTrans) // Transposed matrix type (same dimensions for 3x3)
DEFINE_TRANSPOSE_FUNC(GLdouble, 3, 4, Mat3x4dv, Mat3x4dvTrans)

void mglUniformMatrix3x4dv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 3, 4);
    HANDLE_MATRIX_TRANSPOSE(
                            GLdouble,        // Element type
                            Mat3x4dv,          // Source matrix type
                            Mat3x4dvTrans,     // Destination matrix type
                            Mat3x4dvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLfloat, 3, 4, Mat3x4fv)       // 3x3 matrix type
DEFINE_MATRIX_TYPE(GLfloat, 3, 4, Mat3x4fvTrans) // Transposed matrix type (same dimensions for 3x3)
DEFINE_TRANSPOSE_FUNC(GLfloat, 3, 4, Mat3x4fv, Mat3x4fvTrans)

void mglUniformMatrix3x4fv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 3, 4);
    HANDLE_MATRIX_TRANSPOSE(
                            GLfloat,        // Element type
                            Mat3x4fv,          // Source matrix type
                            Mat3x4fvTrans,     // Destination matrix type
                            Mat3x4fvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLdouble, 4, 4, Mat4x4dv)
DEFINE_MATRIX_TYPE(GLdouble, 4, 4, Mat4x4dvTrans)
DEFINE_TRANSPOSE_FUNC(GLdouble, 4, 4, Mat4x4dv, Mat4x4dvTrans)

void mglUniformMatrix4dv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 4, 4);
    HANDLE_MATRIX_TRANSPOSE(
                            GLdouble,        // Element type
                            Mat4x4dv,          // Source matrix type
                            Mat4x4dvTrans,     // Destination matrix type
                            Mat4x4dvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLfloat, 4, 4, Mat4x4fv)       // 3x3 matrix type
DEFINE_MATRIX_TYPE(GLfloat, 4, 4, Mat4x4fvTrans) // Transposed matrix type (same dimensions for 3x3)
DEFINE_TRANSPOSE_FUNC(GLfloat, 4, 4, Mat4x4fv, Mat4x4fvTrans)

void mglUniformMatrix4fv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 4, 4);
    HANDLE_MATRIX_TRANSPOSE(
                            GLfloat,        // Element type
                            Mat4x4fv,          // Source matrix type
                            Mat4x4fvTrans,     // Destination matrix type
                            Mat4x4fvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLdouble, 4, 2, Mat4x2dv)       // 3x3 matrix type
DEFINE_MATRIX_TYPE(GLdouble, 4, 2, Mat4x2dvTrans) // Transposed matrix type (same dimensions for 3x3)
DEFINE_TRANSPOSE_FUNC(GLdouble, 4, 2, Mat4x2dv, Mat4x2dvTrans)

void mglUniformMatrix4x2dv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 4, 2);
    HANDLE_MATRIX_TRANSPOSE(
                            GLdouble,        // Element type
                            Mat4x2dv,          // Source matrix type
                            Mat4x2dvTrans,     // Destination matrix type
                            Mat4x2dvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLfloat, 4, 2, Mat4x2fv)       // 3x3 matrix type
DEFINE_MATRIX_TYPE(GLfloat, 4, 2, Mat4x2fvTrans) // Transposed matrix type (same dimensions for 3x3)
DEFINE_TRANSPOSE_FUNC(GLfloat, 4, 2, Mat4x2fv, Mat4x2fvTrans)

void mglUniformMatrix4x2fv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 4, 2);
    HANDLE_MATRIX_TRANSPOSE(
                            GLfloat,        // Element type
                            Mat4x2fv,          // Source matrix type
                            Mat4x2fvTrans,     // Destination matrix type
                            Mat4x2fvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLdouble, 4, 3, Mat4x3dv)       // 3x3 matrix type
DEFINE_MATRIX_TYPE(GLdouble, 4, 3, Mat4x3dvTrans) // Transposed matrix type (same dimensions for 3x3)
DEFINE_TRANSPOSE_FUNC(GLdouble, 4, 3, Mat4x3dv, Mat4x3dvTrans)

void mglUniformMatrix4x3dv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 4, 3);
    HANDLE_MATRIX_TRANSPOSE(
                            GLdouble,        // Element type
                            Mat4x3dv,          // Source matrix type
                            Mat4x3dvTrans,     // Destination matrix type
                            Mat4x3dvTranspose  // Transpose function
        );
}

DEFINE_MATRIX_TYPE(GLfloat, 4, 3, Mat4x3fv)       // 3x3 matrix type
DEFINE_MATRIX_TYPE(GLfloat, 4, 3, Mat4x3fvTrans) // Transposed matrix type (same dimensions for 3x3)
DEFINE_TRANSPOSE_FUNC(GLfloat, 4, 3, Mat4x3fv, Mat4x3fvTrans)

void mglUniformMatrix4x3fv(GLMContext ctx, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 4, 3);
    HANDLE_MATRIX_TRANSPOSE(
                            GLfloat,        // Element type
                            Mat4x3fv,          // Source matrix type
                            Mat4x3fvTrans,     // Destination matrix type
                            Mat4x3fvTranspose  // Transpose function
        );
}


/* ---------- glProgramUniform* (DSA) ---------- */

static void puWrite(GLMContext ctx, GLuint program, GLint location, const void *ptr, GLsizei size)
{
    Program *pptr = programForUniform(ctx, program);

    if (pptr == NULL)
        return;

    programUniformWrite(ctx, pptr, location, ptr, size);
}

static void puV(GLMContext ctx, GLuint program, GLint location, GLsizei count, const void *value, int comps, size_t type_size)
{
    ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE);

    if (count == 0)
        return;

    ERROR_CHECK_RETURN(value, GL_INVALID_VALUE);

    puWrite(ctx, program, location, value, (GLsizei)(count * comps * type_size));
}

static void puVf(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value, int comps)
{
    puV(ctx, program, location, count, value, comps, sizeof(GLfloat));
}

static void puVd(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLdouble *value, int comps)
{
    ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE);

    if (count == 0)
        return;

    ERROR_CHECK_RETURN(value, GL_INVALID_VALUE);

    Program *pptr = programForUniform(ctx, program);

    if (pptr == NULL)
        return;

    programUniformWriteD(ctx, pptr, location, value, count * comps * (GLsizei)sizeof(GLdouble));
}

// R columns of C rows, column major. Each matrix in the array transposes on
// its own; treating the whole array as one matrix mixes them together.
static void puTranspose(GLfloat *dst, const GLfloat *src, GLsizei count, int R, int C)
{
    for (GLsizei m = 0; m < count; m++)
    {
        const GLfloat *s = src + (size_t)m * R * C;
        GLfloat *d = dst + (size_t)m * R * C;

        for (int i = 0; i < R * C; i++)
            d[i] = s[(i % C) * R + (i / C)];
    }
}

static void puMatrixfv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value, int R, int C)
{
    GLsizei n;
    GLfloat stack[64];
    GLfloat *buf;

    ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE);

    if (count == 0)
        return;

    ERROR_CHECK_RETURN(value, GL_INVALID_VALUE);

    n = count * R * C;

    if (transpose == GL_FALSE)
    {
        puWrite(ctx, program, location, value, n * (GLsizei)sizeof(GLfloat));
        return;
    }

    if (n <= 64)
    {
        buf = stack;
    }
    else
    {
        buf = (GLfloat *)malloc((size_t)n * sizeof(GLfloat));
        ERROR_CHECK_RETURN(buf, GL_OUT_OF_MEMORY);
    }

    puTranspose(buf, value, count, R, C);

    puWrite(ctx, program, location, buf, n * (GLsizei)sizeof(GLfloat));

    if (buf != stack)
        free(buf);
}

static void puMatrixdv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value, int R, int C)
{
    ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE);

    if (count == 0)
        return;

    ERROR_CHECK_RETURN(value, GL_INVALID_VALUE);

    Program *pptr = programForUniform(ctx, program);

    if (pptr == NULL)
        return;

    GLsizei n = count * R * C;
    GLdouble stack[64];
    GLdouble *buf = n <= 64 ? stack : (GLdouble *)malloc((size_t)n * sizeof(GLdouble));

    ERROR_CHECK_RETURN(buf, GL_OUT_OF_MEMORY);

    // each matrix in the array transposes on its own, as puTranspose does
    for (GLsizei m = 0; m < count; m++)
    {
        const GLdouble *src = value + (size_t)m * R * C;

        for (int i = 0; i < R * C; i++)
            buf[(size_t)m * R * C + i] = transpose ? src[(i % C) * R + (i / C)] : src[i];
    }

    programUniformWriteD(ctx, pptr, location, buf, n * (GLsizei)sizeof(GLdouble));

    if (buf != stack)
        free(buf);
}

void mglProgramUniform1f(GLMContext ctx, GLuint program, GLint location, GLfloat v0)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 1);
    puWrite(ctx, program, location, &v0, sizeof(GLfloat));
}

void mglProgramUniform2f(GLMContext ctx, GLuint program, GLint location, GLfloat v0, GLfloat v1)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 2);
    GLfloat data[] = {v0, v1};

    puWrite(ctx, program, location, data, 2 * sizeof(GLfloat));
}

void mglProgramUniform3f(GLMContext ctx, GLuint program, GLint location, GLfloat v0, GLfloat v1, GLfloat v2)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 3);
    GLfloat data[] = {v0, v1, v2};

    puWrite(ctx, program, location, data, 3 * sizeof(GLfloat));
}

void mglProgramUniform4f(GLMContext ctx, GLuint program, GLint location, GLfloat v0, GLfloat v1, GLfloat v2, GLfloat v3)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 4);
    GLfloat data[] = {v0, v1, v2, v3};

    puWrite(ctx, program, location, data, 4 * sizeof(GLfloat));
}

void mglProgramUniform1fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 1);
    puVf(ctx, program, location, count, value, 1);
}

void mglProgramUniform2fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 2);
    puVf(ctx, program, location, count, value, 2);
}

void mglProgramUniform3fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 3);
    puVf(ctx, program, location, count, value, 3);
}

void mglProgramUniform4fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 0, 4);
    puVf(ctx, program, location, count, value, 4);
}

void mglProgramUniform1i(GLMContext ctx, GLuint program, GLint location, GLint v0)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 1);
    puWrite(ctx, program, location, &v0, sizeof(GLint));
}

void mglProgramUniform2i(GLMContext ctx, GLuint program, GLint location, GLint v0, GLint v1)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 2);
    GLint data[] = {v0, v1};

    puWrite(ctx, program, location, data, 2 * sizeof(GLint));
}

void mglProgramUniform3i(GLMContext ctx, GLuint program, GLint location, GLint v0, GLint v1, GLint v2)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 3);
    GLint data[] = {v0, v1, v2};

    puWrite(ctx, program, location, data, 3 * sizeof(GLint));
}

void mglProgramUniform4i(GLMContext ctx, GLuint program, GLint location, GLint v0, GLint v1, GLint v2, GLint v3)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 4);
    GLint data[] = {v0, v1, v2, v3};

    puWrite(ctx, program, location, data, 4 * sizeof(GLint));
}

void mglProgramUniform1iv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 1);
    puV(ctx, program, location, count, value, 1, sizeof(GLint));
}

void mglProgramUniform2iv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 2);
    puV(ctx, program, location, count, value, 2, sizeof(GLint));
}

void mglProgramUniform3iv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 3);
    puV(ctx, program, location, count, value, 3, sizeof(GLint));
}

void mglProgramUniform4iv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(2, 0, 4);
    puV(ctx, program, location, count, value, 4, sizeof(GLint));
}

void mglProgramUniform1ui(GLMContext ctx, GLuint program, GLint location, GLuint v0)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 1);
    puWrite(ctx, program, location, &v0, sizeof(GLuint));
}

void mglProgramUniform2ui(GLMContext ctx, GLuint program, GLint location, GLuint v0, GLuint v1)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 2);
    GLuint data[] = {v0, v1};

    puWrite(ctx, program, location, data, 2 * sizeof(GLuint));
}

void mglProgramUniform3ui(GLMContext ctx, GLuint program, GLint location, GLuint v0, GLuint v1, GLuint v2)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 3);
    GLuint data[] = {v0, v1, v2};

    puWrite(ctx, program, location, data, 3 * sizeof(GLuint));
}

void mglProgramUniform4ui(GLMContext ctx, GLuint program, GLint location, GLuint v0, GLuint v1, GLuint v2, GLuint v3)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 4);
    GLuint data[] = {v0, v1, v2, v3};

    puWrite(ctx, program, location, data, 4 * sizeof(GLuint));
}

void mglProgramUniform1uiv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 1);
    puV(ctx, program, location, count, value, 1, sizeof(GLuint));
}

void mglProgramUniform2uiv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 2);
    puV(ctx, program, location, count, value, 2, sizeof(GLuint));
}

void mglProgramUniform3uiv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 3);
    puV(ctx, program, location, count, value, 3, sizeof(GLuint));
}

void mglProgramUniform4uiv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLuint *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(3, 0, 4);
    puV(ctx, program, location, count, value, 4, sizeof(GLuint));
}

void mglProgramUniform1d(GLMContext ctx, GLuint program, GLint location, GLdouble v0)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 1);
    puVd(ctx, program, location, 1, &v0, 1);
}

void mglProgramUniform2d(GLMContext ctx, GLuint program, GLint location, GLdouble v0, GLdouble v1)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 2);
    GLdouble data[] = {v0, v1};

    puVd(ctx, program, location, 1, data, 2);
}

void mglProgramUniform3d(GLMContext ctx, GLuint program, GLint location, GLdouble v0, GLdouble v1, GLdouble v2)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 3);
    GLdouble data[] = {v0, v1, v2};

    puVd(ctx, program, location, 1, data, 3);
}

void mglProgramUniform4d(GLMContext ctx, GLuint program, GLint location, GLdouble v0, GLdouble v1, GLdouble v2, GLdouble v3)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 4);
    GLdouble data[] = {v0, v1, v2, v3};

    puVd(ctx, program, location, 1, data, 4);
}

void mglProgramUniform1dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 1);
    puVd(ctx, program, location, count, value, 1);
}

void mglProgramUniform2dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 2);
    puVd(ctx, program, location, count, value, 2);
}

void mglProgramUniform3dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 3);
    puVd(ctx, program, location, count, value, 3);
}

void mglProgramUniform4dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 0, 4);
    puVd(ctx, program, location, count, value, 4);
}

void mglProgramUniformMatrix2fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 2, 2);
    puMatrixfv(ctx, program, location, count, transpose, value, 2, 2);
}

void mglProgramUniformMatrix3fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 3, 3);
    puMatrixfv(ctx, program, location, count, transpose, value, 3, 3);
}

void mglProgramUniformMatrix4fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 4, 4);
    puMatrixfv(ctx, program, location, count, transpose, value, 4, 4);
}

void mglProgramUniformMatrix2x3fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 2, 3);
    puMatrixfv(ctx, program, location, count, transpose, value, 2, 3);
}

void mglProgramUniformMatrix3x2fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 3, 2);
    puMatrixfv(ctx, program, location, count, transpose, value, 3, 2);
}

void mglProgramUniformMatrix2x4fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 2, 4);
    puMatrixfv(ctx, program, location, count, transpose, value, 2, 4);
}

void mglProgramUniformMatrix4x2fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 4, 2);
    puMatrixfv(ctx, program, location, count, transpose, value, 4, 2);
}

void mglProgramUniformMatrix3x4fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 3, 4);
    puMatrixfv(ctx, program, location, count, transpose, value, 3, 4);
}

void mglProgramUniformMatrix4x3fv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLfloat *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(1, 4, 3);
    puMatrixfv(ctx, program, location, count, transpose, value, 4, 3);
}

void mglProgramUniformMatrix2dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 2, 2);
    puMatrixdv(ctx, program, location, count, transpose, value, 2, 2);
}

void mglProgramUniformMatrix3dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 3, 3);
    puMatrixdv(ctx, program, location, count, transpose, value, 3, 3);
}

void mglProgramUniformMatrix4dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 4, 4);
    puMatrixdv(ctx, program, location, count, transpose, value, 4, 4);
}

void mglProgramUniformMatrix2x3dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 2, 3);
    puMatrixdv(ctx, program, location, count, transpose, value, 2, 3);
}

void mglProgramUniformMatrix3x2dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 3, 2);
    puMatrixdv(ctx, program, location, count, transpose, value, 3, 2);
}

void mglProgramUniformMatrix2x4dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 2, 4);
    puMatrixdv(ctx, program, location, count, transpose, value, 2, 4);
}

void mglProgramUniformMatrix4x2dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 4, 2);
    puMatrixdv(ctx, program, location, count, transpose, value, 4, 2);
}

void mglProgramUniformMatrix3x4dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 3, 4);
    puMatrixdv(ctx, program, location, count, transpose, value, 3, 4);
}

void mglProgramUniformMatrix4x3dv(GLMContext ctx, GLuint program, GLint location, GLsizei count, GLboolean transpose, const GLdouble *value)
{
    ctx->uniform_setter = MGL_UNIFORM_SETTER(4, 4, 3);
    puMatrixdv(ctx, program, location, count, transpose, value, 4, 3);
}

/* ---------- uniform value getters ---------- */

// Values are stored as the bytes the app wrote. bufSize, where present, is a
// byte cap and a value that does not fit is an error rather than a truncation.
// One uniform value, element by element. An array lives in the buffer of its
// first element, packed tight, so element N is N values in. A uniform the app
// never wrote reads back as zero.
static void getUniformFrom(GLMContext ctx, Program *pp, GLint location,
                           GLsizei bufSize, void *params, GLenum dst_type);

static void getUniformTyped(GLMContext ctx, GLuint program, GLint location,
                            GLsizei bufSize, void *params, GLenum dst_type)
{
    Program *pp = findProgram(ctx, program);

    GET_UNIFORM_PROGRAM(pp);

    getUniformFrom(ctx, pp, location, bufSize, params, dst_type);
}

// A uniform's value straight off a program object, which may already have
// lost its name. Samplers and images read as their unit.
void mglReadUniform(GLMContext ctx, Program *pp, GLint location, void *params, GLenum as)
{
    SpirvResource *res = mglOpaqueUniformByLocation(pp, location);

    if (res)
    {
        ((GLint *)params)[0] = mglResourceUnit(res, location - (GLint)res->location);
        return;
    }

    getUniformFrom(ctx, pp, location, -1, params, as);
}

static void getUniformFrom(GLMContext ctx, Program *pp, GLint location,
                           GLsizei bufSize, void *params, GLenum dst_type)
{
    ERROR_CHECK_RETURN(location >= 0 && location < MAX_UNIFORM_LOCATIONS, GL_INVALID_OPERATION);

    GLint element = 0;
    SpirvResource *res = plainUniformByLocation(pp, location, &element);
    GLint base = res ? (GLint)res->location : location;
    // a uniform the driver writes reads as this context's value
    const Buffer *buf = *mglUniformStorageSlot(ctx, pp, base);
    size_t stored = pp->uniform_constants.elem_size[base] ? pp->uniform_constants.elem_size[base]
                                                         : sizeof(GLfloat);
    size_t per = res ? storedElementSize(pp, res) : 0;
    size_t have = (buf && buf->data.buffer_data) ? (size_t)buf->size : 0;

    ERROR_CHECK_RETURN(res || have, GL_INVALID_OPERATION);

    // bools are kept as Metal's one-byte bools, packed as packBoolUniform lays them
    if (res && boolComponentsFor(res->gl_type))
    {
        GLuint comps = boolComponentsFor(res->gl_type);
        size_t stride = comps == 1 ? 1 : comps == 2 ? 2 : 4;
        size_t at = (size_t)element * stride, width = 1;

        // a member of a plain struct sits at its offset in the struct's buffer
        if (res->offset >= 0 && res->block_size > 0 && res->block_index == -1)
        {
            GLint owner = (GLint)res->binding;

            buf = (owner >= 0 && owner < MAX_UNIFORM_LOCATIONS) ? *mglUniformStorageSlot(ctx, pp, owner) : NULL;
            have = (buf && buf->data.buffer_data) ? (size_t)buf->size : 0;
            at = (size_t)res->offset + (size_t)element * (size_t)res->array_stride;
            width = 2;
        }

        if (bufSize >= 0)
            ERROR_CHECK_RETURN((size_t)comps * (dst_type == GL_DOUBLE ? 8 : 4) <= (size_t)bufSize,
                               GL_INVALID_OPERATION);

        for (GLuint c = 0; c < comps; c++)
        {
            bool on = false;

            if (have >= at + (c + 1) * width)
            {
                const GLubyte *b = (const GLubyte *)buf->data.buffer_data + at + c * width;

                on = b[0] || (width == 2 && b[1]);
            }

            if (dst_type == GL_FLOAT)
                ((GLfloat *)params)[c] = on ? 1.0f : 0.0f;
            else if (dst_type == GL_DOUBLE)
                ((GLdouble *)params)[c] = on ? 1.0 : 0.0;
            else
                ((GLint *)params)[c] = on ? 1 : 0;
        }

        return;
    }

    size_t offset;

    // a member of a plain struct lives in the struct's buffer, at its offset
    if (res && res->offset >= 0 && res->block_size > 0 && res->block_index == -1 && glTypeSizeBytes(res->gl_type))
    {
        GLint owner = (GLint)res->binding;

        buf = (owner >= 0 && owner < MAX_UNIFORM_LOCATIONS) ? *mglUniformStorageSlot(ctx, pp, owner) : NULL;
        have = (buf && buf->data.buffer_data) ? (size_t)buf->size : 0;
        per = (size_t)glTypeSizeBytes(res->gl_type);
        offset = (size_t)res->offset + (size_t)element * (size_t)res->array_stride;
        stored = isDoubleType(res->gl_type) ? sizeof(GLdouble) : sizeof(GLfloat);
    }
    else
    {
        // a double uniform written through the float path is still sized as doubles
        if (per == 0)
            per = have;

        offset = (size_t)element * per;
    }

    GLsizei n = (GLsizei)(per / stored);
    GLubyte value[128] = {0};

    if (n <= 0 || per > sizeof(value))
        return;

    // what was written, and zero for the rest
    if (res && res->offset >= 0 && res->block_size > 0 && res->block_index == -1 && paddedColumns(res->gl_type))
    {
        for (GLuint c = 0; c < paddedColumns(res->gl_type); c++)
            if (have >= offset + c * 16 + 12)
                memcpy(value + c * 12, (const GLubyte *)buf->data.buffer_data + offset + c * 16, 12);
    }
    else if (have > offset)
        memcpy(value, (const GLubyte *)buf->data.buffer_data + offset,
               have - offset < per ? have - offset : per);

    // the cap counts the bytes this call would write, not the bytes stored
    if (bufSize >= 0)
    {
        size_t elem = (dst_type == GL_DOUBLE) ? sizeof(GLdouble) : sizeof(GLfloat);

        ERROR_CHECK_RETURN((size_t)n * elem <= (size_t)bufSize, GL_INVALID_OPERATION);
    }

    // what the stored values are: doubles, floats, or signed or unsigned ints
    char kind = stored == sizeof(GLdouble) ? 'd' : 'f';

    if (res && kind == 'f')
    {
        switch (res->gl_type)
        {
            case GL_INT: case GL_INT_VEC2: case GL_INT_VEC3: case GL_INT_VEC4: kind = 'i'; break;
            case GL_UNSIGNED_INT: case GL_UNSIGNED_INT_VEC2: case GL_UNSIGNED_INT_VEC3:
            case GL_UNSIGNED_INT_VEC4: kind = 'u'; break;
            default: break;
        }
    }

    for (GLsizei i = 0; i < n; i++)
    {
        GLdouble v;
        GLuint bits;

        memcpy(&bits, value + (size_t)i * sizeof(GLuint), sizeof bits);

        switch (kind)
        {
            case 'd': v = ((const GLdouble *)value)[i]; break;
            case 'i': v = (GLdouble)(GLint)bits; break;
            case 'u': v = (GLdouble)bits; break;
            default:  v = (GLdouble)((const GLfloat *)value)[i]; break;
        }

        switch (dst_type)
        {
            case GL_FLOAT:  ((GLfloat *)params)[i] = (GLfloat)v; break;
            case GL_DOUBLE: ((GLdouble *)params)[i] = v; break;

            // integers keep their bits; floats round to the nearest, and an
            // unsigned query of a negative value is zero
            case GL_INT:
                ((GLint *)params)[i] = (kind == 'i' || kind == 'u') ? (GLint)bits : (GLint)lrint(v);
                break;
            case GL_UNSIGNED_INT:
                ((GLuint *)params)[i] = (kind == 'i' || kind == 'u') ? bits : (v <= 0.0 ? 0u : (GLuint)llrint(v));
                break;
        }
    }
}

void mglGetUniformuiv(GLMContext ctx, GLuint program, GLint location, GLuint *params)
{
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    getUniformTyped(ctx, program, location, -1, params, GL_UNSIGNED_INT);
}

void mglGetUniformdv(GLMContext ctx, GLuint program, GLint location, GLdouble *params)
{
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    getUniformTyped(ctx, program, location, -1, params, GL_DOUBLE);
}

void mglGetnUniformfv(GLMContext ctx, GLuint program, GLint location, GLsizei bufSize, GLfloat *params)
{
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    getUniformTyped(ctx, program, location, bufSize, params, GL_FLOAT);
}

void mglGetnUniformiv(GLMContext ctx, GLuint program, GLint location, GLsizei bufSize, GLint *params)
{
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    getUniformTyped(ctx, program, location, bufSize, params, GL_INT);
}

void mglGetnUniformuiv(GLMContext ctx, GLuint program, GLint location, GLsizei bufSize, GLuint *params)
{
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    getUniformTyped(ctx, program, location, bufSize, params, GL_UNSIGNED_INT);
}

void mglGetnUniformdv(GLMContext ctx, GLuint program, GLint location, GLsizei bufSize, GLdouble *params)
{
    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    getUniformTyped(ctx, program, location, bufSize, params, GL_DOUBLE);
}

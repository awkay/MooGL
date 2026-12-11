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
 * bindless.c
 * MGL
 *
 * GL_ARB_bindless_texture. A handle names a slot in a table of Metal texture
 * IDs and a slot in a table of sampler IDs; the shader compiler turns every
 * use of a handle into a read of those tables (see GlslangToSpv.cpp), and the
 * renderer keeps the tables filled and the textures resident.
 */

#include <stdlib.h>
#include <string.h>

#include "glcorearb.h"
#include "glm_context.h"

#ifdef MGL_GL_CORE

extern __thread GLMContext _ctx;
extern void mgl_lazy_init(void);

Texture *findTexture(GLMContext ctx, GLuint texture);
Sampler *findSampler(GLMContext ctx, GLuint sampler);

#define GET_CONTEXT()   (mgl_lazy_init(), _ctx)
#define HANDLE_TAG      0x4D470000u

static void bindlessError(GLMContext ctx, const char *func, GLenum error)
{
    ctx->error_func(ctx, func, error);
}

static MglHandle *findHandle(GLMContext ctx, GLuint64 value)
{
    MglBindless *b = &ctx->bindless;

    if ((GLuint)(value >> 32) >> 16 != HANDLE_TAG >> 16)
        return NULL;

    for (GLuint i = 0; i < b->count; i++)
        if (b->handles[i].value == value && b->handles[i].tex)
            return &b->handles[i];

    return NULL;
}

static MglHandle *newHandle(GLMContext ctx)
{
    MglBindless *b = &ctx->bindless;

    // a deleted texture's handle is dead, and its slot is reused before the
    // table grows; GL leaves using such a handle undefined
    for (GLuint i = 0; i < b->count; i++)
    {
        if (b->handles[i].tex == NULL)
        {
            GLuint slot = b->handles[i].tex_slot;

            memset(&b->handles[i], 0, sizeof(b->handles[i]));
            b->handles[i].tex_slot = slot;
            return &b->handles[i];
        }
    }

    if (b->next_slot == 0)
        b->next_slot = 1;

    if (b->next_slot >= MGL_BINDLESS_TEXTURES)
        return NULL;

    if (b->count == b->cap)
    {
        GLuint cap = b->cap ? b->cap * 2 : 64;
        MglHandle *grown = realloc(b->handles, cap * sizeof(MglHandle));

        if (grown == NULL)
            return NULL;

        b->handles = grown;
        b->cap = cap;
    }

    MglHandle *h = &b->handles[b->count++];

    memset(h, 0, sizeof(*h));
    h->tex_slot = b->next_slot++;

    return h;
}

// a texture only has a handle once it has storage to point at
static bool hasStorage(Texture *tex)
{
    return tex && tex->width > 0;
}

static GLuint64 textureHandle(GLMContext ctx, const char *func, GLuint texture, GLuint sampler)
{
    Texture *tex = texture ? findTexture(ctx, texture) : NULL;
    Sampler *smp = NULL;

    if (tex == NULL)
    {
        bindlessError(ctx, func, GL_INVALID_VALUE);
        return 0;
    }

    if (sampler)
    {
        smp = findSampler(ctx, sampler);

        if (smp == NULL)
        {
            bindlessError(ctx, func, GL_INVALID_VALUE);
            return 0;
        }
    }

    if (!hasStorage(tex))
    {
        bindlessError(ctx, func, GL_INVALID_OPERATION);
        return 0;
    }

    // the same texture and sampler always give back the same handle
    MglBindless *b = &ctx->bindless;

    for (GLuint i = 0; i < b->count; i++)
        if (!b->handles[i].image && b->handles[i].tex == tex && b->handles[i].sampler_name == sampler)
            return b->handles[i].value;

    MglHandle *h = newHandle(ctx);

    if (h == NULL)
    {
        bindlessError(ctx, func, GL_OUT_OF_MEMORY);
        return 0;
    }

    h->tex = tex;
    tex->has_handle = GL_TRUE;
    h->sampler_name = sampler;
    if (smp)
        smp->has_handle = GL_TRUE;
    h->smp_slot = ctx->mtl_funcs.mtlBindlessSampler(ctx, smp ? &smp->params : &tex->params, tex->target);
    h->value = ((GLuint64)(HANDLE_TAG | h->smp_slot) << 32) | h->tex_slot;

    return h->value;
}

GLuint64 glGetTextureHandleARB(GLuint texture)
{
    GLMContext ctx = GET_CONTEXT();

    return textureHandle(ctx, __FUNCTION__, texture, 0);
}

GLuint64 glGetTextureSamplerHandleARB(GLuint texture, GLuint sampler)
{
    GLMContext ctx = GET_CONTEXT();

    if (sampler == 0)
    {
        bindlessError(ctx, __FUNCTION__, GL_INVALID_VALUE);
        return 0;
    }

    return textureHandle(ctx, __FUNCTION__, texture, sampler);
}

GLuint64 glGetImageHandleARB(GLuint texture, GLint level, GLboolean layered, GLint layer, GLenum format)
{
    GLMContext ctx = GET_CONTEXT();
    Texture *tex = texture ? findTexture(ctx, texture) : NULL;

    if (tex == NULL || level < 0 || layer < 0)
    {
        bindlessError(ctx, __FUNCTION__, GL_INVALID_VALUE);
        return 0;
    }

    if (!hasStorage(tex))
    {
        bindlessError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return 0;
    }

    // ARB_bindless_texture: "The error INVALID_VALUE is generated by
    // GetImageHandleARB if: ... the image for the texture level <level>
    // doesn't exist (i.e., has a size of zero in <texture>); or <layered> is
    // FALSE and <layer> is greater than or equal to the number of layers in
    // the image at level <level>." A buffer or multisample texture has level
    // 0 only, and an image of a target without layers has one layer.
    bool ms = tex->target == GL_TEXTURE_2D_MULTISAMPLE || tex->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY;
    bool level_there = tex->target == GL_TEXTURE_BUFFER || ms ? level == 0 :
                       (GLuint)level < tex->mipmap_levels && tex->faces[0].levels &&
                       tex->faces[0].levels[level].width > 0;
    GLuint layers = level_there ? mglImageLayers(tex, (GLuint)level) : 0;

    if (!level_there || (!layered && (GLuint)layer >= (layers ? layers : 1)))
    {
        bindlessError(ctx, __FUNCTION__, GL_INVALID_VALUE);
        return 0;
    }

    // "The error INVALID_OPERATION is generated by GetImageHandleARB if: the
    // texture object <texture> is not complete (section 3.9.14); <layered>
    // is TRUE and the texture is not a three-dimensional, one-dimensional
    // array, two dimensional array, cube map, or cube map array texture."
    if (!mglTextureSamplingComplete(tex, NULL) ||
        (layered && tex->target != GL_TEXTURE_3D && tex->target != GL_TEXTURE_1D_ARRAY &&
         tex->target != GL_TEXTURE_2D_ARRAY && tex->target != GL_TEXTURE_CUBE_MAP &&
         tex->target != GL_TEXTURE_CUBE_MAP_ARRAY))
    {
        bindlessError(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return 0;
    }

    MglBindless *b = &ctx->bindless;

    for (GLuint i = 0; i < b->count; i++)
    {
        MglHandle *h = &b->handles[i];

        if (h->image && h->tex == tex && h->level == level && h->layered == layered &&
            h->layer == layer && h->format == format)
            return h->value;
    }

    MglHandle *h = newHandle(ctx);

    if (h == NULL)
    {
        bindlessError(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
        return 0;
    }

    h->tex = tex;
    tex->has_handle = GL_TRUE;
    h->image = GL_TRUE;
    (tex->view_of ? tex->view_of : tex)->image_write = GL_TRUE;
    h->level = level;
    h->layered = layered;
    h->layer = layer;
    h->format = format;
    h->value = ((GLuint64)HANDLE_TAG << 32) | h->tex_slot;

    return h->value;
}

void mglNoteCopiedWritable(GLMContext ctx, Buffer *ptr);

static void makeResident(GLMContext ctx, const char *func, GLuint64 handle, bool image, bool resident, GLenum access)
{
    MglHandle *h = findHandle(ctx, handle);

    if (h == NULL || h->image != image || h->resident == resident)
    {
        bindlessError(ctx, func, GL_INVALID_OPERATION);
        return;
    }

    h->resident = resident;
    h->access = access;
    ctx->bindless.serial++;

    // a resident buffer texture can be read (or, as an image, written) by any
    // draw without a binding, so its buffer never takes a direct CPU write
    if (resident && h->tex && h->tex->target == GL_TEXTURE_BUFFER)
    {
        Buffer *buf = NULL;
        GLintptr off = 0;
        GLsizeiptr size = 0;

        if (mglBufferTextureSource(ctx, h->tex, &buf, &off, &size) && buf)
        {
            buf->data.bindless = GL_TRUE;
            if (buf->data.busy)
                buf->data.busy->poisoned = true;

            // an image a shader stores through: a GPU write any RGB32 copy
            // of the buffer has to be made again after
            if (image && access != GL_READ_ONLY)
            {
                buf->data.writable_bound = GL_TRUE;
                mglNoteCopiedWritable(ctx, buf);
            }
        }
    }
}

void glMakeTextureHandleResidentARB(GLuint64 handle)
{
    GLMContext ctx = GET_CONTEXT();

    makeResident(ctx, __FUNCTION__, handle, false, true, GL_READ_ONLY);
}

void glMakeTextureHandleNonResidentARB(GLuint64 handle)
{
    GLMContext ctx = GET_CONTEXT();

    makeResident(ctx, __FUNCTION__, handle, false, false, 0);
}

void glMakeImageHandleResidentARB(GLuint64 handle, GLenum access)
{
    GLMContext ctx = GET_CONTEXT();

    if (access != GL_READ_ONLY && access != GL_WRITE_ONLY && access != GL_READ_WRITE)
    {
        bindlessError(ctx, __FUNCTION__, GL_INVALID_ENUM);
        return;
    }

    makeResident(ctx, __FUNCTION__, handle, true, true, access);
}

void glMakeImageHandleNonResidentARB(GLuint64 handle)
{
    GLMContext ctx = GET_CONTEXT();

    makeResident(ctx, __FUNCTION__, handle, true, false, 0);
}

static GLboolean isResident(GLMContext ctx, const char *func, GLuint64 handle, bool image)
{
    MglHandle *h = findHandle(ctx, handle);

    if (h == NULL || h->image != image)
    {
        bindlessError(ctx, func, GL_INVALID_OPERATION);
        return GL_FALSE;
    }

    return h->resident;
}

GLboolean glIsTextureHandleResidentARB(GLuint64 handle)
{
    GLMContext ctx = GET_CONTEXT();

    return isResident(ctx, __FUNCTION__, handle, false);
}

GLboolean glIsImageHandleResidentARB(GLuint64 handle)
{
    GLMContext ctx = GET_CONTEXT();

    return isResident(ctx, __FUNCTION__, handle, true);
}

// A sampler or image uniform declared for handles is a uvec2 underneath, so a
// handle is written the way two unsigned ints are.
void glUniformHandleui64ARB(GLint location, GLuint64 value)
{
    glUniform2ui(location, (GLuint)value, (GLuint)(value >> 32));
}

void glUniformHandleui64vARB(GLint location, GLsizei count, const GLuint64 *value)
{
    glUniform2uiv(location, count, (const GLuint *)value);
}

void glProgramUniformHandleui64ARB(GLuint program, GLint location, GLuint64 value)
{
    glProgramUniform2ui(program, location, (GLuint)value, (GLuint)(value >> 32));
}

void glProgramUniformHandleui64vARB(GLuint program, GLint location, GLsizei count, const GLuint64 *values)
{
    glProgramUniform2uiv(program, location, count, (const GLuint *)values);
}

void glVertexAttribL1ui64ARB(GLuint index, GLuint64EXT x)
{
    glVertexAttribI2ui(index, (GLuint)x, (GLuint)(x >> 32));
}

void glVertexAttribL1ui64vARB(GLuint index, const GLuint64EXT *v)
{
    glVertexAttribI2uiv(index, (const GLuint *)v);
}

void glGetVertexAttribLui64vARB(GLuint index, GLenum pname, GLuint64EXT *params)
{
    GLuint parts[4] = { 0 };

    glGetVertexAttribIuiv(index, pname, parts);

    if (params)
        *params = pname == GL_CURRENT_VERTEX_ATTRIB ? ((GLuint64EXT)parts[1] << 32) | parts[0] : parts[0];
}

#endif

// A deleted texture takes its handles with it
void mglBindlessForgetTexture(GLMContext ctx, Texture *tex)
{
    MglBindless *b = &ctx->bindless;

    for (GLuint i = 0; i < b->count; i++)
    {
        MglHandle *h = &b->handles[i];

        if (h->tex != tex)
            continue;

        ctx->mtl_funcs.mtlBindlessRelease(ctx, h);
        h->tex = NULL;
        h->resident = GL_FALSE;
        b->serial++;
    }
}

// a texture with a texture or image handle may not change (ARB_bindless_texture);
// handles belong to the share group, so one made in any context counts
bool mglBindlessTextureHasHandle(GLMContext ctx, Texture *tex)
{
    (void)ctx;
    return tex->has_handle;
}

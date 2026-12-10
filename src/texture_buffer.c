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
 * texture_buffer.c
 * MGL
 *
 * Buffer textures (GL_TEXTURE_BUFFER). A buffer texture is a 1D texture whose
 * storage is a buffer object, reinterpreted through a sized internal format,
 * read in a shader with texelFetch on a samplerBuffer.
 */

#include "glm_context.h"
#include "mgl_log.h"
#include "mgl_format_table.h"

void mglNoteCopiedWritable(GLMContext ctx, Buffer *ptr);
void mglUncountCopied(GLMContext ctx, Buffer *ptr);
bool mglBufferTextureSource(GLMContext ctx, const Texture *tex, Buffer **buf, GLintptr *offset, GLsizeiptr *size);

/* functions from buffers.c and textures.c that we call directly */
extern Buffer *findBuffer(GLMContext ctx, GLuint buffer);
extern Texture *findTexture(GLMContext ctx, GLuint texture);
extern Texture *currentTexture(GLMContext ctx, GLuint index);
extern Texture *getTex(GLMContext ctx, GLuint texture, GLenum target);

/* ---- valid sized internal formats for glTexBuffer / glTexBufferRange ----
   Per OpenGL 4.6 Core spec section 8.17 (Buffer Textures), table 8.16.
   Compressed, depth and stencil formats are not accepted.               */
static const GLenum kValidTexBufferFormats[] = {
    GL_R8, GL_R8_SNORM, GL_R16, GL_R16_SNORM, GL_R16F, GL_R32F,
    GL_R8I, GL_R16I, GL_R32I, GL_R8UI, GL_R16UI, GL_R32UI,

    GL_RG8, GL_RG8_SNORM, GL_RG16, GL_RG16_SNORM, GL_RG16F, GL_RG32F,
    GL_RG8I, GL_RG16I, GL_RG32I, GL_RG8UI, GL_RG16UI, GL_RG32UI,

    GL_RGB8, GL_RGB8_SNORM, GL_RGB16, GL_RGB16_SNORM, GL_RGB16F, GL_RGB32F,
    GL_RGB8I, GL_RGB16I, GL_RGB32I, GL_RGB8UI, GL_RGB16UI, GL_RGB32UI,
    GL_SRGB8,

    GL_RGBA8, GL_RGBA8_SNORM, GL_RGBA16, GL_RGBA16_SNORM, GL_RGBA16F, GL_RGBA32F,
    GL_RGBA8I, GL_RGBA16I, GL_RGBA32I, GL_RGBA8UI, GL_RGBA16UI, GL_RGBA32UI,
    GL_SRGB8_ALPHA8,

    GL_RGB10_A2, GL_RGB10_A2UI,
    GL_R11F_G11F_B10F,
    GL_RGB9_E5,
    GL_RGB565,

    GL_R3_G3_B2, GL_RGB4, GL_RGB5, GL_RGB10, GL_RGB12,
    GL_RGBA2, GL_RGBA4, GL_RGB5_A1, GL_RGBA12,
};

static bool is_valid_texbuffer_format(GLenum internalformat)
{
    for (size_t i = 0; i < sizeof(kValidTexBufferFormats) / sizeof(kValidTexBufferFormats[0]); i++)
        if (kValidTexBufferFormats[i] == internalformat)
            return true;

    return false;
}

/* ---- per-texture buffer binding side table ----
   The Texture struct lives in glm_context.h which we cannot modify, so buffer
   texture state is kept here, keyed by the texture name.                   */

#define MAX_BUFFER_TEXTURE_BINDINGS 128

typedef struct BufferTextureBinding_t {
    const void *group;          /* the share group the texture name is of */
    GLuint      texture;        /* texture object name */
    Buffer     *counted;        /* the buffer whose copy_views this RGB32 view
                                   adds to; NULL once that buffer is freed */
    GLuint      buffer;         /* buffer object name (0 = detached) */
    GLenum      internalformat;
    GLintptr    offset;         /* byte offset into the buffer */
    GLsizeiptr  size;           /* byte count; -1 means "whole buffer" */
    bool        in_use;
} BufferTextureBinding;

static BufferTextureBinding s_buf_tex_bindings[MAX_BUFFER_TEXTURE_BINDINGS];

// texture names are per share group: two groups' textures of one name are
// different textures
static BufferTextureBinding *find_buf_tex_binding(GLMContext ctx, GLuint texture)
{
    const void *group = ctx->state.share;

    for (int i = 0; i < MAX_BUFFER_TEXTURE_BINDINGS; i++)
        if (s_buf_tex_bindings[i].in_use && s_buf_tex_bindings[i].texture == texture &&
            s_buf_tex_bindings[i].group == group)
            return &s_buf_tex_bindings[i];

    return NULL;
}

static BufferTextureBinding *alloc_buf_tex_binding(GLMContext ctx, GLuint texture)
{
    BufferTextureBinding *bt = find_buf_tex_binding(ctx, texture);
    if (bt)
        return bt;

    for (int i = 0; i < MAX_BUFFER_TEXTURE_BINDINGS; i++)
    {
        if (!s_buf_tex_bindings[i].in_use)
        {
            s_buf_tex_bindings[i].in_use = true;
            s_buf_tex_bindings[i].group = ctx->state.share;
            s_buf_tex_bindings[i].counted = NULL;
            s_buf_tex_bindings[i].texture = texture;
            s_buf_tex_bindings[i].buffer = 0;
            s_buf_tex_bindings[i].internalformat = 0;
            s_buf_tex_bindings[i].offset = 0;
            s_buf_tex_bindings[i].size = -1;
            return &s_buf_tex_bindings[i];
        }
    }

    MGL_ERR("MGL: buffer texture binding table exhausted\n");
    return NULL;
}

static bool isRGB32(GLenum f)
{
    return f == GL_RGB32F || f == GL_RGB32I || f == GL_RGB32UI;
}

// A binding that ends: an RGB32 one was a view its buffer's copies serve.
// The buffer is the object it was made on, not whatever now has its name.
static void endBinding(GLMContext ctx, BufferTextureBinding *bt)
{
    Buffer *b = bt ? bt->counted : NULL;

    if (bt)
        bt->counted = NULL;
    if (b && b->data.copy_views && --b->data.copy_views == 0)
        mglUncountCopied(ctx, b);
}

// A buffer object is being freed: it stops counting, and no view's end
// reaches it, or a later buffer given its memory or name
void mglForgetBufferViews(GLMContext ctx, Buffer *ptr)
{
    mglUncountCopied(ctx, ptr);
    if (ptr->data.copy_views == 0)
        return;
    for (int i = 0; i < MAX_BUFFER_TEXTURE_BINDINGS; i++)
        if (s_buf_tex_bindings[i].in_use && s_buf_tex_bindings[i].counted == ptr)
            s_buf_tex_bindings[i].counted = NULL;
    ptr->data.copy_views = 0;
}

// The share group is going: its texture names go with it
void mglForgetGroupBufferTextures(const void *group)
{
    for (int i = 0; i < MAX_BUFFER_TEXTURE_BINDINGS; i++)
        if (s_buf_tex_bindings[i].in_use && s_buf_tex_bindings[i].group == group)
            memset(&s_buf_tex_bindings[i], 0, sizeof(s_buf_tex_bindings[i]));
}

// Whether some context of the group has buf where a shader or feedback
// writes it now: a storage, atomic counter or feedback binding, or an image
// unit with write access through a buffer texture viewing it
static bool bufferWritableNow(GLMContext ctx, Buffer *buf)
{
    MGLShareGroup *g = ctx->state.share;
    GLuint n = g ? g->context_count : 1;
    static const int kinds[3] = { _SHADER_STORAGE_BUFFER, _ATOMIC_COUNTER_BUFFER, _TRANSFORM_FEEDBACK_BUFFER };
    bool found = false;

    if (g)
        pthread_mutex_lock(&g->lock);
    for (GLuint c = 0; c < n && !found; c++)
    {
        GLMContext x = g ? g->contexts[c] : ctx;

        for (int k = 0; k < 3 && !found; k++)
            for (int i = 0; i < MAX_BUFFER_BASE_BINDINGS && !found; i++)
                found = x->state.buffer_base[kinds[k]].buffers[i].buf == buf;

        for (int i = 0; x->state.transform_feedback && i < MAX_TF_BUFFERS && !found; i++)
            found = x->state.transform_feedback->buffers[i].buf == buf;

        for (int u = 0; u < TEXTURE_UNITS && !found; u++)
        {
            ImageUnit *iu = &x->state.image_units[u];
            Buffer *src = NULL;
            GLintptr off;
            GLsizeiptr size;

            found = iu->tex && iu->tex->target == GL_TEXTURE_BUFFER && iu->access != GL_READ_ONLY &&
                    mglBufferTextureSource(ctx, iu->tex, &src, &off, &size) && src == buf;
        }

        // and a resident bindless image handle a shader stores through
        for (GLuint i = 0; i < x->bindless.count && !found; i++)
        {
            MglHandle *h = &x->bindless.handles[i];
            Buffer *src = NULL;
            GLintptr off;
            GLsizeiptr size;

            found = h->image && h->resident && h->access != GL_READ_ONLY && h->tex &&
                    h->tex->target == GL_TEXTURE_BUFFER &&
                    mglBufferTextureSource(ctx, h->tex, &src, &off, &size) && src == buf;
        }
    }
    if (g)
        pthread_mutex_unlock(&g->lock);

    return found;
}

// a deleted texture's entry goes, or a later texture given the same name
// inherits it, and the fixed table fills after 128 buffer textures
void mglForgetBufferTexture(GLMContext ctx, GLuint texture)
{
    BufferTextureBinding *bt = find_buf_tex_binding(ctx, texture);

    if (bt)
    {
        endBinding(ctx, bt);
        memset(bt, 0, sizeof(*bt));
    }
}

/* ---- internal helper shared by all four entry points ---- */

bool mglBindlessTextureHasHandle(GLMContext ctx, Texture *tex);

static void tex_buffer_impl(GLMContext ctx, Texture *tex, GLenum internalformat,
                            GLuint buffer, GLintptr offset, GLsizeiptr size,
                            bool is_range)
{
    /* a texture with a handle keeps its storage: the handle reads it, and the
       buffer it reads is marked for that when the handle is made resident */
    if (mglBindlessTextureHasHandle(ctx, tex))
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    /* detach path: buffer 0 unbinds the storage */
    if (buffer == 0)
    {
        BufferTextureBinding *bt = find_buf_tex_binding(ctx, tex->name);
        if (bt)
        {
            endBinding(ctx, bt);
            bt->buffer = 0;
            bt->internalformat = 0;
            bt->offset = 0;
            bt->size = -1;
        }

        /* release any Metal buffer texture we created */
        if (tex->mtl_data)
        {
            ctx->mtl_funcs.mtlDeleteMTLObj(ctx, tex->mtl_data);
            tex->mtl_data = NULL;
        }

        tex->internalformat = 0;
        tex->width = 0;
        tex->height = 0;
        tex->depth = 0;

        return;
    }

    /* validate the internal format */
    if (!is_valid_texbuffer_format(internalformat))
    {
        ERROR_RETURN(GL_INVALID_ENUM);
    }

    /* look up the buffer -- a name that is not a buffer object is an
       INVALID_OPERATION here, not an INVALID_VALUE (spec 8.9) */
    Buffer *buf = findBuffer(ctx, buffer);
    if (!buf)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    /* a buffer with no storage yet has nothing to texture from */
    if (buf->size == 0 || buf->data.buffer_data == 0)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    // an image unit may write it, and the texture holds its storage
    buf->data.gpu_written = buf->data.shader_bound = GL_TRUE;
    __atomic_store_n(&ctx->cpu_lag_epoch, UINT64_MAX, __ATOMIC_RELAXED);
    buf->data.texture_view = GL_TRUE;

    /* glTexBufferRange names its size; glTexBuffer takes the whole buffer */
    if (is_range && size <= 0)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (!is_range)
        size = buf->size - offset;

    /* validate the range */
    if (offset < 0)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (offset + size > buf->size)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    /* glTexBufferRange offset alignment */
    if (is_range)
    {
        GLint alignment = STATE_VAR(texture_buffer_offset_alignment);
        if (alignment <= 0)
            alignment = 1;

        if (offset % alignment != 0)
        {
            ERROR_RETURN(GL_INVALID_VALUE);
        }
    }

    /* store the binding in the side table */
    BufferTextureBinding *bt = alloc_buf_tex_binding(ctx, tex->name);
    if (!bt)
    {
        ERROR_RETURN(GL_OUT_OF_MEMORY);
    }

    // the view it had ends, and an RGB32 one starts: the buffer counts for
    // texel-fetch barriers while it has such views and the GPU may write it,
    // which for its first view is worked out from the bindings there are now
    endBinding(ctx, bt);
    if (isRGB32(internalformat))
    {
        buf->data.texture_copied = GL_TRUE;
        ctx->rgb32_copy_live = true;
        if (buf->data.copy_views++ == 0)
            buf->data.writable_bound = bufferWritableNow(ctx, buf);
        bt->counted = buf;

        // the texture may already sit on an image unit a shader writes through
        for (GLuint u = 0; u < TEXTURE_UNITS; u++)
            if (ctx->state.image_units[u].tex == tex && ctx->state.image_units[u].access != GL_READ_ONLY)
                buf->data.writable_bound = GL_TRUE;
        mglNoteCopiedWritable(ctx, buf);
    }

    bt->buffer = buffer;
    bt->internalformat = internalformat;
    bt->offset = offset;
    // glTexBuffer views the whole buffer, however its storage changes later
    bt->size = is_range ? size : -1;

    /* record the format and size on the texture object so queries
       (GL_TEXTURE_BUFFER_SIZE, GL_TEXTURE_INTERNAL_FORMAT etc.) work */
    tex->internalformat = internalformat;

    /* width holds the byte count; the renderer and query path derive the
       texel count from the format's element size */
    tex->width  = (GLuint)size;
    tex->height = 1;
    tex->depth  = 1;

    /* Release any previous Metal buffer texture. The renderer creates the
       actual MTLTexture lazily when the texture is bound for drawing, at
       which point the buffer's MTLBuffer is guaranteed to exist. */
    if (tex->mtl_data)
    {
        ctx->mtl_funcs.mtlDeleteMTLObj(ctx, tex->mtl_data);
        tex->mtl_data = NULL;
    }

    ctx->state.dirty_bits |= DIRTY_TEX;
}

// What the renderer needs to build the Metal texture: which buffer, and the
// byte range of it the texture sees. A size of -1 means the whole buffer.
// a buffer texture bound to an image unit a shader may write through
void mglNoteBufferTextureWritable(GLMContext ctx, const Texture *tex)
{
    Buffer *buf = NULL;
    GLintptr offset;
    GLsizeiptr size;

    if (mglBufferTextureSource(ctx, tex, &buf, &offset, &size) && buf)
    {
        buf->data.writable_bound = GL_TRUE;
        mglNoteCopiedWritable(ctx, buf);
    }
}

bool mglBufferTextureSource(GLMContext ctx, const Texture *tex, Buffer **buf,
                            GLintptr *offset, GLsizeiptr *size)
{
    BufferTextureBinding *bt = find_buf_tex_binding(ctx, tex->name);

    if (bt == NULL || bt->buffer == 0)
        return false;

    *buf = findBuffer(ctx, bt->buffer);

    if (*buf == NULL)
        return false;

    *offset = bt->offset;
    *size = bt->size < 0 ? (GLsizeiptr)(*buf)->size - bt->offset : bt->size;

    return true;
}

// What a level query reads from a buffer texture: its one level is the
// buffer range it views
bool mglBufferTextureLevelParam(GLMContext ctx, const Texture *tex, GLenum pname, GLint *out)
{
    BufferTextureBinding *bt = find_buf_tex_binding(ctx, tex->name);
    GLenum format = bt ? bt->internalformat : GL_RGBA8;
    Buffer *buf = NULL;
    GLintptr offset = 0;
    GLsizeiptr size = 0;
    bool bound = mglBufferTextureSource(ctx, tex, &buf, &offset, &size);
    size_t texel = mglFormatBytesPerRow(format, 1);

    switch (pname)
    {
        case GL_TEXTURE_BUFFER_DATA_STORE_BINDING: *out = bound ? (GLint)buf->name : 0; return true;
        case GL_TEXTURE_BUFFER_OFFSET:             *out = bound ? (GLint)offset : 0; return true;
        case GL_TEXTURE_BUFFER_SIZE:               *out = bound ? (GLint)size : 0; return true;
        case GL_TEXTURE_INTERNAL_FORMAT:           *out = (GLint)format; return true;
        case GL_TEXTURE_WIDTH:
        {
            // a range past the limit is not an error; the texture just stops there
            GLsizeiptr n = bound && texel ? size / (GLsizeiptr)texel : 0;
            GLint max = STATE_VAR(max_texture_buffer_size);
            *out = (GLint)(max > 0 && n > max ? max : n);
            return true;
        }
        case GL_TEXTURE_HEIGHT:
        case GL_TEXTURE_DEPTH:                     *out = bound ? 1 : 0; return true;
        case GL_TEXTURE_SAMPLES:                   *out = 0; return true;
        case GL_TEXTURE_FIXED_SAMPLE_LOCATIONS:    *out = GL_TRUE; return true;
        case GL_TEXTURE_COMPRESSED:                *out = GL_FALSE; return true;
        case GL_TEXTURE_RED_SIZE:                  *out = mglFormatComponentBits(format, GL_RED); return true;
        case GL_TEXTURE_GREEN_SIZE:                *out = mglFormatComponentBits(format, GL_GREEN); return true;
        case GL_TEXTURE_BLUE_SIZE:                 *out = mglFormatComponentBits(format, GL_BLUE); return true;
        case GL_TEXTURE_ALPHA_SIZE:                *out = mglFormatComponentBits(format, GL_ALPHA); return true;
        case GL_TEXTURE_DEPTH_SIZE:
        case GL_TEXTURE_STENCIL_SIZE:
        case GL_TEXTURE_SHARED_SIZE:               *out = 0; return true;
        case GL_TEXTURE_RED_TYPE:
        case GL_TEXTURE_GREEN_TYPE:
        case GL_TEXTURE_BLUE_TYPE:
        case GL_TEXTURE_ALPHA_TYPE:
        {
            GLenum channel = pname == GL_TEXTURE_RED_TYPE ? GL_RED : pname == GL_TEXTURE_GREEN_TYPE ? GL_GREEN :
                             pname == GL_TEXTURE_BLUE_TYPE ? GL_BLUE : GL_ALPHA;

            *out = mglFormatComponentBits(format, channel) ? (GLint)mglFormatComponentType(format) : GL_NONE;
            return true;
        }
        case GL_TEXTURE_DEPTH_TYPE:                *out = GL_NONE; return true;
    }

    return false;
}

/* ---- entry points ---- */

void mglTexBuffer(GLMContext ctx, GLenum target, GLenum internalformat, GLuint buffer)
{
    if (target != GL_TEXTURE_BUFFER)
    {
        ERROR_RETURN(GL_INVALID_ENUM);
    }

    // The spec's error list for TexBuffer has no "nothing bound" case, so the
    // default buffer texture is a legal target here.
    Texture *tex = getTex(ctx, 0, GL_TEXTURE_BUFFER);
    if (!tex)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    tex_buffer_impl(ctx, tex, internalformat, buffer, 0, 0, false);
}

void mglTexBufferRange(GLMContext ctx, GLenum target, GLenum internalformat,
                       GLuint buffer, GLintptr offset, GLsizeiptr size)
{
    if (target != GL_TEXTURE_BUFFER)
    {
        ERROR_RETURN(GL_INVALID_ENUM);
    }

    Texture *tex = currentTexture(ctx, _TEXTURE_BUFFER_TARGET);
    if (!tex)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    STATE_VAR(texture_binding_buffer) = tex->name;

    tex_buffer_impl(ctx, tex, internalformat, buffer, offset, size, true);
}

void mglTextureBuffer(GLMContext ctx, GLuint texture, GLenum internalformat, GLuint buffer)
{
    Texture *tex = findTexture(ctx, texture);
    if (!tex)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    // only a buffer texture takes a buffer
    ERROR_CHECK_RETURN(tex->target == GL_TEXTURE_BUFFER, GL_INVALID_OPERATION);

    tex_buffer_impl(ctx, tex, internalformat, buffer, 0, 0, false);
}

void mglTextureBufferRange(GLMContext ctx, GLuint texture, GLenum internalformat,
                           GLuint buffer, GLintptr offset, GLsizeiptr size)
{
    Texture *tex = findTexture(ctx, texture);
    if (!tex)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    // only a buffer texture takes a buffer
    ERROR_CHECK_RETURN(tex->target == GL_TEXTURE_BUFFER, GL_INVALID_OPERATION);

    tex_buffer_impl(ctx, tex, internalformat, buffer, offset, size, true);
}

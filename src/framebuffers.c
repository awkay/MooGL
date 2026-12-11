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
 * framebuffers.c
 * MGL
 *
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "glm_context.h"
#include "pixel_utils.h"
#include "mgl_format_table.h"
#include "utils.h"
#include "mgl_log.h"
#include "mgl_es.h"

#define RENDBUF_STATE(_val_)    ctx->state.renderbuffer->_val_

extern GLuint textureIndexFromTarget(GLMContext ctx, GLenum target);
extern Texture *newTexObj(GLMContext ctx, GLenum target);
extern Texture *findTexture(GLMContext ctx, GLuint texture);


#pragma mark renderbuffer logic

static Renderbuffer *newRenderbuffer(GLMContext ctx, GLuint renderbuffer)
{
    Renderbuffer *ptr;

    ptr = (Renderbuffer *)malloc(sizeof(Renderbuffer));

    if (ptr == NULL)
    {
        MGL_ERR("MGL Error: %s: out of memory allocating a Renderbuffer\n", __FUNCTION__);
        ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, NULL);
    }

    bzero(ptr, sizeof(Renderbuffer));

    ptr->name = renderbuffer;

    return ptr;
}

static Renderbuffer *getRenderbuffer(GLMContext ctx, GLuint renderbuffer)
{
    Renderbuffer *ptr;

    ptr = (Renderbuffer *)searchHashTable(&SHARED(renderbuffer_table), renderbuffer);

    if (!ptr)
    {
        ptr = newRenderbuffer(ctx, renderbuffer);

        insertHashElement(&SHARED(renderbuffer_table), renderbuffer, ptr);
    }

    return ptr;
}

static int isRenderBuffer(GLMContext ctx, GLuint renderbuffer)
{
    Renderbuffer *ptr;

    ptr = (Renderbuffer *)searchHashTable(&SHARED(renderbuffer_table), renderbuffer);

    if (ptr)
        return 1;

    return 0;
}

Renderbuffer *findRenderbuffer(GLMContext ctx, GLuint renderbuffer)
{
    Renderbuffer *ptr;

    ptr = (Renderbuffer *)searchHashTable(&SHARED(renderbuffer_table), renderbuffer);

    return ptr;
}

Framebuffer *currentFBOForType(GLMContext ctx, GLenum target)
{
    switch(target)
    {
        case GL_FRAMEBUFFER:
        case GL_DRAW_FRAMEBUFFER:
            return ctx->state.framebuffer;
            break;

        case GL_READ_FRAMEBUFFER:
            return ctx->state.readbuffer;
            break;

        default: ERROR_RETURN_VALUE(GL_INVALID_ENUM, NULL);
    }
}

#pragma mark framebuffer logic
// glDrawBuffers can name an attachment that does not exist yet, so the list is
// kept on the framebuffer and re-applied whenever the attachments change.
void mglApplyDrawBuffers(GLMContext ctx, Framebuffer *fbo)
{
    if (fbo == NULL)
        return;

    // which attachment each fragment output lands in is part of the pass
    fbo->dirty_bits |= DIRTY_FBO_BINDING;

    if (ctx->state.framebuffer == fbo)
        ctx->state.dirty_bits |= DIRTY_FBO;

    for (int i=0; i<MAX_COLOR_ATTACHMENTS; i++)
    {
        FBOAttachment *a = &fbo->color_attachments[i];

        // Only a renderbuffer carries this flag. The union holds a Texture
        // otherwise, and reading that as a Renderbuffer reads the wrong field.
        if (a->textarget == GL_RENDERBUFFER && a->buf.rbo)
            a->buf.rbo->is_draw_buffer = GL_FALSE;
    }

    for (GLsizei i=0; i<fbo->n_draw_buffers; i++)
    {
        GLenum b = fbo->draw_buffers[i];

        if (b < GL_COLOR_ATTACHMENT0 ||
            b >= GL_COLOR_ATTACHMENT0 + MAX_COLOR_ATTACHMENTS)
            continue;

        FBOAttachment *a = &fbo->color_attachments[b - GL_COLOR_ATTACHMENT0];

        if (a->textarget == GL_RENDERBUFFER && a->buf.rbo)
            a->buf.rbo->is_draw_buffer = GL_TRUE;
    }
}

static Framebuffer *newFramebuffer(GLMContext ctx, GLuint framebuffer)
{
    Framebuffer *ptr;

    ptr = (Framebuffer *)malloc(sizeof(Framebuffer));

    if (ptr == NULL)
    {
        MGL_ERR("MGL Error: %s: out of memory allocating a Framebuffer\n", __FUNCTION__);
        ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, NULL);
    }

    bzero(ptr, sizeof(Framebuffer));

    ptr->name = framebuffer;
    ptr->draw_buffer = GL_COLOR_ATTACHMENT0;
    ptr->draw_buffers[0] = GL_COLOR_ATTACHMENT0;
    ptr->read_buffer = GL_COLOR_ATTACHMENT0;
    ptr->n_draw_buffers = 1;

    return ptr;
}

static Framebuffer *getFramebuffer(GLMContext ctx, GLuint framebuffer)
{
    Framebuffer *ptr;

    ptr = (Framebuffer *)searchHashTable(&STATE(framebuffer_table), framebuffer);

    if (!ptr)
    {
        ptr = newFramebuffer(ctx, framebuffer);

        insertHashElement(&STATE(framebuffer_table), framebuffer, ptr);
    }

    return ptr;
}

static int isFramebuffer(GLMContext ctx, GLuint framebuffer)
{
    Framebuffer *ptr;

    ptr = (Framebuffer *)searchHashTable(&STATE(framebuffer_table), framebuffer);

    if (ptr)
        return 1;

    return 0;
}

Framebuffer *findFrameBuffer(GLMContext ctx, GLuint framebuffer)
{
    Framebuffer *ptr;

    ptr = (Framebuffer *)searchHashTable(&STATE(framebuffer_table), framebuffer);

    return ptr;
}

#pragma mark Framebuffer calls
GLboolean mglIsFramebuffer(GLMContext ctx, GLuint framebuffer)
{
    return isFramebuffer(ctx, framebuffer);
}

void mglGenFramebuffers(GLMContext ctx, GLsizei n, GLuint *framebuffers)
{
    // negative n would run past the caller's array
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(framebuffers, GL_INVALID_VALUE);

    while(n--)
    {
        *framebuffers++ = getNewName(&STATE(framebuffer_table));
    }
}

// GL_SAMPLES is whatever the attachments carry. An FBO with no attachments
// falls back to the count set with glFramebufferParameteri, and the window's
// framebuffer is single-sampled.
GLsizei mglFramebufferSamples(Framebuffer *fbo);

GLsizei mglDrawFramebufferSamples(GLMContext ctx)
{
    return mglFramebufferSamples(ctx->state.framebuffer);
}

GLsizei mglFramebufferSamples(Framebuffer *fbo)
{
    Texture *tex;

    if (fbo == NULL)
        return 0;

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        if (fbo->color_attachments[i].texture == 0)
            continue;

        tex = fbo->color_attachments[i].textarget == GL_RENDERBUFFER
                ? fbo->color_attachments[i].buf.rbo->tex
                : fbo->color_attachments[i].buf.tex;

        if (tex && tex->samples > 1)
            return tex->samples;
    }

    if (fbo->depth.texture)
    {
        tex = fbo->depth.textarget == GL_RENDERBUFFER
                ? fbo->depth.buf.rbo->tex : fbo->depth.buf.tex;

        if (tex && tex->samples > 1)
            return tex->samples;
    }

    if (fbo->stencil.texture)
    {
        tex = fbo->stencil.textarget == GL_RENDERBUFFER
                ? fbo->stencil.buf.rbo->tex : fbo->stencil.buf.tex;

        if (tex && tex->samples > 1)
            return tex->samples;
    }

    // Metal rasterises 1, 2, 4 or 8 samples; GL lets the count round up
    if (fbo->color_attachment_bitfield == 0 && !fbo->depth.texture && !fbo->stencil.texture)
    {
        GLsizei n = fbo->default_samples;

        return n <= 2 ? n : n <= 4 ? 4 : 8;
    }

    return 0;
}

// the read buffer in effect is the one the bound read framebuffer keeps
void mglSyncReadBuffer(GLMContext ctx)
{
    STATE(read_buffer) = STATE(readbuffer) ? STATE(readbuffer)->read_buffer : STATE(default_read_buffer);
}

// glClear only records what to clear; a framebuffer being left, deleted or
// reattached has to have it done first, or its images never see it. NULL is
// the default framebuffer.
void mglApplyClearsFor(GLMContext ctx, Framebuffer *fbo)
{
    bool pending = ctx->state.clear_framebuffer == fbo && ctx->state.clear_bitmask;

    for (int i = 0; fbo && !pending && i < MAX_COLOR_ATTACHMENTS; i++)
        pending = fbo->color_attachments[i].clear_bitmask != 0;

    if (fbo && !pending)
        pending = (fbo->depth.clear_bitmask | fbo->stencil.clear_bitmask) != 0;

    if (!pending || ctx->mtl_funcs.mtlApplyPendingClears == NULL)
        return;

    Framebuffer *bound = ctx->state.framebuffer;

    ctx->state.framebuffer = fbo;
    ctx->state.dirty_bits |= DIRTY_FBO;
    ctx->mtl_funcs.mtlApplyPendingClears(ctx);
    ctx->state.framebuffer = bound;
    ctx->state.dirty_bits |= DIRTY_FBO;
}

void mglBindFramebuffer(GLMContext ctx, GLenum target, GLuint framebuffer)
{
    Framebuffer *ptr;
    bool draw_changed = false;

    ERROR_CHECK_RETURN(target == GL_FRAMEBUFFER || target == GL_DRAW_FRAMEBUFFER || target == GL_READ_FRAMEBUFFER,
                       GL_INVALID_ENUM);

    if(framebuffer)
    {
        ptr = getFramebuffer(ctx, framebuffer);
        MGL_INFO("MGL: glBindFramebuffer target=%x fbo=%u ptr=%p\n", target, framebuffer, ptr);

        // re-attaches what it holds, which may make another context's
        // changes to it visible (5.3.2, 5.3.3 rule 4)
        if (ptr)
            mglNoteBind(ctx, &ptr->bound_at);
    }
    else
    {
        ptr = NULL;
        MGL_INFO("MGL: glBindFramebuffer target=%x fbo=0 (default framebuffer)\n", target);
    }

    if ((target == GL_FRAMEBUFFER || target == GL_DRAW_FRAMEBUFFER) && ctx->state.framebuffer != ptr)
    {
        mglApplyClearsFor(ctx, ctx->state.framebuffer);

        // Enough recorded work goes to the GPU at a framebuffer boundary, so it
        // starts on the frame early. Fewer, larger command buffers: one per
        // switch cost a commit each and left the GPU gaps between them.
        if (ctx->mtl_funcs.mtlCommitWork && ctx->work_since_commit >= MGL_COMMIT_WORK_BUDGET)
            ctx->mtl_funcs.mtlCommitWork(ctx);
    }

    Framebuffer *was_draw = ctx->state.framebuffer;

    switch(target) {
        case GL_DRAW_FRAMEBUFFER:
            ctx->state.framebuffer = ptr;
            break;

        case GL_READ_FRAMEBUFFER:
            ctx->state.readbuffer = ptr;
            break;

        case GL_FRAMEBUFFER:
            ctx->state.framebuffer = ptr;
            ctx->state.readbuffer = ptr;
            break;
    }

    draw_changed = (ctx->state.framebuffer != was_draw);

    // the draw buffer belongs to the framebuffer, so swap in the new one's
    if (ctx->state.framebuffer)
        STATE(draw_buffer) = ctx->state.framebuffer->draw_buffer;
    else
        STATE(draw_buffer) = STATE(default_draw_buffer);

    // rebinding the bound draw framebuffer, or binding only for reading,
    // leaves the render pass as it is unless its attachments changed
    if (draw_changed || (ctx->state.framebuffer && (ctx->state.framebuffer->dirty_bits & DIRTY_FBO_BINDING)))
        STATE(dirty_bits) |= DIRTY_FBO;

    if (target == GL_FRAMEBUFFER || target == GL_DRAW_FRAMEBUFFER)
        STATE(var.draw_framebuffer_binding) = framebuffer;

    if (target == GL_FRAMEBUFFER || target == GL_READ_FRAMEBUFFER)
        STATE(var.read_framebuffer_binding) = framebuffer;

    mglSyncReadBuffer(ctx);
}

void mglDeleteFramebuffers(GLMContext ctx, GLsizei n, const GLuint *framebuffers)
{
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    for (GLsizei i = 0; i < n; i++)
    {
        if (framebuffers[i] == 0)
            continue;
            
        Framebuffer *fbo = findFrameBuffer(ctx, framebuffers[i]);
        if (!fbo)
            continue;

        mglApplyClearsFor(ctx, fbo);
            
        // a bound one goes back to the window
        if (ctx->state.framebuffer == fbo)
            mglBindFramebuffer(ctx, GL_DRAW_FRAMEBUFFER, 0);
        if (ctx->state.readbuffer == fbo)
            mglBindFramebuffer(ctx, GL_READ_FRAMEBUFFER, 0);
            
        // Remove from hash table
        deleteHashElement(&STATE(framebuffer_table), framebuffers[i]);
        mglForgetObjectLabel(ctx, GL_FRAMEBUFFER, framebuffers[i], NULL);
        
        // Free the framebuffer
        free(fbo);
    }

    // a deleted texture or renderbuffer it was the last to hold can go now
    mglSweepRetiredTextures(ctx);
    mglSweepRetiredRenderbuffers(ctx);

    mglSyncReadBuffer(ctx);

    STATE(dirty_bits) |= DIRTY_FBO;
}

// The image an attachment points at, whichever way it was attached.
static Texture *attachmentImage(const FBOAttachment *a)
{
    if (a->textarget == GL_RENDERBUFFER)
        return a->buf.rbo ? a->buf.rbo->tex : NULL;

    return a->buf.tex;
}

// something is attached, whether or not it has storage yet: a renderbuffer
// with none makes the framebuffer incomplete, not empty
static bool attachmentUsed(const FBOAttachment *a)
{
    return a->textarget != 0 && a->texture != 0;
}

// How many layers a single-layer attachment may pick from at this level.
static GLuint attachmentLayers(const Texture *tex, GLuint level)
{
    switch (tex->target)
    {
        case GL_TEXTURE_3D:
            return tex->faces[0].levels[level].depth ? tex->faces[0].levels[level].depth : 1;
        case GL_TEXTURE_1D_ARRAY:
            return tex->height ? tex->height : 1;
        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            return tex->depth ? tex->depth : 1;
        case GL_TEXTURE_CUBE_MAP:
            return 6;
    }

    return 1;
}

// GL 4.6 9.4.1: the image exists, has size, the layer is inside it, and its
// format can be rendered to at this attachment point.
static bool attachmentComplete(const FBOAttachment *a, GLenum point)
{
    Texture *tex = attachmentImage(a);
    GLuint face = 0;

    if (tex == NULL)
        return false;

    if (a->textarget >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && a->textarget <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z)
        face = a->textarget - GL_TEXTURE_CUBE_MAP_POSITIVE_X;

    if (tex->faces[face].levels == NULL || a->level >= tex->mipmap_levels)
        return false;

    if (tex->faces[face].levels[a->level].width == 0 || tex->faces[face].levels[a->level].height == 0)
        return false;

    if (!a->layered && a->layer >= attachmentLayers(tex, a->level))
        return false;

    const MGLFormatDesc *fd = mglFormatDesc(tex->internalformat);

    if (fd == NULL)
        return false;

    if (point == GL_DEPTH_ATTACHMENT)
        return fd->kind == MGL_FMT_DEPTH || fd->kind == MGL_FMT_DEPTH_STENCIL;

    if (point == GL_STENCIL_ATTACHMENT)
        return fd->kind == MGL_FMT_STENCIL || fd->kind == MGL_FMT_DEPTH_STENCIL;

    // Anything uncompressed and colour that Metal can hold renders here. The
    // spec's required list is a floor, and refusing a format MGL does draw to
    // would break programs that work today.
    return (fd->kind == MGL_FMT_COLOR_FLOAT || fd->kind == MGL_FMT_COLOR_INT ||
            fd->kind == MGL_FMT_COLOR_UINT) && !mglFormatIsCompressed(tex->internalformat);
}

GLenum  mglCheckFramebufferStatus(GLMContext ctx, GLenum target);

// GL 4.6 9.4.4: clearing or drawing into an incomplete framebuffer is an
// error, and there is nothing for Metal to encode into besides.
bool mglDrawFramebufferComplete(GLMContext ctx)
{
    if (ctx->state.framebuffer == NULL ||
        mglCheckFramebufferStatus(ctx, GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE)
        return true;

    ctx->error_func(ctx, __FUNCTION__, GL_INVALID_FRAMEBUFFER_OPERATION);

    return false;
}

// GL 4.6 9.4.2. This used to answer COMPLETE for everything, and it read
// colour attachment 0's texture whether or not there was one.
GLenum  mglCheckFramebufferStatus(GLMContext ctx, GLenum target)
{
    Framebuffer *fbo = currentFBOForType(ctx, target);
    const FBOAttachment *all[MAX_COLOR_ATTACHMENTS + 2];
    GLenum points[MAX_COLOR_ATTACHMENTS + 2];
    int n = 0;

    // the default framebuffer is always complete; a bad target returns 0
    if (!fbo)
        return (ctx->state.error == GL_INVALID_ENUM) ? 0 : GL_FRAMEBUFFER_COMPLETE;

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS && i < STATE(max_color_attachments); i++)
        if (attachmentUsed(&fbo->color_attachments[i]))
        {
            all[n] = &fbo->color_attachments[i];
            points[n++] = GL_COLOR_ATTACHMENT0 + i;
        }

    if (attachmentUsed(&fbo->depth))
    {
        all[n] = &fbo->depth;
        points[n++] = GL_DEPTH_ATTACHMENT;
    }

    if (attachmentUsed(&fbo->stencil))
    {
        all[n] = &fbo->stencil;
        points[n++] = GL_STENCIL_ATTACHMENT;
    }

    // nothing attached is fine only when the defaults say how big it is
    if (n == 0)
        return (fbo->default_width > 0 && fbo->default_height > 0)
               ? GL_FRAMEBUFFER_COMPLETE : GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT;

    for (int i = 0; i < n; i++)
        if (!attachmentComplete(all[i], points[i]))
            return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;

#ifdef MGL_OGL_ES
    // ES 3.0 4.4.4: a mutable texture attached past its base level has to be
    // mipmap complete, and cube complete for a cube map
    for (int i = 0; ctx->es && i < n; i++)
    {
        Texture *tex = attachmentImage(all[i]);

        if (points[i] >= GL_COLOR_ATTACHMENT0 && points[i] < GL_COLOR_ATTACHMENT0 + MAX_COLOR_ATTACHMENTS &&
            !mglESColorRenderable(tex->internalformat))
            return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;

        // only sized formats are depth or stencil renderable
        if (tex->es_unsized_depth)
            return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;

        if (all[i]->textarget == GL_RENDERBUFFER || tex->immutable_storage ||
            all[i]->level == (GLint)tex->params.base_level)
            continue;

        TextureParameter mip = tex->params;

        mip.min_filter = GL_NEAREST_MIPMAP_NEAREST;
        mip.mag_filter = GL_NEAREST;

        if (all[i]->level < (GLint)tex->params.base_level || all[i]->level > (GLint)tex->params.max_level ||
            !mglTextureSamplingComplete(tex, &mip))
            return GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
    }
#endif

    // every image has to report the same sample count
    for (int i = 1; i < n; i++)
        if (attachmentImage(all[i])->samples != attachmentImage(all[0])->samples)
            return GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE;

    // GL 4.6 9.4.2: textures agree on fixed sample locations, and next to a
    // renderbuffer they all have them
    bool renderbuffer = false, fixed = false, variable = false;

    for (int i = 0; i < n; i++)
    {
        if (all[i]->textarget == GL_RENDERBUFFER)
            renderbuffer = true;
        else if (attachmentImage(all[i])->variable_sample_locations)
            variable = true;
        else
            fixed = true;
    }

    if (variable && (renderbuffer || fixed))
        return GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE;

    // layered or not, all of them; and layered ones all of one texture target
    for (int i = 1; i < n; i++)
    {
        if (all[i]->layered != all[0]->layered)
            return GL_FRAMEBUFFER_INCOMPLETE_LAYER_TARGETS;

        if (all[0]->layered && attachmentImage(all[i])->target != attachmentImage(all[0])->target)
            return GL_FRAMEBUFFER_INCOMPLETE_LAYER_TARGETS;
    }

    // Metal takes a separate depth image and stencil image, but a packed
    // depth-stencil one only as both halves of itself. GL allows saying so.
    if (attachmentUsed(&fbo->depth) && attachmentUsed(&fbo->stencil))
    {
        Texture *d = attachmentImage(&fbo->depth), *st = attachmentImage(&fbo->stencil);
        bool packed = mglFormatKind(d->internalformat) == MGL_FMT_DEPTH_STENCIL ||
                      mglFormatKind(st->internalformat) == MGL_FMT_DEPTH_STENCIL;
        bool same = d == st && fbo->depth.level == fbo->stencil.level &&
                    fbo->depth.layer == fbo->stencil.layer;

        if (packed && !same)
            return GL_FRAMEBUFFER_UNSUPPORTED;
    }

    return GL_FRAMEBUFFER_COMPLETE;
}

#pragma mark Renderbuffer calls
GLboolean mglIsRenderbuffer(GLMContext ctx, GLuint renderbuffer)
{
    return isRenderBuffer(ctx, renderbuffer);
}

void mglGenRenderbuffers(GLMContext ctx, GLsizei n, GLuint *renderbuffers)
{
    // negative n would run past the caller's array
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(renderbuffers, GL_INVALID_VALUE);

    while(n--)
    {
        *renderbuffers++ = getNewName(&SHARED(renderbuffer_table));
    }
}

void mglBindRenderbuffer(GLMContext ctx, GLenum target, GLuint renderbuffer)
{
    Renderbuffer    *ptr;

    // if (ctx->state.framebuffer == NULL)
    // {
    //     // no fbo bound..
    //     assert(0);
    // }

    ERROR_CHECK_RETURN(target == GL_RENDERBUFFER, GL_INVALID_ENUM);

    if (renderbuffer)
    {
        ptr = getRenderbuffer(ctx, renderbuffer);

        ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

        // may make another context's changes visible (5.3.3 rule 4)
        mglNoteBind(ctx, &ptr->bound_at);
    }
    else
    {
        ptr = NULL;
    }

    ctx->state.renderbuffer = ptr;
    // no dirty state
}

static void detachRenderbuffer(Framebuffer *fbo, Renderbuffer *rbo)
{
    FBOAttachment *points[MAX_COLOR_ATTACHMENTS + 2];
    int count = 0;

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
        points[count++] = &fbo->color_attachments[i];

    points[count++] = &fbo->depth;
    points[count++] = &fbo->stencil;

    for (int i = 0; i < count; i++)
    {
        FBOAttachment *a = points[i];

        if (a->textarget == GL_RENDERBUFFER && a->buf.rbo == rbo)
        {
            a->buf.rbo = NULL;
            a->textarget = 0;
            a->texture = 0;
            a->dirty_bits |= DIRTY_FBO_BINDING;
        }
    }

    fbo->dirty_bits |= DIRTY_FBO_BINDING;
}

static bool framebufferHoldsRenderbuffer(GLMContext ctx, const Renderbuffer *rbo)
{
    for (size_t k = 0; k < STATE(framebuffer_table).size; k++)
    {
        Framebuffer *fb = (Framebuffer *)STATE(framebuffer_table).keys[k].data;

        if (fb == NULL)
            continue;

        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
            if (fb->color_attachments[i].textarget == GL_RENDERBUFFER && fb->color_attachments[i].buf.rbo == rbo)
                return true;

        if ((fb->depth.textarget == GL_RENDERBUFFER && fb->depth.buf.rbo == rbo) ||
            (fb->stencil.textarget == GL_RENDERBUFFER && fb->stencil.buf.rbo == rbo))
            return true;
    }

    return false;
}

// new storage for a renderbuffer: a pass open on a framebuffer that holds it
// still draws into the old, so the next clear or draw starts one on the new
static void markFramebuffersHoldingRenderbuffer(GLMContext ctx, const Renderbuffer *rbo)
{
    for (size_t k = 0; k < STATE(framebuffer_table).size; k++)
    {
        Framebuffer *fb = (Framebuffer *)STATE(framebuffer_table).keys[k].data;
        bool holds = false;

        if (fb == NULL)
            continue;

        for (int i = 0; i < MAX_COLOR_ATTACHMENTS && !holds; i++)
            holds = fb->color_attachments[i].textarget == GL_RENDERBUFFER && fb->color_attachments[i].buf.rbo == rbo;

        if (holds || (fb->depth.textarget == GL_RENDERBUFFER && fb->depth.buf.rbo == rbo) ||
            (fb->stencil.textarget == GL_RENDERBUFFER && fb->stencil.buf.rbo == rbo))
            fb->dirty_bits |= DIRTY_FBO_BINDING;
    }
}

static void freeRenderbuffer(GLMContext ctx, Renderbuffer *rbo)
{
    if (ctx->state.renderbuffer == rbo)
        ctx->state.renderbuffer = NULL;

    if (rbo->tex)
        mglFreeTextureObject(ctx, rbo->tex);

    free(rbo);
}

static void retireRenderbuffer(GLMContext ctx, Renderbuffer *rbo)
{
    Renderbuffer **grown = (Renderbuffer **)realloc(SHARED(retired_renderbuffers),
                                                    (SHARED(retired_renderbuffer_count) + 1) * sizeof(Renderbuffer *));

    // with nowhere to note it, keeping it is safer than freeing it
    if (grown == NULL)
        return;

    SHARED(retired_renderbuffers) = grown;
    SHARED(retired_renderbuffers)[SHARED(retired_renderbuffer_count)++] = rbo;
}

// a deleted renderbuffer goes once no framebuffer holds it any more
void mglSweepRetiredRenderbuffers(GLMContext ctx)
{
    GLuint kept = 0;

    for (GLuint i = 0; i < SHARED(retired_renderbuffer_count); i++)
    {
        Renderbuffer *rbo = SHARED(retired_renderbuffers)[i];

        if (framebufferHoldsRenderbuffer(ctx, rbo))
            SHARED(retired_renderbuffers)[kept++] = rbo;
        else
            freeRenderbuffer(ctx, rbo);
    }

    SHARED(retired_renderbuffer_count) = kept;
}

void mglDeleteRenderbuffers(GLMContext ctx, GLsizei n, const GLuint *renderbuffers)
{
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    if (n == 0)
        return;

    ERROR_CHECK_RETURN(renderbuffers, GL_INVALID_VALUE);

    for (GLsizei i = 0; i < n; i++)
    {
        Renderbuffer *rbo;

        // GL ignores 0 and any name that was never generated
        if (renderbuffers[i] == 0)
            continue;

        rbo = findRenderbuffer(ctx, renderbuffers[i]);

        if (!rbo)
            continue;

        if (ctx->state.renderbuffer == rbo)
            ctx->state.renderbuffer = NULL;

        // GL detaches a deleted renderbuffer from the framebuffers bound now
        // and nowhere else: one that is not bound keeps it, so the object
        // lives on without its name until that framebuffer lets it go
        if (STATE(framebuffer))
            detachRenderbuffer(STATE(framebuffer), rbo);

        if (STATE(readbuffer) && STATE(readbuffer) != STATE(framebuffer))
            detachRenderbuffer(STATE(readbuffer), rbo);

        deleteHashElement(&SHARED(renderbuffer_table), renderbuffers[i]);
        mglForgetObjectLabel(ctx, GL_RENDERBUFFER, renderbuffers[i], NULL);

        if (mglHoldIfUsedElsewhere(ctx, GL_RENDERBUFFER, rbo))
            continue;

        if (framebufferHoldsRenderbuffer(ctx, rbo))
            retireRenderbuffer(ctx, rbo);
        else
            freeRenderbuffer(ctx, rbo);
    }

    mglSweepHeldObjects(ctx);
    STATE(dirty_bits) |= DIRTY_FBO;
}

static void renderbufferStorage(GLMContext ctx, Renderbuffer *rbo, GLsizei samples,
                                GLenum internalformat, GLsizei width, GLsizei height)
{
    Texture *tex;

    ERROR_CHECK_RETURN(rbo, GL_INVALID_OPERATION);

    // only something a framebuffer can draw into makes a renderbuffer
    const MGLFormatDesc *fd = mglFormatDesc(mglFormatSizedForBase(internalformat));
    bool renderable = fd->gl_format != 0 && !mglFormatIsCompressed(internalformat) &&
                      (fd->color_renderable || fd->kind == MGL_FMT_DEPTH ||
                       fd->kind == MGL_FMT_STENCIL || fd->kind == MGL_FMT_DEPTH_STENCIL);

    ERROR_CHECK_RETURN(renderable, GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(width >= 0 && height >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(samples >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(width <= (GLsizei)STATE(var.max_renderbuffer_size), GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(height <= (GLsizei)STATE(var.max_renderbuffer_size), GL_INVALID_VALUE);

    // integer formats have their own, lower, limit
    GLuint most = (fd->kind == MGL_FMT_COLOR_INT || fd->kind == MGL_FMT_COLOR_UINT)
                ? STATE(var.max_integer_samples) : STATE(var.max_samples);

    ERROR_CHECK_RETURN((GLuint)samples <= most, GL_INVALID_OPERATION);

    // re-specifying replaces the old image
    if (rbo->tex)
    {
        mglFreeTextureObject(ctx, rbo->tex);
        rbo->tex = NULL;
    }

    tex = newTexObj(ctx, GL_RENDERBUFFER);

    ERROR_CHECK_RETURN(tex, GL_OUT_OF_MEMORY);

    createTextureLevel(ctx, tex, 0, 0, false, internalformat, width, height, 1, 0, 0, NULL, false);

    tex->access = GL_READ_WRITE;
    tex->is_render_target = true;
    tex->samples = mglRoundSamples(samples);

    rbo->tex = tex;
    rbo->dirty_bits |= DIRTY_FBO_BINDING;
    markFramebuffersHoldingRenderbuffer(ctx, rbo);

    STATE(dirty_bits) |= DIRTY_FBO;
}

void mglRenderbufferStorage(GLMContext ctx, GLenum target, GLenum internalformat, GLsizei width, GLsizei height)
{
    ERROR_CHECK_RETURN(target == GL_RENDERBUFFER, GL_INVALID_ENUM);

    renderbufferStorage(ctx, ctx->state.renderbuffer, 0, internalformat, width, height);
}

static void getRenderbufferParameter(GLMContext ctx, Renderbuffer *rbo, GLenum pname, GLint *params)
{
    Texture *tex;

    ERROR_CHECK_RETURN(rbo, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    tex = rbo->tex;

    // legal to query before storage is given; the image is just 0x0
    if (!tex)
    {
        switch(pname)
        {
            case GL_RENDERBUFFER_WIDTH:
            case GL_RENDERBUFFER_HEIGHT:
            case GL_RENDERBUFFER_SAMPLES:
                *params = 0;
                return;

            // ES 3.0 6.1.15 starts a renderbuffer at GL_RGBA4
            case GL_RENDERBUFFER_INTERNAL_FORMAT:
                *params = GL_RGBA;
#ifdef MGL_OGL_ES
                if (ctx->es)
                    *params = GL_RGBA4;
#endif
                return;

            case GL_RENDERBUFFER_RED_SIZE:
            case GL_RENDERBUFFER_GREEN_SIZE:
            case GL_RENDERBUFFER_BLUE_SIZE:
            case GL_RENDERBUFFER_ALPHA_SIZE:
            case GL_RENDERBUFFER_DEPTH_SIZE:
            case GL_RENDERBUFFER_STENCIL_SIZE:
                *params = 0;
                return;

            default:
                ERROR_RETURN(GL_INVALID_ENUM);
        }
    }

    switch(pname)
    {
        case GL_RENDERBUFFER_WIDTH:
            *params = tex->width; return;

        case GL_RENDERBUFFER_HEIGHT:
            *params = tex->height; return;

        case GL_RENDERBUFFER_INTERNAL_FORMAT:
            *params = tex->internalformat; return;

        case GL_RENDERBUFFER_SAMPLES:
            *params = tex->samples; return;

        case GL_RENDERBUFFER_RED_SIZE:
            *params = bitcountForInternalFormat(tex->internalformat, GL_RED); return;

        case GL_RENDERBUFFER_GREEN_SIZE:
            *params = bitcountForInternalFormat(tex->internalformat, GL_GREEN); return;

        case GL_RENDERBUFFER_BLUE_SIZE:
            *params = bitcountForInternalFormat(tex->internalformat, GL_BLUE); return;

        case GL_RENDERBUFFER_ALPHA_SIZE:
            *params = bitcountForInternalFormat(tex->internalformat, GL_ALPHA); return;

        case GL_RENDERBUFFER_DEPTH_SIZE:
            *params = bitcountForInternalFormat(tex->internalformat, GL_DEPTH_COMPONENT); return;

        case GL_RENDERBUFFER_STENCIL_SIZE:
            *params = bitcountForInternalFormat(tex->internalformat, GL_STENCIL_INDEX); return;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

void mglGetRenderbufferParameteriv(GLMContext ctx, GLenum target, GLenum pname, GLint *params)
{
    ERROR_CHECK_RETURN(target == GL_RENDERBUFFER, GL_INVALID_ENUM);

    getRenderbufferParameter(ctx, ctx->state.renderbuffer, pname, params);
}


#pragma mark Framebuffer Texture Bind calls
FBOAttachment *getFBOAttachment(GLMContext ctx, Framebuffer *fbo, GLenum attachment)
{
    switch(attachment)
    {
        case GL_DEPTH_ATTACHMENT:
        case GL_DEPTH_STENCIL_ATTACHMENT:
            return &fbo->depth;
            break;

        case GL_STENCIL_ATTACHMENT:
            return &fbo->stencil;
            break;

        default:
            attachment = attachment - GL_COLOR_ATTACHMENT0;

            // anything that isn't a real colour attachment lands here too,
            // so bound it rather than indexing off the end of the array
            if (attachment >= MAX_COLOR_ATTACHMENTS)
                return NULL;

            return &fbo->color_attachments[attachment];
            break;
    }
}

bool isColorAttachment(GLMContext ctx, GLuint attachment)
{
    return ((attachment >= GL_COLOR_ATTACHMENT0) &&
            (attachment < (GL_COLOR_ATTACHMENT0 + STATE(max_color_attachments))));
}

// COLOR_ATTACHMENTm past the limit is a real name used wrongly; anything
// else is not a name at all
static GLenum attachmentError(GLuint attachment)
{
    return (attachment >= GL_COLOR_ATTACHMENT0 && attachment <= GL_COLOR_ATTACHMENT31)
           ? GL_INVALID_OPERATION : GL_INVALID_ENUM;
}

bool isCubeMapTarget(GLMContext ctx, GLuint textarget)
{
    return ((textarget >= GL_TEXTURE_CUBE_MAP_POSITIVE_X) &&
            (textarget <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z));
}

void framebufferTexture(GLMContext ctx, GLenum target, GLenum attachment_type, GLenum attachment, GLenum textarget, GLuint texture, GLint level, GLint layer)
{
    Framebuffer *fbo;
    Texture *tex;
    FBOAttachment *fbo_attachment_ptr;

    fbo = currentFBOForType(ctx, target);

    // NULL means a bad target, or the default framebuffer, which has no attachments
    ERROR_CHECK_RETURN(fbo, GL_INVALID_OPERATION);

    mglApplyClearsFor(ctx, fbo);

    // Log FBO texture attachments for large textures (framebuffer size)
    if (texture != 0) {
        Texture *t = findTexture(ctx, texture);
        if (t && t->width >= 640 && t->height >= 400) {
            MGL_INFO("MGL DEBUG: FBO attach tex %u (%dx%d) to FBO %u attachment 0x%x\n",
                    texture, t->width, t->height, fbo ? fbo->name : 0, attachment);
        }
    }

    switch(attachment)
    {
        case GL_DEPTH_ATTACHMENT:
        case GL_STENCIL_ATTACHMENT:
        case GL_DEPTH_STENCIL_ATTACHMENT:
            break;

        default:
            if (isColorAttachment(ctx, attachment))
            {
                GLuint index;

                index = attachment - GL_COLOR_ATTACHMENT0;
                if (texture)
                {
                    fbo->color_attachment_bitfield |= (0x1 << index);
                }
                else
                {
                    fbo->color_attachment_bitfield &= ~(0x1 << index);
                }
                break;
            }

            ERROR_RETURN(attachmentError(attachment));
    }

    if (texture)
    {
        tex = findTexture(ctx, texture);

#ifdef MGL_OGL_ES
        ERROR_CHECK_RETURN(tex || !ctx->es, GL_INVALID_OPERATION);
#endif
        ERROR_CHECK_RETURN(tex, GL_INVALID_VALUE);

        // a buffer texture is not an image a framebuffer can hold
        ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_BUFFER, GL_INVALID_OPERATION);

        // glFramebufferTexture has no textarget, so take the texture's own
        if (textarget == GL_NONE)
            textarget = tex->target;

        switch(textarget)
        {
            case GL_TEXTURE_BUFFER:
            case GL_TEXTURE_1D:
            case GL_TEXTURE_2D:
            case GL_TEXTURE_3D:
            case GL_TEXTURE_RECTANGLE:
            case GL_TEXTURE_1D_ARRAY:
            case GL_TEXTURE_2D_ARRAY:
            case GL_TEXTURE_2D_MULTISAMPLE:
            case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
            case GL_TEXTURE_CUBE_MAP:
            case GL_TEXTURE_CUBE_MAP_ARRAY:
                break;

            default:
                if (tex->target == GL_TEXTURE_CUBE_MAP)
                {
                    if (isCubeMapTarget(ctx, textarget))
                    {
                        break;
                    }
                }

                STATE(error) = GL_INVALID_OPERATION;
                return;

                break;
        }

        if (level < 0)
        {
            STATE(error) = GL_INVALID_VALUE;
            return;
        }

        // only a level no texture of this target could have is an error; one
        // this texture lacks leaves the framebuffer incomplete
        {
            GLuint biggest = textarget == GL_TEXTURE_3D ? STATE_VAR(max_3d_texture_size) :
                             isCubeMapTarget(ctx, textarget) ? STATE_VAR(max_cube_map_texture_size) :
                             STATE_VAR(max_texture_size);

            if (biggest && level > ilog2(biggest))
            {
                STATE(error) = GL_INVALID_VALUE;
                return;
            }

            // GL 4.6 9.2.8: an immutable texture has exactly the levels it was given
            if (tex->immutable_storage && level >= (GLint)tex->mipmap_levels)
            {
                STATE(error) = GL_INVALID_VALUE;
                return;
            }
        }

        if (level > 0)
        {
            switch(textarget)
            {
                // If textarget is GL_TEXTURE_RECTANGLE, GL_TEXTURE_2D_MULTISAMPLE, or GL_TEXTURE_2D_MULTISAMPLE_ARRAY, then level must be zero.
                case GL_TEXTURE_RECTANGLE:
                case GL_TEXTURE_2D_MULTISAMPLE:
                case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
                    STATE(error) = GL_INVALID_VALUE;
                    return;

                // if textarget is GL_TEXTURE_3D, then level must be greater than or equal to zero and less than or equal to $log_2$ of the value of GL_MAX_3D_TEXTURE_SIZE.
                case GL_TEXTURE_3D:
                    if (level > ilog2(STATE_VAR(max_3d_texture_size)))
                    {
                        ERROR_RETURN(GL_INVALID_VALUE);
                        return;
                    }
                    break;

                default:
                    if (tex->target == GL_TEXTURE_CUBE_MAP)
                    {
                        // if textarget is one of GL_TEXTURE_CUBE_MAP_POSITIVE_X, GL_TEXTURE_CUBE_MAP_POSITIVE_Y, GL_TEXTURE_CUBE_MAP_POSITIVE_Z, GL_TEXTURE_CUBE_MAP_NEGATIVE_X, GL_TEXTURE_CUBE_MAP_NEGATIVE_Y, or GL_TEXTURE_CUBE_MAP_NEGATIVE_Z, then level must be greater than or equal to zero and less than or equal to $log_2$ of the value of GL_MAX_CUBE_MAP_TEXTURE_SIZE.

                        if (isCubeMapTarget(ctx, textarget))
                        {
                            if (level >=0 && level <= ilog2(STATE_VAR(max_texture_size)))
                            {
                                break;
                            }

                            ERROR_RETURN(GL_INVALID_VALUE);
                            return;
                        }
                    }
                    else if (level > (GLint)ilog2(STATE_VAR(max_texture_size)))
                    {
                        // For all other values of textarget, level must be greater than or equal to zero and less than or equal to $log_2$ of the value of GL_MAX_TEXTURE_SIZE.


                        ERROR_RETURN(GL_INVALID_VALUE);
                        return;
                    }
                    break;
            }
        }
    }
    else
    {
        // ignore all error checking
        tex = NULL;
    }

    fbo_attachment_ptr = getFBOAttachment(ctx, fbo, attachment);

    fbo_attachment_ptr->texture = texture;
    fbo_attachment_ptr->textarget = textarget;
    fbo_attachment_ptr->level = level;
    fbo_attachment_ptr->layer = layer;
    fbo_attachment_ptr->layered = attachment_type == GL_NONE && tex &&
                                  (tex->target == GL_TEXTURE_3D || tex->target == GL_TEXTURE_1D_ARRAY ||
                                   tex->target == GL_TEXTURE_2D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP ||
                                   tex->target == GL_TEXTURE_CUBE_MAP_ARRAY ||
                                   tex->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY);
    fbo_attachment_ptr->clear_bitmask = 0;
    fbo_attachment_ptr->clear_color[0] = 0.f;
    fbo_attachment_ptr->clear_color[1] = 0.f;
    fbo_attachment_ptr->clear_color[2] = 0.f;
    fbo_attachment_ptr->clear_color[3] = 0.f;
    fbo_attachment_ptr->buf.tex = tex;

    mglApplyDrawBuffers(ctx, fbo);

    if (attachment == GL_DEPTH_STENCIL_ATTACHMENT)
    {
        fbo->stencil = fbo->depth;
    }

    fbo->dirty_bits |= DIRTY_FBO_BINDING;

    // the draw has to notice, not just the framebuffer
    STATE(dirty_bits) |= DIRTY_FBO;

    // what this attachment replaced may have been all that kept one alive
    mglSweepRetiredTextures(ctx);
    mglSweepRetiredRenderbuffers(ctx);
}

/*
 target
 Specifies the target to which the framebuffer is bound for all commands except glNamedFramebufferTexture.

 framebuffer
 Specifies the name of the framebuffer object for glNamedFramebufferTexture.

 attachment
 Specifies the attachment point of the framebuffer.

 textarget
 For glFramebufferTexture1D, glFramebufferTexture2D and glFramebufferTexture3D, specifies what type of texture is expected in the texture parameter, or for cube map textures, which face is to be attached.

 texture
 Specifies the name of an existing texture object to attach.

 level
 Specifies the mipmap level of the texture object to attach.
 */

void mglFramebufferTexture(GLMContext ctx, GLenum target, GLenum attachment, GLuint texture, GLint level)
{
    framebufferTexture(ctx, target, GL_NONE, attachment, GL_NONE, texture, level, 0);
}


// glFramebufferTextureND only takes a texture whose own target is textarget
static bool textargetMatchesTexture(GLMContext ctx, GLenum textarget, GLuint texture)
{
    Texture *tex;

    if (texture == 0)
        return true;

    tex = findTexture(ctx, texture);

    // a bad name, or a name never bound to a target: the attach path reports it
    if (tex == NULL || tex->target == 0)
        return true;

    if (tex->target == GL_TEXTURE_CUBE_MAP && isCubeMapTarget(ctx, textarget))
        return true;

    return tex->target == textarget;
}

void mglFramebufferTexture1D(GLMContext ctx, GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level)
{
    ERROR_CHECK_RETURN(textarget == GL_TEXTURE_1D, GL_INVALID_ENUM);

    ERROR_CHECK_RETURN(textargetMatchesTexture(ctx, textarget, texture), GL_INVALID_OPERATION);

    framebufferTexture(ctx, target, GL_TEXTURE_1D, attachment, textarget, texture, level, 0);
}

void mglFramebufferTexture2D(GLMContext ctx, GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level)
{
    switch(textarget)
    {
        case GL_TEXTURE_2D:
        case GL_TEXTURE_RECTANGLE:
        case GL_TEXTURE_2D_MULTISAMPLE:
            break;

        default:
            if (isCubeMapTarget(ctx, textarget))
            {
                break;
            }

            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(textargetMatchesTexture(ctx, textarget, texture), GL_INVALID_OPERATION);

    framebufferTexture(ctx, target, GL_TEXTURE_2D, attachment, textarget, texture, level, 0);
}

void mglFramebufferTexture3D(GLMContext ctx, GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level, GLint zoffset)
{
    ERROR_CHECK_RETURN(textarget == GL_TEXTURE_3D, GL_INVALID_ENUM);

    ERROR_CHECK_RETURN(textargetMatchesTexture(ctx, textarget, texture), GL_INVALID_OPERATION);

    framebufferTexture(ctx, target, GL_TEXTURE_3D, attachment, textarget, texture, level, zoffset);
}

void mglFramebufferTextureLayer(GLMContext ctx, GLenum target, GLenum attachment, GLuint texture, GLint level, GLint layer)
{
    // the layer has to fit the kind of texture it names
    Texture *t = texture ? findTexture(ctx, texture) : NULL;

    // here a name that is not a texture is the wrong object, not a bad value
    ERROR_CHECK_RETURN(texture == 0 || t, GL_INVALID_OPERATION);

    if (t)
    {
        // GL 4.6 9.2.8: only textures with layers or faces
        ERROR_CHECK_RETURN(t->target == GL_TEXTURE_3D || t->target == GL_TEXTURE_1D_ARRAY ||
                           t->target == GL_TEXTURE_2D_ARRAY || t->target == GL_TEXTURE_CUBE_MAP ||
                           t->target == GL_TEXTURE_CUBE_MAP_ARRAY || t->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY,
                           GL_INVALID_OPERATION);

        GLint most = t->target == GL_TEXTURE_3D ? (GLint)STATE_VAR(max_3d_texture_size)
                                                : (GLint)STATE_VAR(max_array_texture_layers);

        ERROR_CHECK_RETURN(layer >= 0 && layer < most, GL_INVALID_VALUE);
    }

    framebufferTexture(ctx, target, GL_TEXTURE_3D, attachment, GL_TEXTURE_3D, texture, level, layer);
}


void mglFramebufferRenderbuffer(GLMContext ctx, GLenum target, GLenum attachment, GLenum renderbuffertarget, GLuint renderbuffer)
{
    Framebuffer *fbo;
    Renderbuffer *rbo;
    FBOAttachment *fbo_attachment_ptr;

    ERROR_CHECK_RETURN(renderbuffertarget == GL_RENDERBUFFER, GL_INVALID_ENUM);

    fbo = currentFBOForType(ctx, target);

    // NULL means a bad target, or the default framebuffer, which has no attachments
    ERROR_CHECK_RETURN(fbo, GL_INVALID_OPERATION);

    mglApplyClearsFor(ctx, fbo);

    switch(attachment)
    {
        case GL_DEPTH_ATTACHMENT:
        case GL_DEPTH_STENCIL_ATTACHMENT:
        case GL_STENCIL_ATTACHMENT:
            break;

        default:
            if (isColorAttachment(ctx, attachment))
            {
                GLuint index;

                index = attachment - GL_COLOR_ATTACHMENT0;
                if (renderbuffer)
                {
                    fbo->color_attachment_bitfield |= (0x1 << index);
                }
                else
                {
                    fbo->color_attachment_bitfield &= ~(0x1 << index);
                }
                break;
            }

            ERROR_RETURN(attachmentError(attachment));
    }

    if (renderbuffer)
    {
        rbo = findRenderbuffer(ctx, renderbuffer);

        ERROR_CHECK_RETURN(rbo, GL_INVALID_OPERATION);
    }
    else
    {
        rbo = NULL;
    }

    fbo_attachment_ptr = getFBOAttachment(ctx, fbo, attachment);

    fbo_attachment_ptr->textarget = GL_RENDERBUFFER;
    fbo_attachment_ptr->layered = GL_FALSE;
    fbo_attachment_ptr->texture = renderbuffer;
    fbo_attachment_ptr->level = 0;
    fbo_attachment_ptr->buf.rbo = rbo;

    mglApplyDrawBuffers(ctx, fbo);

    if (rbo)
        rbo->is_draw_buffer = GL_FALSE;

    if (attachment == GL_DEPTH_STENCIL_ATTACHMENT)
    {
        fbo->stencil = fbo->depth;
    }

    fbo->dirty_bits |= DIRTY_FBO_BINDING;

    // the draw has to notice, not just the framebuffer
    STATE(dirty_bits) |= DIRTY_FBO;

    // what this attachment replaced may have been all that kept one alive
    mglSweepRetiredTextures(ctx);
    mglSweepRetiredRenderbuffers(ctx);
}

#pragma mark =====

void getFramebufferAttachmentParameteriv(GLMContext ctx, GLuint framebuffer, GLenum target, GLenum attachment, GLenum pname, GLint *params)
{
    Framebuffer *fbo;
    FBOAttachment *fbo_attachment_ptr;

    switch(target)
    {
        case GL_DRAW_FRAMEBUFFER:
        case GL_FRAMEBUFFER:
            fbo = ctx->state.framebuffer;
            break;

        case GL_READ_FRAMEBUFFER:
            fbo = ctx->state.readbuffer;
            break;

        default:
            // target is zero for the Named variant, which passes a name instead
            ERROR_CHECK_RETURN(target == 0, GL_INVALID_ENUM);

            // name 0 is the default framebuffer, not a bad name
            if (framebuffer)
            {
                fbo = findFrameBuffer(ctx, framebuffer);

                ERROR_CHECK_RETURN(fbo, GL_INVALID_OPERATION);
            }
            else
            {
                fbo = NULL;
            }
            break;
    }

    if (fbo)
    {
        GLuint level __attribute__((unused));
        Texture *tex;
        GLenum target;

        switch(attachment)
        {
            case GL_DEPTH_ATTACHMENT:
            case GL_STENCIL_ATTACHMENT:
            case GL_DEPTH_STENCIL_ATTACHMENT:
                break;

            default:
                // a framebuffer object has no FRONT/BACK/LEFT/RIGHT buffers
                ERROR_CHECK_RETURN(isColorAttachment(ctx, attachment), attachmentError(attachment));
        }

        // depth and stencil have different component types, and the two
        // halves only answer as one when they are the same image
        if (attachment == GL_DEPTH_STENCIL_ATTACHMENT)
        {
            ERROR_CHECK_RETURN(pname != GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE, GL_INVALID_OPERATION);
            ERROR_CHECK_RETURN(fbo->depth.texture == fbo->stencil.texture &&
                               fbo->depth.textarget == fbo->stencil.textarget, GL_INVALID_OPERATION);
        }

        fbo_attachment_ptr = getFBOAttachment(ctx, fbo, attachment);

        if (fbo_attachment_ptr == NULL || fbo_attachment_ptr->texture == 0)
        {
            // nothing hangs there, so the only two questions with an answer
            // are what it is and what it is called
            switch(pname)
            {
                case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE:
                    *params = GL_NONE;
                    return;

                case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME:
                    *params = 0;
                    return;

                default:
                    ERROR_RETURN(GL_INVALID_OPERATION);
            }
        }

        level = fbo_attachment_ptr->level;
        target = fbo_attachment_ptr->textarget;

        // a renderbuffer has no level, layer or face to ask about
        if (target == GL_RENDERBUFFER &&
            (pname == GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL || pname == GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER ||
             pname == GL_FRAMEBUFFER_ATTACHMENT_LAYERED || pname == GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE))
        {
            ERROR_RETURN(GL_INVALID_ENUM);
        }

        if (target == GL_RENDERBUFFER)
        {
            tex = fbo_attachment_ptr->buf.rbo ? fbo_attachment_ptr->buf.rbo->tex : NULL;
        }
        else
        {
            tex = fbo_attachment_ptr->buf.tex;
        }

        // a renderbuffer that was named but never given storage has no texture
        if (tex == NULL)
        {
            switch(pname)
            {
                case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE:
                    *params = (target == GL_RENDERBUFFER) ? GL_RENDERBUFFER : GL_TEXTURE;
                    return;

                case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME:
                    *params = fbo_attachment_ptr->texture;
                    return;

                case GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE:
                    *params = GL_NONE;
                    return;

                // the default format is not sRGB
                case GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING:
                    *params = GL_LINEAR;
                    return;

                case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL:
                case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER:
                case GL_FRAMEBUFFER_ATTACHMENT_LAYERED:
                case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE:
                case GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE:
                case GL_FRAMEBUFFER_ATTACHMENT_GREEN_SIZE:
                case GL_FRAMEBUFFER_ATTACHMENT_BLUE_SIZE:
                case GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE:
                case GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE:
                case GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE:
                    *params = 0;
                    return;

                default:
                    ERROR_RETURN(GL_INVALID_ENUM);
            }
        }

        switch(pname)
        {
            case GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE:
                *params = bitcountForInternalFormat(tex->internalformat, GL_RED);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_GREEN_SIZE:
                *params = bitcountForInternalFormat(tex->internalformat, GL_GREEN);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_BLUE_SIZE:
                *params = bitcountForInternalFormat(tex->internalformat, GL_BLUE);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE:
                *params = bitcountForInternalFormat(tex->internalformat, GL_ALPHA);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE:
                *params = bitcountForInternalFormat(tex->internalformat, GL_DEPTH_COMPONENT);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE:
                *params = bitcountForInternalFormat(tex->internalformat, GL_STENCIL_INDEX);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE:
                *params = mglFormatComponentType(tex->internalformat);
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING:
                *params = mglFormatIsSRGB(tex->internalformat) ? GL_SRGB : GL_LINEAR;
                return;

            // glFramebufferTexture on an array, cube or 3D texture attaches every layer
            case GL_FRAMEBUFFER_ATTACHMENT_LAYERED:
                *params = fbo_attachment_ptr->layered ? GL_TRUE : GL_FALSE;
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_CUBE_MAP_FACE:
                *params = isCubeMapTarget(ctx, fbo_attachment_ptr->textarget)
                        ? (GLint)fbo_attachment_ptr->textarget : 0;
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE:
                *params = (fbo_attachment_ptr->textarget == GL_RENDERBUFFER)
                        ? GL_RENDERBUFFER : GL_TEXTURE;
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME:
                *params = fbo_attachment_ptr->texture;
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL:
                *params = fbo_attachment_ptr->level;
                return;

            case GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER:
                *params = fbo_attachment_ptr->layer;
                return;

            default:
                ERROR_RETURN(GL_INVALID_ENUM);
        }
    }
    else
    {
        // default framebuffer
        switch(attachment)
        {
            case GL_FRONT_LEFT:
            case GL_FRONT_RIGHT:
            case GL_BACK_LEFT:
            case GL_BACK_RIGHT:
            case GL_DEPTH:
            case GL_STENCIL:
                switch(pname)
                {
                    case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE:
                        *params = GL_FRAMEBUFFER_DEFAULT;
                        return;

                    case GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME:
                        *params = 0;
                        return;

                    case GL_FRAMEBUFFER_ATTACHMENT_COMPONENT_TYPE:
                        *params = GL_UNSIGNED_NORMALIZED;
                        return;

                    case GL_FRAMEBUFFER_ATTACHMENT_COLOR_ENCODING:
                        *params = GL_LINEAR;
                        return;

                    case GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE:
                    case GL_FRAMEBUFFER_ATTACHMENT_GREEN_SIZE:
                    case GL_FRAMEBUFFER_ATTACHMENT_BLUE_SIZE:
                    case GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE:
                        *params = 8;
                        return;

                    case GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE:
                        *params = (attachment == GL_DEPTH) ? 24 : 0;
                        return;

                    case GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE:
                        *params = (attachment == GL_STENCIL) ? 8 : 0;
                        return;

                    default:
                        ERROR_RETURN(GL_INVALID_ENUM);
                }

            default:
                ERROR_RETURN(GL_INVALID_ENUM);
        }
    }
}

void mglGetFramebufferAttachmentParameteriv(GLMContext ctx, GLenum target, GLenum attachment, GLenum pname, GLint *params)
{
    getFramebufferAttachmentParameteriv(ctx, 0, target, attachment, pname, params);
}

void mglGetNamedFramebufferAttachmentParameteriv(GLMContext ctx, GLuint framebuffer, GLenum attachment, GLenum pname, GLint *params)
{
    getFramebufferAttachmentParameteriv(ctx, framebuffer, 0, attachment, pname, params);
}


static int blitColorKind(GLenum internalformat)
{
    int kind = internalformat ? mglFormatKind(internalformat) : MGL_FMT_COLOR_FLOAT;

    return kind == MGL_FMT_COLOR_INT || kind == MGL_FMT_COLOR_UINT ? kind : MGL_FMT_COLOR_FLOAT;
}

// GL 4.6 18.3.1: integer and other colour do not mix, integers are not
// filtered, and depth and stencil formats have to match
static bool blitFormatsAgree(GLMContext ctx, GLbitfield mask, GLenum filter)
{
    Framebuffer *read = ctx->state.readbuffer, *draw = ctx->state.framebuffer;
    GLenum rf = mglReadColorInternalFormat(ctx);

    if ((mask & GL_COLOR_BUFFER_BIT) && (read == NULL || rf))
    {
        int rk = blitColorKind(rf);

        if (filter == GL_LINEAR && rk != MGL_FMT_COLOR_FLOAT)
            return false;

        for (GLsizei i = 0; draw && i < draw->n_draw_buffers; i++)
        {
            GLenum b = draw->draw_buffers[i];
            Texture *tex;

            if (b < GL_COLOR_ATTACHMENT0 || b >= GL_COLOR_ATTACHMENT0 + MAX_COLOR_ATTACHMENTS)
                continue;

            tex = attachmentImage(&draw->color_attachments[b - GL_COLOR_ATTACHMENT0]);

            if (tex && blitColorKind(tex->internalformat) != rk)
                return false;
        }

        if (draw == NULL && rk != MGL_FMT_COLOR_FLOAT)
            return false;
    }

    if (read && draw)
    {
        Texture *rd = attachmentImage(&read->depth), *dd = attachmentImage(&draw->depth);
        Texture *rs = attachmentImage(&read->stencil), *ds = attachmentImage(&draw->stencil);

        if ((mask & GL_DEPTH_BUFFER_BIT) && rd && dd && rd->internalformat != dd->internalformat)
            return false;

        if ((mask & GL_STENCIL_BUFFER_BIT) && rs && ds && rs->internalformat != ds->internalformat)
            return false;
    }

    return true;
}

void mglBlitFramebuffer(GLMContext ctx, GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1, GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1, GLbitfield mask, GLenum filter)
{
    if (mglFrameTraceOn())
        mglFrameTrace("blit fbo %u -> %u, %d,%d-%d,%d -> %d,%d-%d,%d mask=%x",
                      ctx->state.readbuffer ? ctx->state.readbuffer->name : 0,
                      ctx->state.framebuffer ? ctx->state.framebuffer->name : 0,
                      srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1, mask);

    ERROR_CHECK_RETURN((mask & ~(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)) == 0,
                      GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(filter == GL_NEAREST || filter == GL_LINEAR, GL_INVALID_ENUM);
    // depth and stencil are not filtered
    ERROR_CHECK_RETURN(filter == GL_NEAREST || !(mask & (GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT)),
                       GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(mglCheckFramebufferStatus(ctx, GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE &&
                       mglCheckFramebufferStatus(ctx, GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
                       GL_INVALID_FRAMEBUFFER_OPERATION);
    ERROR_CHECK_RETURN(blitFormatsAgree(ctx, mask, filter), GL_INVALID_OPERATION);

    // a multisampled side is copied sample for sample, so the sizes have to match
    if (mglFramebufferSamples(ctx->state.readbuffer) || mglDrawFramebufferSamples(ctx))
        ERROR_CHECK_RETURN(abs(srcX1 - srcX0) == abs(dstX1 - dstX0) && abs(srcY1 - srcY0) == abs(dstY1 - dstY0),
                           GL_INVALID_OPERATION);

    // a rendering command (GL 4.6 2.4), so conditional rendering discards it
    // (10.9); the errors above are still raised
    if (mglConditionalRenderSkips(ctx))
        return;

    MGL_INFO("MGL: glBlitFramebuffer src(%d,%d)-(%d,%d) dst(%d,%d)-(%d,%d) mask=0x%x\n",
            srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1, mask);
    ctx->mtl_funcs.mtlBlitFramebuffer(ctx, srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1, mask, filter);
}

void mglRenderbufferStorageMultisample(GLMContext ctx, GLenum target, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height)
{
    ERROR_CHECK_RETURN(target == GL_RENDERBUFFER, GL_INVALID_ENUM);

    renderbufferStorage(ctx, ctx->state.renderbuffer, samples, internalformat, width, height);
}

static void framebufferParameter(GLMContext ctx, Framebuffer *fbo, GLenum pname, GLint param)
{
    // these do not apply to the default framebuffer
    ERROR_CHECK_RETURN(fbo, GL_INVALID_OPERATION);

    switch(pname) {
        case GL_FRAMEBUFFER_DEFAULT_WIDTH:
            if (param < 0 || (GLuint)param > STATE_VAR(max_framebuffer_width)) {
                ERROR_RETURN(GL_INVALID_VALUE);
            }
            fbo->default_width = param;
            break;
        case GL_FRAMEBUFFER_DEFAULT_HEIGHT:
            if (param < 0 || (GLuint)param > STATE_VAR(max_framebuffer_height)) {
                ERROR_RETURN(GL_INVALID_VALUE);
            }
            fbo->default_height = param;
            break;
        case GL_FRAMEBUFFER_DEFAULT_LAYERS:
            if (param < 0 || (GLuint)param > STATE_VAR(max_framebuffer_layers)) {
                ERROR_RETURN(GL_INVALID_VALUE);
            }
            fbo->default_layers = param;
            break;
        case GL_FRAMEBUFFER_DEFAULT_SAMPLES:
            if (param < 0 || (GLuint)param > STATE_VAR(max_framebuffer_samples)) {
                ERROR_RETURN(GL_INVALID_VALUE);
            }
            fbo->default_samples = param;
            break;
        case GL_FRAMEBUFFER_DEFAULT_FIXED_SAMPLE_LOCATIONS:
            fbo->default_fixed_sample_locations = param ? GL_TRUE : GL_FALSE;
            break;
        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

static Framebuffer *fboForTarget(GLMContext ctx, GLenum target, bool *ok)
{
    *ok = true;

    switch(target)
    {
        case GL_FRAMEBUFFER:
        case GL_DRAW_FRAMEBUFFER:
            return STATE(framebuffer);

        case GL_READ_FRAMEBUFFER:
            return STATE(readbuffer);
    }

    *ok = false;

    return NULL;
}

void mglFramebufferParameteri(GLMContext ctx, GLenum target, GLenum pname, GLint param)
{
    bool ok;
    Framebuffer *fbo = fboForTarget(ctx, target, &ok);

    ERROR_CHECK_RETURN(ok, GL_INVALID_ENUM);

    framebufferParameter(ctx, fbo, pname, param);
}

// What ReadPixels will accept for the colour buffer currently being read.
// GL always allows RGBA/UNSIGNED_BYTE for a normalised buffer, but an integer
// buffer has to name an integer pair or the caller reads integers as floats.
// the internal format of the colour buffer being read, or 0 for the window's
GLenum mglReadColorInternalFormat(GLMContext ctx)
{
    Framebuffer *fbo = ctx->state.readbuffer;
    GLenum internalformat = 0;

    if (fbo == NULL)
        return 0;

    {
        GLuint att = 0;

        if (ctx->state.read_buffer >= GL_COLOR_ATTACHMENT0 &&
            ctx->state.read_buffer < GL_COLOR_ATTACHMENT0 + MAX_COLOR_ATTACHMENTS)
            att = ctx->state.read_buffer - GL_COLOR_ATTACHMENT0;

        if (fbo->color_attachments[att].textarget == GL_RENDERBUFFER)
        {
            if (fbo->color_attachments[att].buf.rbo && fbo->color_attachments[att].buf.rbo->tex)
                internalformat = fbo->color_attachments[att].buf.rbo->tex->internalformat;
        }
        else if (fbo->color_attachments[att].buf.tex)
        {
            internalformat = fbo->color_attachments[att].buf.tex->internalformat;
        }
    }

    return internalformat;
}

void mglReadColorFormatAndType(GLMContext ctx, GLenum *format, GLenum *type)
{
    GLenum internalformat = mglReadColorInternalFormat(ctx);

    *format = GL_RGBA;
    *type = GL_UNSIGNED_BYTE;

    if (internalformat == 0)
        return;

    switch (mglFormatKind(internalformat))
    {
        case MGL_FMT_COLOR_INT:
            *format = GL_RGBA_INTEGER;
            *type = GL_INT;
            break;

        case MGL_FMT_COLOR_UINT:
            *format = GL_RGBA_INTEGER;
            *type = GL_UNSIGNED_INT;
            break;

        default:
            break;
    }
}

static void getFramebufferParameter(GLMContext ctx, Framebuffer *fbo, GLenum pname, GLint *params)
{
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    // The window's own framebuffer has no object behind it. It still answers
    // the questions that are about the surface rather than about an
    // attachment; the rest belong to a framebuffer object only.
    if (fbo == NULL)
    {
        switch(pname)
        {
            case GL_DOUBLEBUFFER:            *params = !ctx->present_on_flush; return;
            case GL_STEREO:                  *params = GL_FALSE; return;
            case GL_SAMPLES:                 *params = 0;        return;
            case GL_SAMPLE_BUFFERS:          *params = 0;        return;
            case GL_IMPLEMENTATION_COLOR_READ_FORMAT:
            case GL_IMPLEMENTATION_COLOR_READ_TYPE:
            {
                GLenum f, t;

                mglReadColorFormatAndType(ctx, &f, &t);
                *params = (GLint)(pname == GL_IMPLEMENTATION_COLOR_READ_FORMAT ? f : t);
                return;
            }

            default:
                ERROR_RETURN(GL_INVALID_OPERATION);
        }
    }

    switch(pname)
    {
        case GL_FRAMEBUFFER_DEFAULT_WIDTH:   *params = fbo->default_width;  return;
        case GL_FRAMEBUFFER_DEFAULT_HEIGHT:  *params = fbo->default_height; return;
        case GL_FRAMEBUFFER_DEFAULT_LAYERS:  *params = fbo->default_layers; return;
        case GL_FRAMEBUFFER_DEFAULT_SAMPLES: *params = fbo->default_samples; return;

        case GL_FRAMEBUFFER_DEFAULT_FIXED_SAMPLE_LOCATIONS:
            *params = fbo->default_fixed_sample_locations;
            return;

        case GL_DOUBLEBUFFER:            *params = GL_FALSE; return;
        case GL_STEREO:                  *params = GL_FALSE; return;
        case GL_SAMPLES:                 *params = 0;        return;
        case GL_SAMPLE_BUFFERS:          *params = 0;        return;
        case GL_IMPLEMENTATION_COLOR_READ_FORMAT:
        case GL_IMPLEMENTATION_COLOR_READ_TYPE:
        {
            GLenum f, t;

            mglReadColorFormatAndType(ctx, &f, &t);
            *params = (GLint)(pname == GL_IMPLEMENTATION_COLOR_READ_FORMAT ? f : t);
            return;
        }

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

void mglGetFramebufferParameteriv(GLMContext ctx, GLenum target, GLenum pname, GLint *params)
{
    bool ok;
    Framebuffer *fbo = fboForTarget(ctx, target, &ok);

    ERROR_CHECK_RETURN(ok, GL_INVALID_ENUM);

    getFramebufferParameter(ctx, fbo, pname, params);
}

// what glInvalidate*Framebuffer may name: a framebuffer object's own
// attachments, or the window's COLOR, DEPTH and STENCIL
static GLenum invalidateError(GLMContext ctx, Framebuffer *fbo, GLsizei n, const GLenum *atts)
{
    for (GLsizei i = 0; i < n; i++)
    {
        GLenum a = atts[i];

        if (fbo)
        {
            if (a == GL_DEPTH_ATTACHMENT || a == GL_STENCIL_ATTACHMENT || a == GL_DEPTH_STENCIL_ATTACHMENT ||
                isColorAttachment(ctx, a))
                continue;

            return attachmentError(a);
        }

        if (a != GL_COLOR && a != GL_DEPTH && a != GL_STENCIL &&
            a != GL_FRONT_LEFT && a != GL_FRONT_RIGHT && a != GL_BACK_LEFT && a != GL_BACK_RIGHT)
            return GL_INVALID_ENUM;
    }

    return GL_NO_ERROR;
}

// The attachments an invalidate names, and the area, for the backend: the
// next pass on fbo need not load what is wholly invalidated (GL 4.6 17.4.4).
// Names fbo lacks are ignored.
static void invalidateAttachments(GLMContext ctx, Framebuffer *fbo, GLsizei n, const GLenum *attachments,
                                  GLint x, GLint y, GLsizei width, GLsizei height)
{
    GLuint mask = 0;

    if (ctx->mtl_funcs.mtlInvalidateAttachments == NULL)
        return;

    for (GLsizei i = 0; i < n; i++)
    {
        GLenum a = attachments[i];

        if (fbo == NULL)
        {
            // the window: COLOR, the left buffers, DEPTH and STENCIL; it has
            // no right buffers, so those name nothing
            if (a == GL_COLOR)
                mask |= MGL_INVALIDATE_COLOR;
            else if (a == GL_FRONT_LEFT)
                mask |= MGL_INVALIDATE_FRONT;
            else if (a == GL_BACK_LEFT)
                mask |= MGL_INVALIDATE_BACK;
            else if (a == GL_DEPTH)
                mask |= MGL_INVALIDATE_DEPTH;
            else if (a == GL_STENCIL)
                mask |= MGL_INVALIDATE_STENCIL;
        }
        else if (a >= GL_COLOR_ATTACHMENT0 && a < GL_COLOR_ATTACHMENT0 + MAX_COLOR_ATTACHMENTS)
            mask |= 1u << (a - GL_COLOR_ATTACHMENT0);
        else if (a == GL_DEPTH_ATTACHMENT)
            mask |= MGL_INVALIDATE_DEPTH;
        else if (a == GL_STENCIL_ATTACHMENT)
            mask |= MGL_INVALIDATE_STENCIL;
        else if (a == GL_DEPTH_STENCIL_ATTACHMENT)
            mask |= MGL_INVALIDATE_DEPTH | MGL_INVALIDATE_STENCIL;
    }

    if (mask)
        ctx->mtl_funcs.mtlInvalidateAttachments(ctx, fbo, mask, x, y, width, height);
}

void mglInvalidateFramebuffer(GLMContext ctx, GLenum target, GLsizei numAttachments, const GLenum *attachments)
{
    bool ok;
    Framebuffer *fbo = fboForTarget(ctx, target, &ok);

    ERROR_CHECK_RETURN(ok, GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(numAttachments >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(numAttachments == 0 || attachments, GL_INVALID_VALUE);

    GLenum err = invalidateError(ctx, fbo, numAttachments, attachments);
    ERROR_CHECK_RETURN(err == GL_NO_ERROR, err);

    // GL 4.6 17.4.4: the area is the largest viewport, which no image exceeds
    invalidateAttachments(ctx, fbo, numAttachments, attachments, 0, 0, INT32_MAX, INT32_MAX);
}

void mglInvalidateSubFramebuffer(GLMContext ctx, GLenum target, GLsizei numAttachments, const GLenum *attachments, GLint x, GLint y, GLsizei width, GLsizei height)
{
    bool ok;
    Framebuffer *fbo = fboForTarget(ctx, target, &ok);

    ERROR_CHECK_RETURN(ok, GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(numAttachments >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(numAttachments == 0 || attachments, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(width >= 0 && height >= 0, GL_INVALID_VALUE);

    GLenum err = invalidateError(ctx, fbo, numAttachments, attachments);
    ERROR_CHECK_RETURN(err == GL_NO_ERROR, err);

    // only an attachment the area covers whole is acted on; the rest of the
    // area may be kept, which GL allows (17.4.4: "need not preserve")
    invalidateAttachments(ctx, fbo, numAttachments, attachments, x, y, width, height);
}

// implemented in draw_buffers.c
void mglDrawBuffer(GLMContext ctx, GLenum buf);
void mglDrawBuffers(GLMContext ctx, GLsizei n, const GLenum *bufs);
void mglReadBuffer(GLMContext ctx, GLenum src);
void mglClearBufferiv(GLMContext ctx, GLenum buffer, GLint drawbuffer, const GLint *value);
void mglClearBufferuiv(GLMContext ctx, GLenum buffer, GLint drawbuffer, const GLuint *value);
void mglClearBufferfv(GLMContext ctx, GLenum buffer, GLint drawbuffer, const GLfloat *value);
void mglClearBufferfi(GLMContext ctx, GLenum buffer, GLint drawbuffer, GLfloat depth, GLint stencil);
void mglBlitFramebuffer(GLMContext ctx, GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1, GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1, GLbitfield mask, GLenum filter);

// The bound-state entry points below all work off STATE(framebuffer). The DSA
// forms borrow them by binding, calling, and putting the old binding back.
typedef struct {
    Framebuffer *draw;
    Framebuffer *read;
    GLuint draw_name;
    GLuint read_name;
} SavedFBO;

static bool pushFBO(GLMContext ctx, GLuint framebuffer, SavedFBO *saved)
{
    Framebuffer *fbo = NULL;

    if (framebuffer)
    {
        fbo = findFrameBuffer(ctx, framebuffer);

        if (!fbo)
            return false;
    }

    saved->draw = STATE(framebuffer);
    saved->read = STATE(readbuffer);
    saved->draw_name = STATE(var.draw_framebuffer_binding);
    saved->read_name = STATE(var.read_framebuffer_binding);

    STATE(framebuffer) = fbo;
    STATE(readbuffer)  = fbo;
    STATE(var.draw_framebuffer_binding) = framebuffer;
    STATE(var.read_framebuffer_binding) = framebuffer;

    mglSyncReadBuffer(ctx);

    return true;
}

static void popFBO(GLMContext ctx, SavedFBO *saved)
{
    STATE(framebuffer) = saved->draw;
    STATE(readbuffer)  = saved->read;
    STATE(var.draw_framebuffer_binding) = saved->draw_name;
    STATE(var.read_framebuffer_binding) = saved->read_name;

    mglSyncReadBuffer(ctx);

    STATE(dirty_bits) |= DIRTY_FBO;
}

void mglCreateFramebuffers(GLMContext ctx, GLsizei n, GLuint *framebuffers)
{
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    if (n == 0)
        return;

    ERROR_CHECK_RETURN(framebuffers, GL_INVALID_VALUE);

    for (GLsizei i = 0; i < n; i++)
    {
        framebuffers[i] = getNewName(&STATE(framebuffer_table));

        // DSA creates the object up front, unlike Gen
        getFramebuffer(ctx, framebuffers[i]);
    }
}

void mglNamedFramebufferRenderbuffer(GLMContext ctx, GLuint framebuffer, GLenum attachment, GLenum renderbuffertarget, GLuint renderbuffer)
{
    SavedFBO saved;

    ERROR_CHECK_RETURN(pushFBO(ctx, framebuffer, &saved), GL_INVALID_OPERATION);

    mglFramebufferRenderbuffer(ctx, GL_FRAMEBUFFER, attachment, renderbuffertarget, renderbuffer);

    popFBO(ctx, &saved);
}

void mglNamedFramebufferParameteri(GLMContext ctx, GLuint framebuffer, GLenum pname, GLint param)
{
    Framebuffer *fbo = findFrameBuffer(ctx, framebuffer);

    ERROR_CHECK_RETURN(fbo, GL_INVALID_OPERATION);

    framebufferParameter(ctx, fbo, pname, param);
}

void mglNamedFramebufferTexture(GLMContext ctx, GLuint framebuffer, GLenum attachment, GLuint texture, GLint level)
{
    SavedFBO saved;

    ERROR_CHECK_RETURN(pushFBO(ctx, framebuffer, &saved), GL_INVALID_OPERATION);

    // the DSA form calls a name that isn't a texture a bad value
    if (texture && !findTexture(ctx, texture))
    {
        popFBO(ctx, &saved);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    mglFramebufferTexture(ctx, GL_FRAMEBUFFER, attachment, texture, level);

    popFBO(ctx, &saved);
}

void mglNamedFramebufferTextureLayer(GLMContext ctx, GLuint framebuffer, GLenum attachment, GLuint texture, GLint level, GLint layer)
{
    SavedFBO saved;

    ERROR_CHECK_RETURN(pushFBO(ctx, framebuffer, &saved), GL_INVALID_OPERATION);

    mglFramebufferTextureLayer(ctx, GL_FRAMEBUFFER, attachment, texture, level, layer);

    popFBO(ctx, &saved);
}

void mglNamedFramebufferDrawBuffer(GLMContext ctx, GLuint framebuffer, GLenum buf)
{
    SavedFBO saved;

    ERROR_CHECK_RETURN(pushFBO(ctx, framebuffer, &saved), GL_INVALID_OPERATION);

    mglDrawBuffer(ctx, buf);

    popFBO(ctx, &saved);
}

void mglNamedFramebufferDrawBuffers(GLMContext ctx, GLuint framebuffer, GLsizei n, const GLenum *bufs)
{
    SavedFBO saved;

    ERROR_CHECK_RETURN(pushFBO(ctx, framebuffer, &saved), GL_INVALID_OPERATION);

    mglDrawBuffers(ctx, n, bufs);

    popFBO(ctx, &saved);
}

void mglNamedFramebufferReadBuffer(GLMContext ctx, GLuint framebuffer, GLenum src)
{
    SavedFBO saved;

    ERROR_CHECK_RETURN(pushFBO(ctx, framebuffer, &saved), GL_INVALID_OPERATION);

    mglReadBuffer(ctx, src);

    popFBO(ctx, &saved);
}

void mglInvalidateNamedFramebufferData(GLMContext ctx, GLuint framebuffer, GLsizei numAttachments, const GLenum *attachments)
{
    ERROR_CHECK_RETURN(numAttachments >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(numAttachments == 0 || attachments, GL_INVALID_VALUE);

    Framebuffer *fbo = framebuffer ? findFrameBuffer(ctx, framebuffer) : NULL;

    if (framebuffer)
        ERROR_CHECK_RETURN(fbo, GL_INVALID_OPERATION);

    GLenum err = invalidateError(ctx, fbo, numAttachments, attachments);
    ERROR_CHECK_RETURN(err == GL_NO_ERROR, err);

    invalidateAttachments(ctx, fbo, numAttachments, attachments, 0, 0, INT32_MAX, INT32_MAX);
}

void mglInvalidateNamedFramebufferSubData(GLMContext ctx, GLuint framebuffer, GLsizei numAttachments, const GLenum *attachments, GLint x, GLint y, GLsizei width, GLsizei height)
{
    ERROR_CHECK_RETURN(numAttachments >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(numAttachments == 0 || attachments, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(width >= 0 && height >= 0, GL_INVALID_VALUE);

    Framebuffer *fbo = framebuffer ? findFrameBuffer(ctx, framebuffer) : NULL;

    if (framebuffer)
        ERROR_CHECK_RETURN(fbo, GL_INVALID_OPERATION);

    GLenum err = invalidateError(ctx, fbo, numAttachments, attachments);
    ERROR_CHECK_RETURN(err == GL_NO_ERROR, err);

    // only an attachment the area covers whole is acted on; the rest of the
    // area may be kept, which GL allows (17.4.4: "need not preserve")
    invalidateAttachments(ctx, fbo, numAttachments, attachments, x, y, width, height);
}

void mglClearNamedFramebufferiv(GLMContext ctx, GLuint framebuffer, GLenum buffer, GLint drawbuffer, const GLint *value)
{
    SavedFBO saved;

    ERROR_CHECK_RETURN(pushFBO(ctx, framebuffer, &saved), GL_INVALID_OPERATION);

    mglClearBufferiv(ctx, buffer, drawbuffer, value);

    popFBO(ctx, &saved);
}

void mglClearNamedFramebufferuiv(GLMContext ctx, GLuint framebuffer, GLenum buffer, GLint drawbuffer, const GLuint *value)
{
    SavedFBO saved;

    ERROR_CHECK_RETURN(pushFBO(ctx, framebuffer, &saved), GL_INVALID_OPERATION);

    mglClearBufferuiv(ctx, buffer, drawbuffer, value);

    popFBO(ctx, &saved);
}

void mglClearNamedFramebufferfv(GLMContext ctx, GLuint framebuffer, GLenum buffer, GLint drawbuffer, const GLfloat *value)
{
    SavedFBO saved;

    ERROR_CHECK_RETURN(pushFBO(ctx, framebuffer, &saved), GL_INVALID_OPERATION);

    mglClearBufferfv(ctx, buffer, drawbuffer, value);

    popFBO(ctx, &saved);
}

void mglClearNamedFramebufferfi(GLMContext ctx, GLuint framebuffer, GLenum buffer, GLint drawbuffer, GLfloat depth, GLint stencil)
{
    SavedFBO saved;

    ERROR_CHECK_RETURN(pushFBO(ctx, framebuffer, &saved), GL_INVALID_OPERATION);

    mglClearBufferfi(ctx, buffer, drawbuffer, depth, stencil);

    popFBO(ctx, &saved);
}

void mglBlitNamedFramebuffer(GLMContext ctx, GLuint readFramebuffer, GLuint drawFramebuffer, GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1, GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1, GLbitfield mask, GLenum filter)
{
    Framebuffer *save_draw = STATE(framebuffer);
    Framebuffer *save_read = STATE(readbuffer);
    Framebuffer *rfbo = NULL, *dfbo = NULL;

    if (readFramebuffer)
    {
        rfbo = findFrameBuffer(ctx, readFramebuffer);
        ERROR_CHECK_RETURN(rfbo, GL_INVALID_OPERATION);
    }

    if (drawFramebuffer)
    {
        dfbo = findFrameBuffer(ctx, drawFramebuffer);
        ERROR_CHECK_RETURN(dfbo, GL_INVALID_OPERATION);
    }

    STATE(readbuffer)  = rfbo;
    STATE(framebuffer) = dfbo;
    mglSyncReadBuffer(ctx);

    mglBlitFramebuffer(ctx, srcX0, srcY0, srcX1, srcY1, dstX0, dstY0, dstX1, dstY1, mask, filter);

    STATE(framebuffer) = save_draw;
    STATE(readbuffer)  = save_read;
    mglSyncReadBuffer(ctx);
    STATE(dirty_bits) |= DIRTY_FBO;
}

GLenum mglCheckNamedFramebufferStatus(GLMContext ctx, GLuint framebuffer, GLenum target)
{
    SavedFBO saved;
    GLenum status;

    if (framebuffer == 0)
        return GL_FRAMEBUFFER_COMPLETE;

    ERROR_CHECK_RETURN_VALUE(pushFBO(ctx, framebuffer, &saved), GL_INVALID_OPERATION, 0);

    status = mglCheckFramebufferStatus(ctx, target);

    popFBO(ctx, &saved);

    return status;
}

void mglGetNamedFramebufferParameteriv(GLMContext ctx, GLuint framebuffer, GLenum pname, GLint *params)
{
    // zero names the window's own framebuffer here, not a missing object
    Framebuffer *fbo = framebuffer ? findFrameBuffer(ctx, framebuffer) : NULL;

    ERROR_CHECK_RETURN(framebuffer == 0 || fbo, GL_INVALID_OPERATION);

    getFramebufferParameter(ctx, fbo, pname, params);
}

void mglCreateRenderbuffers(GLMContext ctx, GLsizei n, GLuint *renderbuffers)
{
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    if (n == 0)
        return;

    ERROR_CHECK_RETURN(renderbuffers, GL_INVALID_VALUE);

    for (GLsizei i = 0; i < n; i++)
    {
        renderbuffers[i] = getNewName(&SHARED(renderbuffer_table));

        getRenderbuffer(ctx, renderbuffers[i]);
    }
}

void mglNamedRenderbufferStorage(GLMContext ctx, GLuint renderbuffer, GLenum internalformat, GLsizei width, GLsizei height)
{
    Renderbuffer *rbo = findRenderbuffer(ctx, renderbuffer);

    ERROR_CHECK_RETURN(rbo, GL_INVALID_OPERATION);

    renderbufferStorage(ctx, rbo, 0, internalformat, width, height);
}

void mglNamedRenderbufferStorageMultisample(GLMContext ctx, GLuint renderbuffer, GLsizei samples, GLenum internalformat, GLsizei width, GLsizei height)
{
    Renderbuffer *rbo = findRenderbuffer(ctx, renderbuffer);

    ERROR_CHECK_RETURN(rbo, GL_INVALID_OPERATION);

    renderbufferStorage(ctx, rbo, samples, internalformat, width, height);
}

void mglGetNamedRenderbufferParameteriv(GLMContext ctx, GLuint renderbuffer, GLenum pname, GLint *params)
{
    Renderbuffer *rbo = findRenderbuffer(ctx, renderbuffer);

    ERROR_CHECK_RETURN(rbo, GL_INVALID_OPERATION);

    getRenderbufferParameter(ctx, rbo, pname, params);
}


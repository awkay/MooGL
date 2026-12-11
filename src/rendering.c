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
 * rendering.c
 * MGL
 *
 */

#include <mach/mach_vm.h>
#include <mach/mach_init.h>
#include <mach/vm_map.h>
#include <limits.h>
#include <stdio.h>
#include <stdint.h>

#include "mgl.h"
#include "mgl_format_table.h"
#include "pixel_convert.h"

#include "pixel_utils.h"
#include "glm_context.h"
#include "buffers.h"
#include "mgl_log.h"

static void clearMask(GLMContext ctx, GLbitfield mask)
{
    // clears still waiting on this framebuffer add up
    if (ctx->state.clear_framebuffer == ctx->state.framebuffer)
        ctx->state.clear_bitmask |= mask;
    else
        ctx->state.clear_bitmask = mask;
    ctx->state.clear_framebuffer = ctx->state.framebuffer;

    // The renderer clears now, or keeps the values for the next pass to load
    // with (type 1). DIRTY_STATE makes it open a pass when nothing else draws.
    ctx->state.dirty_bits |= DIRTY_STATE;

    if (ctx->mtl_funcs.mtlClearBuffer)
        ctx->mtl_funcs.mtlClearBuffer(ctx, 1, mask);
}

void mglClear(GLMContext ctx, GLbitfield mask)
{
    if (mglFrameTraceOn())
        mglFrameTrace("clear fbo=%u mask=%x colour=%.2f %.2f %.2f %.2f scissor=%d",
                      ctx->state.framebuffer ? ctx->state.framebuffer->name : 0, mask,
                      ctx->state.color_clear_value[0], ctx->state.color_clear_value[1],
                      ctx->state.color_clear_value[2], ctx->state.color_clear_value[3],
                      ctx->state.caps.scissor_test);

    GLbitfield valid = GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT;

#ifdef MGL_COMPAT_CONTEXTS
    // a compatibility context takes the accumulation buffer's bit; it has no
    // accumulation buffer, so the bit clears nothing. ES never had the bit.
#ifdef MGL_OGL_ES
    if (ctx->compat && ctx->es == NULL)
#else
    if (ctx->compat)
#endif
        valid |= GL_ACCUM_BUFFER_BIT;
#endif

    if (mask & ~valid)
    {
        MGL_ERR("MGL Error: mglClear: invalid mask 0x%x\n", mask);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    mask &= GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT;

    // the window's draw buffer GL_NONE: no colour buffer is cleared (17.4.3)
    if (ctx->state.framebuffer == NULL && STATE(default_draw_buffer) == GL_NONE)
        mask &= ~GL_COLOR_BUFFER_BIT;

    if (!mglDrawFramebufferComplete(ctx) || mglConditionalRenderSkips(ctx) || ctx->state.caps.rasterizer_discard)
        return;

    // under GL_LEFT or GL_FRONT_AND_BACK the window's pass has both of its
    // colour buffers, and clears them together
    clearMask(ctx, mask);
}

void mglClearColor(GLMContext ctx, GLfloat red, GLfloat green, GLfloat blue, GLfloat alpha)
{
    ctx->state.color_clear_value[0] = red;
    ctx->state.color_clear_value[1] = green;
    ctx->state.color_clear_value[2] = blue;
    ctx->state.color_clear_value[3] = alpha;

    ctx->state.dirty_bits |= DIRTY_STATE;
}

void mglClearStencil(GLMContext ctx, GLint s)
{
    ctx->state.var.stencil_clear_value = s;

    ctx->state.dirty_bits |= DIRTY_STATE;
}

void mglClearDepth(GLMContext ctx, GLdouble depth)
{
    ctx->state.var.depth_clear_value = depth < 0.0 ? 0.0 : depth > 1.0 ? 1.0 : depth;

    ctx->state.dirty_bits |= DIRTY_STATE;
}

static GLfloat clamp01(GLfloat d)
{
    return d < 0.0f ? 0.0f : d > 1.0f ? 1.0f : d;
}

// glClearBuffer* depth is clamped like ClearDepth for a fixed-point depth
// buffer and taken as given for a floating-point one (GL 4.6 17.4.3.1)
static GLfloat clearBufferDepth(Framebuffer *fbo, GLfloat d)
{
    const FBOAttachment *a = &fbo->depth;
    GLenum f = 0;

    if (a->textarget == GL_RENDERBUFFER)
        f = a->buf.rbo && a->buf.rbo->tex ? a->buf.rbo->tex->internalformat : 0;
    else if (a->buf.tex)
        f = a->buf.tex->internalformat;

    return f == GL_DEPTH_COMPONENT32F || f == GL_DEPTH32F_STENCIL8 ? d : clamp01(d);
}

// The window's framebuffer has no Framebuffer object behind it, so a
// glClearBuffer* aimed at it goes the same way glClear does. The renderer
// takes its values from the glClear* state and uses them before returning
// (a glClearBuffer is never deferred), so they are lent to it and put back:
// glClearBuffer* leaves that state alone (GL 4.6 17.4.3.1).
static bool clearDefaultFramebuffer(GLMContext ctx, GLenum buffer, GLint drawbuffer, const GLfloat *value)
{
    GLfloat colour[4];
    GLdouble depth = ctx->state.var.depth_clear_value;
    GLint stencil = ctx->state.var.stencil_clear_value;
    GLbitfield mask;

    switch (buffer) {
        case GL_COLOR:
            ERROR_CHECK_RETURN_VALUE(drawbuffer == 0, GL_INVALID_VALUE, false);
            // draw buffer 0 is GL_NONE: nothing to clear
            if (STATE(default_draw_buffer) == GL_NONE)
                return true;
            mask = GL_COLOR_BUFFER_BIT;
            break;
        case GL_DEPTH:
            mask = GL_DEPTH_BUFFER_BIT;
            break;
        case GL_STENCIL:
            mask = GL_STENCIL_BUFFER_BIT;
            break;
        case GL_DEPTH_STENCIL:
            mask = GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT;
            break;
        default:
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
    }

    // a glClear still waiting on another framebuffer (a DSA call swapped this
    // one in) is that framebuffer's, and goes there first
    if (ctx->state.clear_bitmask && ctx->state.clear_framebuffer != ctx->state.framebuffer)
        mglApplyClearsFor(ctx, ctx->state.clear_framebuffer);

    memcpy(colour, ctx->state.color_clear_value, sizeof colour);

    if (buffer == GL_COLOR)
        memcpy(ctx->state.color_clear_value, value, sizeof colour);
    if (mask & GL_DEPTH_BUFFER_BIT)
        ctx->state.var.depth_clear_value = clamp01(value[0]);
    if (buffer == GL_STENCIL)
        ctx->state.var.stencil_clear_value = (GLint)value[0];
    else if (buffer == GL_DEPTH_STENCIL)
        ctx->state.var.stencil_clear_value = (GLint)value[1];

    ctx->state.clear_bitmask = mask;
    ctx->state.clear_framebuffer = ctx->state.framebuffer;
    ctx->state.dirty_bits |= DIRTY_STATE;

    if (ctx->mtl_funcs.mtlClearBuffer)
        ctx->mtl_funcs.mtlClearBuffer(ctx, 0, mask);

    memcpy(ctx->state.color_clear_value, colour, sizeof colour);
    ctx->state.var.depth_clear_value = depth;
    ctx->state.var.stencil_clear_value = stencil;

    return true;
}

// glClear runs its pass straight away; the per-buffer forms do the same, or a
// framebuffer switched away from before its next draw kept the clear for later
static void clearNow(GLMContext ctx)
{
    if (ctx->mtl_funcs.mtlClearBuffer)
        ctx->mtl_funcs.mtlClearBuffer(ctx, 0, 0);
}

// glClearBuffer's drawbuffer is a draw buffer slot, not an attachment number:
// it clears whatever glDrawBuffers put there, and nothing if that is GL_NONE
static FBOAttachment *clearSlot(Framebuffer *fbo, GLint drawbuffer)
{
    if (drawbuffer >= fbo->n_draw_buffers)
        return NULL;

    GLenum b = fbo->draw_buffers[drawbuffer];

    if (b < GL_COLOR_ATTACHMENT0 || b >= GL_COLOR_ATTACHMENT0 + MAX_COLOR_ATTACHMENTS)
        return NULL;

    return &fbo->color_attachments[b - GL_COLOR_ATTACHMENT0];
}

void mglClearBufferfv(GLMContext ctx, GLenum buffer, GLint drawbuffer, const GLfloat *value)
{
    Framebuffer * fbo = ctx->state.framebuffer;
    FBOAttachment * fboa;

    if (!mglDrawFramebufferComplete(ctx) || mglConditionalRenderSkips(ctx) || ctx->state.caps.rasterizer_discard)
        return;

    ERROR_CHECK_RETURN(value, GL_INVALID_VALUE);

    if (fbo == NULL)
    {
        clearDefaultFramebuffer(ctx, buffer, drawbuffer, value);
        return;
    }

    switch (buffer) {
        case GL_COLOR:
            ERROR_CHECK_RETURN(drawbuffer >= 0 && drawbuffer < MAX_COLOR_ATTACHMENTS, GL_INVALID_VALUE);
            fboa = clearSlot(fbo, drawbuffer);
            if (fboa == NULL)
                break;
            fboa->clear_bitmask |= GL_COLOR_BUFFER_BIT;
            fboa->clear_color[0] = value[0];
            fboa->clear_color[1] = value[1];
            fboa->clear_color[2] = value[2];
            fboa->clear_color[3] = value[3];
            break;
        case GL_DEPTH:
            ERROR_CHECK_RETURN(drawbuffer == 0, GL_INVALID_VALUE);
            fboa = &fbo->depth;
            fboa->clear_bitmask |= GL_DEPTH_BUFFER_BIT;
            fboa->clear_color[0] = clearBufferDepth(fbo, value[0]);
            break;
        // stencil is cleared through the integer and depth-stencil forms only
        default:
            MGL_ERR("MGL Error: mglClearBufferfv: invalid buffer 0x%x\n", buffer);
            ERROR_RETURN(GL_INVALID_ENUM);
            break;
    }

    clearNow(ctx);
}

void mglClearBufferfi(GLMContext ctx, GLenum buffer, GLint drawbuffer, GLfloat depth, GLint stencil)
{
    Framebuffer * fbo = ctx->state.framebuffer;
    FBOAttachment * fboa;

    if (!mglDrawFramebufferComplete(ctx) || mglConditionalRenderSkips(ctx) || ctx->state.caps.rasterizer_discard)
        return;

    if (buffer != GL_DEPTH_STENCIL)
    {
        MGL_ERR("MGL Error: mglClearBufferfi: invalid buffer 0x%x\n", buffer);
        ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(drawbuffer == 0, GL_INVALID_VALUE);

    if (fbo == NULL)
    {
        GLfloat v[2] = { depth, (GLfloat)stencil };

        clearDefaultFramebuffer(ctx, buffer, drawbuffer, v);
        return;
    }

    fboa = &fbo->depth;
    fboa->clear_bitmask |= GL_DEPTH_BUFFER_BIT;
    fboa->clear_color[0] = clearBufferDepth(fbo, depth);

    fboa = &fbo->stencil;
    fboa->clear_bitmask |= GL_STENCIL_BUFFER_BIT;
    fboa->clear_color[0] = stencil;

    clearNow(ctx);
}

void MGLswapBuffers(GLMContext ctx);

void mglFinish(GLMContext ctx)
{
    MGL_INFO("MGL: mglFinish called - flushing and waiting for GPU\n");
    if (ctx->present_on_flush)
        MGLswapBuffers(ctx);
    ctx->mtl_funcs.mtlFlush(ctx, true);
    mglFollowRelinks(ctx);
}

void mglFlush(GLMContext ctx)
{
    if (ctx->present_on_flush)
        MGLswapBuffers(ctx);
    else
        ctx->mtl_funcs.mtlFlush(ctx, false);
    mglFollowRelinks(ctx);
}

// A name GL knows as a draw buffer at all. Anything else is GL_INVALID_ENUM.
static bool drawBufferKnown(GLenum b)
{
    switch (b)
    {
        case GL_NONE:
        case GL_FRONT_LEFT: case GL_FRONT_RIGHT:
        case GL_BACK_LEFT:  case GL_BACK_RIGHT:
        case GL_FRONT: case GL_BACK:
        case GL_LEFT:  case GL_RIGHT:
        case GL_FRONT_AND_BACK:
            return true;
    }

    // GL names 32 colour attachments whatever this implementation offers
    return b >= GL_COLOR_ATTACHMENT0 && b <= GL_COLOR_ATTACHMENT0 + 31;
}

// Whether the window has the colour buffer b names (GL 4.6 17.4.1, table
// 17.4): it is mono, so no right buffers, and a single-buffered one has no
// back buffers. GL_NONE and the names covering a front buffer always exist.
static bool defaultHasBuffer(GLMContext ctx, GLenum b)
{
    switch (b)
    {
        case GL_FRONT_RIGHT: case GL_BACK_RIGHT: case GL_RIGHT:
            return false;
        case GL_BACK: case GL_BACK_LEFT:
            return !ctx->present_on_flush;
    }

    return !(b >= GL_COLOR_ATTACHMENT0 && b <= GL_COLOR_ATTACHMENT0 + 31);
}

static bool drawBufferIsAttachment(GLMContext ctx, GLenum b)
{
    return b >= GL_COLOR_ATTACHMENT0 &&
           b < GL_COLOR_ATTACHMENT0 + (GLenum)STATE(max_color_attachments);
}

void mglDrawBuffers(GLMContext ctx, GLsizei n, const GLenum *bufs)
{
    ERROR_CHECK_RETURN(n >= 0 && n <= (GLsizei)STATE_VAR(max_draw_buffers), GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(n <= MAX_COLOR_ATTACHMENTS, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(n == 0 || bufs, GL_INVALID_VALUE);

    Framebuffer *fbo = ctx->state.framebuffer;

    mglApplyClearsFor(ctx, fbo);

    // Check the whole list before touching anything: a call that fails has to
    // leave the old draw buffers exactly as they were.
    for (GLsizei i = 0; i < n; ++i)
    {
        GLenum b = bufs[i];

        // FRONT, LEFT, RIGHT and FRONT_AND_BACK can each mean more than one
        // buffer, so a list may not use them for either kind of framebuffer
        ERROR_CHECK_RETURN(drawBufferKnown(b) && b != GL_FRONT && b != GL_LEFT &&
                           b != GL_RIGHT && b != GL_FRONT_AND_BACK, GL_INVALID_ENUM);
    }

    for (GLsizei i = 0; i < n; ++i)
    {
        GLenum b = bufs[i];

        // the same buffer cannot be named twice, though GL_NONE may repeat
        if (b != GL_NONE)
            for (GLsizei j = 0; j < i; ++j)
                ERROR_CHECK_RETURN(bufs[j] != b, GL_INVALID_OPERATION);

        if (fbo)
        {
            // a framebuffer object takes its own attachments and nothing else
            ERROR_CHECK_RETURN(b == GL_NONE || drawBufferIsAttachment(ctx, b), GL_INVALID_OPERATION);
        }
        else
        {
            // BACK stands for both back buffers, so it only works on its own;
            // a single-buffered context takes it as the left buffer (17.4.1)
            ERROR_CHECK_RETURN(b != GL_BACK || n == 1, GL_INVALID_OPERATION);
            ERROR_CHECK_RETURN(b == GL_BACK || defaultHasBuffer(ctx, b), GL_INVALID_OPERATION);
        }
    }

    GLenum first = n > 0 ? bufs[0] : GL_NONE;

    if (fbo)
    {
        for (GLsizei i = 0; i < n; ++i)
            fbo->draw_buffers[i] = bufs[i];

        fbo->n_draw_buffers = n;
        fbo->draw_buffer = first;

        mglApplyDrawBuffers(ctx, fbo);
    }
    else
    {
        // the window's pass is made for one of its buffers
        if (STATE(default_draw_buffer) != first)
            STATE(dirty_bits) |= DIRTY_FBO;
        STATE(default_draw_buffer) = first;
    }

    STATE(draw_buffer) = first;
    STATE(dirty_bits) |= DIRTY_STATE;
}

void mglDrawBuffer(GLMContext ctx, GLenum buf)
{
    Framebuffer *fbo = ctx->state.framebuffer;

    ERROR_CHECK_RETURN(drawBufferKnown(buf), GL_INVALID_ENUM);

    mglApplyClearsFor(ctx, fbo);

    if (fbo)
    {
        // Naming an attachment that has nothing in it yet is legal -- whether
        // it is usable is the draw call's problem, not this one's.
        ERROR_CHECK_RETURN(buf == GL_NONE || drawBufferIsAttachment(ctx, buf), GL_INVALID_OPERATION);

        fbo->draw_buffers[0] = buf;
        fbo->n_draw_buffers = 1;
        fbo->draw_buffer = buf;

        mglApplyDrawBuffers(ctx, fbo);
    }
    else
    {
        ERROR_CHECK_RETURN(defaultHasBuffer(ctx, buf), GL_INVALID_OPERATION);

        if (STATE(default_draw_buffer) != buf)
            STATE(dirty_bits) |= DIRTY_FBO;
        STATE(default_draw_buffer) = buf;
    }

    STATE(draw_buffer) = buf;
    STATE(dirty_bits) |= DIRTY_STATE;
}

void mglReadBuffer(GLMContext ctx, GLenum buf)
{
    Framebuffer *fbo = ctx->state.readbuffer;
    bool attachment = buf >= GL_COLOR_ATTACHMENT0 && buf <= GL_COLOR_ATTACHMENT31;

    switch(buf)
    {
        case GL_FRONT:
        case GL_BACK:
        case GL_NONE:
        case GL_FRONT_LEFT:
        case GL_FRONT_RIGHT:
        case GL_BACK_LEFT:
        case GL_BACK_RIGHT:
        case GL_LEFT:
        case GL_RIGHT:
        case GL_FRONT_AND_BACK:
            break;

        default:
            if (attachment)
                break;

            MGL_ERR("MGL Error: mglReadBuffer: invalid enum 0x%x\n", buf);
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    if (fbo)
    {
        // a framebuffer object reads only its own attachments
        ERROR_CHECK_RETURN(buf == GL_NONE || attachment, GL_INVALID_OPERATION);
        ERROR_CHECK_RETURN(!attachment || (GLint)(buf - GL_COLOR_ATTACHMENT0) < (GLint)STATE(max_color_attachments),
                           GL_INVALID_OPERATION);
    }
    else
    {
        // the window has no attachments, no right eye, and no back buffer
        // when single-buffered
        ERROR_CHECK_RETURN(defaultHasBuffer(ctx, buf), GL_INVALID_OPERATION);
    }

    if (fbo)
        fbo->read_buffer = buf;
    else
        STATE(default_read_buffer) = buf;

    STATE(read_buffer) = buf;
    STATE(dirty_bits) |= DIRTY_STATE;
}

// the sixteen pnames glPixelStorei and glPixelStoref take in core
static bool validPixelStorePname(GLenum pname)
{
    switch(pname)
    {
        case GL_PACK_SWAP_BYTES:
        case GL_PACK_LSB_FIRST:
        case GL_PACK_ROW_LENGTH:
        case GL_PACK_IMAGE_HEIGHT:
        case GL_PACK_SKIP_ROWS:
        case GL_PACK_SKIP_PIXELS:
        case GL_PACK_SKIP_IMAGES:
        case GL_PACK_ALIGNMENT:
        case GL_UNPACK_SWAP_BYTES:
        case GL_UNPACK_LSB_FIRST:
        case GL_UNPACK_ROW_LENGTH:
        case GL_UNPACK_IMAGE_HEIGHT:
        case GL_UNPACK_SKIP_ROWS:
        case GL_UNPACK_SKIP_PIXELS:
        case GL_UNPACK_SKIP_IMAGES:
        case GL_UNPACK_ALIGNMENT:
        case GL_UNPACK_COMPRESSED_BLOCK_WIDTH:
        case GL_UNPACK_COMPRESSED_BLOCK_HEIGHT:
        case GL_UNPACK_COMPRESSED_BLOCK_DEPTH:
        case GL_UNPACK_COMPRESSED_BLOCK_SIZE:
        case GL_PACK_COMPRESSED_BLOCK_WIDTH:
        case GL_PACK_COMPRESSED_BLOCK_HEIGHT:
        case GL_PACK_COMPRESSED_BLOCK_DEPTH:
        case GL_PACK_COMPRESSED_BLOCK_SIZE:
            return true;
    }

    return false;
}

// glGet answers these from here; none of them were answered at all
bool mglPixelStoreGet(GLMContext ctx, GLenum pname, GLint *out)
{
    const PixelStore *pk = &ctx->state.pack, *up = &ctx->state.unpack;

    switch (pname)
    {
        case GL_PACK_SWAP_BYTES:                *out = pk->swap_bytes; return true;
        case GL_PACK_LSB_FIRST:                 *out = pk->lsb_first; return true;
        case GL_PACK_ROW_LENGTH:                *out = pk->row_length; return true;
        case GL_PACK_IMAGE_HEIGHT:              *out = pk->image_height; return true;
        case GL_PACK_SKIP_ROWS:                 *out = pk->skip_rows; return true;
        case GL_PACK_SKIP_PIXELS:               *out = pk->skip_pixels; return true;
        case GL_PACK_SKIP_IMAGES:               *out = pk->skip_images; return true;
        case GL_PACK_ALIGNMENT:                 *out = pk->alignment; return true;
        case GL_PACK_COMPRESSED_BLOCK_WIDTH:    *out = pk->compressed_block_width; return true;
        case GL_PACK_COMPRESSED_BLOCK_HEIGHT:   *out = pk->compressed_block_height; return true;
        case GL_PACK_COMPRESSED_BLOCK_DEPTH:    *out = pk->compressed_block_depth; return true;
        case GL_PACK_COMPRESSED_BLOCK_SIZE:     *out = pk->compressed_block_size; return true;
        case GL_UNPACK_SWAP_BYTES:              *out = up->swap_bytes; return true;
        case GL_UNPACK_LSB_FIRST:               *out = up->lsb_first; return true;
        case GL_UNPACK_ROW_LENGTH:              *out = up->row_length; return true;
        case GL_UNPACK_IMAGE_HEIGHT:            *out = up->image_height; return true;
        case GL_UNPACK_SKIP_ROWS:               *out = up->skip_rows; return true;
        case GL_UNPACK_SKIP_PIXELS:             *out = up->skip_pixels; return true;
        case GL_UNPACK_SKIP_IMAGES:             *out = up->skip_images; return true;
        case GL_UNPACK_ALIGNMENT:               *out = up->alignment; return true;
        case GL_UNPACK_COMPRESSED_BLOCK_WIDTH:  *out = up->compressed_block_width; return true;
        case GL_UNPACK_COMPRESSED_BLOCK_HEIGHT: *out = up->compressed_block_height; return true;
        case GL_UNPACK_COMPRESSED_BLOCK_DEPTH:  *out = up->compressed_block_depth; return true;
        case GL_UNPACK_COMPRESSED_BLOCK_SIZE:   *out = up->compressed_block_size; return true;
    }

    return false;
}

void mglPixelStorei(GLMContext ctx, GLenum pname, GLint param)
{
    if (!validPixelStorePname(pname)) {
        MGL_ERR("MGL Error: mglPixelStorei: invalid pname 0x%x\n", pname);
        ERROR_RETURN(GL_INVALID_ENUM);
    }

    // ERROR_CHECK_RETURN(param >= 0, GL_INVALID_VALUE);
    if (param < 0) {
        MGL_ERR("MGL Error: mglPixelStorei: param < 0 (%d) for pname 0x%x\n", param, pname);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    switch(pname)
    {
        case GL_PACK_SWAP_BYTES:
            ctx->state.pack.swap_bytes = (param != 0 ? true : false);
            break;

        case GL_PACK_LSB_FIRST:
            ctx->state.pack.lsb_first = (param != 0 ? true : false);
            break;

        case GL_PACK_ROW_LENGTH:
            ctx->state.pack.row_length = param;
            break;

        case GL_PACK_IMAGE_HEIGHT:
            ctx->state.pack.image_height = param;
            break;

        case GL_PACK_SKIP_ROWS:
            ctx->state.pack.skip_rows = param;
            break;

        case GL_PACK_SKIP_PIXELS:
            ctx->state.pack.skip_pixels = param;
            break;

        case GL_PACK_SKIP_IMAGES:
            ctx->state.pack.skip_images = param;
            break;

        case GL_PACK_ALIGNMENT:
            switch(param)
            {
                case 1:
                case 2:
                case 4:
                case 8:
                    ctx->state.pack.alignment = param;
                    break;

                default:
                    MGL_ERR("MGL Error: mglPixelStorei: invalid PACK_ALIGNMENT %d\n", param);
                    ERROR_RETURN(GL_INVALID_VALUE);
                    break;
            }
            break;

        case GL_UNPACK_SWAP_BYTES:
            ctx->state.unpack.swap_bytes = (param != 0 ? true : false);
            break;

        case GL_UNPACK_LSB_FIRST:
            ctx->state.unpack.lsb_first = (param != 0 ? true : false);
            break;

        case GL_UNPACK_ROW_LENGTH:
            ctx->state.unpack.row_length = param;
            break;
        case GL_UNPACK_IMAGE_HEIGHT:
            ctx->state.unpack.image_height = param;
            break;

        case GL_UNPACK_SKIP_ROWS:
            ctx->state.unpack.skip_rows = param;
            break;

        case GL_UNPACK_SKIP_PIXELS:
            ctx->state.unpack.skip_pixels = param;
            break;

        case GL_UNPACK_SKIP_IMAGES:
            ctx->state.unpack.skip_images = param;
            break;

        case GL_UNPACK_COMPRESSED_BLOCK_WIDTH:  ctx->state.unpack.compressed_block_width = param; break;
        case GL_UNPACK_COMPRESSED_BLOCK_HEIGHT: ctx->state.unpack.compressed_block_height = param; break;
        case GL_UNPACK_COMPRESSED_BLOCK_DEPTH:  ctx->state.unpack.compressed_block_depth = param; break;
        case GL_UNPACK_COMPRESSED_BLOCK_SIZE:   ctx->state.unpack.compressed_block_size = param; break;
        case GL_PACK_COMPRESSED_BLOCK_WIDTH:    ctx->state.pack.compressed_block_width = param; break;
        case GL_PACK_COMPRESSED_BLOCK_HEIGHT:   ctx->state.pack.compressed_block_height = param; break;
        case GL_PACK_COMPRESSED_BLOCK_DEPTH:    ctx->state.pack.compressed_block_depth = param; break;
        case GL_PACK_COMPRESSED_BLOCK_SIZE:     ctx->state.pack.compressed_block_size = param; break;

        case GL_UNPACK_ALIGNMENT:
            switch(param)
            {
                case 1:
                case 2:
                case 4:
                case 8:
                    ctx->state.unpack.alignment = param;
                    break;

                default:
                    MGL_ERR("MGL Error: mglPixelStorei: invalid UNPACK_ALIGNMENT %d\n", param);
                    ERROR_RETURN(GL_INVALID_VALUE);
                    break;
            }
            break;
    }
}

void mglPixelStoref(GLMContext ctx, GLenum pname, GLfloat param)
{
    mglPixelStorei(ctx, pname, (GLint)param);
}

static bool fboAttachmentPresent(const FBOAttachment *att)
{
    return att && (att->buf.tex != NULL || att->buf.rbo != NULL);
}

// GL_CLAMP_READ_COLOR: GL_FIXED_ONLY, the default, clamps a fixed-point
// buffer's colours to [0, 1], signed-normalised ones included
static bool readClamps(GLMContext ctx, GLenum src_format)
{
    if (ctx->state.var.clamp_read_color == GL_TRUE)
        return true;

    if (ctx->state.var.clamp_read_color == GL_FALSE)
        return false;

    // the default framebuffer is fixed-point
    if (src_format == 0)
        return true;

    const MGLFormatDesc *d = mglFormatDesc(src_format);

    return d && d->kind == MGL_FMT_COLOR_FLOAT && d->upload_type != GL_FLOAT && d->upload_type != GL_HALF_FLOAT &&
           d->upload_type != GL_UNSIGNED_INT_10F_11F_11F_REV && d->upload_type != GL_UNSIGNED_INT_5_9_9_9_REV;
}

void mglReadPixels(GLMContext ctx, GLint x, GLint y, GLsizei width, GLsizei height, GLenum format, GLenum type, void *pixels)
{
    GLuint pixel_size;

    pixel_size = sizeForFormatType(format, type);
    // ERROR_CHECK_RETURN(pixel_size != 0, GL_INVALID_ENUM);
    if (pixel_size == 0) {
        MGL_ERR("MGL Error: mglReadPixels: invalid format/type combination (format=0x%x type=0x%x)\n", format, type);
        ERROR_RETURN(GL_INVALID_ENUM);
    }

    // DEPTH_STENCIL with any type but the two packed ones is a bad enum,
    // GL 4.6 section 18.2.2, not a mismatched pair
    ERROR_CHECK_RETURN(format != GL_DEPTH_STENCIL || type == GL_UNSIGNED_INT_24_8 ||
                       type == GL_FLOAT_32_UNSIGNED_INT_24_8_REV, GL_INVALID_ENUM);

    GLenum src_format = 0;

    // the read buffer decides which client formats are legal here -- except a
    // depth or stencil read, which comes from its own attachment and ignores
    // whichever colour buffer READ_BUFFER names
    if (format != GL_DEPTH_COMPONENT && format != GL_DEPTH_STENCIL &&
        format != GL_STENCIL_INDEX)
    {
        Framebuffer *fbo = ctx->state.readbuffer;

        if (fbo)
        {
            GLuint att = 0;

            if (ctx->state.read_buffer >= GL_COLOR_ATTACHMENT0 &&
                ctx->state.read_buffer < GL_COLOR_ATTACHMENT0 + MAX_COLOR_ATTACHMENTS)
                att = ctx->state.read_buffer - GL_COLOR_ATTACHMENT0;

            if (fbo->color_attachments[att].textarget == GL_RENDERBUFFER)
            {
                if (fbo->color_attachments[att].buf.rbo && fbo->color_attachments[att].buf.rbo->tex)
                    src_format = fbo->color_attachments[att].buf.rbo->tex->internalformat;
            }
            else if (fbo->color_attachments[att].buf.tex)
            {
                src_format = fbo->color_attachments[att].buf.tex->internalformat;
            }
        }

        if (src_format)
            ERROR_CHECK_RETURN(mglReadbackFormatAgrees(src_format, format), GL_INVALID_OPERATION);
    }

    ERROR_CHECK_RETURN(mglFormatTypeAgrees(format, type), GL_INVALID_OPERATION);

    // ERROR_CHECK_RETURN(width > 0, GL_INVALID_ENUM);
    if (width < 0) {
        MGL_ERR("MGL Error: mglReadPixels: width < 0 (%d)\n", width);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    // ERROR_CHECK_RETURN(height > 0, GL_INVALID_ENUM);
    if (height < 0) {
        MGL_ERR("MGL Error: mglReadPixels: height < 0 (%d)\n", height);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    // GL 4.6 18.2.1: a multisampled framebuffer is resolved with a blit, not read
    ERROR_CHECK_RETURN(mglFramebufferSamples(ctx->state.readbuffer) == 0, GL_INVALID_OPERATION);

    if (width == 0 || height == 0)
    {
        return;
    }

    size_t pitch_size;
    GLuint pitch;
    size_t buffer_size;

    pitch_size = mglPixelStoreRowPitch(&ctx->state.pack, width, pixel_size);
    if (pitch_size > UINT_MAX)
    {
        MGL_ERR("MGL Error: mglReadPixels: pitch overflow (width=%d pixel_size=%u)\n", width, pixel_size);
        ERROR_RETURN(GL_OUT_OF_MEMORY);
    }
    pitch = (GLuint)pitch_size;

    if (pitch_size > 0 && (size_t)height > (SIZE_MAX / pitch_size))
    {
        MGL_ERR("MGL Error: mglReadPixels: buffer_size overflow (pitch=%zu height=%d)\n", pitch_size, height);
        ERROR_RETURN(GL_OUT_OF_MEMORY);
    }
    buffer_size = pitch_size * (size_t)height;
    if (buffer_size > UINT_MAX)
    {
        MGL_ERR("MGL Error: mglReadPixels: buffer_size exceeds API limit (%zu)\n", buffer_size);
        ERROR_RETURN(GL_OUT_OF_MEMORY);
    }

    switch(format)
    {
        // a user framebuffer brings its own depth and stencil; only the default
        // one answers to the context's formats
        case GL_STENCIL_INDEX:
            ERROR_CHECK_RETURN(ctx->state.readbuffer
                               ? fboAttachmentPresent(&ctx->state.readbuffer->stencil)
                               : ctx->stencil_format.mtl_pixel_format > 0, GL_INVALID_OPERATION);
            break;

        case GL_DEPTH_COMPONENT:
            ERROR_CHECK_RETURN(ctx->state.readbuffer
                               ? fboAttachmentPresent(&ctx->state.readbuffer->depth)
                               : ctx->depth_format.mtl_pixel_format > 0, GL_INVALID_OPERATION);
            break;

        case GL_DEPTH_STENCIL:
            ERROR_CHECK_RETURN(ctx->state.readbuffer
                               ? (fboAttachmentPresent(&ctx->state.readbuffer->depth) &&
                                  fboAttachmentPresent(&ctx->state.readbuffer->stencil))
                               : ((ctx->depth_format.mtl_pixel_format > 0) &&
                                  (ctx->stencil_format.mtl_pixel_format > 0)), GL_INVALID_OPERATION);
            switch(type)
            {
                case GL_UNSIGNED_INT_24_8:
                case GL_FLOAT_32_UNSIGNED_INT_24_8_REV:
                    break;

                default:
                    ERROR_RETURN(GL_INVALID_ENUM);
                    break;
            }
            break;

        default:
            break;
    }

    // the packed types name their client formats in table 8.5, which
    // mglFormatTypeAgrees above already applies -- including the _INTEGER
    // spellings a second, stricter switch here used to reject

    if (STATE(buffers[_PIXEL_PACK_BUFFER]))
    {
        Buffer *ptr;
        uintptr_t offset;
        uint8_t *base;

        ptr = STATE(buffers[_PIXEL_PACK_BUFFER]);

        // a persistent mapping is meant to stay mapped while the GPU writes
        // through it, so only an ordinary mapping is an error here
        if (ptr->mapped && !(ptr->access & GL_MAP_PERSISTENT_BIT)) {
            MGL_ERR("MGL Error: mglReadPixels: pixel pack buffer is mapped\n");
            ERROR_RETURN(GL_INVALID_OPERATION);
        }

        if (ptr->size < 0)
        {
            MGL_ERR("MGL Error: mglReadPixels: pixel pack buffer has negative size (%ld)\n", (long)ptr->size);
            ERROR_RETURN(GL_INVALID_OPERATION);
        }

        offset = (uintptr_t)pixels;
        if (pixel_size && (offset % (uintptr_t)pixel_size) != 0)
        {
            MGL_ERR("MGL Error: mglReadPixels: pixel pack buffer offset not aligned (offset=%lu pixel_size=%u)\n", (unsigned long)offset, pixel_size);
            ERROR_RETURN(GL_INVALID_OPERATION);
        }

        if ((size_t)ptr->size < offset || (size_t)ptr->size - offset < buffer_size)
        {
            MGL_ERR("MGL Error: mglReadPixels: pixel pack buffer too small (size=%ld offset=%lu req=%zu)\n",
                    (long)ptr->size, (unsigned long)offset, buffer_size);
            ERROR_RETURN(GL_INVALID_OPERATION);
        }

        base = (uint8_t *)(uintptr_t)ptr->data.buffer_data;
        if (!base)
        {
            MGL_ERR("MGL Error: mglReadPixels: pixel pack buffer has no CPU storage\n");
            ERROR_RETURN(GL_INVALID_OPERATION);
        }

        pixels = (void *)(base + offset);
    }

    if (!STATE(buffers[_PIXEL_PACK_BUFFER]) && pixels == NULL)
    {
        MGL_ERR("MGL Error: mglReadPixels: pixels is NULL with no pixel pack buffer bound\n");
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    // the renderer converts straight into the caller's buffer
    pixels = (GLubyte *)pixels + mglPixelStoreSkipBytes2D(&ctx->state.pack, pixel_size, pitch);

    GLuint fixups = 0;

    // an RGB buffer is kept in RGBA, and its alpha reads as 1 whatever is stored there
    if ((format == GL_RGBA || format == GL_RGBA_INTEGER) && src_format &&
        (src_format == GL_RGB || (mglFormatDesc(src_format)->base_format == GL_RGB &&
                                  mglFormatDesc(src_format)->bits[3] == 0)))
        fixups |= MGL_READ_ALPHA_ONE;

    if (type == GL_FLOAT && format != GL_DEPTH_COMPONENT && format != GL_DEPTH_STENCIL &&
        format != GL_STENCIL_INDEX && readClamps(ctx, src_format))
        fixups |= MGL_READ_CLAMP;

    if (ctx->state.pack.swap_bytes)
        fixups |= MGL_READ_SWAP;

    Buffer *pack = STATE(buffers[_PIXEL_PACK_BUFFER]);

    // into a pack buffer nothing else can see, the read is recorded now and
    // its bytes brought in when the buffer is next read
    if (pack && mglBufferDefersReads(ctx, pack))
    {
        void *read = ctx->mtl_funcs.mtlReadPixelsBegin(ctx, format, x, y, width, height);
        size_t at = (size_t)((GLubyte *)pixels - (GLubyte *)(uintptr_t)pack->data.buffer_data);
        size_t bytes = height > 0 ? (size_t)(height - 1) * pitch + (size_t)width * pixel_size : 0;

        // nothing to read, or an error raised already
        if (read == NULL)
            return;

        if (mglBufferDeferRead(ctx, pack, read, at, bytes, (GLuint)pitch, format, type, width, height, pixel_size, fixups))
            return;

        ctx->mtl_funcs.mtlReadPixelsEnd(ctx, read, pixels, (GLuint)pitch, format, type);
        mglReadPixelsFixups(pixels, (GLuint)pitch, format, type, width, height, pixel_size, fixups);
        mglBufferCPUWrote(ctx, pack);
        return;
    }

    // earlier reads into the same buffer land before this one
    if (pack)
        mglBufferFinishReads(ctx, pack);

    ctx->mtl_funcs.mtlReadPixels(ctx, pixels, pitch, format, type, x, y, width, height);
    mglReadPixelsFixups(pixels, (GLuint)pitch, format, type, width, height, pixel_size, fixups);

    // the read waited for all earlier work; caches keyed on the contents
    // still have to see the new bytes
    if (pack)
        mglBufferCPUWrote(ctx, pack);
}

void mglReadPixelsFixups(void *pixels, GLuint pitch, GLenum format, GLenum type, GLsizei width, GLsizei height,
                         GLuint pixel_size, GLuint fixups)
{
    if (fixups & MGL_READ_ALPHA_ONE)
    {
        for (GLsizei r = 0; r < height; r++)
        {
            GLubyte *row = (GLubyte *)pixels + (size_t)r * pitch;

            for (GLsizei c = 0; c < width; c++)
            {
                if (type == GL_UNSIGNED_BYTE)
                    row[c * 4 + 3] = 255;
                else if (type == GL_FLOAT)
                    ((GLfloat *)row)[c * 4 + 3] = 1.0f;
                else if (type == GL_INT || type == GL_UNSIGNED_INT)
                    ((GLint *)row)[c * 4 + 3] = 1;
            }
        }
    }

    if (fixups & MGL_READ_CLAMP)
    {
        for (GLsizei r = 0; r < height; r++)
        {
            GLfloat *row = (GLfloat *)((GLubyte *)pixels + (size_t)r * pitch);

            for (size_t i = 0; i < (size_t)width * pixel_size / sizeof(GLfloat); i++)
                row[i] = row[i] < 0.0f ? 0.0f : row[i] > 1.0f ? 1.0f : row[i];
        }
    }

    if (fixups & MGL_READ_SWAP)
        mglSwapPixelBytes(pixels, pitch, format, type, width, height);
}


void mglReadnPixels(GLMContext ctx, GLint x, GLint y, GLsizei width, GLsizei height, GLenum format, GLenum type, GLsizei bufSize, void *data)
{
    GLuint pixel_bytes;

    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(width >= 0 && height >= 0, GL_INVALID_VALUE);

    pixel_bytes = sizeForFormatType(format, type);

    if (pixel_bytes)
    {
        GLint64 needed = (GLint64)width * (GLint64)height * (GLint64)pixel_bytes;

        ERROR_CHECK_RETURN(needed <= (GLint64)bufSize, GL_INVALID_OPERATION);
    }

    mglReadPixels(ctx, x, y, width, height, format, type, data);
}

// integer attachments are cleared with the value as written, not normalized
static void clearBufferInteger(GLMContext ctx, GLenum buffer, GLint drawbuffer,
                               const GLfloat *v, bool allow_stencil)
{
    Framebuffer *fbo = ctx->state.framebuffer;
    FBOAttachment *fboa;

    if (fbo == NULL)
    {
        clearDefaultFramebuffer(ctx, buffer, drawbuffer, v);
        return;
    }

    switch (buffer)
    {
        case GL_COLOR:
            ERROR_CHECK_RETURN(drawbuffer >= 0 && drawbuffer < MAX_COLOR_ATTACHMENTS, GL_INVALID_VALUE);

            fboa = clearSlot(fbo, drawbuffer);
            if (fboa == NULL)
                break;
            fboa->clear_bitmask |= GL_COLOR_BUFFER_BIT;
            memcpy(fboa->clear_color, v, 4 * sizeof(GLfloat));
            break;

        case GL_STENCIL:
            ERROR_CHECK_RETURN(allow_stencil, GL_INVALID_ENUM);
            ERROR_CHECK_RETURN(drawbuffer == 0, GL_INVALID_VALUE);

            fboa = &fbo->stencil;
            fboa->clear_bitmask |= GL_STENCIL_BUFFER_BIT;
            fboa->clear_color[0] = v[0];
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    clearNow(ctx);
}

void mglClearBufferiv(GLMContext ctx, GLenum buffer, GLint drawbuffer, const GLint *value)
{
    GLfloat v[4];

    ERROR_CHECK_RETURN(value, GL_INVALID_VALUE);

    if (!mglDrawFramebufferComplete(ctx) || mglConditionalRenderSkips(ctx) || ctx->state.caps.rasterizer_discard)
        return;

    for (int i = 0; i < 4; i++)
        v[i] = (GLfloat)value[i];

    clearBufferInteger(ctx, buffer, drawbuffer, v, true);
}

void mglClearBufferuiv(GLMContext ctx, GLenum buffer, GLint drawbuffer, const GLuint *value)
{
    GLfloat v[4];

    ERROR_CHECK_RETURN(value, GL_INVALID_VALUE);

    if (!mglDrawFramebufferComplete(ctx) || mglConditionalRenderSkips(ctx) || ctx->state.caps.rasterizer_discard)
        return;

    for (int i = 0; i < 4; i++)
        v[i] = (GLfloat)value[i];

    clearBufferInteger(ctx, buffer, drawbuffer, v, false);
}

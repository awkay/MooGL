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
 * textures.c
 * MGL
 *
 */

#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach_vm.h>
#include <mach/mach_init.h>
#include <mach/vm_map.h>

#include <stdio.h>

#include <Accelerate/Accelerate.h>

#include "pixel_utils.h"
#include "pixel_convert.h"
#include "mgl_format_table.h"
#include "utils.h"
#include "glm_context.h"
#include "buffers.h"
#include "mgl_log.h"

extern void *getBufferData(GLMContext ctx, Buffer *ptr);

bool texSubImage(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, void *pixels);
void invalidateTexture(GLMContext ctx, Texture *tex);
static void freeLevelData(TextureLevel *lvl);

// enough for a 32768 texel base level
#define MGL_TEX_LEVEL_SLOTS 16

// How many levels a texture has room for. A mutable texture may be given
// levels past the end of its current chain (smallest first, or ahead of a
// larger base image); they are kept, outside the chain, until it reaches them.
static GLuint levelSlots(const Texture *tex)
{
    return tex->immutable_storage ? tex->mipmap_levels : MAX(tex->mipmap_levels, tex->level_slots);
}

// true once TexImage or TexStorage has actually defined this level
static bool texLevelDefined(Texture *tex, GLuint face, GLint level)
{
    if (tex == NULL || level < 0 || face >= _CUBE_MAP_MAX_FACE)
        return false;

    if (tex->faces[face].levels == NULL)
        return false;

    if ((GLuint)level >= levelSlots(tex))
        return false;

    return tex->faces[face].levels[level].complete;
}

// the highest level a texture of this target can have
static GLint maxLevelFor(GLMContext ctx, GLenum target)
{
    switch (target)
    {
        case GL_TEXTURE_3D:
            return (GLint)ilog2(STATE_VAR(max_3d_texture_size));
        case GL_TEXTURE_CUBE_MAP:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            return (GLint)ilog2(STATE_VAR(max_cube_map_texture_size));
        case GL_TEXTURE_RECTANGLE:
            return 0;
    }

    return (GLint)ilog2(STATE_VAR(max_texture_size));
}

// a cube map face target names the cube map object it belongs to
GLenum normalizeTextureTarget(GLenum target)
{
    if (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z)
        return GL_TEXTURE_CUBE_MAP;

    return target;
}

GLuint textureIndexFromTarget(GLMContext ctx, GLenum target)
{
    switch(normalizeTextureTarget(target))
    {
        case GL_TEXTURE_BUFFER: return _TEXTURE_BUFFER_TARGET;
        case GL_TEXTURE_1D: return _TEXTURE_1D;
        case GL_TEXTURE_2D: return _TEXTURE_2D;
        case GL_TEXTURE_3D: return _TEXTURE_3D;
        case GL_TEXTURE_RECTANGLE: return _TEXTURE_RECTANGLE;
        case GL_TEXTURE_1D_ARRAY: return _TEXTURE_1D_ARRAY;
        case GL_TEXTURE_2D_ARRAY: return _TEXTURE_2D_ARRAY;
        case GL_TEXTURE_CUBE_MAP: return _TEXTURE_CUBE_MAP;
        case GL_TEXTURE_CUBE_MAP_ARRAY: return _TEXTURE_CUBE_MAP_ARRAY;
        case GL_TEXTURE_2D_MULTISAMPLE: return _TEXTURE_2D_MULTISAMPLE;
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY: return _TEXTURE_2D_MULTISAMPLE_ARRAY;
        case GL_RENDERBUFFER: return _RENDERBUFFER;

        default:
            break;
    }

    return _MAX_TEXTURE_TYPES;
}

Texture *currentTexture(GLMContext ctx, GLuint index)
{
    GLuint active_texture;

    active_texture = STATE(active_texture);

    return STATE(texture_units[active_texture].textures[index]);
}

Texture *newTexObj(GLMContext ctx, GLenum target)
{
    Texture *ptr;
    GLuint index;

    index = textureIndexFromTarget(ctx, target);
    ERROR_CHECK_RETURN_VALUE(index != _MAX_TEXTURE_TYPES, GL_INVALID_ENUM, NULL);

    ptr = (Texture *)malloc(sizeof(Texture));
    // CRITICAL SECURITY FIX: Check malloc result instead of using assert()
    if (!ptr) {
        MGL_ERR("MGL SECURITY ERROR: Failed to allocate memory for texture\n");
        STATE(error) = GL_OUT_OF_MEMORY;
        return NULL;
    }

    bzero(ptr, sizeof(Texture));

    ptr->name = TEX_OBJ_RES_NAME;
    ptr->target = normalizeTextureTarget(target);
    ptr->index = index;

    float black_color[] = {0,0,0,0};

    ptr->params.depth_stencil_mode = GL_DEPTH_COMPONENT;
    ptr->params.base_level = 0;
    memcpy(ptr->params.border_color, black_color, 4 * sizeof(float));
    // defaults from the GL 4.6 core texture state table
    ptr->params.compare_func = GL_LEQUAL;
    ptr->params.compare_mode = GL_NONE;
    ptr->params.lod_bias = 0.0;
    ptr->params.min_filter = GL_NEAREST_MIPMAP_LINEAR;
    ptr->params.mag_filter = GL_LINEAR;
    ptr->params.max_anisotropy = 1.0;
    ptr->params.min_lod = -1000;
    ptr->params.max_lod = 1000;
    ptr->params.max_level = 1000;
    ptr->params.swizzle_r = GL_RED;
    ptr->params.swizzle_g = GL_GREEN;
    ptr->params.swizzle_b = GL_BLUE;
    ptr->params.swizzle_a = GL_ALPHA;
    ptr->params.wrap_s = GL_REPEAT;
    ptr->params.wrap_t = GL_REPEAT;
    ptr->params.wrap_r = GL_REPEAT;

    // a rectangle has no mip chain and does not repeat
    if (ptr->target == GL_TEXTURE_RECTANGLE)
    {
        ptr->params.min_filter = GL_LINEAR;
        ptr->params.wrap_s = GL_CLAMP_TO_EDGE;
        ptr->params.wrap_t = GL_CLAMP_TO_EDGE;
        ptr->params.wrap_r = GL_CLAMP_TO_EDGE;
    }

    return ptr;
}

Texture *newTexture(GLMContext ctx, GLenum target, GLuint texture)
{
    Texture *ptr;
    GLuint index;

    index = textureIndexFromTarget(ctx, target);
    ERROR_CHECK_RETURN_VALUE(index != _MAX_TEXTURE_TYPES, GL_INVALID_ENUM, NULL);

    ptr = newTexObj(ctx, target);

    ptr->name = texture;

    return ptr;
}

static Texture *getTexture(GLMContext ctx, GLenum target, GLuint texture)
{
    Texture *ptr;

    ptr = (Texture *)searchHashTable(&SHARED(texture_table), texture);

    if (!ptr)
    {
        ptr = newTexture(ctx, target, texture);

        insertHashElement(&SHARED(texture_table), texture, ptr);
    }

    return ptr;
}

static int isTexture(GLMContext ctx, GLuint texture)
{
    Texture *ptr;

    ptr = (Texture *)searchHashTable(&SHARED(texture_table), texture);

    if (ptr)
        return 1;

    return 0;
}

Texture *findTexture(GLMContext ctx, GLuint texture)
{
    Texture *ptr;

    ptr = (Texture *)searchHashTable(&SHARED(texture_table), texture);

    return ptr;
}

Texture *getTex(GLMContext ctx, GLuint name, GLenum target)
{
    GLuint index;
    Texture *ptr;

    // a direct state access call names the texture and gives no target;
    // zero is then no texture at all
    ERROR_CHECK_RETURN_VALUE(name != 0 || target != 0, GL_INVALID_OPERATION, NULL);

    if (name == 0)
    {
        index = textureIndexFromTarget(ctx, target);

        ERROR_CHECK_RETURN_VALUE(index != _MAX_TEXTURE_TYPES, GL_INVALID_ENUM, NULL);

        ptr = currentTexture(ctx, index);

        if (!ptr) {
            GLuint active_texture = STATE(active_texture);

            // A new one each time was never freed: binding 0 drops it from
            // the unit, and the conformance suite's reset between cases
            // made thousands.
            if (STATE(default_textures[index]) == NULL)
                STATE(default_textures[index]) = newTexObj(ctx, target);

            ptr = STATE(default_textures[index]);

            ERROR_CHECK_RETURN_VALUE(ptr, GL_OUT_OF_MEMORY, NULL);

            STATE(texture_units[active_texture].textures[index]) = ptr;
        }
    }
    else
    {
        ptr = findTexture(ctx, name);

        ERROR_CHECK_RETURN_VALUE(ptr, GL_INVALID_OPERATION, NULL);

        target = ptr->target;

        index = textureIndexFromTarget(ctx, target);

        ERROR_CHECK_RETURN_VALUE(index != _MAX_TEXTURE_TYPES, GL_INVALID_ENUM, NULL);
    }

    return ptr;
}

bool checkInternalFormatForMetal(GLMContext ctx, GLuint internalformat)
{
    // see if we can actually use this internal format
    GLenum mtl_format;
    mtl_format = mtlFormatForGLInternalFormat(internalformat);

    if (mtl_format == MTLPixelFormatInvalid)
    {
        // Only warn once per format to reduce log spam during capability probing
        static unsigned warned_formats[64] = {0};
        static int warned_count = 0;
        int already_warned = 0;
        for (int i = 0; i < warned_count && i < 64; i++) {
            if (warned_formats[i] == internalformat) { already_warned = 1; break; }
        }
        if (!already_warned && warned_count < 64) {
            warned_formats[warned_count++] = internalformat;
            // Only warn for standard GL format ranges (not internal Mesa/Gallium enums)
            // Skip 0x2xxx (GL get parameters), 0x8Dxx-0x9xxx (internal enums)
            if (internalformat >= 0x8040 && internalformat < 0x8D70) {
                MGL_INFO("MGL: checkInternalFormatForMetal - internalformat 0x%x has no Metal equivalent\n", internalformat);
            }
        }
        return false;
    }

    return true;
}


// glGetIntegerv(GL_TEXTURE_BINDING_*) reads these and nothing else writes them
static void recordTextureBinding(GLMContext ctx, GLenum target, GLuint texture)
{
    switch(normalizeTextureTarget(target))
    {
        case GL_TEXTURE_1D:       STATE_VAR(texture_binding_1d) = texture; break;
        case GL_TEXTURE_2D:       STATE_VAR(texture_binding_2d) = texture; break;
        case GL_TEXTURE_3D:       STATE_VAR(texture_binding_3d) = texture; break;
        case GL_TEXTURE_CUBE_MAP: STATE_VAR(texture_binding_cube_map) = texture; break;
        case GL_TEXTURE_1D_ARRAY: STATE_VAR(texture_binding_1d_array) = texture; break;
        case GL_TEXTURE_2D_ARRAY: STATE_VAR(texture_binding_2d_array) = texture; break;
        case GL_TEXTURE_BUFFER:   STATE_VAR(texture_binding_buffer) = texture; break;
        case GL_TEXTURE_RECTANGLE: STATE_VAR(texture_binding_rectangle) = texture; break;
        case GL_TEXTURE_2D_MULTISAMPLE: STATE_VAR(texture_binding_2d_multisample) = texture; break;
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY: STATE_VAR(texture_binding_2d_multisample_array) = texture; break;

        default:
            break;
    }
}

// GL_TEXTURE_BINDING_* always describes the active unit, so the whole set is
// rebuilt from it rather than patched one target at a time
static void clearTextureBindings(GLMContext ctx)
{
    STATE_VAR(texture_binding_1d) = 0;
    STATE_VAR(texture_binding_2d) = 0;
    STATE_VAR(texture_binding_3d) = 0;
    STATE_VAR(texture_binding_cube_map) = 0;
    STATE_VAR(texture_binding_1d_array) = 0;
    STATE_VAR(texture_binding_2d_array) = 0;
    STATE_VAR(texture_binding_buffer) = 0;
    STATE_VAR(texture_binding_rectangle) = 0;
    STATE_VAR(texture_binding_2d_multisample) = 0;
    STATE_VAR(texture_binding_2d_multisample_array) = 0;
}

static void syncTextureBindings(GLMContext ctx)
{
    TextureUnit *unit;

    clearTextureBindings(ctx);

    unit = &STATE(texture_units[STATE(active_texture)]);

    for (int i = 0; i < _MAX_TEXTURE_TYPES; i++)
    {
        Texture *tex = unit->textures[i];

        // the nameless object MGL invents for an unbound target is not a binding
        if (tex && tex->name != TEX_OBJ_RES_NAME)
            recordTextureBinding(ctx, tex->target, tex->name);
    }
}

// for code that sets the units directly and puts them back
void mglSyncTextureBindings(GLMContext ctx)
{
    syncTextureBindings(ctx);
}

#pragma mark basic tex calls bind / delete / gen...
void mglGenTextures(GLMContext ctx, GLsizei n, GLuint *textures)
{
    // negative n would run past the caller's array
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(textures, GL_INVALID_VALUE);

    while(n--)
    {
        *textures++ = getNewName(&SHARED(texture_table));

        // TEX_OBJ_RES_NAME has special name.. skip it
        if (SHARED(texture_table.current_name) == TEX_OBJ_RES_NAME)
            getNewName(&SHARED(texture_table));
    }
}

void mglCreateTextures(GLMContext ctx, GLenum target, GLsizei n, GLuint *textures)
{
    // negative n would run past the caller's array
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    mglGenTextures(ctx, n, textures);

    while(n--)
    {
        // create a texture object
        getTexture(ctx, target, *textures++);
    }
}

// another context of the share group may change what this one has bound
static inline bool sharedWithAnother(GLMContext ctx)
{
    return ctx->state.share && SHARED(context_count) > 1;
}

void mglBindTexture(GLMContext ctx, GLenum target, GLuint texture)
{
    GLuint active_texture;
    GLint index;
    Texture *ptr;

    index = textureIndexFromTarget(ctx, target);
    ERROR_CHECK_RETURN(index != _MAX_TEXTURE_TYPES, GL_INVALID_ENUM);

    if (texture)
    {
        ptr = getTexture(ctx, target, texture);

        ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);
        // a texture keeps the target it was first bound to
        ERROR_CHECK_RETURN(ptr->target == 0 || ptr->target == normalizeTextureTarget(target), GL_INVALID_OPERATION);

        // may make another context's changes visible (5.3.3 rule 4)
        mglNoteBind(ctx, &ptr->bound_at);
    }
    else
    {
        ptr = NULL;
    }

    active_texture = STATE(active_texture);

    // the same texture again: the mask, the unit and the binding queries
    // already say so. Marked unlikely: a plain branch here cost texture-heavy
    // frames ~4% (mgl_bench draws_texture_switch), where binds nearly always change.
    // Not for a buffer texture, nor while the share group has another
    // context: the texture, or its buffer, may have been changed there, which
    // a bind here must make visible (GL 4.6 §5.3, D.3.3 rule 4).
    if (__builtin_expect(ptr && STATE(texture_units[active_texture].textures[index]) == ptr &&
                         STATE(active_textures[active_texture]) == ptr, 0) &&
        ptr->target != GL_TEXTURE_BUFFER && !sharedWithAnother(ctx))
        return;

    GLuint mask_index = active_texture / 32;
    GLuint mask = 0x1u << (active_texture % 32);

    if (ptr)
    {
        STATE(active_texture_mask[mask_index]) |= mask;
    }
    else
    {
        STATE(active_texture_mask[mask_index]) &= ~mask;
    }

    STATE(active_textures[active_texture]) = ptr;
    STATE(texture_units[active_texture].textures[index]) = ptr;
    STATE(dirty_bits) |= DIRTY_TEX;

    syncTextureBindings(ctx);
}

// An empty image unit reads back as GL's defaults: read-only, GL_R8 (GL_R32UI in ES)
void mglResetImageUnit(GLMContext ctx, GLuint unit)
{
    bzero(&ctx->state.image_units[unit], sizeof(ImageUnit));
    ctx->state.image_units[unit].access = GL_READ_ONLY;
    ctx->state.image_units[unit].internalformat = GL_R8;
#ifdef MGL_OGL_ES
    if (ctx->es)
        ctx->state.image_units[unit].internalformat = GL_R32UI;
#endif
    ctx->state.dirty_bits |= DIRTY_IMAGE_UNIT_STATE;
}

// GL 4.6 table 8.33, the formats an image unit can name
bool mglIsImageUnitFormat(GLenum f)
{
    switch (f)
    {
        case GL_RGBA32F: case GL_RGBA16F: case GL_RG32F: case GL_RG16F: case GL_R11F_G11F_B10F:
        case GL_R32F: case GL_R16F:
        case GL_RGBA32UI: case GL_RGBA16UI: case GL_RGB10_A2UI: case GL_RGBA8UI: case GL_RG32UI:
        case GL_RG16UI: case GL_RG8UI: case GL_R32UI: case GL_R16UI: case GL_R8UI:
        case GL_RGBA32I: case GL_RGBA16I: case GL_RGBA8I: case GL_RG32I: case GL_RG16I: case GL_RG8I:
        case GL_R32I: case GL_R16I: case GL_R8I:
        case GL_RGBA16: case GL_RGB10_A2: case GL_RGBA8: case GL_RG16: case GL_RG8: case GL_R16: case GL_R8:
        case GL_RGBA16_SNORM: case GL_RGBA8_SNORM: case GL_RG16_SNORM: case GL_RG8_SNORM:
        case GL_R16_SNORM: case GL_R8_SNORM:
            return true;
    }

    return false;
}

void mglNoteBufferTextureWritable(GLMContext ctx, const Texture *tex);

void mglBindImageTexture(GLMContext ctx, GLuint unit, GLuint texture, GLint level, GLboolean layered, GLint layer, GLenum access, GLenum internalformat)
{
    Texture *ptr;

    // the units GL reports, not however many MGL has room for
    ERROR_CHECK_RETURN(unit < (GLuint)STATE_VAR(max_image_units) && unit < TEXTURE_UNITS, GL_INVALID_VALUE);

    // checked even when the texture is zero
    ERROR_CHECK_RETURN(mglIsImageUnitFormat(internalformat), GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(level >= 0 && layer >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(access == GL_READ_ONLY || access == GL_WRITE_ONLY || access == GL_READ_WRITE,
                       GL_INVALID_ENUM);

    if (texture == 0)
    {
        // zero breaks whatever was bound to the unit
        mglResetImageUnit(ctx, unit);
        return;
    }

    // a name that was never a texture is INVALID_VALUE here, so look it up
    // directly rather than through getTex, which calls it INVALID_OPERATION
    ptr = findTexture(ctx, texture);

    if (!ptr) {
        MGL_ERR("MGL Error: mglBindImageTexture: texture %d not found\n", texture);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    // may make another context's changes visible (5.3.3 rule 4)
    mglNoteBind(ctx, &ptr->bound_at);

    // ERROR_CHECK_RETURN(level >= 0, GL_INVALID_VALUE);
    if (level < 0) {
        MGL_ERR("MGL Error: mglBindImageTexture: level < 0 (%d)\n", level);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    // ERROR_CHECK_RETURN(layered >= 0, GL_INVALID_VALUE);
    if (layered < 0) {
        MGL_ERR("MGL Error: mglBindImageTexture: layered < 0 (%d)\n", layered);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    switch(access)
    {
        case GL_READ_ONLY:
        case GL_WRITE_ONLY:
        case GL_READ_WRITE:
            break;

        default:
            MGL_ERR("MGL Error: mglBindImageTexture: invalid access 0x%x\n", access);
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    // ERROR_CHECK_RETURN(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_ENUM);
    if (!checkInternalFormatForMetal(ctx, internalformat)) {
        MGL_ERR("MGL Error: mglBindImageTexture: invalid internalformat 0x%x\n", internalformat);
        ERROR_RETURN(GL_INVALID_ENUM);
    }

    // A format other than the texture's own is not an error (GL 4.6 8.26):
    // one of the same size reads the texels as that format, and any other
    // leaves the unit unusable.

    // A level the texture does not have is not an error -- GL 4.6 8.26 lists
    // none -- it only leaves the unit incomplete, and the renderer clamps it.
    // A buffer texture has no levels in this bookkeeping at all, so every
    // imageBuffer bind was refused here.

    
    ImageUnit unit_params;

    if (ptr->access != access)
    {
        ptr->dirty_bits |= DIRTY_TEXTURE_ACCESS;
        ptr->access = access;
    }

    unit_params.texture = texture;
    unit_params.level = level;
    unit_params.layered = layered;
    unit_params.layer = layer;
    unit_params.access = access;
    unit_params.internalformat = internalformat;
    unit_params.tex = ptr;

    ctx->state.image_units[unit] = unit_params;
    (ptr->view_of ? ptr->view_of : ptr)->image_write = GL_TRUE;

    // a shader may write the buffer a buffer texture views through the unit
    if (ptr->target == GL_TEXTURE_BUFFER && access != GL_READ_ONLY)
        mglNoteBufferTextureWritable(ctx, ptr);

    // another format of the same size reads the texels as that format, which
    // Metal only allows on a texture made to be viewed that way; the renderer
    // remakes it before the next draw that needs it
    if (ptr->internalformat != internalformat &&
        mglFormatDesc(ptr->internalformat)->bytes_per_block == mglFormatDesc(internalformat)->bytes_per_block)
        ptr->format_view_wanted = GL_TRUE;

    ctx->state.dirty_bits |= DIRTY_IMAGE_UNIT_STATE;
}

void mglBindlessForgetTexture(GLMContext ctx, Texture *tex);

static bool attachmentHolds(const FBOAttachment *a, const Texture *tex)
{
    return a->textarget != GL_RENDERBUFFER && a->buf.tex == tex;
}

static bool framebufferHolds(GLMContext ctx, const Texture *tex)
{
    for (size_t k = 0; k < STATE(framebuffer_table).size; k++)
    {
        Framebuffer *fb = (Framebuffer *)STATE(framebuffer_table).keys[k].data;

        if (fb == NULL)
            continue;

        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
            if (attachmentHolds(&fb->color_attachments[i], tex))
                return true;

        if (attachmentHolds(&fb->depth, tex) || attachmentHolds(&fb->stencil, tex))
            return true;
    }

    return false;
}

static void markFramebuffersHolding(GLMContext ctx, const Texture *tex)
{
    for (size_t k = 0; k < STATE(framebuffer_table).size; k++)
    {
        Framebuffer *fb = (Framebuffer *)STATE(framebuffer_table).keys[k].data;
        bool holds = false;

        if (fb == NULL)
            continue;

        for (int i = 0; i < MAX_COLOR_ATTACHMENTS && !holds; i++)
            holds = attachmentHolds(&fb->color_attachments[i], tex);

        if (holds || attachmentHolds(&fb->depth, tex) || attachmentHolds(&fb->stencil, tex))
        {
            fb->dirty_bits |= DIRTY_FBO_BINDING;
            STATE(dirty_bits) |= DIRTY_FBO;
        }
    }
}

// A level defined again on a texture Metal already has is remade in the
// renderer at the same size too: a pass open on a framebuffer that holds it
// still draws into the old storage, so the next clear or draw starts one on
// the new (as invalidateTexture does for a size or format change).
static void noteStorageRemade(GLMContext ctx, Texture *tex)
{
    if (tex->mtl_data)
        markFramebuffersHolding(ctx, tex);
}

// GL detaches a deleted texture from the framebuffers bound now, as though
// each attachment point had been given texture 0; others keep it.
static void detachTexture(Framebuffer *fbo, const Texture *tex)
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

        if (attachmentHolds(a, tex))
        {
            a->buf.tex = NULL;
            a->textarget = 0;
            a->texture = 0;
            a->dirty_bits |= DIRTY_FBO_BINDING;
        }
    }

    fbo->dirty_bits |= DIRTY_FBO_BINDING;
}

static void retireTexture(GLMContext ctx, Texture *tex);

// everything a texture object owns, and the object
void mglFreeTextureObject(GLMContext ctx, Texture *tex)
{
    Texture *orig = tex->view_of;

    // views still read its storage; the last of them to go frees it
    if (tex->view_count)
    {
        tex->deleted = GL_TRUE;
        return;
    }

    invalidateTexture(ctx, tex);

    if (tex->params.mtl_data)
        ctx->mtl_funcs.mtlDeleteMTLObj(ctx, tex->params.mtl_data);

    free(tex->sparse_bits);
    free(tex);

    if (orig && orig->view_count && --orig->view_count == 0 && orig->deleted)
    {
        if (framebufferHolds(ctx, orig))
            retireTexture(ctx, orig);
        else
            mglFreeTextureObject(ctx, orig);
    }
}

static void retireTexture(GLMContext ctx, Texture *tex)
{
    Texture **grown = (Texture **)realloc(SHARED(retired_textures),
                                          (SHARED(retired_texture_count) + 1) * sizeof(Texture *));

    // with nowhere to note it, keeping it is safer than freeing it
    if (grown == NULL)
        return;

    SHARED(retired_textures) = grown;
    SHARED(retired_textures)[SHARED(retired_texture_count)++] = tex;
}

void mglSweepRetiredTextures(GLMContext ctx)
{
    GLuint kept = 0;

    for (GLuint i = 0; i < SHARED(retired_texture_count); i++)
    {
        Texture *tex = SHARED(retired_textures)[i];

        if (framebufferHolds(ctx, tex))
            SHARED(retired_textures)[kept++] = tex;
        else
            mglFreeTextureObject(ctx, tex);
    }

    SHARED(retired_texture_count) = kept;
}

void mglDeleteTextures(GLMContext ctx, GLsizei n, const GLuint *textures)
{
    // negative n would run past the caller's array
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    while(n--)
    {
        GLuint name;

        name = *textures++;

        Texture *tex;

        tex = findTexture(ctx, name);

        if(tex)
        {
            for(int i=0; i<TEXTURE_UNITS; i++)
            {
                if(ctx->state.active_textures[i] == tex)
                {
                    ctx->state.active_textures[i] = NULL;

                    // the mask says which units hold something; leaving the bit
                    // behind sends every later draw looking for a texture that
                    // is gone
                    ctx->state.active_texture_mask[i / 32] &= ~(0x1 << (i % 32));

                    ctx->state.dirty_bits |= DIRTY_TEX_BINDING;
                }

                if (ctx->state.texture_units[i].textures[tex->index] == tex)
                    ctx->state.texture_units[i].textures[tex->index] = NULL;
            }

            syncTextureBindings(ctx);

            for(int i=0; i<TEXTURE_UNITS; i++)
            {
                if(ctx->state.image_units[i].texture == name)
                    mglResetImageUnit(ctx, (GLuint)i);
            }

            mglBindlessForgetTexture(ctx, tex);

            // another context using it keeps all of it until it lets go
            bool held = mglHoldIfUsedElsewhere(ctx, GL_TEXTURE, tex);

            if (STATE(framebuffer))
                detachTexture(STATE(framebuffer), tex);

            if (STATE(readbuffer) && STATE(readbuffer) != STATE(framebuffer))
                detachTexture(STATE(readbuffer), tex);

            // a framebuffer that is not bound keeps the image attached, so it
            // keeps its storage too until it lets go
            bool attached = !held && framebufferHolds(ctx, tex);

            // views keep the storage alive, so only the name goes
            if (tex->view_count == 0 && !held && !attached)
            {
                if (tex->mtl_data)
                {
                    ctx->mtl_funcs.mtlDeleteMTLObj(ctx, tex->mtl_data);
                    tex->mtl_data = NULL;
                }

                // the name has to stop existing or glIsTexture keeps saying yes
                invalidateTexture(ctx, tex);
            }

            deleteHashElement(&SHARED(texture_table), name);
            mglForgetObjectLabel(ctx, GL_TEXTURE, name, NULL);
            mglForgetBufferTexture(ctx, name);

            if (held)
                ;
            else if (attached)
                retireTexture(ctx, tex);
            else
                mglFreeTextureObject(ctx, tex);
        }
    }

    mglSweepRetiredTextures(ctx);
    mglSweepHeldObjects(ctx);
}

// GL 4.6 section 8.17: whether a texture can be sampled with these filters.
// One that cannot reads as (0, 0, 0, 1). sampler is the bound sampler
// object's parameters, or NULL to use the texture's own.
bool mglTextureSamplingComplete(Texture *tex, const TextureParameter *sampler)
{
    const TextureParameter *sp = sampler ? sampler : &tex->params;
    GLenum minf = sp->min_filter, magf = sp->mag_filter;
    GLuint base = tex->params.base_level;
    int faces = (tex->target == GL_TEXTURE_CUBE_MAP) ? 6 : 1;

    if (tex->target == GL_TEXTURE_BUFFER || tex->target == GL_TEXTURE_2D_MULTISAMPLE ||
        tex->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY || tex->view_of || tex->view_count)
        return true;

    // GL 4.6 8.14.3: for immutable-format textures level_base is clamped to
    // [0, levels - 1] and level_max then to [level_base, levels - 1]; 8.17
    // judges completeness with those values, so a base level past the last
    // level is the last level, and the base is never past the maximum
    if (tex->immutable_storage && tex->mipmap_levels && base >= tex->mipmap_levels)
        base = tex->mipmap_levels - 1;

    if (base >= tex->mipmap_levels || tex->faces[0].levels == NULL)
        return false;

    // a level given the wrong size anywhere in the chain sampling reads,
    // from past the base level to the last one the chain and MAX_LEVEL allow
    if (tex->mismatched_levels && minf != GL_NEAREST && minf != GL_LINEAR && base < 31)
    {
        GLuint last = MIN(MIN((GLuint)tex->params.max_level, tex->mipmap_levels - 1), 31u);
        GLuint span = last > base ? (GLuint)(((1ull << (last + 1)) - 1) & ~((1ull << (base + 1)) - 1)) : 0;

        if (tex->mismatched_levels & span)
            return false;
    }

    const TextureLevel *b = &tex->faces[0].levels[base];

    if (!b->complete || b->width == 0)
        return false;

    for (int f = 1; f < faces; f++)
    {
        const TextureLevel *l = tex->faces[f].levels ? &tex->faces[f].levels[base] : NULL;

        if (!l || !l->complete || l->width != b->width || l->height != b->height ||
            l->mtl_format != b->mtl_format)
            return false;
    }

    if (faces == 6 && b->width != b->height)
        return false;

    // integer and stencil texels cannot be filtered
    MGLFormatKind kind = (MGLFormatKind)mglFormatDesc(tex->internalformat)->kind;
    bool unfilterable = kind == MGL_FMT_COLOR_INT || kind == MGL_FMT_COLOR_UINT || kind == MGL_FMT_STENCIL ||
                        (kind == MGL_FMT_DEPTH_STENCIL && tex->params.depth_stencil_mode == GL_STENCIL_INDEX);

    if (unfilterable && (magf != GL_NEAREST ||
                         (minf != GL_NEAREST && minf != GL_NEAREST_MIPMAP_NEAREST)))
        return false;

    if (minf == GL_NEAREST || minf == GL_LINEAR)
        return true;

    // every level of immutable storage is there (TexStorage*), and its
    // clamped maximum is at least its base
    if (tex->immutable_storage)
        return true;

    if (base > tex->params.max_level)
        return false;

    // the chain from the base level down to 1x1, or to the max level
    bool layers_in_h = tex->target == GL_TEXTURE_1D_ARRAY;
    bool layers_in_d = tex->target == GL_TEXTURE_2D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP_ARRAY;
    GLuint w = b->width, h = b->height, d = b->depth;
    GLuint biggest = MAX(w, MAX(layers_in_h ? 1 : h, layers_in_d ? 1 : d));
    GLuint p = 0;

    while ((biggest >> p) > 1)
        p++;

    GLuint q = MIN(base + p, tex->params.max_level);

    for (GLuint lv = base + 1; lv <= q; lv++)
    {
        GLuint k = lv - base;
        GLuint ew = MAX(1u, w >> k);
        GLuint eh = layers_in_h ? h : MAX(1u, h >> k);
        GLuint ed = layers_in_d ? d : MAX(1u, d >> k);

        if (lv >= tex->mipmap_levels)
            return false;

        for (int f = 0; f < faces; f++)
        {
            const TextureLevel *l = &tex->faces[f].levels[lv];

            if (!l->complete || l->width != ew || (tex->target != GL_TEXTURE_1D && l->height != eh) ||
                ((tex->target == GL_TEXTURE_3D || layers_in_d) && l->depth != ed) ||
                l->mtl_format != b->mtl_format)
                return false;
        }
    }

    return true;
}

// GL 4.6 section 8.26: an access through iu is invalid, loads zero and drops
// stores, if its texture is incomplete (filtering aside: images do not
// filter, and a level other than the base needs the mipmaps complete); if
// its level is below the texture's base level or past its maximum level, or
// is not there; or if the texture has layers, one layer is bound, and that
// layer or face does not exist. glBindImageTexture takes any level and layer
// that is not negative (8.26 Errors), so these are found here, not there.
// The base and maximum levels of immutable storage or a view are clamped to
// the levels it has (8.17).
bool mglImageUnitValid(const struct ImageUnit_t *iu)
{
    Texture *tex = iu->tex;
    TextureParameter p = tex->params;
    GLuint level = iu->level;
    GLenum target = tex->target;

    if (target == GL_TEXTURE_BUFFER)
        return true;

    p.min_filter = GL_NEAREST;
    p.mag_filter = GL_NEAREST;

    if (!mglTextureSamplingComplete(tex, &p))
        return false;

    bool ms = target == GL_TEXTURE_2D_MULTISAMPLE || target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY;
    GLuint levels = ms ? 1 : tex->mipmap_levels;
    GLuint base = tex->params.base_level, top = tex->params.max_level;

    if (levels == 0 || level >= levels)
        return false;
    if (tex->immutable_storage || tex->view_of)
    {
        base = MIN(base, levels - 1);
        top = MIN(MAX(base, top), levels - 1);
    }
    if (!ms && (level < base || level > top))
        return false;

    if (level != base)
    {
        p.min_filter = GL_NEAREST_MIPMAP_NEAREST;
        if (!mglTextureSamplingComplete(tex, &p))
            return false;
    }

    // no layers: the whole level is bound, whatever the layer
    if (!iu->layered && mglImageLayers(tex, level) && (GLuint)iu->layer >= mglImageLayers(tex, level))
        return false;

    return true;
}

// The layers (or faces, or layer-faces) an image of tex has at level, which
// one layer of it bound picks from; 0 for a target without layers
GLuint mglImageLayers(const Texture *tex, GLuint level)
{
    switch (tex->target)
    {
        case GL_TEXTURE_1D_ARRAY: return tex->height;
        case GL_TEXTURE_2D_ARRAY: case GL_TEXTURE_CUBE_MAP_ARRAY: case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
            return tex->depth;
        case GL_TEXTURE_3D: return MAX(1u, level < 32 ? tex->depth >> level : 0);
        case GL_TEXTURE_CUBE_MAP: return 6;
        default: return 0;
    }
}

GLboolean mglIsTexture(GLMContext ctx, GLuint texture)
{
    return isTexture(ctx, texture);
}

void mglInvalidateTexImage(GLMContext ctx, GLuint texture, GLint level)
{
    Texture *tex;

    tex = findTexture(ctx, texture);

    ERROR_CHECK_RETURN(tex, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(level >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN((GLuint)level < tex->mipmap_levels, GL_INVALID_VALUE);

    // discarding the contents is optional; MGL keeps them
}

void mglInvalidateTexSubImage(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth)
{
    Texture *tex;

    tex = findTexture(ctx, texture);

    ERROR_CHECK_RETURN(tex, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(level >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN((GLuint)level < tex->mipmap_levels, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(xoffset >= 0 && yoffset >= 0 && zoffset >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(width >= 0 && height >= 0 && depth >= 0, GL_INVALID_VALUE);

    // discarding the contents is optional; MGL keeps them
}

void mglBindImageTextures(GLMContext ctx, GLuint first, GLsizei count, const GLuint *textures)
{
    ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN((GLuint64)first + (GLuint64)count <= (GLuint64)STATE_VAR(max_image_units), GL_INVALID_OPERATION);

    for (GLsizei i = 0; i < count; i++)
    {
        GLuint name = textures ? textures[i] : 0;
        Texture *tex;
        bool layered;

        // zero, or no array at all, empties the unit
        if (name == 0)
        {
            mglResetImageUnit(ctx, first + i);
            continue;
        }

        // a bad entry is an error for its own unit only; the rest still bind
        tex = findTexture(ctx, name);

        // no level 0 means no format to bind; a buffer texture has no levels
        if (tex == NULL || (tex->mipmap_levels == 0 && tex->target != GL_TEXTURE_BUFFER))
        {
            ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
            continue;
        }

        // level 0, every layer, read and write, in the texture's own format
        layered = tex->target == GL_TEXTURE_1D_ARRAY || tex->target == GL_TEXTURE_2D_ARRAY ||
                  tex->target == GL_TEXTURE_3D || tex->target == GL_TEXTURE_CUBE_MAP ||
                  tex->target == GL_TEXTURE_CUBE_MAP_ARRAY || tex->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY;

        mglBindImageTexture(ctx, first + i, name, 0, layered, 0, GL_READ_WRITE, tex->internalformat);
    }
}

void mglClientActiveTexture(GLMContext ctx, GLenum texture)
{
    // picks which fixed-function texture coordinate array later calls talk to.
    // MGL has no fixed-function pipeline at all, so there is nothing to pick
    // and nothing a caller could do with the state afterwards
    MGL_ERR("MGL Error: glClientActiveTexture: MGL has no fixed function texture coordinate arrays\n");

    ERROR_RETURN(GL_INVALID_OPERATION);
}

void mglActiveTexture(GLMContext ctx, GLenum texture)
{
    texture -= GL_TEXTURE0;

    if (texture >= STATE_VAR(max_combined_texture_image_units))
    {
        ERROR_RETURN(GL_INVALID_ENUM);
    }

    STATE(active_texture) = texture;

    // the binding queries follow the active unit
    syncTextureBindings(ctx);
}

void mglBindTextures(GLMContext ctx, GLuint first, GLsizei count, const GLuint *textures)
{
    void mglBindTextureUnit(GLMContext ctx, GLuint unit, GLuint texture);

    // first is a zero-based unit index, and the active unit is left alone
    ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN((GLuint64)first + (GLuint64)count <= (GLuint64)STATE_VAR(max_combined_texture_image_units),
                       GL_INVALID_OPERATION);

    for (GLsizei i = 0; i < count; i++)
    {
        // a null array unbinds the whole span; a bad name only fails its own
        // unit, which mglBindTextureUnit reports
        mglBindTextureUnit(ctx, first + i, textures ? textures[i] : 0);
    }
}

void mglBindTextureUnit(GLMContext ctx, GLuint unit, GLuint texture)
{
    // binds into a unit without disturbing the current active unit
    Texture *ptr;
    GLint index;

    // unit is a zero-based index here, not a GL_TEXTURE0 enum
    ERROR_CHECK_RETURN(unit < TEXTURE_UNITS, GL_INVALID_VALUE);

    if (texture == 0)
    {
        // nothing bound to the unit already
        if (STATE(active_textures[unit]) == NULL)
        {
            bool any = false;

            for (int i = 0; i < _MAX_TEXTURE_TYPES; i++)
                any |= STATE(texture_units[unit].textures[i]) != NULL;

            if (!any)
                return;
        }

        for (int i = 0; i < _MAX_TEXTURE_TYPES; i++)
            STATE(texture_units[unit].textures[i]) = NULL;

        // the shader binder reads active_textures, so it has to be kept in
        // step here too or a DSA bind is invisible to every draw
        STATE(active_textures[unit]) = NULL;
        STATE(active_texture_mask[unit / 32]) &= ~(0x1 << (unit % 32));
        STATE(dirty_bits) |= DIRTY_TEX;

        if (unit == STATE(active_texture))
            syncTextureBindings(ctx);

        return;
    }

    ptr = findTexture(ctx, texture);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    // textures[] is indexed by our own target index, not by the GL enum
    index = textureIndexFromTarget(ctx, ptr->target);

    ERROR_CHECK_RETURN(index != _MAX_TEXTURE_TYPES, GL_INVALID_OPERATION);

    // may make another context's changes visible (5.3.3 rule 4)
    mglNoteBind(ctx, &ptr->bound_at);

    // a buffer texture re-attached may have to show another context's new
    // store, and any texture another context's changes (GL 4.6 §5.3, D.3.3
    // rule 4), as in mglBindTexture
    if (STATE(texture_units[unit].textures[index]) == ptr && STATE(active_textures[unit]) == ptr &&
        ptr->target != GL_TEXTURE_BUFFER && !sharedWithAnother(ctx))
        return;

    STATE(texture_units[unit].textures[index]) = ptr;
    STATE(active_textures[unit]) = ptr;
    STATE(active_texture_mask[unit / 32]) |= (0x1 << (unit % 32));
    STATE(dirty_bits) |= DIRTY_TEX;

    if (unit == STATE(active_texture))
        syncTextureBindings(ctx);
}

static size_t page_size_align(size_t size);

// glGenerateMipmap defines every level down to 1x1 (or GL_TEXTURE_MAX_LEVEL).
// Levels the app never gave get storage here, so the Metal texture is made
// with room for the chain Metal is about to fill.
static void defineMipChain(GLMContext ctx, Texture *tex)
{
    bool is_3d = tex->target == GL_TEXTURE_3D;
    bool layers_in_height = tex->target == GL_TEXTURE_1D_ARRAY;
    int faces = (tex->target == GL_TEXTURE_CUBE_MAP) ? 6 : 1;
    TextureLevel *base = &tex->faces[0].levels[0];
    GLsizei w = base->width, h = base->height, d = base->depth;
    GLuint biggest = MAX(w, MAX(layers_in_height ? 1 : h, is_3d ? d : 1));
    GLuint last = ilog2(biggest);

    if (tex->immutable_storage || mglFormatIsCompressed(tex->internalformat))
        return;

    if (last > tex->params.max_level)
        last = tex->params.max_level;

    if (last >= (GLuint)tex->mipmap_levels)
        last = tex->mipmap_levels - 1;

    for (GLuint level = 1; level <= last; level++)
    {
        w = MAX(w / 2, 1);

        if (!layers_in_height)
            h = MAX(h / 2, 1);

        if (is_3d)
            d = MAX(d / 2, 1);

        for (int face = 0; face < faces; face++)
        {
            TextureLevel *lvl = &tex->faces[face].levels[level];
            size_t size = mglFormatImageSize(tex->internalformat, w, h, d ? d : 1);
            vm_address_t data;

            if (lvl->complete && lvl->width == w && lvl->height == h && lvl->depth == d)
                continue;

            if (size == 0 || vm_allocate(mach_task_self(), &data, page_size_align(size), VM_FLAGS_ANYWHERE) != KERN_SUCCESS)
                return;

            freeLevelData(lvl);

            lvl->width = w;
            lvl->height = h;
            lvl->depth = d;
            lvl->pitch = mglFormatBytesPerRow(tex->internalformat, w);
            lvl->data = data;
            lvl->data_size = page_size_align(size);
            lvl->mtl_format = base->mtl_format;
            lvl->complete = true;
            lvl->cpu_newer = true;
        }

        tex->num_levels = MAX(tex->num_levels, level + 1);
    }
}

void generateMipmaps(GLMContext ctx, GLuint texture, GLenum target)
{
    Texture *ptr;

    ptr = getTex(ctx, texture, target);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    // a rectangle, multisample or buffer texture has no mip chain
    switch (ptr->target)
    {
        case GL_TEXTURE_1D: case GL_TEXTURE_2D: case GL_TEXTURE_3D:
        case GL_TEXTURE_1D_ARRAY: case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_CUBE_MAP: case GL_TEXTURE_CUBE_MAP_ARRAY:
            break;

        default:
            ERROR_RETURN(GL_INVALID_OPERATION);
    }

    // level 0 needs to be filled out for mipmap geneation
    ERROR_CHECK_RETURN(ptr->faces[0].levels, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(ptr->faces[0].levels[0].complete, GL_INVALID_OPERATION);

    // a cube needs all six faces, square and alike, before it has a chain
    if (ptr->target == GL_TEXTURE_CUBE_MAP)
    {
        TextureLevel *first = &ptr->faces[0].levels[0];

        ERROR_CHECK_RETURN(first->width == first->height, GL_INVALID_OPERATION);

        for (int f = 1; f < 6; f++)
        {
            TextureLevel *l = ptr->faces[f].levels ? &ptr->faces[f].levels[0] : NULL;

            ERROR_CHECK_RETURN(l && l->complete && l->width == first->width &&
                               l->height == first->height && l->mtl_format == first->mtl_format,
                               GL_INVALID_OPERATION);
        }
    }

    defineMipChain(ctx, ptr);

    ptr->mipmapped = true;
    ptr->genmipmaps = true;

    // immutable storage already has every level in Metal; making it again
    // would only throw away what is in it
    if (!ptr->immutable_storage)
        ptr->dirty_bits |= DIRTY_TEXTURE_LEVEL;

    ctx->mtl_funcs.mtlGenerateMipmaps(ctx, ptr);
}

void mglGenerateMipmap(GLMContext ctx, GLenum target)
{
    switch(target)
    {
        case GL_TEXTURE_1D:
        case GL_TEXTURE_2D:
        case GL_TEXTURE_3D:
        case GL_TEXTURE_1D_ARRAY:
        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_CUBE_MAP:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    generateMipmaps(ctx, 0, target);
}

void mglGenerateTextureMipmap(GLMContext ctx, GLuint texture)
{
    generateMipmaps(ctx, texture, 0);
}

static size_t page_size_align(size_t size)
{
    if (size & (4096-1))
    {
        size_t pad_size = 0;

        pad_size = 4096 - (size & (4096-1));

        size += pad_size;
    }

    return size;
}

// A level's own copy of its pixels, whether or not the level was finished.
// Freeing only complete levels kept whatever a failed upload had allocated.
static void freeLevelData(TextureLevel *lvl)
{
    if (lvl->data)
        vm_deallocate(mach_task_self(), lvl->data, lvl->data_size);

    lvl->data = 0;
    lvl->data_size = 0;
}

static void markFramebuffersHolding(GLMContext ctx, const Texture *tex);

void invalidateTexture(GLMContext ctx, Texture *tex)
{
    // a pass open on a framebuffer that holds it still draws into the old
    // storage: the next clear or draw starts one on the new
    if (tex->mtl_data)
        markFramebuffersHolding(ctx, tex);

    if (tex->mtl_data)
    {
        ctx->mtl_funcs.mtlDeleteMTLObj(ctx, tex->mtl_data);

        // Forget it as well as release it. Left behind, the next bind hands a
        // freed texture to a render pass and Metal dies tearing the pass down.
        tex->mtl_data = NULL;
    }

    if (tex->mtl_sample_view)
    {
        ctx->mtl_funcs.mtlDeleteMTLObj(ctx, tex->mtl_sample_view);
        tex->mtl_sample_view = NULL;
        tex->mtl_sample_base = NULL;
    }

    if (tex->mtl_image_views)
    {
        CFRelease(tex->mtl_image_views);
        tex->mtl_image_views = NULL;
        tex->mtl_image_views_base = NULL;
    }

    for(int face=0; face<_CUBE_MAP_MAX_FACE; face++)
    {
        if (tex->faces[face].levels == NULL)
            continue;

        for(GLuint i=0; i<levelSlots(tex); i++)
            freeLevelData(&tex->faces[face].levels[i]);
    }

    for(int i=0; i<6; i++)
    {
        if (tex->faces[i].levels)
            free(tex->faces[i].levels);
    }

    if (tex->mtl_view_src)
        ctx->mtl_funcs.mtlDeleteMTLObj(ctx, tex->mtl_view_src);

    // the object itself stays bound and keeps its name, so only wipe its
    // contents -- clearing target/index/params here left the texture
    // unusable for every later draw
    GLuint name = tex->name;
    GLuint target = tex->target;
    GLuint index = tex->index;
    GLboolean immutable_storage = tex->immutable_storage;
    GLenum access = tex->access;
    TextureParameter params = tex->params;
    Texture *view_of = tex->view_of;
    GLuint view_count = tex->view_count;
    GLboolean deleted = tex->deleted;
    // a multisample texture's new image was given its sample count first
    GLsizei samples = tex->samples;

    bzero(tex, sizeof(Texture));

    tex->samples = samples;

    tex->view_of = view_of;
    tex->view_count = view_count;
    tex->deleted = deleted;

    tex->name = name;
    tex->target = target;
    tex->index = index;
    tex->immutable_storage = immutable_storage;
    tex->access = access;
    tex->params = params;
}

// A level added to a texture the GPU has drawn into, or copied into, must not
// lose what is there
static void keepGPUContents(GLMContext ctx, Texture *tex)
{
    if (tex->mtl_data && ctx->mtl_funcs.mtlRefreshTexture)
        ctx->mtl_funcs.mtlRefreshTexture(ctx, tex);
}

void initBaseTexLevel(GLMContext ctx, Texture *tex, GLint internalformat, GLsizei width, GLsizei height, GLsizei depth)
{
    tex->mipmapped = 0;
    tex->mismatched_levels = 0;
    tex->mipmap_levels = ilog2(MAX(MAX(width, height), tex->target == GL_TEXTURE_3D ? depth : 1)) + 1;
    tex->level_slots = MAX(tex->mipmap_levels, MGL_TEX_LEVEL_SLOTS);

    for(int face=0; face<_CUBE_MAP_MAX_FACE; face++)
    {
        tex->faces[face].levels = (TextureLevel *)calloc(tex->level_slots, sizeof(TextureLevel));
        if (!tex->faces[face].levels) {
            MGL_ERR("MGL SECURITY ERROR: calloc failed for face %d with %d levels\n", face, tex->mipmap_levels);
            // CRITICAL FIX: Handle gracefully instead of crashing
            STATE(error) = GL_OUT_OF_MEMORY;
            return;
        }
    }

    tex->internalformat = internalformat;
    tex->width = width;
    tex->height = height;
    tex->depth = depth;
    tex->complete = false;

    for(int face=0; face<_CUBE_MAP_MAX_FACE; face++)
    {
        for(int i=0; i<tex->mipmap_levels; i++)
        {
            tex->faces[face].levels[i].complete = false;
        }
    }
}

bool checkTexLevelParams(GLMContext ctx, Texture *tex, GLint level, GLuint internalformat, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type)
{
    GLuint base_width, base_height;

    if (level >= tex->mipmap_levels)
    {
        return false;
    }

    if (tex->target == GL_TEXTURE_2D)
    {
        if (level != 0)
        {
            base_width = tex->width;
            base_height = tex->height;

            // a level is max(1, floor(base >> level)) -- the chain bottoms out
            // at 1, it does not run off to zero on the shorter axis first
            while(level--)
            {
                base_width = base_width > 1 ? base_width >> 1 : 1;
                base_height = base_height > 1 ? base_height >> 1 : 1;
            }

            if (width != base_width || height != base_height)
            {
                return false;
            }
        }
    }

    if (internalformat)
    {
        // internal formats don't jive
        if (internalformat != tex->internalformat)
        {
            return false;
        }
    }
    else
    {
        GLuint temp_internalformat;

        // check if we are expected to convert data
        temp_internalformat = internalFormatForGLFormatType(format, type);

        if (temp_internalformat != tex->internalformat)
        {
            return false;
        }
    }

    if (internalformat && checkInternalFormatForMetal(ctx, internalformat) == false)
    {
        return false;
    }

    return true;
}


// GL_RED_INTEGER and friends carry raw integers, not normalised values.
static bool formatIsIntegerPixelFormat(GLenum format)
{
    switch (format)
    {
        case GL_RED_INTEGER:
        case GL_RG_INTEGER:
        case GL_RGB_INTEGER:
        case GL_BGR_INTEGER:
        case GL_RGBA_INTEGER:
        case GL_BGRA_INTEGER:
        case GL_GREEN_INTEGER:
        case GL_BLUE_INTEGER:
            return true;
    }

    return false;
}

bool verifyInternalFormatAndFormatType(GLMContext ctx, GLint internalformat, GLenum format, GLenum type)
{
    switch(internalformat)
    {
        // GL 4.6 8.5: an internal format that is none of the valid values is
        // INVALID_VALUE, and core E.2.2 took 1 to 4 off that list. A
        // compatibility context, where they are legal, has already turned
        // them into base formats (legacyComponents); only core and ES get here.
        case 1: case 2: case 3: case 4:
            ERROR_RETURN_VALUE(GL_INVALID_VALUE, false);

        // unsized formats
        case GL_DEPTH_COMPONENT:
        case GL_DEPTH_STENCIL:
        case GL_RED:
        case GL_RG:
        case GL_RGB:
        case GL_RGBA:
            break;

        // sized formats
        case GL_R8:
        case GL_R8_SNORM:
        case GL_R16:
        case GL_R16_SNORM:
        case GL_RG8:
        case GL_RG8_SNORM:
        case GL_RG16:
        case GL_RG16_SNORM:
        case GL_R3_G3_B2:
        case GL_RGB4:
        case GL_RGB5:
        case GL_RGB8:
        case GL_RGB8_SNORM:
        case GL_RGB10:
        case GL_RGB12:
        case GL_RGB16_SNORM:
        case GL_RGBA2:
        case GL_RGBA4:
        case GL_RGB5_A1:
        case GL_RGBA8:
        case GL_RGBA8_SNORM:
        case GL_RGB10_A2:
        case GL_RGB10_A2UI:
        case GL_RGBA12:
        case GL_RGBA16:
        case GL_SRGB8:
        case GL_SRGB8_ALPHA8:
        case GL_R16F:
        case GL_RG16F:
        case GL_RGB16F:
        case GL_RGBA16F:
        case GL_R32F:
        case GL_RG32F:
        case GL_RGB32F:
        case GL_RGBA32F:
        case GL_R11F_G11F_B10F:
        case GL_RGB9_E5:
        case GL_R8I:
        case GL_R8UI:
        case GL_R16I:
        case GL_R16UI:
        case GL_R32I:
        case GL_R32UI:
        case GL_RG8I:
        case GL_RG8UI:
        case GL_RG16I:
        case GL_RG16UI:
        case GL_RG32I:
        case GL_RG32UI:
        case GL_RGB8I:
        case GL_RGB8UI:
        case GL_RGB16I:
        case GL_RGB16UI:
        case GL_RGB32I:
        case GL_RGB32UI:
        case GL_RGBA8I:
        case GL_RGBA8UI:
        case GL_RGBA16I:
        case GL_RGBA16UI:
        case GL_RGBA32I:
        case GL_RGBA32UI:
        // Missing SNORM/UI formats used by virgl
        case 0x9014: // GL_ALPHA8_SNORM
        case 0x9016: // GL_LUMINANCE8_ALPHA8_SNORM
        case 0x9018: // GL_ALPHA16_SNORM
        case 0x901a: // GL_LUMINANCE16_ALPHA16_SNORM
        case 0x8d7e: // GL_ALPHA8UI_EXT
            break;

        // compressed types
        case GL_COMPRESSED_RED:
        case GL_COMPRESSED_RG:
        case GL_COMPRESSED_RGB:
        case GL_COMPRESSED_RGBA:
        case GL_COMPRESSED_SRGB:
        case GL_COMPRESSED_SRGB_ALPHA:
        case GL_COMPRESSED_RED_RGTC1:
        case GL_COMPRESSED_SIGNED_RED_RGTC1:
        case GL_COMPRESSED_RG_RGTC2:
        case GL_COMPRESSED_SIGNED_RG_RGTC2:
        case GL_COMPRESSED_RGBA_BPTC_UNORM:
        case GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM:
        case GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT:
        case GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT:
            break;

        // Legacy alpha/luminance formats (deprecated but still used)
        case 0x803c: // GL_ALPHA8
        case 0x803e: // GL_ALPHA16
        case 0x8040: // GL_LUMINANCE8
        case 0x8042: // GL_LUMINANCE16
        case 0x8045: // GL_LUMINANCE8_ALPHA8
        case 0x8048: // GL_LUMINANCE16_ALPHA16
        case 0x8816: // GL_ALPHA16F_ARB
        case 0x8818: // GL_LUMINANCE16F_ARB
        case 0x8819: // GL_LUMINANCE_ALPHA16F_ARB
        case 0x881c: // GL_ALPHA32F_ARB
        case 0x881e: // GL_LUMINANCE32F_ARB
        case 0x881f: // GL_LUMINANCE_ALPHA32F_ARB
            break;

        // ASTC compressed formats
        case 0x93b0: // GL_COMPRESSED_RGBA_ASTC_4x4_KHR
        case 0x93b1: // GL_COMPRESSED_RGBA_ASTC_5x4_KHR
        case 0x93b2: // GL_COMPRESSED_RGBA_ASTC_5x5_KHR
        case 0x93b3: // GL_COMPRESSED_RGBA_ASTC_6x5_KHR
        case 0x93b4: // GL_COMPRESSED_RGBA_ASTC_6x6_KHR
        case 0x93b5: // GL_COMPRESSED_RGBA_ASTC_8x5_KHR
        case 0x93b6: // GL_COMPRESSED_RGBA_ASTC_8x6_KHR
        case 0x93b7: // GL_COMPRESSED_RGBA_ASTC_8x8_KHR
        case 0x93b8: // GL_COMPRESSED_RGBA_ASTC_10x5_KHR
        case 0x93b9: // GL_COMPRESSED_RGBA_ASTC_10x6_KHR
        case 0x93ba: // GL_COMPRESSED_RGBA_ASTC_10x8_KHR
        case 0x93bb: // GL_COMPRESSED_RGBA_ASTC_10x10_KHR
        case 0x93bc: // GL_COMPRESSED_RGBA_ASTC_12x10_KHR
        case 0x93bd: // GL_COMPRESSED_RGBA_ASTC_12x12_KHR
        case 0x93d0: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR
        case 0x93d1: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_5x4_KHR
        case 0x93d2: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_5x5_KHR
        case 0x93d3: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_6x5_KHR
        case 0x93d4: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_6x6_KHR
        case 0x93d5: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_8x5_KHR
        case 0x93d6: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_8x6_KHR
        case 0x93d7: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_8x8_KHR
        case 0x93d8: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_10x5_KHR
        case 0x93d9: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_10x6_KHR
        case 0x93da: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_10x8_KHR
        case 0x93db: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_10x10_KHR
        case 0x93dc: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_12x10_KHR
        case 0x93dd: // GL_COMPRESSED_SRGB8_ALPHA8_ASTC_12x12_KHR
            break;

        // ETC2/EAC compressed formats
        case 0x9270: // GL_COMPRESSED_R11_EAC
        case 0x9271: // GL_COMPRESSED_SIGNED_R11_EAC
        case 0x9272: // GL_COMPRESSED_RG11_EAC
        case 0x9273: // GL_COMPRESSED_SIGNED_RG11_EAC
        case 0x9274: // GL_COMPRESSED_RGB8_ETC2
        case 0x9275: // GL_COMPRESSED_SRGB8_ETC2
        case 0x9276: // GL_COMPRESSED_RGB8_PUNCHTHROUGH_ALPHA1_ETC2
        case 0x9277: // GL_COMPRESSED_SRGB8_PUNCHTHROUGH_ALPHA1_ETC2
        case 0x9278: // GL_COMPRESSED_RGBA8_ETC2_EAC
        case 0x9279: // GL_COMPRESSED_SRGB8_ALPHA8_ETC2_EAC
            break;

        // S3TC/DXT compressed formats
        case 0x83f0: // GL_COMPRESSED_RGB_S3TC_DXT1_EXT
        case 0x83f1: // GL_COMPRESSED_RGBA_S3TC_DXT1_EXT
        case 0x83f2: // GL_COMPRESSED_RGBA_S3TC_DXT3_EXT
        case 0x83f3: // GL_COMPRESSED_RGBA_S3TC_DXT5_EXT
        case 0x8c4c: // GL_COMPRESSED_SRGB_S3TC_DXT1_EXT
        case 0x8c4d: // GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT
        case 0x8c4e: // GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT
        case 0x8c4f: // GL_COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT
            break;

        // Additional integer formats (alternate enum values used by some implementations)
        case 0x8d72: // alternate GL_RGBA8I
        case 0x8d75: // alternate GL_RGB8I
        case 0x8d78: // alternate GL_RGBA8UI
        case 0x8d7a: // alternate GL_RGB8UI
        case 0x8d7b: // GL_ALPHA8I_EXT
        // case 0x8d7e: // alternate GL_RGBA32UI - Duplicate of GL_ALPHA8UI_EXT
        case 0x8d80: // alternate GL_RGB32UI
        case 0x8d81: // GL_ALPHA32I_EXT
        case 0x8d84: // alternate GL_RGBA16I
        case 0x8d86: // alternate GL_RGB16I
        case 0x8d87: // GL_ALPHA16I_EXT
        case 0x8d8a: // alternate GL_RGBA32I
        case 0x8d8c: // alternate GL_RGB32I
        case 0x8d8d: // GL_ALPHA32I_EXT
        case 0x8d90: // alternate GL_RGBA16UI
        case 0x8d92: // alternate GL_RGB16UI
        case 0x8d93: // GL_ALPHA16UI_EXT
            break;

        // SNORM formats
        case 0x8f9b: // GL_SIGNED_NORMALIZED
        case 0x8fbd: // GL_RGB10_A2UI (alternate)
        case 0x8fbe: // GL_RGBA16_SNORM
            break;

        // Depth/stencil special formats
        // case 0x9014: // GL_DEPTH_COMPONENT16_NONLINEAR_NV - Duplicate of GL_ALPHA8_SNORM
        // case 0x9016: // GL_TEXTURE_2D_MULTISAMPLE - Duplicate of GL_LUMINANCE8_ALPHA8_SNORM
        // case 0x9018: // GL_TEXTURE_2D_MULTISAMPLE_ARRAY - Duplicate of GL_ALPHA16_SNORM
        // case 0x901a: // GL_PROXY_TEXTURE_2D_MULTISAMPLE_ARRAY - Duplicate of GL_LUMINANCE16_ALPHA16_SNORM
            break;

        case GL_DEPTH_COMPONENT16:
        case GL_DEPTH_COMPONENT24:
        case GL_DEPTH_COMPONENT32:
        case GL_DEPTH_COMPONENT32F:
        case GL_DEPTH24_STENCIL8:
        case GL_DEPTH32F_STENCIL8:
            ERROR_CHECK_RETURN_VALUE(format == GL_DEPTH_COMPONENT || format == GL_DEPTH_STENCIL,
                                     GL_INVALID_OPERATION, false);
            break;
            
        case GL_STENCIL_INDEX8:
            ERROR_CHECK_RETURN_VALUE(format == GL_STENCIL_INDEX, GL_INVALID_OPERATION, false);
            break;
            
        case GL_RGB565:
            break;

        // the compatibility profile's one- and two-channel formats
        case GL_LUMINANCE: case GL_LUMINANCE_ALPHA:
        case GL_INTENSITY: case GL_INTENSITY8: case GL_INTENSITY16:
            break;

        default:
            // Log warning but don't error - many formats work even if not explicitly listed
            MGL_ERR("MGL WARNING: verifyInternalFormat unknown internalformat 0x%x\n", internalformat);
            break;
    }

    switch(format)
    {
        case GL_RED:
        case GL_GREEN:
        case GL_BLUE:
        case GL_GREEN_INTEGER:
        case GL_BLUE_INTEGER:
        case GL_RG:
        case GL_RGB:
        case GL_BGR:
        case GL_RGBA:
        case GL_BGRA:
        case GL_RED_INTEGER:
        case GL_RG_INTEGER:
        case GL_RGB_INTEGER:
        case GL_BGR_INTEGER:
        case GL_RGBA_INTEGER:
        case GL_BGRA_INTEGER:
        case GL_STENCIL_INDEX:
        case GL_DEPTH_COMPONENT:
        case GL_DEPTH_STENCIL:
        // Legacy formats (deprecated but still used by virglrenderer)
        case 0x1906: // GL_ALPHA
        case 0x1909: // GL_LUMINANCE
        case 0x190a: // GL_LUMINANCE_ALPHA
        case 0x8000: // GL_COLOR_INDEX (legacy)
        case 0x8d97: // GL_ALPHA_INTEGER
        case 0x8d9c: // GL_LUMINANCE_INTEGER_EXT
        case 0x8d9d: // GL_LUMINANCE_ALPHA_INTEGER_EXT
            break;

        default:
            // nothing past here could convert a format it doesn't know
            MGL_ERR("MGL Error: verifyFormat unknown format 0x%x\n", format);
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
    }

    switch(type)
    {
        case GL_UNSIGNED_BYTE:
        case GL_BYTE:
        case GL_UNSIGNED_SHORT:
        case GL_SHORT:
        case GL_UNSIGNED_INT:
        case GL_INT:
        case GL_FLOAT:
        case GL_HALF_FLOAT:
            break;

        case GL_UNSIGNED_BYTE_3_3_2:
        case GL_UNSIGNED_BYTE_2_3_3_REV:
        case GL_UNSIGNED_SHORT_5_6_5:
        case GL_UNSIGNED_SHORT_5_6_5_REV:
            ERROR_CHECK_RETURN_VALUE(format == GL_RGB || format == GL_RGB_INTEGER,
                                     GL_INVALID_OPERATION, false);
            break;

        case GL_UNSIGNED_SHORT_4_4_4_4:
        case GL_UNSIGNED_SHORT_4_4_4_4_REV:
        case GL_UNSIGNED_SHORT_5_5_5_1:
        case GL_UNSIGNED_SHORT_1_5_5_5_REV:
        case GL_UNSIGNED_INT_8_8_8_8:
        case GL_UNSIGNED_INT_8_8_8_8_REV:
        case GL_UNSIGNED_INT_10_10_10_2:
        case GL_UNSIGNED_INT_2_10_10_10_REV:
            // Allow RGBA, BGRA, and integer variants (RGBA_INTEGER, RGB_INTEGER, BGRA_INTEGER)
            ERROR_CHECK_RETURN_VALUE((format == GL_RGBA || format == GL_BGRA || 
                                      format == GL_RGBA_INTEGER || format == GL_RGB_INTEGER ||
                                      format == GL_BGRA_INTEGER), GL_INVALID_OPERATION, false);
            break;
            
        case GL_UNSIGNED_INT_24_8:
            ERROR_CHECK_RETURN_VALUE(format == GL_DEPTH_STENCIL, GL_INVALID_OPERATION, false);
            break;
            
        case GL_FLOAT_32_UNSIGNED_INT_24_8_REV:
            ERROR_CHECK_RETURN_VALUE(format == GL_DEPTH_STENCIL, GL_INVALID_OPERATION, false);
            break;
        
        // Packed float types for special formats
        case 0x8c3b: // GL_UNSIGNED_INT_10F_11F_11F_REV
        case 0x8c3e: // GL_UNSIGNED_INT_5_9_9_9_REV
            break;
            
        default:
            MGL_ERR("MGL Error: verifyInternalFormat unknown type 0x%x\n", type);
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
    }

    // The pixel format has to belong to the same family as the storage: you
    // cannot feed GL_BLUE into a depth texture, or plain GL_RGBA into an
    // integer one. GL 4.6 table 8.2 spells the pairings out; this is the part
    // of it that does not depend on component counts.
    {
        // the unsized base formats carry no kind of their own, so ask about the
        // sized format they stand for
        uint8_t kind = mglFormatKind(mglFormatSizedForBase((GLenum)internalformat));
        bool fmt_depth = (format == GL_DEPTH_COMPONENT);
        bool fmt_stencil = (format == GL_STENCIL_INDEX);
        bool fmt_ds = (format == GL_DEPTH_STENCIL);
        bool fmt_int = formatIsIntegerPixelFormat(format);

        switch (kind)
        {
            // Depth and depth-stencil storage take either client format:
            // depth data goes into a depth-stencil texture, and a packed
            // depth-stencil upload fills a depth one. GL_STENCIL_INDEX is not
            // an upload format for either.
            case MGL_FMT_DEPTH:
            case MGL_FMT_DEPTH_STENCIL:
                ERROR_CHECK_RETURN_VALUE(fmt_depth || fmt_ds, GL_INVALID_OPERATION, false);
                break;

            case MGL_FMT_STENCIL:
                ERROR_CHECK_RETURN_VALUE(fmt_stencil, GL_INVALID_OPERATION, false);
                break;

            case MGL_FMT_COLOR_INT:
            case MGL_FMT_COLOR_UINT:
                ERROR_CHECK_RETURN_VALUE(fmt_int, GL_INVALID_OPERATION, false);
                break;

            // a compressed colour format is not an integer format either
            case MGL_FMT_COMPRESSED:
            case MGL_FMT_COLOR_FLOAT:
                ERROR_CHECK_RETURN_VALUE(!fmt_int && !fmt_depth && !fmt_stencil && !fmt_ds,
                                         GL_INVALID_OPERATION, false);
                break;

            default:
                break;
        }
    }

    // table 8.5: a packed type names the client formats it may pair with, and
    // a float type is not allowed with an integer format
    ERROR_CHECK_RETURN_VALUE(mglFormatTypeAgrees(format, type), GL_INVALID_OPERATION, false);

    return true;
}


bool unpackTexture(GLMContext ctx, Texture *tex, GLuint face, GLuint level, GLenum format, GLenum type, void *src_data, void *dst_data, size_t src_pitch, size_t xoffset, size_t yoffset, size_t zoffset, size_t width, size_t height, size_t depth)
{
    GLubyte *src, *dst;
    size_t dst_pitch, dst_pixel_size, level_height, slice_pitch, rows;
    MGLNativeFormat native = MGL_NF_UNKNOWN;
    bool straight_copy;

    src = (GLubyte *)src_data;
    dst = (GLubyte *)dst_data;

    ERROR_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, false);

    // A level with no storage has nowhere for this to go. The bounds check
    // below only runs when data_size is known, so without this a level that
    // was never allocated wrote through a null pointer.
    ERROR_CHECK_RETURN_VALUE(dst, GL_INVALID_OPERATION, false);
    ERROR_CHECK_RETURN_VALUE(tex->faces[face].levels[level].data_size, GL_INVALID_OPERATION, false);

    dst_pitch = tex->faces[face].levels[level].pitch;
    assert(dst_pitch);

    dst_pixel_size = sizeForInternalFormat(tex->internalformat, format, type);
    ERROR_CHECK_RETURN_VALUE(dst_pixel_size, GL_INVALID_OPERATION, false);

    // alpha, luminance and luminance-alpha keep their channels in R and RG
    {
        int legacy = mglLegacyFormatClass(tex->internalformat);

        if ((legacy == 2 && format == GL_ALPHA) || (legacy == 3 && format == GL_LUMINANCE))
            format = GL_RED;
        else if (legacy == 4 && format == GL_LUMINANCE_ALPHA)
            format = GL_RG;
    }

    // client data whose components already match the storage goes straight in
    straight_copy = mglUploadNeedsNoConversion(tex->internalformat, format, type);

    if (straight_copy == false)
    {
        native = mglNativeFormatForGLInternalFormat(tex->internalformat);

        if (native == MGL_NF_UNKNOWN)
        {
            MGL_ERR("MGL Error: unpackTexture: no conversion from 0x%x/0x%x into 0x%x\n",
                    format, type, tex->internalformat);
            ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
        }
    }

    // a sub-rectangle steps by the level's own size, not the region's
    level_height = tex->faces[face].levels[level].height;
    if (level_height == 0)
        level_height = height;

    if (xoffset || yoffset || zoffset)
    {
        dst += xoffset * dst_pixel_size;
        dst += yoffset * dst_pitch;
        dst += zoffset * dst_pitch * level_height;
    }

    // 3d and array textures keep their slices back to back
    slice_pitch = dst_pitch * level_height;
    rows = height ? height : 1;

    // The client's images sit GL_UNPACK_IMAGE_HEIGHT rows apart when that is
    // set, which can be taller than the image being taken out of each one.
    size_t src_rows_per_image = ctx->state.unpack.image_height > 0
                              ? (size_t)ctx->state.unpack.image_height : rows;

    // never write past the level: a cube face holds one face, not six
    if (tex->faces[face].levels[level].data_size)
    {
        size_t last = (size_t)(dst - (GLubyte *)dst_data)
                    + ((depth ? depth : 1) - 1) * slice_pitch
                    + (rows - 1) * dst_pitch
                    + width * dst_pixel_size;

        if (last > tex->faces[face].levels[level].data_size)
        {
            MGL_ERR("MGL Error: unpackTexture: %zu bytes past the end of level %u\n",
                    last - tex->faces[face].levels[level].data_size, level);
            ERROR_RETURN_VALUE(GL_INVALID_VALUE, false);
        }
    }

    // UNPACK_SWAP_BYTES reverses the client bytes before they are read
    GLubyte *swapped = NULL;

    if (ctx->state.unpack.swap_bytes && src_pitch && rows)
    {
        size_t bytes = src_pitch * (src_rows_per_image * ((depth ? depth : 1) - 1) + rows);

        swapped = (GLubyte *)malloc(bytes);

        if (swapped)
        {
            memcpy(swapped, src, bytes);
            mglSwapPixelBytes(swapped, src_pitch, format, type,
                              (GLsizei)width, (GLsizei)(bytes / src_pitch));
            src = swapped;
        }
    }

    for (size_t z = 0; z < (depth ? depth : 1); z++)
    {
        GLubyte *slice = dst + z * slice_pitch;
        const GLubyte *src_slice = src + z * src_pitch * src_rows_per_image;

        if (straight_copy)
        {
            for (size_t y = 0; y < rows; y++)
                memcpy(slice + y * dst_pitch, src_slice + y * src_pitch, width * dst_pixel_size);
        }
        else if (mglConvertPixelsToNative(src_slice, src_pitch, format, type,
                                          slice, dst_pitch, native,
                                          (GLsizei)width, (GLsizei)rows) == GL_FALSE)
        {
            MGL_ERR("MGL Error: unpackTexture: conversion from 0x%x/0x%x into 0x%x failed\n",
                    format, type, tex->internalformat);
            free(swapped);
            ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
        }

        // GL 4.6 8.4.4.2: depth values are clamped to [0, 1] on the way in
        if (tex->internalformat == GL_DEPTH_COMPONENT32F && type == GL_FLOAT && dst_pixel_size == 4)
            for (size_t y = 0; y < rows; y++)
            {
                float *d = (float *)(slice + y * dst_pitch);

                for (size_t x = 0; x < width; x++)
                    d[x] = d[x] < 0.0f ? 0.0f : d[x] > 1.0f ? 1.0f : d[x];
            }
    }

    free(swapped);

    return true;
}

#pragma mark texImage 1D/2D/3D
// Forward declaration
bool texSubImage(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, void *pixels);

// Compress client pixels into an RGTC level and store the blocks, so that a
// compressed internal format behaves the way the specification says rather
// than refusing the upload.
static bool compressUploadedTexLevel(GLMContext ctx, Texture *tex, GLuint face, GLint level,
                                     GLenum internalformat, GLsizei width, GLsizei height,
                                     GLsizei depth, GLenum format, GLenum type, const void *pixels)
{
    size_t image_size, src_pitch, alloc;
    vm_address_t data;
    GLubyte *blocks;

    if (level == 0)
    {
        if (tex->mipmap_levels == 0)
        {
            initBaseTexLevel(ctx, tex, internalformat, width, height, depth);
        }
        else if (width != (GLsizei)tex->width || height != (GLsizei)tex->height ||
                 internalformat != tex->internalformat)
        {
            invalidateTexture(ctx, tex);
            initBaseTexLevel(ctx, tex, internalformat, width, height, depth);
        }
    }

    ERROR_CHECK_RETURN_VALUE(tex->faces[face].levels, GL_OUT_OF_MEMORY, false);
    ERROR_CHECK_RETURN_VALUE(level >= 0 && (GLuint)level < tex->mipmap_levels, GL_INVALID_VALUE, false);

    image_size = mglFormatImageSize(internalformat, width, height, depth ? depth : 1);
    ERROR_CHECK_RETURN_VALUE(image_size, GL_INVALID_VALUE, false);

    src_pitch = mglPixelStoreRowPitch(&ctx->state.unpack, width, sizeForFormatType(format, type));

    // the unpack skips pick where in the client's pixels the image starts
    pixels = (const GLubyte *)pixels +
             (depth > 1 ? mglPixelStoreSkipBytes(&ctx->state.unpack, height, sizeForFormatType(format, type), src_pitch)
                        : mglPixelStoreSkipBytes2D(&ctx->state.unpack, sizeForFormatType(format, type), src_pitch));

    alloc = page_size_align(image_size);

    if (vm_allocate(mach_task_self(), &data, alloc, VM_FLAGS_ANYWHERE) != KERN_SUCCESS)
        ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, false);

    blocks = (GLubyte *)data;

    // UNPACK_SWAP_BYTES reverses the client bytes before they are read
    GLubyte *swapped = NULL;

    if (ctx->state.unpack.swap_bytes && src_pitch && height > 0)
    {
        // the last row may end short of a full pitch
        size_t bytes = src_pitch * (size_t)(height - 1) + (size_t)width * sizeForFormatType(format, type);

        swapped = (GLubyte *)calloc(1, src_pitch * (size_t)height);

        if (swapped)
        {
            memcpy(swapped, pixels, bytes);
            mglSwapPixelBytes(swapped, src_pitch, format, type, width, height);
            pixels = swapped;
        }
    }

    GLboolean compressed = mglCompressPixels((const GLubyte *)pixels, src_pitch, format, type,
                                             blocks, internalformat, width, height);

    free(swapped);

    if (compressed == GL_FALSE)
    {
        vm_deallocate(mach_task_self(), data, alloc);
        MGL_ERR("MGL Error: no conversion from 0x%x/0x%x into compressed 0x%x\n",
                format, type, internalformat);
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
    }

    {
        TextureLevel *lvl = &tex->faces[face].levels[level];

        freeLevelData(lvl);

        lvl->width = width;
        lvl->height = height;
        lvl->depth = depth;
        lvl->pitch = mglFormatBytesPerRow(internalformat, width);
        lvl->data = data;
        lvl->data_size = alloc;
        lvl->mtl_format = mtlFormatForGLInternalFormat(internalformat);
        lvl->complete = true;
        lvl->cpu_newer = true;
    }

    tex->num_levels = MAX(tex->num_levels, level + 1);
    tex->dirty_bits |= DIRTY_TEXTURE_DATA;
    STATE(dirty_bits) |= DIRTY_TEX;
    keepGPUContents(ctx, tex);

    return true;
}

// One compressed level's worth of block storage. glTexStorage and
// glCompressedTexImage both land here; only the latter has data to copy in.
static bool allocCompressedLevel(GLMContext ctx, Texture *tex, GLuint face, GLint level,
                                 GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth)
{
    size_t pitch, rows, slices, alloc_size;
    vm_address_t texture_data;
    kern_return_t err;
    TextureLevel *lvl;

    ERROR_CHECK_RETURN_VALUE(tex->faces[face].levels, GL_OUT_OF_MEMORY, false);
    ERROR_CHECK_RETURN_VALUE(level >= 0 && (GLuint)level < tex->mipmap_levels, GL_INVALID_VALUE, false);

    pitch = mglFormatBytesPerRow(internalformat, width);
    ERROR_CHECK_RETURN_VALUE(pitch, GL_INVALID_ENUM, false);

    // Blocks only fill every fourth row, but compressedTexSubLevel and the
    // uploader both step this level a pixel row at a time -- so the allocation
    // has to be as tall as the level, the same as glCompressedTexImage's.
    rows = (size_t)(height > 0 ? height : 1);
    slices = depth > 0 ? (size_t)depth : 1;
    alloc_size = page_size_align(pitch * rows * slices);

    lvl = &tex->faces[face].levels[level];

    freeLevelData(lvl);

    err = vm_allocate((vm_map_t)mach_task_self(), &texture_data, alloc_size, VM_FLAGS_ANYWHERE);

    if (err != 0 || texture_data == 0)
        ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, false);

    tex->num_levels = MAX(tex->num_levels, (GLuint)level + 1);
    lvl->width = width;
    lvl->height = height;
    lvl->depth = depth;
    lvl->pitch = pitch;
    lvl->data = texture_data;
    lvl->data_size = alloc_size;
    lvl->complete = true;
    lvl->cpu_newer = true;

    tex->dirty_bits |= DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA;
    STATE(dirty_bits) |= DIRTY_TEX;
    noteStorageRemade(ctx, tex);

    return true;
}

// How far the unpack walks from the first byte it reads: the skip, then every
// full row and slice before the last one, then the last row itself.
static size_t unpackExtent(const PixelStore *ps, GLsizei width, GLsizei height,
                           GLsizei depth, GLuint pixel_size, size_t row_pitch, bool is_3d)
{
    size_t rows   = height > 0 ? (size_t)height : 1;
    size_t slices = depth  > 0 ? (size_t)depth  : 1;
    size_t rows_per_image = (ps && ps->image_height > 0) ? (size_t)ps->image_height : rows;

    size_t skip = is_3d ? mglPixelStoreSkipBytes(ps, height, pixel_size, row_pitch)
                        : mglPixelStoreSkipBytes2D(ps, pixel_size, row_pitch);

    return skip
         + (slices - 1) * rows_per_image * row_pitch
         + (rows - 1) * row_pitch
         + (size_t)width * pixel_size;
}

// With a pixel unpack buffer bound, the "pixels" argument is a byte offset
// into that buffer rather than a pointer. Turns it into an address, or says
// no. Every caller used to take the offset on trust, which is how a texture
// upload could read off the end of the buffer.
static bool resolveUnpackSource(GLMContext ctx, const void **pixels, size_t bytes, GLenum type)
{
    Buffer *ptr = STATE(buffers[_PIXEL_UNPACK_BUFFER]);
    GLubyte *base;
    size_t offset;

    if (ptr == NULL)
        return true;

    // A persistent mapping is meant to stay mapped while the GPU reads through
    // it, so only an ordinary mapping is an error here.
    if (ptr->mapped && !(ptr->access & GL_MAP_PERSISTENT_BIT))
    {
        MGL_ERR("MGL Error: %s: pixel unpack buffer %u is mapped\n", __FUNCTION__, ptr->name);
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
    }

    base = getBufferData(ctx, ptr);
    offset = (size_t)*pixels;

    // GL 4.6 8.4.4.1: the offset is a whole number of the type's data
    ERROR_CHECK_RETURN_VALUE(offset % sizeForType(type) == 0, GL_INVALID_OPERATION, false);

    if (base == NULL || offset > (size_t)ptr->size || bytes > (size_t)ptr->size - offset)
    {
        MGL_ERR("MGL Error: %s: unpack wants %zu bytes at offset %zu of a %zu byte buffer\n",
                __FUNCTION__, bytes, offset, (size_t)ptr->size);
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
    }

    // the upload copies the bytes now: GPU writes into them must land first
    mglBufferCPUReadRange(ctx, ptr, offset, offset + bytes);

    *pixels = base + offset;

    return true;
}

// the size a level of the texture's chain has; array layers do not shrink
static void chainLevelSize(Texture *tex, GLint level, GLsizei *w, GLsizei *h, GLsizei *d)
{
    *w = (GLsizei)MAX(1u, tex->width >> level);
    *h = tex->target == GL_TEXTURE_1D_ARRAY ? (GLsizei)tex->height : (GLsizei)MAX(1u, tex->height >> level);
    *d = tex->target == GL_TEXTURE_3D ? (GLsizei)MAX(1u, tex->depth >> level) : (GLsizei)tex->depth;
}

// GL 4.6 section 8.17: a level of a size the chain does not have is legal
// and makes the texture mipmap-incomplete. Each such level of the chain is
// noted here, on any face; one past the end of the chain is no part of it.
static void noteLevelShape(Texture *tex, GLint level)
{
    bool layers_d = tex->target == GL_TEXTURE_2D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP_ARRAY;
    GLsizei ew, eh, ed;
    bool odd = false;

    if (level <= 0 || level >= 32)
        return;

    if ((GLuint)level < tex->mipmap_levels)
    {
        chainLevelSize(tex, level, &ew, &eh, &ed);

        for (int f = 0; f < _CUBE_MAP_MAX_FACE && !odd; f++)
        {
            const TextureLevel *l = tex->faces[f].levels ? &tex->faces[f].levels[level] : NULL;

            if (l && l->complete && l->width &&
                ((GLsizei)l->width != ew || (tex->target != GL_TEXTURE_1D && (GLsizei)l->height != eh) ||
                 ((tex->target == GL_TEXTURE_3D || layers_d) && (GLsizei)l->depth != ed)))
                odd = true;
        }
    }

    if (odd)
        tex->mismatched_levels |= 1u << level;
    else
        tex->mismatched_levels &= ~(1u << level);
}

// The chain rebuilt for a new base image. GL keeps the other levels as they
// were given (section 8.5), so every stored level of the same format stays:
// one that now fits the chain goes to the GPU from the CPU copy, one that
// still does not stays noted and in the CPU copy only.
static void rechainTexture(GLMContext ctx, Texture *tex, GLint internalformat, GLsizei width, GLsizei height,
                           GLsizei depth)
{
    GLuint old_levels = levelSlots(tex);
    GLint old_format = (GLint)tex->internalformat;
    TextureLevel *kept = calloc((size_t)_CUBE_MAP_MAX_FACE * (old_levels ? old_levels : 1), sizeof(TextureLevel));

    for (int f = 0; kept && f < _CUBE_MAP_MAX_FACE; f++)
        for (GLuint l = 0; tex->faces[f].levels && l < old_levels; l++)
        {
            TextureLevel *lvl = &tex->faces[f].levels[l];

            if (lvl->complete && lvl->data)
            {
                kept[f * old_levels + l] = *lvl;
                lvl->data = 0;
                lvl->data_size = 0;
            }
        }

    invalidateTexture(ctx, tex);
    initBaseTexLevel(ctx, tex, internalformat, width, height, depth);

    for (int f = 0; kept && f < _CUBE_MAP_MAX_FACE; f++)
        for (GLuint l = 0; l < old_levels; l++)
        {
            TextureLevel *k = &kept[f * old_levels + l];

            if (k->data == 0)
                continue;

            if (old_format == internalformat && l < levelSlots(tex) && tex->faces[f].levels)
            {
                tex->faces[f].levels[l] = *k;
                tex->faces[f].levels[l].cpu_newer = true;
                tex->num_levels = MAX(tex->num_levels, l + 1);
            }
            else
                freeLevelData(k);
        }

    for (GLuint l = 1; l < old_levels && l < 32; l++)
        noteLevelShape(tex, (GLint)l);

    free(kept);
    tex->dirty_bits |= DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA;
}

bool createTextureLevel(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLboolean is_array, GLint internalformat, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, void *pixels, GLboolean proxy)
{
    // a level that is to be kept apart from the chain, in the CPU copy
    bool odd_level = false;

    // ARB_bindless_texture: a texture a handle names keeps its images' size
    // and format
    ERROR_CHECK_RETURN_VALUE(proxy || !tex->has_handle, GL_INVALID_OPERATION, false);

    // all the levels are created on a tex storage call.. if we get here we should just assert
    if (tex->immutable_storage)
    {
        // Compatibility: Treat glTexImage* on immutable texture as glTexSubImage*
        // This allows guests to update content using glTexImage* which is common in some drivers
        // We pass 0 for offsets. texSubImage will handle validation.
        return texSubImage(ctx, tex, face, level, 0, 0, 0, width, height, depth, format, type, pixels);
    }
    
    if (level == 0)
    {
        if (!proxy)
            tex->generic_compressed = internalformat == GL_COMPRESSED_RED || internalformat == GL_COMPRESSED_RG ||
                                      internalformat == GL_COMPRESSED_RGB || internalformat == GL_COMPRESSED_RGBA ||
                                      internalformat == GL_COMPRESSED_SRGB || internalformat == GL_COMPRESSED_SRGB_ALPHA;

        if (internalformat == 0)
        {
            internalformat = internalFormatForGLFormatType(format, type);

            if (internalformat == 0)
            {
                ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
            }
        }
        else if (pixels)
        {
            // The app asked for this internal format and GL says it gets it.
            // Where the upload data is laid out differently, unpackTexture
            // converts -- adopting the data's format instead used to turn an
            // sRGB or 10/10/10/2 texture into a plain RGBA8 one behind its back.
            GLuint temp_format = internalFormatForGLFormatType(format, type);

            if (temp_format == 0 && checkInternalFormatForMetal(ctx, internalformat) == false)
            {
                ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
            }
        }

        // GL lets the app name a base format and leave the bit depth to us
        internalformat = mglFormatSizedForBase(internalformat);

        // see if we can actually use this internal format
        if (checkInternalFormatForMetal(ctx, internalformat) == false)
        {
            ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
        }

        if (tex->mipmap_levels == 0)
        {
            // uninitialized tex
            initBaseTexLevel(ctx, tex, internalformat, width, height, depth);
        }
        else if (tex->target == GL_TEXTURE_CUBE_MAP && internalformat != tex->internalformat &&
                 width == (GLsizei)tex->width && height == (GLsizei)tex->height && (GLuint)depth == tex->depth)
        {
            // a face in another format leaves the others as they are, and the
            // cube just stops being complete; the texture takes the new one
            for (int f = 0; f < _CUBE_MAP_MAX_FACE; f++)
                for (GLuint l = 0; tex->faces[f].levels && l < tex->mipmap_levels; l++)
                    if (tex->faces[f].levels[l].complete && tex->faces[f].levels[l].given_format == 0)
                        tex->faces[f].levels[l].given_format = tex->internalformat;

            tex->internalformat = internalformat;
        }
        else if (width != tex->width || height != tex->height || internalformat != tex->internalformat ||
                 (GLuint)depth != tex->depth)
        {
            rechainTexture(ctx, tex, internalformat, width, height, depth);
        }
    }
    else
    {
        // Levels may be defined in any order. If this is the first one we have
        // seen, size the chain from what the base level would have to be for
        // this level to sit where it does.
        if (tex->mipmap_levels == 0)
        {
            GLsizei base_w = width, base_h = height;

            internalformat = mglFormatSizedForBase(internalformat ? internalformat
                                                   : internalFormatForGLFormatType(format, type));

            if (checkInternalFormatForMetal(ctx, internalformat) == false)
            {
                ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
            }

            for (GLint l = 0; l < level; l++)
            {
                base_w = base_w > 0 ? base_w * 2 : 1;
                base_h = base_h > 0 ? base_h * 2 : 1;
            }

            initBaseTexLevel(ctx, tex, internalformat, base_w, base_h, depth);
        }
        else
        {
            // the base level stored GL_RGB as GL_RGB8, so this one is named the same way
            if (internalformat)
                internalformat = mglFormatSizedForBase(internalformat);

            // A level of the wrong size, or past the end of the chain, is legal
            // and makes the texture incomplete. The Metal texture keeps the
            // chain's shape, so the level is kept in the CPU copy only.
            bool beyond = (GLuint)level >= tex->mipmap_levels;

            if ((GLuint)level < levelSlots(tex) && level < 32 && !proxy &&
                (internalformat == 0 || internalformat == (GLint)tex->internalformat))
            {
                bool layers_h = tex->target == GL_TEXTURE_1D_ARRAY;
                bool layers_d = tex->target == GL_TEXTURE_2D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP_ARRAY;
                GLsizei ew = 0, eh = 0, ed = 0;

                if (!beyond)
                    chainLevelSize(tex, level, &ew, &eh, &ed);

                if (beyond || width != ew || (tex->target != GL_TEXTURE_1D && height != eh) ||
                    ((tex->target == GL_TEXTURE_3D || layers_d) && depth != ed))
                {
                    // with no base image yet the chain was only a guess, so
                    // guess again from this level
                    if (!texLevelDefined(tex, face, 0))
                    {
                        GLsizei bw = width, bh = height, bd = depth;

                        for (GLint l = 0; l < level; l++)
                        {
                            bw *= 2;
                            if (!layers_h)
                                bh *= 2;
                            if (tex->target == GL_TEXTURE_3D)
                                bd *= 2;
                        }

                        rechainTexture(ctx, tex, (GLint)tex->internalformat, bw, bh, bd);
                        odd_level = false;
                    }
                    else
                        odd_level = true;
                }
            }

            if (!odd_level &&
                checkTexLevelParams(ctx, tex, level, internalformat, width, height, depth, format, type) == false)
                ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
        }
    }

    // This is the one place the unpack buffer is resolved. It used to happen
    // again further down, which took the address the first one produced and
    // used it as a second offset -- reliably off the end of memory.
    {
        GLuint    up_size  = sizeForFormatType(format, type);
        size_t    up_pitch = mglPixelStoreRowPitch(&ctx->state.unpack, width, up_size);
        bool      up_3d    = (depth > 1 || tex->target == GL_TEXTURE_3D ||
                              tex->target == GL_TEXTURE_2D_ARRAY ||
                              tex->target == GL_TEXTURE_1D_ARRAY ||
                              tex->target == GL_TEXTURE_CUBE_MAP_ARRAY);

        if (resolveUnpackSource(ctx, (const void **)&pixels,
                                unpackExtent(&ctx->state.unpack, width, height, depth,
                                             up_size, up_pitch, up_3d), type) == false)
            return false;
    }

    tex->num_levels = MAX(tex->num_levels, level + 1);
    tex->faces[face].levels[level].width = width;
    tex->faces[face].levels[level].height = height;
    tex->faces[face].levels[level].depth = depth;

    kern_return_t err;
    vm_address_t texture_data;
    size_t pixel_size;
    size_t internal_size;
    size_t texture_size;
    size_t src_pitch;

    // GL 4.6 section 8.5 lets an application hand uncompressed pixels to a
    // compressed internal format and expects the driver to compress them.
    {
        if (pixels && mglFormatCompressible(internalformat))
            return compressUploadedTexLevel(ctx, tex, face, level, internalformat,
                                            width, height, depth, format, type, pixels);
    }

    // glTexStorage* names a compressed internal format and no client format at
    // all. Sizing that through the uncompressed path fails, so the level never
    // got allocated and every glCompressedTexSubImage into it was refused.
    if (mglFormatIsCompressed(internalformat))
        return allocCompressedLevel(ctx, tex, face, level, internalformat,
                                    width, height, depth);

    pixel_size = sizeForInternalFormat(internalformat, format, type);
    ERROR_CHECK_RETURN_VALUE(pixel_size, GL_INVALID_ENUM, false);

    // A zero-sized level is legal -- it defines the level and releases its
    // storage. Nothing to allocate, nothing to upload.
    if (width == 0 || height == 0 || depth == 0)
    {
        TextureLevel *lvl = &tex->faces[face].levels[level];

        freeLevelData(lvl);

        lvl->pitch = 0;
        lvl->data = 0;
        lvl->data_size = 0;
        lvl->complete = true;

        return true;
    }

    assert(height);
    assert(depth);

    tex->faces[face].levels[level].pitch = pixel_size * width;

    if (depth > 1)
    {
        // 3d texture
        internal_size = pixel_size * width * height * depth;
    }
    else if (height > 1)
    {
        // 2d texture
        internal_size = pixel_size * width * height;
    }
    else
    {
        // 1d texture
        internal_size = pixel_size * width;
    }

    texture_size = page_size_align(internal_size);
    assert(texture_size);

    switch(mtlFormatForGLInternalFormat(internalformat))
    {
        case MTLPixelFormatDepth16Unorm:
        case MTLPixelFormatDepth32Float:
        case MTLPixelFormatDepth24Unorm_Stencil8:
        case MTLPixelFormatDepth32Float_Stencil8:
            tex->mtl_requires_private_storage = true;
            break;

        default:
            tex->mtl_requires_private_storage = false;
            break;
    }

    // Private storage is about how Metal holds the texture, not about whether
    // GL can write it. A depth or depth-stencil level still needs its own copy
    // here, or glTexImage's pixels and glTexSubImage have nowhere to go; the
    // upload stages through a buffer and blits, which private storage allows.
    {
        // specifying a level again replaces what it held
        freeLevelData(&tex->faces[face].levels[level]);

        // Allocate directly from VM
        err = vm_allocate((vm_map_t) mach_task_self(),
                          (vm_address_t*) &texture_data,
                          texture_size,
                          VM_FLAGS_ANYWHERE);
        if (err != 0 || texture_data == 0)
        {
            MGL_ERR("MGL Error: %s: could not allocate %zu bytes for a texture level\n",
                    __FUNCTION__, (size_t)texture_size);
            ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, false);
        }

        tex->faces[face].levels[level].data_size = texture_size;
        tex->faces[face].levels[level].data = (vm_address_t)texture_data;

        if (pixels)
        {
            GLuint src_pixel_size = sizeForFormatType(format, type);

            src_pitch = mglPixelStoreRowPitch(&ctx->state.unpack, width, src_pixel_size);

            if (ctx->state.unpack.row_length > 0 && ctx->state.unpack.row_length < width)
            {
                ERROR_RETURN_VALUE(GL_INVALID_VALUE, false);
            }

            // the unpack buffer was already resolved above

            pixels = (void *)((const GLubyte *)pixels +
                     ((depth > 1 || tex->target == GL_TEXTURE_3D || tex->target == GL_TEXTURE_2D_ARRAY ||
                       tex->target == GL_TEXTURE_1D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP_ARRAY)
                      ? mglPixelStoreSkipBytes(&ctx->state.unpack, height, src_pixel_size, src_pitch)
                      : mglPixelStoreSkipBytes2D(&ctx->state.unpack, src_pixel_size, src_pitch)));

            if (unpackTexture(ctx, tex, face, level, format, type, (void *)pixels, (void *)texture_data, src_pitch, 0, 0, 0, width, height, depth) == false)
                return false;

            tex->dirty_bits |= DIRTY_TEXTURE_DATA;
        };
    }

    tex->faces[face].levels[level].complete = true;
    tex->faces[face].levels[level].cpu_newer = true;
    tex->faces[face].levels[level].given_format = 0;

    // only where the level, or one before it on another face, was odd
    if (odd_level || (level > 0 && level < 32 && (tex->mismatched_levels >> level & 1)))
        noteLevelShape(tex, level);

    tex->dirty_bits |= DIRTY_TEXTURE_LEVEL;
    STATE(dirty_bits) |= DIRTY_TEX;
    noteStorageRemade(ctx, tex);
    keepGPUContents(ctx, tex);

    return true;
}

#ifdef MGL_COMPAT_CONTEXTS
// GL 1.0 named an internal format by its number of components, which a
// compatibility context still takes
static GLint legacyComponents(GLMContext ctx, GLint internalformat)
{
#ifdef MGL_OGL_ES
    if (ctx->es)
        return internalformat;
#endif

    if (ctx->compat == NULL)
        return internalformat;

    switch (internalformat)
    {
        case 1: return GL_LUMINANCE;
        case 2: return GL_LUMINANCE_ALPHA;
        case 3: return GL_RGB;
        case 4: return GL_RGBA;
    }

    return internalformat;
}
#endif

// the target a proxy target stands for, or 0 when it is not one
GLenum mglProxyBase(GLenum target)
{
    switch (target)
    {
        case GL_PROXY_TEXTURE_1D: return GL_TEXTURE_1D;
        case GL_PROXY_TEXTURE_2D: return GL_TEXTURE_2D;
        case GL_PROXY_TEXTURE_3D: return GL_TEXTURE_3D;
        case GL_PROXY_TEXTURE_RECTANGLE: return GL_TEXTURE_RECTANGLE;
        case GL_PROXY_TEXTURE_1D_ARRAY: return GL_TEXTURE_1D_ARRAY;
        case GL_PROXY_TEXTURE_2D_ARRAY: return GL_TEXTURE_2D_ARRAY;
        case GL_PROXY_TEXTURE_CUBE_MAP: return GL_TEXTURE_CUBE_MAP;
        case GL_PROXY_TEXTURE_CUBE_MAP_ARRAY: return GL_TEXTURE_CUBE_MAP_ARRAY;
    }

    return 0;
}

static bool proxyFits(GLMContext ctx, GLenum base, GLint level, GLenum sized, GLsizei w, GLsizei h, GLsizei d)
{
    GLuint max = STATE_VAR(max_texture_size), layers = STATE_VAR(max_array_texture_layers);
    bool h_size = true, d_size = false;

    switch (base)
    {
        case GL_TEXTURE_1D:
            h_size = false;
            break;
        case GL_TEXTURE_1D_ARRAY:
            h_size = false;
            if ((GLuint)h > layers)
                return false;
            break;
        case GL_TEXTURE_2D_ARRAY:
            if ((GLuint)d > layers)
                return false;
            break;
        case GL_TEXTURE_3D:
            max = STATE_VAR(max_3d_texture_size);
            d_size = true;
            break;
        case GL_TEXTURE_RECTANGLE:
            max = STATE_VAR(max_rectangle_texture_size);
            if (level)
                return false;
            break;
        case GL_TEXTURE_CUBE_MAP:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            max = STATE_VAR(max_cube_map_texture_size);
            if (w != h || (base == GL_TEXTURE_CUBE_MAP_ARRAY && (d % 6 || (GLuint)d > layers)))
                return false;
            break;
    }

    if (level > (GLint)ilog2(max))
        return false;

    max >>= level;

    return (GLuint)w <= max && (!h_size || (GLuint)h <= max) && (!d_size || (GLuint)d <= max) &&
           sized != 0 && checkInternalFormatForMetal(ctx, sized);
}

// glTexImage or glTexStorage on a proxy target: notes the size each level
// would have, or zero when the texture would not fit
void mglProxyImage(GLMContext ctx, GLenum target, GLint level, GLsizei levels, GLint internalformat, GLenum format,
                   GLenum type, GLsizei w, GLsizei h, GLsizei d)
{
    GLenum base = mglProxyBase(target);
    GLuint index = textureIndexFromTarget(ctx, base);
    GLenum sized = mglFormatSizedForBase(internalformat ? (GLenum)internalformat
                                         : internalFormatForGLFormatType(format, type));
    bool layers_h = base == GL_TEXTURE_1D_ARRAY;
    bool layers_d = base == GL_TEXTURE_2D_ARRAY || base == GL_TEXTURE_CUBE_MAP_ARRAY;
    bool fits = level >= 0 && level + levels <= MGL_PROXY_LEVELS;

    for (GLsizei l = 0; fits && l < levels; l++)
        fits = proxyFits(ctx, base, level + l, sized, MAX(1, w >> l), layers_h ? h : MAX(1, h >> l),
                         layers_d ? d : MAX(1, d >> l));

    for (GLsizei l = 0; l < levels && level >= 0 && level + l < MGL_PROXY_LEVELS; l++)
    {
        MGLProxyLevel *p = &STATE(proxy_levels[index][level + l]);

        if (!fits)
        {
            memset(p, 0, sizeof(*p));
            continue;
        }

        p->width = MAX(1, w >> l);
        p->height = layers_h ? h : MAX(1, h >> l);
        p->depth = base == GL_TEXTURE_3D ? MAX(1, d >> l) : d;
        p->internalformat = sized;
    }
}

void mglTexImage1D(GLMContext ctx, GLenum target, GLint level, GLint internalformat, GLsizei width, GLint border, GLenum format, GLenum type, const void *pixels)
{
#ifdef MGL_COMPAT_CONTEXTS
    internalformat = legacyComponents(ctx, internalformat);
#endif

    Texture *tex;
    bool proxy;

    proxy = false;

    switch(target)
    {
        case GL_TEXTURE_1D:
            break;

        case GL_PROXY_TEXTURE_1D:
            proxy = true;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(level >= 0, GL_INVALID_VALUE);

    // verifyFormatType sets the error
    ERROR_CHECK_RETURN(verifyInternalFormatAndFormatType(ctx, internalformat, format, type), 0);

    ERROR_CHECK_RETURN(width >= 0, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(border == 0, GL_INVALID_VALUE);

    if (mglProxyBase(target))
    {
        mglProxyImage(ctx, target, level, 1, internalformat, format, type, width, 1, 1);
        return;
    }

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    tex->access = GL_READ_ONLY;

    createTextureLevel(ctx, tex, 0, level, false, internalformat, width, 1, 1, format, type, (void *)pixels, proxy);
}

// GL 4.6 8.5.1: a level past what the largest image could have, or a size
// over the target's maximum, is GL_INVALID_VALUE
static bool imageSizeAllowed(GLMContext ctx, GLenum target, GLint level, GLsizei width, GLsizei height,
                             GLsizei depth)
{
    GLuint most = STATE_VAR(max_texture_size), layers = 0;

    switch (target)
    {
        case GL_TEXTURE_CUBE_MAP_POSITIVE_X: case GL_TEXTURE_CUBE_MAP_NEGATIVE_X:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Y: case GL_TEXTURE_CUBE_MAP_NEGATIVE_Y:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Z: case GL_TEXTURE_CUBE_MAP_NEGATIVE_Z:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            most = STATE_VAR(max_cube_map_texture_size);
            if (width != height)
                return false;
            break;
        case GL_TEXTURE_3D:
            most = STATE_VAR(max_3d_texture_size);
            break;
        case GL_TEXTURE_1D_ARRAY:
        case GL_TEXTURE_2D_ARRAY:
            layers = STATE_VAR(max_array_texture_layers);
            break;
        case GL_TEXTURE_RECTANGLE:
            most = STATE_VAR(max_rectangle_texture_size);
            break;
    }

    if (most == 0 || level > (GLint)ilog2(most))
        return most == 0;

    if ((GLuint)width > most)
        return false;

    if (target == GL_TEXTURE_1D_ARRAY)
        return layers == 0 || (GLuint)height <= layers;

    if ((GLuint)height > most)
        return false;

    if (target == GL_TEXTURE_2D_ARRAY || target == GL_TEXTURE_CUBE_MAP_ARRAY)
        return layers == 0 || (GLuint)depth <= layers;

    return target != GL_TEXTURE_3D || (GLuint)depth <= most;
}

void mglTexImage2D(GLMContext ctx, GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height, GLint border, GLenum format, GLenum type, const void *pixels)
{
#ifdef MGL_COMPAT_CONTEXTS
    internalformat = legacyComponents(ctx, internalformat);
#endif

    Texture *tex;
    GLuint face;
    GLboolean is_array;
    GLboolean proxy;

    MGL_INFO("MGL: mglTexImage2D called - target=0x%x, level=%d, internalformat=0x%x, width=%d, height=%d, format=0x%x, type=0x%x\n",
            target, level, internalformat, width, height, format, type);

    face = 0;
    is_array = false;
    proxy = false;

    switch(target)
    {
        case GL_TEXTURE_2D:
            break;

        case GL_PROXY_TEXTURE_2D:
        case GL_PROXY_TEXTURE_CUBE_MAP:
            proxy = true;
            break;

        case GL_TEXTURE_1D_ARRAY:
            is_array = true;
            break;

        case GL_PROXY_TEXTURE_1D_ARRAY:
            is_array = true;
            proxy = true;
            break;

        case GL_TEXTURE_CUBE_MAP_POSITIVE_X:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_X:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Y:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Y:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Z:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Z:
            face = target - GL_TEXTURE_CUBE_MAP_POSITIVE_X;
            break;

        case GL_PROXY_TEXTURE_RECTANGLE:
            proxy = true;
            ERROR_CHECK_RETURN(level==0, GL_INVALID_OPERATION);
            break;

        case GL_TEXTURE_RECTANGLE:
            ERROR_CHECK_RETURN(level==0, GL_INVALID_OPERATION);
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(level >= 0, GL_INVALID_VALUE);

    // verifyFormatType sets the error
    ERROR_CHECK_RETURN(verifyInternalFormatAndFormatType(ctx, internalformat, format, type), 0);

    ERROR_CHECK_RETURN(width >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(height >= 0, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(border == 0, GL_INVALID_VALUE);

    if (mglProxyBase(target))
    {
        mglProxyImage(ctx, target, level, 1, internalformat, format, type, width, height, 1);
        return;
    }

    ERROR_CHECK_RETURN(imageSizeAllowed(ctx, target, level, width, height, 1), GL_INVALID_VALUE);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    tex->access = GL_READ_ONLY;

    createTextureLevel(ctx, tex, face, level, is_array, internalformat, width, height, 1, format, type, (void *)pixels, proxy);
}

// TexImage2DMultisample moved to texture_multisample.c

// GL 4.6 sections 8.5 and 8.7: a 3D texture cannot hold depth or stencil,
// and of the compressed formats in table 8.17 only BPTC may be 3D.
static bool formatAllowedIn3D(GLenum internalformat)
{
    switch (internalformat)
    {
        case GL_DEPTH_COMPONENT:
        case GL_DEPTH_STENCIL:
        case GL_STENCIL_INDEX:
        case GL_COMPRESSED_RED_RGTC1:
        case GL_COMPRESSED_SIGNED_RED_RGTC1:
        case GL_COMPRESSED_RG_RGTC2:
        case GL_COMPRESSED_SIGNED_RG_RGTC2:
        case 0x9270: case 0x9271: case 0x9272: case 0x9273: case 0x9274:
        case 0x9275: case 0x9276: case 0x9277: case 0x9278: case 0x9279:   // ETC2 and EAC
            return false;
    }

    const MGLFormatDesc *d = mglFormatDesc(internalformat);

    return !(d && (d->base_format == GL_DEPTH_COMPONENT || d->base_format == GL_DEPTH_STENCIL ||
                   d->base_format == GL_STENCIL_INDEX));
}

void mglTexImage3D(GLMContext ctx, GLenum target, GLint level, GLint internalformat, GLsizei width, GLsizei height, GLsizei depth, GLint border, GLenum format, GLenum type, const void *pixels)
{
#ifdef MGL_COMPAT_CONTEXTS
    internalformat = legacyComponents(ctx, internalformat);
#endif

    Texture *tex;
    GLboolean is_array;
    GLboolean proxy;

    is_array = false;
    proxy = false;

    switch(target)
    {
        case GL_TEXTURE_3D:
            break;

        case GL_PROXY_TEXTURE_3D:
            proxy = true;
            break;

        case GL_TEXTURE_2D_ARRAY:
        case GL_PROXY_TEXTURE_2D_ARRAY:
            is_array = true;
            break;

        // stored like a 2D array, six faces to a layer
        case GL_TEXTURE_CUBE_MAP_ARRAY:
        case GL_PROXY_TEXTURE_CUBE_MAP_ARRAY:
            ERROR_CHECK_RETURN(width == height && depth % 6 == 0, GL_INVALID_VALUE);
            is_array = true;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(level >= 0, GL_INVALID_VALUE);

    // verifyFormatType sets the error
    ERROR_CHECK_RETURN(verifyInternalFormatAndFormatType(ctx, internalformat, format, type), 0);

    ERROR_CHECK_RETURN(width >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(height >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(depth >= 0, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(border == 0, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(is_array || formatAllowedIn3D(internalformat), GL_INVALID_OPERATION);

    if (mglProxyBase(target))
    {
        mglProxyImage(ctx, target, level, 1, internalformat, format, type, width, height, depth);
        return;
    }

    ERROR_CHECK_RETURN(imageSizeAllowed(ctx, target, level, width, height, depth), GL_INVALID_VALUE);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    tex->access = GL_READ_ONLY;

    createTextureLevel(ctx, tex, 0, level, is_array, internalformat, width, height, depth, format, type, (void *)pixels, proxy);
}

// TexImage3DMultisample moved to texture_multisample.c

#pragma mark texSubImage
static bool compressedTexSubLevel(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLsizei imageSize, const void *data);

// Compresses a rectangle of plain pixels into RGTC blocks and stores them
// like glCompressedTexSubImage would
static bool compressedSubImageFromPixels(GLMContext ctx, Texture *tex, GLuint face, GLint level,
                                         GLint xoffset, GLint yoffset, GLint zoffset,
                                         GLsizei width, GLsizei height, GLsizei depth,
                                         GLenum format, GLenum type, const void *pixels, size_t src_pitch)
{
    GLsizei d = depth > 0 ? depth : 1;
    size_t slice = mglFormatImageSize(tex->internalformat, width, height, 1);
    size_t rows_per_image = ctx->state.unpack.image_height > 0 ? (size_t)ctx->state.unpack.image_height
                                                                : (size_t)height;
    GLubyte *blocks = (GLubyte *)calloc(slice ? slice * (size_t)d : 1, 1);
    Buffer *pbo = STATE(buffers[_PIXEL_UNPACK_BUFFER]);
    bool ok = blocks != NULL && slice != 0;

    for (GLsizei z = 0; ok && z < d; z++)
        ok = mglCompressPixels((const GLubyte *)pixels + (size_t)z * src_pitch * rows_per_image, src_pitch,
                               format, type, blocks + (size_t)z * slice, tex->internalformat,
                               width, height) == GL_TRUE;

    if (!ok)
    {
        free(blocks);
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
    }

    // the blocks are in memory here, not in the unpack buffer the pixels came from
    STATE(buffers[_PIXEL_UNPACK_BUFFER]) = NULL;
    ok = compressedTexSubLevel(ctx, tex, face, level, xoffset, yoffset, zoffset, width, height, d,
                               tex->internalformat, (GLsizei)(slice * (size_t)d), blocks);
    STATE(buffers[_PIXEL_UNPACK_BUFFER]) = pbo;

    free(blocks);

    return ok;
}

// A view has no pixels of its own: each of its layers is a layer of the
// original, written there in the view's own format
static bool viewSubImage(GLMContext ctx, Texture *view, GLuint face, GLint level,
                         GLint xoffset, GLint yoffset, GLint zoffset,
                         GLsizei width, GLsizei height, GLsizei depth,
                         GLenum format, GLenum type, const void *pixels, size_t src_pitch)
{
    Texture *orig = view->view_of, shim;
    GLuint olevel = (GLuint)level + view->view_min_level;
    size_t rows_per_image = ctx->state.unpack.image_height > 0 ? (size_t)ctx->state.unpack.image_height
                                                                : (size_t)height;
    bool by_row = view->target == GL_TEXTURE_1D_ARRAY;
    bool by_slice = view->target == GL_TEXTURE_2D_ARRAY || view->target == GL_TEXTURE_CUBE_MAP_ARRAY ||
                    view->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY;
    GLint first = 0, count = 1;
    size_t step = 0;

    if (by_row)
    {
        first = yoffset; count = height; step = src_pitch;
    }
    else if (by_slice)
    {
        first = zoffset; count = depth; step = src_pitch * rows_per_image;
    }
    else if (view->target == GL_TEXTURE_CUBE_MAP)
    {
        first = (GLint)face;
    }

    // the original's storage, converted into as the view's format
    shim = *orig;
    shim.internalformat = view->internalformat;

    for (GLint i = 0; i < count; i++)
    {
        GLuint layer = view->view_min_layer + (GLuint)(first + i), oface = 0;
        GLint y = by_row ? 0 : yoffset, z = by_slice ? 0 : zoffset;
        GLsizei h = by_row ? 1 : height, d = by_slice ? 1 : depth;
        TextureLevel *lvl;

        switch (orig->target)
        {
            case GL_TEXTURE_CUBE_MAP:       oface = layer; break;
            case GL_TEXTURE_1D_ARRAY:       y = (GLint)layer; break;
            case GL_TEXTURE_2D_ARRAY:
            case GL_TEXTURE_CUBE_MAP_ARRAY:
            case GL_TEXTURE_2D_MULTISAMPLE_ARRAY: z = (GLint)layer; break;
        }

        lvl = &orig->faces[oface].levels[olevel];
        ERROR_CHECK_RETURN_VALUE(lvl->data, GL_INVALID_OPERATION, false);

        if (!unpackTexture(ctx, &shim, oface, olevel, format, type, (GLubyte *)pixels + (size_t)i * step,
                           (void *)lvl->data, src_pitch, (size_t)xoffset, (size_t)y, (size_t)z,
                           (size_t)width, (size_t)h, (size_t)d))
            return false;

        if (!(ctx->mtl_funcs.mtlUpdateTexRegion &&
              ctx->mtl_funcs.mtlUpdateTexRegion(ctx, orig, oface, olevel, (size_t)xoffset, (size_t)y, (size_t)z,
                                                (size_t)width, (size_t)h, (size_t)d)))
        {
            lvl->cpu_newer = true;
            orig->dirty_bits |= DIRTY_TEXTURE_DATA;
        }
    }

    STATE(dirty_bits) |= DIRTY_TEX;

    return true;
}

bool texSubImage(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, void *pixels)
{
    // Debug: Log large texture uploads (VM framebuffer size)
    if (width >= 640 && height >= 400) {
        MGL_INFO("MGL DEBUG: texSubImage tex_id=%u %dx%d at (%d,%d) pixels=%p\n",
                tex ? tex->name : 0, width, height, xoffset, yoffset, pixels);
    }
    
    // ERROR_CHECK_RETURN_VALUE(tex != NULL, GL_INVALID_OPERATION, false);
    if (tex == NULL) {
        MGL_ERR("MGL Error: texSubImage: tex is NULL\n");
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
    }

    ERROR_CHECK_RETURN_VALUE(level >= 0 && level <= maxLevelFor(ctx, tex->target), GL_INVALID_VALUE, false);

    // ERROR_CHECK_RETURN_VALUE(level <= tex->num_levels, GL_INVALID_OPERATION, false);
    if (level > tex->num_levels) {
        MGL_ERR("MGL Error: texSubImage: level %d > num_levels %d\n", level, tex->num_levels);
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
    }
    
    if (!tex->faces[face].levels) {
        MGL_ERR("MGL Error: texSubImage: levels is NULL\n");
        ERROR_CHECK_RETURN_VALUE(false, GL_INVALID_OPERATION, false);
    }
    
    // ERROR_CHECK_RETURN_VALUE(tex->faces[face].levels[level].complete, GL_INVALID_OPERATION, false);
    if (!tex->faces[face].levels[level].complete) {
        MGL_ERR("MGL Error: texSubImage: level %d not complete\n", level);
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
    }

    // unpack from pixel buffer
    {
        GLuint    up_size  = sizeForFormatType(format, type);
        size_t    up_pitch = mglPixelStoreRowPitch(&ctx->state.unpack, width, up_size);
        bool      up_3d    = (depth > 1 || tex->target == GL_TEXTURE_3D ||
                              tex->target == GL_TEXTURE_2D_ARRAY ||
                              tex->target == GL_TEXTURE_1D_ARRAY ||
                              tex->target == GL_TEXTURE_CUBE_MAP_ARRAY);

        if (resolveUnpackSource(ctx, (const void **)&pixels,
                                unpackExtent(&ctx->state.unpack, width, height, depth,
                                             up_size, up_pitch, up_3d), type) == false)
            return false;
    }

    // no src data.. return
    ERROR_CHECK_RETURN_VALUE(pixels, GL_INVALID_OPERATION, false);

    size_t src_pitch;

    {
        GLuint src_pixel_size = sizeForFormatType(format, type);

        src_pitch = mglPixelStoreRowPitch(&ctx->state.unpack, width, src_pixel_size);

        if (ctx->state.unpack.row_length > 0 && ctx->state.unpack.row_length < width)
        {
            ERROR_RETURN_VALUE(GL_INVALID_VALUE, false);
        }

        pixels = (GLubyte *)pixels +
                 ((depth > 1 || tex->target == GL_TEXTURE_3D || tex->target == GL_TEXTURE_2D_ARRAY ||
                   tex->target == GL_TEXTURE_1D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP_ARRAY)
                  ? mglPixelStoreSkipBytes(&ctx->state.unpack, height, src_pixel_size, src_pitch)
                  : mglPixelStoreSkipBytes2D(&ctx->state.unpack, src_pixel_size, src_pitch));
    }

    if (tex->view_of)
        return viewSubImage(ctx, tex, face, level, xoffset, yoffset, zoffset, width, height, depth,
                            format, type, pixels, src_pitch);

    // plain pixels into an RGTC or BPTC texture are compressed on the way in,
    // as glTexImage already does
    {
        if (mglFormatCompressible(tex->internalformat))
            return compressedSubImageFromPixels(ctx, tex, face, level, xoffset, yoffset, zoffset,
                                                width, height, depth, format, type, pixels, src_pitch);
    }

    void *texture_data;

    texture_data = (void *)tex->faces[face].levels[level].data;
    
    if (unpackTexture(ctx, tex, face, level, format, type, pixels, texture_data, src_pitch, xoffset, yoffset, zoffset, width, height, depth) == false)
        return false;

    // a level the chain has no room for lives in the CPU copy only
    if (mglLevelCPUOnly(tex, level))
        return true;

    // straight into the Metal texture where it already exists, otherwise
    // the next draw makes it from the CPU copy
    if (ctx->mtl_funcs.mtlUpdateTexRegion &&
        ctx->mtl_funcs.mtlUpdateTexRegion(ctx, tex, face, (GLuint)level, (size_t)xoffset, (size_t)yoffset,
                                          (size_t)zoffset, (size_t)width, (size_t)height, (size_t)depth))
        return true;

    tex->faces[face].levels[level].cpu_newer = true;
    tex->dirty_bits |= DIRTY_TEXTURE_DATA;
    // the next draw, in this pass too, uploads it before it samples
    STATE(dirty_bits) |= DIRTY_TEX;

    return true;
}

#pragma mark texSubImage1D
// With an unpack buffer bound, pixels is an offset into it, and it has to
// land on a whole datum of the type being read
static bool unpackAligned(GLMContext ctx, const void *pixels, GLenum type)
{
    size_t n;

    if (STATE(buffers[_PIXEL_UNPACK_BUFFER]) == NULL)
        return true;

    switch (type)
    {
        case GL_UNSIGNED_BYTE: case GL_BYTE:
        case GL_UNSIGNED_BYTE_3_3_2: case GL_UNSIGNED_BYTE_2_3_3_REV:
            n = 1; break;

        case GL_UNSIGNED_SHORT: case GL_SHORT: case GL_HALF_FLOAT:
        case GL_UNSIGNED_SHORT_5_6_5: case GL_UNSIGNED_SHORT_5_6_5_REV:
        case GL_UNSIGNED_SHORT_4_4_4_4: case GL_UNSIGNED_SHORT_4_4_4_4_REV:
        case GL_UNSIGNED_SHORT_5_5_5_1: case GL_UNSIGNED_SHORT_1_5_5_5_REV:
            n = 2; break;

        default:
            n = 4; break;
    }

    return ((uintptr_t)pixels % n) == 0;
}

void texSubImage1D(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLint xoffset, GLsizei width, GLenum format, GLenum type, const void *pixels)
{
    ERROR_CHECK_RETURN(level >= 0 && level <= (GLint)ilog2(STATE_VAR(max_texture_size)), GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    // an undefined level is an operation error, and it outranks the bounds
    // check below -- width against a zero-sized level is meaningless
    ERROR_CHECK_RETURN(texLevelDefined(tex, face, level), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(verifyInternalFormatAndFormatType(ctx, tex->internalformat, format, type), 0);
    ERROR_CHECK_RETURN(unpackAligned(ctx, pixels, type), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(width >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(xoffset >= 0, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(width + xoffset <= (GLint)tex->faces[face].levels[level].width, GL_INVALID_VALUE);

    texSubImage(ctx, tex, face, level, xoffset, 0, 0, width, 1, 1, format, type, (void *)pixels);
}

void mglTexSubImage1D(GLMContext ctx, GLenum target, GLint level, GLint xoffset, GLsizei width, GLenum format, GLenum type, const void *pixels)
{
    Texture *tex;

    switch(target)
    {
        case GL_TEXTURE_1D:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);

    texSubImage1D(ctx, tex, 0, level, xoffset, width, format, type, pixels);
}

void mglTextureSubImage1D(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLsizei width, GLenum format, GLenum type, const void *pixels)
{
    Texture *tex;

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);

   texSubImage1D(ctx, tex, 0, level, xoffset, width, format, type, pixels);
}

#pragma mark texSubImage2D
bool texSubImage2D(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLint xoffset, GLint yoffset, GLsizei width, GLsizei height, GLenum format, GLenum type, const void *pixels)
{
    ERROR_CHECK_RETURN_VALUE(level >= 0 && level <= (GLint)ilog2(STATE_VAR(max_texture_size)), GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, false);
    ERROR_CHECK_RETURN_VALUE(texLevelDefined(tex, face, level), GL_INVALID_OPERATION, false);

    ERROR_CHECK_RETURN_VALUE(verifyInternalFormatAndFormatType(ctx, tex->internalformat, format, type), 0, false);
    ERROR_CHECK_RETURN_VALUE(unpackAligned(ctx, pixels, type), GL_INVALID_OPERATION, false);

    ERROR_CHECK_RETURN_VALUE(width >= 0, GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(height >= 0, GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(xoffset >= 0 && yoffset >= 0, GL_INVALID_VALUE, false);

    ERROR_CHECK_RETURN_VALUE(width + xoffset <= (GLint)tex->faces[face].levels[level].width, GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(height + yoffset <= (GLint)tex->faces[face].levels[level].height, GL_INVALID_VALUE, false);

    texSubImage(ctx, tex, face, level, xoffset, yoffset, 0, width, height, 1, format, type, (void *)pixels);

    return true;
}

void mglTexSubImage2D(GLMContext ctx, GLenum target, GLint level, GLint xoffset, GLint yoffset, GLsizei width, GLsizei height, GLenum format, GLenum type, const void *pixels)
{
    Texture *tex;
    GLuint face;

    face = 0;

    switch(target)
    {
        case GL_TEXTURE_2D:
        case GL_TEXTURE_1D_ARRAY:
        case GL_TEXTURE_RECTANGLE:
            break;

        case GL_TEXTURE_CUBE_MAP_POSITIVE_X:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_X:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Y:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Y:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Z:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Z:
            face = target - GL_TEXTURE_CUBE_MAP_POSITIVE_X;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    tex = getTex(ctx, 0, target);

    if (!tex) {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }
    
    texSubImage2D(ctx, tex, face, level, xoffset, yoffset, width, height, format, type, pixels);
}

void mglTextureSubImage2D(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLsizei width, GLsizei height, GLenum format, GLenum type, const void *pixels)
{
    Texture *tex;

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);

    texSubImage2D(ctx, tex, 0, level, xoffset, yoffset, width, height, format, type, pixels);
}

#pragma mark texSubImage3D
void texSubImage3D(GLMContext ctx, Texture *tex, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, const void *pixels)
{
    ERROR_CHECK_RETURN(level >= 0 && level <= maxLevelFor(ctx, tex ? tex->target : GL_TEXTURE_2D), GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(texLevelDefined(tex, 0, level), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(verifyInternalFormatAndFormatType(ctx, tex->internalformat, format, type), 0);
    ERROR_CHECK_RETURN(unpackAligned(ctx, pixels, type), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(width >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(height >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(depth >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(xoffset >= 0 && yoffset >= 0 && zoffset >= 0, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(width + xoffset <= (GLint)tex->faces[0].levels[level].width, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(height + yoffset <= (GLint)tex->faces[0].levels[level].height, GL_INVALID_VALUE);

    // GL 4.5 lets the DSA call address a cube map's faces as its z; each face
    // is its own image here, one client image apart
    if (tex->target == GL_TEXTURE_CUBE_MAP)
    {
        ERROR_CHECK_RETURN(depth + zoffset <= 6, GL_INVALID_VALUE);

        size_t row = mglPixelStoreRowPitch(&ctx->state.unpack, width, sizeForFormatType(format, type));
        size_t rows = ctx->state.unpack.image_height > 0 ? (size_t)ctx->state.unpack.image_height : (size_t)height;

        for (GLsizei f = 0; f < depth; f++)
            texSubImage(ctx, tex, (GLuint)(zoffset + f), level, xoffset, yoffset, 0, width, height, 1,
                        format, type, (char *)pixels + (size_t)f * row * rows);
        return;
    }

    ERROR_CHECK_RETURN(depth + zoffset <= (GLint)tex->faces[0].levels[level].depth, GL_INVALID_VALUE);

    texSubImage(ctx, tex, 0, level, xoffset, yoffset, zoffset, width, height, depth, format, type, (void *)pixels);
}

void mglTexSubImage3D(GLMContext ctx, GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, const void *pixels)
{
    Texture *tex;

    switch(target)
    {
        case GL_TEXTURE_3D:
        case GL_TEXTURE_2D_ARRAY:
        // every face of every cube is a layer, as in glTexImage3D
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);

    texSubImage3D(ctx, tex, level, xoffset, yoffset, zoffset, width, height, depth, format, type, pixels);
}

void mglTextureSubImage3D(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, const void *pixels)
{
    Texture *tex;

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);

    texSubImage3D(ctx, tex, level, xoffset, yoffset, zoffset, width, height, depth, format, type, pixels);
}

#pragma mark TexStorage

void texStorage(GLMContext ctx, Texture *tex, GLuint faces, GLsizei levels, GLboolean is_array, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth, GLboolean proxy)
{
    // the DSA entry points take a name, and a name nothing was created under
    // arrives here as NULL
    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(proxy || !tex->has_handle, GL_INVALID_OPERATION);

    // GL 4.6 8.19: no more levels than the largest dimension has. An array's
    // layers and a 1D texture's height are not dimensions that shrink.
    {
        bool one_d = tex->target == GL_TEXTURE_1D || tex->target == GL_PROXY_TEXTURE_1D ||
                     tex->target == GL_TEXTURE_1D_ARRAY || tex->target == GL_PROXY_TEXTURE_1D_ARRAY;
        bool three_d = tex->target == GL_TEXTURE_3D || tex->target == GL_PROXY_TEXTURE_3D;
        GLsizei most = width;

        if (!one_d)
            most = MAX(most, height);
        if (three_d)
            most = MAX(most, depth);

        ERROR_CHECK_RETURN(levels <= 0 || most <= 0 || (GLuint)levels <= ilog2((GLuint)most) + 1, GL_INVALID_OPERATION);
    }

    if (!proxy)
    {
        GLenum err = mglSparseStorageError(ctx, tex, levels, internalformat, width, height, depth);

        ERROR_CHECK_RETURN(err == GL_NO_ERROR, err);
    }

    tex->access = GL_READ_ONLY;

    for(int face=0; face<faces; face++)
    {
        GLuint level_width, level_height, level_depth;

        level_width = width;
        level_height = height;
        level_depth = depth;

        for(int level=0; level<levels; level++)
        {
            createTextureLevel(ctx, tex, face, level, is_array, internalformat, level_width, level_height, level_depth, 0, 0, NULL, proxy);

            level_width >>= 1;

            // a 1D array keeps its layer count in height, which never shrinks
            if (tex->target != GL_TEXTURE_1D_ARRAY && tex->target != GL_PROXY_TEXTURE_1D_ARRAY)
                level_height >>= 1;

            // a 3D texture's depth shrinks with the level; an array's layers do not
            if (tex->target == GL_TEXTURE_3D)
                level_depth >>= 1;
            
            // Mipmap dimensions must be at least 1
            if (level_width == 0) level_width = 1;
            if (level_height == 0) level_height = 1;
            if (level_depth == 0) level_depth = 1;
        }
    }

    // storage holds exactly the levels that were asked for -- the renderer
    // refuses a texture whose level count does not match its mip chain
    if (levels > 0 && (GLuint)levels < tex->mipmap_levels)
        tex->mipmap_levels = levels;

    // mark it immutable
    tex->immutable_storage = BUFFER_IMMUTABLE_STORAGE_FLAG;

    // bind it to metal
    ctx->mtl_funcs.mtlBindTexture(ctx, tex);

    ERROR_CHECK_RETURN(tex->mtl_data, GL_OUT_OF_MEMORY);
}

void mglTexStorage1D(GLMContext ctx, GLenum target, GLsizei levels, GLenum internalformat, GLsizei width)
{
    Texture *tex;
    GLboolean proxy;

    proxy = false;

    switch(target)
    {
        case GL_TEXTURE_1D:
            break;

        case GL_PROXY_TEXTURE_1D:
            proxy = true;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(levels > 0, GL_INVALID_VALUE);

    // glTexStorage takes sized formats only; one GL has never heard of is an enum error
    ERROR_CHECK_RETURN(mglFormatDesc(internalformat)->gl_format != 0 &&
                       mglFormatSizedForBase(internalformat) == internalformat, GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(width > 0, GL_INVALID_VALUE);

    if (mglProxyBase(target))
    {
        mglProxyImage(ctx, target, 0, levels, internalformat, 0, 0, width, 1, 1);
        return;
    }

    tex = getTex(ctx, 0, target);

    // GL 4.6 8.19: the default texture cannot be given storage
    ERROR_CHECK_RETURN(proxy || tex == NULL || (tex->name != 0 && tex->name != TEX_OBJ_RES_NAME), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);

    texStorage(ctx, tex, 1, levels, false, internalformat, width, 1, 1, proxy);
}

void mglTextureStorage1D(GLMContext ctx, GLuint texture, GLsizei levels, GLenum internalformat, GLsizei width)
{
    Texture *tex;

    ERROR_CHECK_RETURN(levels > 0, GL_INVALID_VALUE);

    // glTexStorage takes sized formats only; one GL has never heard of is an enum error
    ERROR_CHECK_RETURN(mglFormatDesc(internalformat)->gl_format != 0 &&
                       mglFormatSizedForBase(internalformat) == internalformat, GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(width > 0, GL_INVALID_VALUE);

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex != NULL, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(tex->target == GL_TEXTURE_1D, GL_INVALID_OPERATION);

    texStorage(ctx, tex, 1, levels, false, internalformat, width, 1, 1, false);
}

void mglTexStorage2D(GLMContext ctx, GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height)
{
    Texture *tex;
    GLboolean is_array;
    GLboolean proxy;
    GLuint num_faces;

    is_array = false;
    proxy = false;
    num_faces = 1;

    switch(target)
    {
        case GL_TEXTURE_2D:
        case GL_TEXTURE_RECTANGLE:
            break;

        case GL_PROXY_TEXTURE_2D:
        case GL_PROXY_TEXTURE_RECTANGLE:
            proxy = true;
            break;

        case GL_TEXTURE_CUBE_MAP:
            num_faces = 6;
            break;

        case GL_PROXY_TEXTURE_CUBE_MAP:
            num_faces = 6;
            proxy = true;
            break;

        case GL_TEXTURE_1D_ARRAY:
            is_array = true;
            break;

        case GL_PROXY_TEXTURE_1D_ARRAY:
            is_array = true;
            proxy = true;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(levels > 0, GL_INVALID_VALUE);

    // glTexStorage takes sized formats only; one GL has never heard of is an enum error
    ERROR_CHECK_RETURN(mglFormatDesc(internalformat)->gl_format != 0 &&
                       mglFormatSizedForBase(internalformat) == internalformat, GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(width > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(height > 0, GL_INVALID_VALUE);

    if (mglProxyBase(target))
    {
        mglProxyImage(ctx, target, 0, levels, internalformat, 0, 0, width, height, 1);
        return;
    }

    tex = getTex(ctx, 0, target);

    // GL 4.6 8.19: the default texture cannot be given storage
    ERROR_CHECK_RETURN(proxy || tex == NULL || (tex->name != 0 && tex->name != TEX_OBJ_RES_NAME), GL_INVALID_OPERATION);
    
    MGL_INFO("MGL: mglTexStorage2D target=0x%x levels=%d internalformat=0x%x %dx%d tex=%p\n",
            target, levels, internalformat, width, height, tex);
    fflush(stderr);

    texStorage(ctx, tex, num_faces, levels, is_array, internalformat, width, height, 1, proxy);
}


void mglTextureStorage2D(GLMContext ctx, GLuint texture, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height)
{
    Texture *tex;

    ERROR_CHECK_RETURN(levels > 0, GL_INVALID_VALUE);

    // glTexStorage takes sized formats only; one GL has never heard of is an enum error
    ERROR_CHECK_RETURN(mglFormatDesc(internalformat)->gl_format != 0 &&
                       mglFormatSizedForBase(internalformat) == internalformat, GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(width > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(height > 0, GL_INVALID_VALUE);

    tex = getTex(ctx, texture, 0);
    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(tex->target == GL_TEXTURE_2D || tex->target == GL_TEXTURE_1D_ARRAY ||
                       tex->target == GL_TEXTURE_RECTANGLE || tex->target == GL_TEXTURE_CUBE_MAP,
                       GL_INVALID_OPERATION);

    // the texture's own target decides the shape: a cube map has six faces
    // and a 1D array keeps its layers in height
    GLuint faces = tex->target == GL_TEXTURE_CUBE_MAP ? 6 : 1;
    GLboolean is_array = tex->target == GL_TEXTURE_1D_ARRAY;

    texStorage(ctx, tex, faces, levels, is_array, internalformat, width, height, 1, false);
}

// TextureStorage2DMultisample moved to texture_multisample.c

void mglTexStorage3D(GLMContext ctx, GLenum target, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth)
{
    Texture *tex;
    GLboolean is_array;
    GLboolean proxy;

    is_array = false;
    proxy = false;

    switch(target)
    {
        case GL_TEXTURE_3D:
            break;

        case GL_PROXY_TEXTURE_3D:
            proxy = true;
            break;

        case GL_TEXTURE_2D_ARRAY:
            is_array = true;
            break;

        case GL_TEXTURE_CUBE_MAP_ARRAY:
            ERROR_CHECK_RETURN(width == height && depth % 6 == 0, GL_INVALID_VALUE);
            is_array = true;
            break;

        case GL_PROXY_TEXTURE_2D_ARRAY:
        case GL_PROXY_TEXTURE_CUBE_MAP_ARRAY:
            is_array = true;
            proxy = true;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(checkMaxLevels(levels, width, height, depth), GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(levels > 0, GL_INVALID_VALUE);

    // glTexStorage takes sized formats only; one GL has never heard of is an enum error
    ERROR_CHECK_RETURN(mglFormatDesc(internalformat)->gl_format != 0 &&
                       mglFormatSizedForBase(internalformat) == internalformat, GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(is_array || formatAllowedIn3D(internalformat), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(width > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(height > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(depth > 0, GL_INVALID_VALUE);

    if (mglProxyBase(target))
    {
        mglProxyImage(ctx, target, 0, levels, internalformat, 0, 0, width, height, depth);
        return;
    }

    tex = getTex(ctx, 0, target);

    // GL 4.6 8.19: the default texture cannot be given storage
    ERROR_CHECK_RETURN(proxy || tex == NULL || (tex->name != 0 && tex->name != TEX_OBJ_RES_NAME), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    texStorage(ctx, tex, 1, levels, is_array, internalformat, width, height, depth, proxy);
}

void mglTextureStorage3D(GLMContext ctx, GLuint texture, GLsizei levels, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth)
{
    Texture *tex;

    ERROR_CHECK_RETURN(levels > 0, GL_INVALID_VALUE);

    // glTexStorage takes sized formats only; one GL has never heard of is an enum error
    ERROR_CHECK_RETURN(mglFormatDesc(internalformat)->gl_format != 0 &&
                       mglFormatSizedForBase(internalformat) == internalformat, GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(width > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(height > 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(depth > 0, GL_INVALID_VALUE);

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    // a buffer texture has no levels or parameters for this to reach
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_BUFFER, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(tex->target == GL_TEXTURE_3D || tex->target == GL_TEXTURE_2D_ARRAY ||
                       tex->target == GL_TEXTURE_CUBE_MAP_ARRAY, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_3D || formatAllowedIn3D(internalformat), GL_INVALID_OPERATION);

    texStorage(ctx, tex, 1, levels,
               tex->target == GL_TEXTURE_2D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP_ARRAY,
               internalformat, width, height, depth, false);
}

// TextureStorage3DMultisample moved to texture_multisample.c


// The format a clear value may be handed in. GL 4.6 section 8.20 says it has
// to name the same kind of data the texture holds: depth into depth, integer
// into integer, and colour into colour.
static bool clearFormatMatchesTexture(GLenum internalformat, GLenum format)
{
    const MGLFormatDesc *d = mglFormatDesc(internalformat);
    bool format_is_integer;
    bool format_is_depth = format == GL_DEPTH_COMPONENT;
    bool format_is_stencil = format == GL_STENCIL_INDEX;
    bool format_is_depth_stencil = format == GL_DEPTH_STENCIL;

    switch (format)
    {
        case GL_RED_INTEGER:
        case GL_GREEN_INTEGER:
        case GL_BLUE_INTEGER:
        case GL_RG_INTEGER:
        case GL_RGB_INTEGER:
        case GL_RGBA_INTEGER:
        case GL_BGR_INTEGER:
        case GL_BGRA_INTEGER:
            format_is_integer = true;
            break;

        default:
            format_is_integer = false;
            break;
    }

    switch (d->kind)
    {
        case MGL_FMT_DEPTH:         return format_is_depth;
        case MGL_FMT_STENCIL:       return format_is_stencil;
        case MGL_FMT_DEPTH_STENCIL: return format_is_depth_stencil;
        case MGL_FMT_COLOR_INT:
        case MGL_FMT_COLOR_UINT:    return format_is_integer;

        default:
            return !format_is_integer && !format_is_depth &&
                   !format_is_stencil && !format_is_depth_stencil;
    }
}

// the checks glClearTexImage and glClearTexSubImage share
static Texture *clearableTexture(GLMContext ctx, GLuint texture, GLint level, GLenum format)
{
    Texture *tex = findTexture(ctx, texture);

    // zero is not a texture name here, and neither is a name nobody made
    ERROR_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, NULL);

    // a buffer texture holds someone else's buffer, so there is nothing to clear
    ERROR_CHECK_RETURN_VALUE(tex->target != GL_TEXTURE_BUFFER, GL_INVALID_OPERATION, NULL);

    ERROR_CHECK_RETURN_VALUE(level >= 0, GL_INVALID_VALUE, NULL);
    ERROR_CHECK_RETURN_VALUE(texLevelDefined(tex, 0, level), GL_INVALID_OPERATION, NULL);
    ERROR_CHECK_RETURN_VALUE(!mglFormatIsCompressed(tex->internalformat), GL_INVALID_OPERATION, NULL);

    // the generic compressed names count too, though MGL stores them plain
    ERROR_CHECK_RETURN_VALUE(!tex->generic_compressed, GL_INVALID_OPERATION, NULL);

    ERROR_CHECK_RETURN_VALUE(clearFormatMatchesTexture(tex->internalformat, format),
                             GL_INVALID_OPERATION, NULL);

    return tex;
}

#pragma mark clear tex image
void mglClearTexSubImage(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, const void *data);

void mglClearTexImage(GLMContext ctx, GLuint texture, GLint level, GLenum format, GLenum type, const void *data)
{
    Texture *tex = clearableTexture(ctx, texture, level, format);
    GLsizei w, h, d;

    if (!tex)
        return;

    // the whole level: every layer of an array, every slice of a 3D texture
    // and every face of a cube, which the sub-image clear already handles
    w = tex->width >> level;
    h = tex->height >> level;
    d = 1;

    switch (tex->target)
    {
        case GL_TEXTURE_1D:
            h = 1;
            break;

        case GL_TEXTURE_1D_ARRAY:
            h = tex->height;
            break;

        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            d = tex->depth;
            break;

        case GL_TEXTURE_3D:
            d = tex->depth >> level;
            break;

        case GL_TEXTURE_CUBE_MAP:
            d = 6;
            break;
    }

    mglClearTexSubImage(ctx, texture, level, 0, 0, 0,
                        w > 0 ? w : 1, h > 0 ? h : 1, d > 0 ? d : 1, format, type, data);
}

// The clear value converted once, then repeated over the region in the
// texture's own layout. Pixel store state plays no part in a clear.
static bool clearTexRegion(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLint x, GLint y, GLint z,
                           GLsizei w, GLsizei h, GLsizei d, GLenum format, GLenum type, const void *data)
{
    TextureLevel *lv = &tex->faces[face].levels[level];
    GLubyte texel[16] = { 0 }, *dst, *row;
    size_t px = sizeForInternalFormat(tex->internalformat, format, type);
    size_t level_height = lv->height ? lv->height : (size_t)h;
    size_t slice_pitch = lv->pitch * level_height;

    if (px == 0 || px > sizeof texel || tex->view_of || mglFormatCompressible(tex->internalformat) ||
        lv->data == 0 || lv->data_size == 0 || !lv->complete)
        return false;

    if ((size_t)x * px + (size_t)w * px > lv->pitch ||
        (size_t)(z + d - 1) * slice_pitch + (size_t)(y + h - 1) * lv->pitch + (size_t)(x + w) * px > lv->data_size)
        return false;

    if (data && mglUploadNeedsNoConversion(tex->internalformat, format, type))
        memcpy(texel, data, px);
    else if (data)
    {
        MGLNativeFormat native = mglNativeFormatForGLInternalFormat(tex->internalformat);

        if (native == MGL_NF_UNKNOWN || !mglConvertPixelsToNative(data, 0, format, type, texel, 0, native, 1, 1))
            return false;
    }

    dst = (GLubyte *)lv->data + (size_t)z * slice_pitch + (size_t)y * lv->pitch + (size_t)x * px;
    row = dst;
    for (GLsizei i = 0; i < w; i++)
        memcpy(row + (size_t)i * px, texel, px);

    for (GLsizei k = 0; k < d; k++)
        for (GLsizei j = 0; j < h; j++)
        {
            GLubyte *out = dst + (size_t)k * slice_pitch + (size_t)j * lv->pitch;

            if (out != row)
                memcpy(out, row, (size_t)w * px);
        }

    if (!(ctx->mtl_funcs.mtlClearTexRegion &&
          ctx->mtl_funcs.mtlClearTexRegion(ctx, tex, face, (GLuint)level, (size_t)x, (size_t)y, (size_t)z,
                                           (size_t)w, (size_t)h, (size_t)d, texel)))
    {
        // made again from the CPU copy when next bound, which a draw with
        // nothing else changed only does with DIRTY_TEX
        lv->cpu_newer = true;
        tex->dirty_bits |= DIRTY_TEXTURE_DATA;
        ctx->state.dirty_bits |= DIRTY_TEX;
    }

    return true;
}

void mglClearTexSubImage(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, const void *data)
{
    MGL_INFO("MGL: glClearTexSubImage called - texture=%u %dx%dx%d at (%d,%d,%d)\n",
            texture, width, height, depth, xoffset, yoffset, zoffset);
    
    ERROR_CHECK_RETURN(width >= 0 && height >= 0 && depth >= 0, GL_INVALID_VALUE);

    Texture *tex = clearableTexture(ctx, texture, level, format);

    if (!tex)
        return;

    // GL 4.6 section 8.20: an empty region is a no-op, not an error
    if (width == 0 || height == 0 || depth == 0)
        return;

    size_t pixel_size = sizeForFormatType(format, type);

    ERROR_CHECK_RETURN(pixel_size, GL_INVALID_ENUM);

    // CRITICAL SECURITY FIX: Prevent integer overflow in texture subimage allocation
    if ((size_t)width > SIZE_MAX / (size_t)height / (size_t)depth / pixel_size) {
        MGL_ERR("MGL SECURITY ERROR: Texture subimage allocation would overflow: %dx%dx%dx%zu\n", width, height, depth, pixel_size);
        STATE(error) = GL_OUT_OF_MEMORY;
        return;
    }

    size_t size = (size_t)width * height * depth * pixel_size;
    
    // a cubemap keeps every face in its own allocation, so z selects a face
    GLuint first_face = 0;
    GLuint face_count = 1;

    if (tex->target == GL_TEXTURE_CUBE_MAP)
    {
        first_face = (GLuint)zoffset;
        face_count = (GLuint)(depth > 0 ? depth : 1);
        zoffset = 0;
        depth = 1;

        if (first_face + face_count > _CUBE_MAP_MAX_FACE) {
            ERROR_RETURN(GL_INVALID_VALUE);
        }
    }

    if (tex->faces[first_face].levels)
    {
        GLuint f;

        for (f = 0; f < face_count; f++)
            if (!clearTexRegion(ctx, tex, first_face + f, level, xoffset, yoffset, zoffset,
                                width, height, depth, format, type, data))
                break;

        if (f == face_count)
            return;
    }

    void *fill_data = calloc(1, size);
    if (fill_data == NULL) {
        STATE(error) = GL_OUT_OF_MEMORY;
        return;
    }

    if (data) {
        // one face's worth: every face is filled from the same buffer
        for (size_t i = 0; i < (size_t)width * height * depth; i++) {
            memcpy((char*)fill_data + i * pixel_size, data, pixel_size);
        }
    }

    for (GLuint f = 0; f < face_count; f++) {
        texSubImage(ctx, tex, first_face + f, level, xoffset, yoffset, zoffset, width, height, depth, format, type, fill_data);
    }

    free(fill_data);
}

#pragma mark compressed tex image

// GL keeps six "pick something for me" names that carry no block layout.
// A compressed upload has to name a real format.
static bool genericCompressedFormat(GLenum internalformat)
{
    switch(internalformat)
    {
        case GL_COMPRESSED_RED:
        case GL_COMPRESSED_RG:
        case GL_COMPRESSED_RGB:
        case GL_COMPRESSED_RGBA:
        case GL_COMPRESSED_SRGB:
        case GL_COMPRESSED_SRGB_ALPHA:
            return true;

        default:
            return false;
    }
}

// Is this a specific compressed format this device can actually hold?
static bool checkCompressedFormat(GLMContext ctx, GLenum internalformat)
{
    const MGLFormatDesc *desc;

    if (genericCompressedFormat(internalformat))
    {
        MGL_ERR("MGL Error: compressed upload needs a specific format, not 0x%x\n", internalformat);
        ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
    }

    desc = mglFormatDesc(internalformat);

    if (desc->gl_format == 0 || desc->kind != MGL_FMT_COMPRESSED)
    {
        MGL_ERR("MGL Error: 0x%x is not a compressed internal format\n", internalformat);
        ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
    }

    if (mglFormatMetalFormat(internalformat) == MTLPixelFormatInvalid)
    {
        MGL_ERR("MGL Error: %s is a compressed format Metal cannot hold on this device\n", desc->name);
        ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
    }

    return true;
}

// compressed data may come from a pixel unpack buffer, where the pointer is
// really an offset
static const void *compressedSrcData(GLMContext ctx, const void *data, GLsizei imageSize);

// GL 4.2 lets the unpack modes reach compressed data once the application says
// how big a block is: row length and the skips then count whole blocks, and
// the rectangle being uploaded sits inside a larger image. This gathers it
// into the tight layout the rest of the path expects. Returns what to upload;
// *owned is set when a copy had to be made and must be freed.
static const void *compressedUnpack(GLMContext ctx, GLsizei w, GLsizei h, GLsizei d,
                                    const void *data, GLsizei imageSize, void **owned)
{
    const PixelStore *ps = &ctx->state.unpack;
    GLint bw = ps->compressed_block_width, bh = ps->compressed_block_height;
    GLint bd = ps->compressed_block_depth, bs = ps->compressed_block_size;

    *owned = NULL;

    bool apply = bs > 0 && bw > 0 && (h <= 1 || bh > 0) && (d <= 1 || bd > 0);
    bool moved = ps->row_length || ps->skip_pixels || ps->skip_rows ||
                 ps->image_height || ps->skip_images;

    if (!apply || !moved)
        return compressedSrcData(ctx, data, imageSize);

    if (bh <= 0) bh = 1;
    if (bd <= 0) bd = 1;

    size_t out_row   = (size_t)((w + bw - 1) / bw) * (size_t)bs;
    size_t out_rows  = (size_t)((h + bh - 1) / bh);
    size_t out_slabs = (size_t)((d + bd - 1) / bd);

    GLint full_w = ps->row_length > 0 ? ps->row_length : w;
    GLint full_h = ps->image_height > 0 ? ps->image_height : h;

    size_t row_pitch   = (size_t)((full_w + bw - 1) / bw) * (size_t)bs;
    size_t image_pitch = (size_t)((full_h + bh - 1) / bh) * row_pitch;
    size_t skip = (size_t)(ps->skip_pixels / bw) * (size_t)bs +
                  (size_t)(ps->skip_rows / bh) * row_pitch +
                  (size_t)(ps->skip_images / bd) * image_pitch;
    size_t extent = skip + (out_slabs - 1) * image_pitch + (out_rows - 1) * row_pitch + out_row;

    // resolve against the whole extent read, not just the packed size
    const GLubyte *src = compressedSrcData(ctx, data, (GLsizei)extent);

    if (src == NULL)
        return NULL;

    GLubyte *dst = (GLubyte *)malloc(out_row * out_rows * out_slabs);

    if (dst == NULL)
    {
        ctx->error_func(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
        return NULL;
    }

    for (size_t z = 0; z < out_slabs; z++)
        for (size_t r = 0; r < out_rows; r++)
            memcpy(dst + (z * out_rows + r) * out_row, src + skip + z * image_pitch + r * row_pitch, out_row);

    *owned = dst;

    return dst;
}

static const void *compressedSrcData(GLMContext ctx, const void *data, GLsizei imageSize)
{
    Buffer *ptr;

    ptr = STATE(buffers[_PIXEL_UNPACK_BUFFER]);

    if (ptr == NULL)
        return data;

    if (ptr->mapped)
    {
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return NULL;
    }

    GLubyte *buffer_data;
    size_t offset;

    buffer_data = getBufferData(ctx, ptr);
    offset = (size_t)data;

    if (buffer_data == NULL || offset + (size_t)imageSize > (size_t)ptr->size)
    {
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return NULL;
    }

    mglBufferCPUReadRange(ctx, ptr, offset, offset + (size_t)imageSize);

    return &buffer_data[offset];
}

// Lays out one compressed level. Rows here are block rows, but the renderer
// walks a level a pixel row at a time, so the allocation leaves room for it
// to read past the blocks that hold real data.
static bool compressedTexLevel(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth, GLsizei imageSize, const void *data)
{
    size_t pitch, rows, slices, alloc_size;
    vm_address_t texture_data;
    kern_return_t err;

    ERROR_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, false);

    // glCompressedTexImage cannot redefine immutable storage, nor a texture a
    // bindless handle names
    ERROR_CHECK_RETURN_VALUE(tex->immutable_storage == false && !tex->has_handle, GL_INVALID_OPERATION, false);

    ERROR_CHECK_RETURN_VALUE((size_t)imageSize == mglFormatImageSize(internalformat, width, height, depth),
                             GL_INVALID_VALUE, false);

    if (level == 0)
    {
        if (tex->mipmap_levels == 0)
        {
            initBaseTexLevel(ctx, tex, internalformat, width, height, depth);
        }
        else if (internalformat != tex->internalformat)
        {
            invalidateTexture(ctx, tex);
            initBaseTexLevel(ctx, tex, internalformat, width, height, depth);
        }
        // a new size keeps the other levels, as glTexImage does
        else if (width != (GLsizei)tex->width || height != (GLsizei)tex->height ||
                 (GLuint)depth != tex->depth)
        {
            rechainTexture(ctx, tex, (GLint)internalformat, width, height, depth);
        }
    }
    else
    {
        ERROR_CHECK_RETURN_VALUE(tex->mipmap_levels, GL_INVALID_OPERATION, false);
        ERROR_CHECK_RETURN_VALUE((GLuint)level < levelSlots(tex), GL_INVALID_VALUE, false);
        ERROR_CHECK_RETURN_VALUE(internalformat == tex->internalformat, GL_INVALID_OPERATION, false);
    }

    ERROR_CHECK_RETURN_VALUE(tex->faces[face].levels, GL_OUT_OF_MEMORY, false);

    void *packed = NULL;

    data = compressedUnpack(ctx, width, height, depth, data, imageSize, &packed);

    if (data == NULL && imageSize)
    {
        // compressedSrcData already raised when a buffer was at fault; a plain
        // NULL pointer just means "allocate, do not fill"
        if (STATE(buffers[_PIXEL_UNPACK_BUFFER]))
            return false;
    }

    // an empty image is legal; the level just holds nothing
    if (width == 0 || height == 0 || depth == 0)
    {
        free(packed);
        freeLevelData(&tex->faces[face].levels[level]);
        tex->num_levels = MAX(tex->num_levels, (GLuint)level + 1);
        tex->faces[face].levels[level].width = width;
        tex->faces[face].levels[level].height = height;
        tex->faces[face].levels[level].depth = depth;
        tex->faces[face].levels[level].complete = false;
        return true;
    }

    pitch = mglFormatBytesPerRow(internalformat, width);

    if (pitch == 0)
    {
        MGL_ERR("MGL Error: %s: no row size for compressed format 0x%x at %dx%dx%d level %d\n",
                __FUNCTION__, internalformat, width, height, depth, level);
        free(packed);
        ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
    }

    rows = height > 0 ? (size_t)height : 1;
    slices = depth > 0 ? (size_t)depth : 1;

    alloc_size = page_size_align(pitch * rows * slices);

    freeLevelData(&tex->faces[face].levels[level]);

    err = vm_allocate((vm_map_t)mach_task_self(), (vm_address_t *)&texture_data, alloc_size, VM_FLAGS_ANYWHERE);

    if (err != 0 || texture_data == 0)
    {
        MGL_ERR("MGL Error: %s: could not allocate %zu bytes for a compressed level\n", __FUNCTION__, alloc_size);
        free(packed);
        ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, false);
    }

    if (data)
        memcpy((void *)texture_data, data, (size_t)imageSize);

    free(packed);

    tex->num_levels = MAX(tex->num_levels, (GLuint)level + 1);
    tex->faces[face].levels[level].width = width;
    tex->faces[face].levels[level].height = height;
    tex->faces[face].levels[level].depth = depth;
    tex->faces[face].levels[level].pitch = pitch;
    tex->faces[face].levels[level].data = texture_data;
    tex->faces[face].levels[level].data_size = alloc_size;
    tex->faces[face].levels[level].complete = true;
    tex->faces[face].levels[level].cpu_newer = true;
    tex->faces[face].levels[level].given_format = 0;

    // A level of a size the chain does not have is legal and makes the
    // texture incomplete (GL 4.6 section 8.17). It is kept, so it reads back,
    // but only in the CPU copy: the Metal texture has the chain's shape.
    noteLevelShape(tex, level);

    tex->dirty_bits |= DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA;
    STATE(dirty_bits) |= DIRTY_TEX;
    noteStorageRemade(ctx, tex);
    keepGPUContents(ctx, tex);

    return true;
}

// Where one image of a compressed level starts: a face of a cube map, a
// layer of an array, the first slice of anything else. A view has no pixels
// of its own: its image n is its original's layer view_min_layer + n, which
// for a cube map original is a face. A layer is one row per row of blocks.
static vm_address_t imageData(const Texture *tex, GLint level, GLuint image)
{
    const Texture *orig = tex->view_of ? tex->view_of : tex;
    GLuint layer = (tex->view_of ? tex->view_min_layer : 0) + image;
    GLuint olevel = (GLuint)level + (tex->view_of ? tex->view_min_level : 0);
    const MGLFormatDesc *desc = mglFormatDesc(orig->internalformat);
    const TextureLevel *l;
    size_t stride;

    if (orig->target == GL_TEXTURE_CUBE_MAP)
        return layer < 6 && orig->faces[layer].levels ? orig->faces[layer].levels[olevel].data : 0;

    l = &orig->faces[0].levels[olevel];

    if (l->data == 0 || desc == NULL || desc->block_h == 0)
        return 0;

    if (orig->target == GL_TEXTURE_1D_ARRAY)
        stride = l->pitch;
    else if (orig->target == GL_TEXTURE_2D_ARRAY || orig->target == GL_TEXTURE_CUBE_MAP_ARRAY)
        stride = l->pitch * (((l->height ? l->height : 1) + desc->block_h - 1) / desc->block_h);
    else
        return layer == 0 ? l->data : 0;

    if ((layer + 1) * stride > l->data_size)
        return 0;

    return l->data + layer * stride;
}

// Where a level's pixels start: for a cube map, those of one face
static vm_address_t levelData(const Texture *tex, GLuint face, GLint level)
{
    return imageData(tex, level, tex->target == GL_TEXTURE_CUBE_MAP ? face : 0);
}

// Patches block rows into a level that already exists.

static bool compressedTexSubLevel(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLsizei imageSize, const void *data)
{
    const MGLFormatDesc *desc;
    TextureLevel *lvl;
    size_t src_pitch, dst_pitch, block_rows, slice_pitch;

    ERROR_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, false);
    ERROR_CHECK_RETURN_VALUE(level >= 0, GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(texLevelDefined(tex, face, level), GL_INVALID_OPERATION, false);

    // the incoming format has to be the one the level was built with
    ERROR_CHECK_RETURN_VALUE(format == tex->internalformat, GL_INVALID_OPERATION, false);

    ERROR_CHECK_RETURN_VALUE(width >= 0 && height >= 0 && depth >= 0, GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(xoffset >= 0 && yoffset >= 0 && zoffset >= 0, GL_INVALID_VALUE, false);

    ERROR_CHECK_RETURN_VALUE((size_t)imageSize == mglFormatImageSize(format, width, height, depth),
                             GL_INVALID_VALUE, false);

    desc = mglFormatDesc(format);
    lvl = &tex->faces[face].levels[level];

    // a partial update has to land on block boundaries, except where it runs
    // to the edge of the level
    if ((xoffset % desc->block_w) || (yoffset % desc->block_h))
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);

    if ((width % desc->block_w) && (xoffset + width != (GLint)lvl->width))
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);

    if ((height % desc->block_h) && (yoffset + height != (GLint)lvl->height))
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);

    ERROR_CHECK_RETURN_VALUE(xoffset + width <= (GLint)lvl->width, GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(yoffset + height <= (GLint)(lvl->height ? lvl->height : 1), GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(zoffset + depth <= (GLint)(lvl->depth ? lvl->depth : 1), GL_INVALID_VALUE, false);

    // a view writes each of its layers into the original's, once the region
    // has been checked against the view's own level and layers
    if (tex->view_of)
    {
        Texture *orig = tex->view_of, shim = *orig;
        bool arrayed = tex->target == GL_TEXTURE_2D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP_ARRAY;
        GLsizei n = arrayed ? (depth > 0 ? depth : 1) : 1;
        size_t slice_bytes = (size_t)imageSize / (size_t)n;

        shim.internalformat = tex->internalformat;

        for (GLsizei z = 0; z < n; z++)
        {
            GLuint layer = tex->view_min_layer +
                           (arrayed ? (GLuint)(zoffset + z) : tex->target == GL_TEXTURE_CUBE_MAP ? face : 0);
            GLuint oface = orig->target == GL_TEXTURE_CUBE_MAP ? layer : 0;
            // the face of a cube map original is already chosen by oface
            GLint oz = orig->target == GL_TEXTURE_2D_ARRAY || orig->target == GL_TEXTURE_CUBE_MAP_ARRAY
                     ? (GLint)layer : orig->target == GL_TEXTURE_CUBE_MAP ? 0 : zoffset;

            if (!compressedTexSubLevel(ctx, &shim, oface, level + (GLint)tex->view_min_level, xoffset, yoffset,
                                       oz, width, height, arrayed ? 1 : depth, format, (GLsizei)slice_bytes,
                                       (const GLubyte *)data + (size_t)z * slice_bytes))
                return false;
        }

        // only a layer that could not go straight into the texture remakes it
        orig->dirty_bits |= shim.dirty_bits & DIRTY_TEXTURE_DATA;
        return true;
    }

    void *packed = NULL;

    data = compressedUnpack(ctx, width, height, depth, data, imageSize, &packed);

    ERROR_CHECK_RETURN_VALUE(data, GL_INVALID_OPERATION, false);

    src_pitch = mglFormatBytesPerRow(format, width);
    dst_pitch = lvl->pitch;
    block_rows = ((size_t)(height > 0 ? height : 1) + desc->block_h - 1) / desc->block_h;
    // a level keeps one row per row of blocks, slices packed one after another
    slice_pitch = dst_pitch * (((lvl->height ? lvl->height : 1) + desc->block_h - 1) / desc->block_h);

    for (size_t z = 0; z < (size_t)(depth > 0 ? depth : 1); z++)
    {
        GLubyte *dst = (GLubyte *)lvl->data
                     + ((size_t)zoffset + z) * slice_pitch
                     + ((size_t)yoffset / desc->block_h) * dst_pitch
                     + ((size_t)xoffset / desc->block_w) * desc->bytes_per_block;

        const GLubyte *src = (const GLubyte *)data + z * src_pitch * block_rows;

        for (size_t row = 0; row < block_rows; row++)
            memcpy(dst + row * dst_pitch, src + row * src_pitch, src_pitch);
    }

    free(packed);

    // a level the chain has no room for lives in the CPU copy only
    if (mglLevelCPUOnly(tex, level))
        return true;

    // straight into the Metal texture where it already exists, after the work
    // already queued; making it again from the CPU copy would lose whatever
    // the GPU copied into the rest of the level
    if (ctx->mtl_funcs.mtlUpdateTexRegion &&
        ctx->mtl_funcs.mtlUpdateTexRegion(ctx, tex, face, (GLuint)level, (size_t)xoffset, (size_t)yoffset,
                                          (size_t)zoffset, (size_t)width, (size_t)height, (size_t)depth))
        return true;

    lvl->cpu_newer = true;
    tex->dirty_bits |= DIRTY_TEXTURE_DATA;
    STATE(dirty_bits) |= DIRTY_TEX;

    return true;
}

void mglCompressedTexImage3D(GLMContext ctx, GLenum target, GLint level, GLenum internalformat, GLsizei width, GLsizei height, GLsizei depth, GLint border, GLsizei imageSize, const void *data)
{
    Texture *tex;

    ERROR_CHECK_RETURN(border == 0, GL_INVALID_VALUE);

    switch(target)
    {
        case GL_TEXTURE_3D:
        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
        case GL_PROXY_TEXTURE_3D:
        case GL_PROXY_TEXTURE_2D_ARRAY:
        case GL_PROXY_TEXTURE_CUBE_MAP_ARRAY:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(checkCompressedFormat(ctx, internalformat), 0);
    ERROR_CHECK_RETURN((target != GL_TEXTURE_3D && target != GL_PROXY_TEXTURE_3D) ||
                       formatAllowedIn3D(internalformat), GL_INVALID_OPERATION);

    {
        bool is3d = target == GL_TEXTURE_3D || target == GL_PROXY_TEXTURE_3D;
        GLuint most = is3d ? STATE_VAR(max_3d_texture_size) : STATE_VAR(max_texture_size);
        GLuint most_depth = is3d ? most : STATE_VAR(max_array_texture_layers);

        ERROR_CHECK_RETURN(level >= 0 && level <= (GLint)ilog2(most), GL_INVALID_VALUE);
        ERROR_CHECK_RETURN(width >= 0 && height >= 0 && depth >= 0, GL_INVALID_VALUE);
        ERROR_CHECK_RETURN((GLuint)width <= most && (GLuint)height <= most && (GLuint)depth <= most_depth,
                           GL_INVALID_VALUE);
    }
    ERROR_CHECK_RETURN(imageSize >= 0, GL_INVALID_VALUE);

    if (mglProxyBase(target))
    {
        mglProxyImage(ctx, target, level, 1, internalformat, 0, 0, width, height, depth);
        return;
    }

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    compressedTexLevel(ctx, tex, 0, level, internalformat, width, height, depth, imageSize, data);
}

void mglCompressedTexImage2D(GLMContext ctx, GLenum target, GLint level, GLenum internalformat, GLsizei width, GLsizei height, GLint border, GLsizei imageSize, const void *data)
{
    Texture *tex;
    GLuint face;

    ERROR_CHECK_RETURN(border == 0, GL_INVALID_VALUE);

    face = 0;

    switch(target)
    {
        case GL_TEXTURE_2D:
        case GL_TEXTURE_1D_ARRAY:
        case GL_PROXY_TEXTURE_2D:
        case GL_PROXY_TEXTURE_1D_ARRAY:
        case GL_PROXY_TEXTURE_CUBE_MAP:
            break;

        case GL_TEXTURE_CUBE_MAP_POSITIVE_X:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_X:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Y:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Y:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Z:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Z:
            face = target - GL_TEXTURE_CUBE_MAP_POSITIVE_X;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(checkCompressedFormat(ctx, internalformat), 0);

    ERROR_CHECK_RETURN(level >= 0 && level <= (GLint)ilog2(STATE_VAR(max_texture_size)), GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(width >= 0 && height >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN((GLuint)width <= STATE_VAR(max_texture_size) && (GLuint)height <= STATE_VAR(max_texture_size),
                       GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(!(target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z) ||
                       width == height, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(imageSize >= 0, GL_INVALID_VALUE);

    if (mglProxyBase(target))
    {
        mglProxyImage(ctx, target, level, 1, internalformat, 0, 0, width, height, 1);
        return;
    }

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    compressedTexLevel(ctx, tex, face, level, internalformat, width, height, 1, imageSize, data);
}

void mglCompressedTexImage1D(GLMContext ctx, GLenum target, GLint level, GLenum internalformat, GLsizei width, GLint border, GLsizei imageSize, const void *data)
{
    ERROR_CHECK_RETURN(border == 0, GL_INVALID_VALUE);

    switch(target)
    {
        case GL_TEXTURE_1D:
        case GL_PROXY_TEXTURE_1D:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    // every compressed format MGL knows has a block taller than one texel,
    // so a 1D compressed image can never be laid out
    MGL_ERR("MGL Error: glCompressedTexImage1D: no compressed format Metal supports has a 1D layout\n");

    ERROR_RETURN(GL_INVALID_ENUM);
}

void mglCompressedTexSubImage3D(GLMContext ctx, GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLsizei imageSize, const void *data)
{
    Texture *tex;

    switch(target)
    {
        case GL_TEXTURE_3D:
        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(checkCompressedFormat(ctx, format), 0);
    ERROR_CHECK_RETURN(level >= 0 && level <= (GLint)ilog2(STATE_VAR(max_texture_size)), GL_INVALID_VALUE);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    compressedTexSubLevel(ctx, tex, 0, level, xoffset, yoffset, zoffset, width, height, depth, format, imageSize, data);
}

void mglCompressedTexSubImage2D(GLMContext ctx, GLenum target, GLint level, GLint xoffset, GLint yoffset, GLsizei width, GLsizei height, GLenum format, GLsizei imageSize, const void *data)
{
    Texture *tex;
    GLuint face;

    face = 0;

    switch(target)
    {
        case GL_TEXTURE_2D:
        case GL_TEXTURE_1D_ARRAY:
            break;

        case GL_TEXTURE_CUBE_MAP_POSITIVE_X:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_X:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Y:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Y:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Z:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Z:
            face = target - GL_TEXTURE_CUBE_MAP_POSITIVE_X;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(checkCompressedFormat(ctx, format), 0);
    ERROR_CHECK_RETURN(level >= 0 && level <= (GLint)ilog2(STATE_VAR(max_texture_size)), GL_INVALID_VALUE);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    compressedTexSubLevel(ctx, tex, face, level, xoffset, yoffset, 0, width, height, 1, format, imageSize, data);
}

void mglCompressedTexSubImage1D(GLMContext ctx, GLenum target, GLint level, GLint xoffset, GLsizei width, GLenum format, GLsizei imageSize, const void *data)
{
    switch(target)
    {
        case GL_TEXTURE_1D:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    MGL_ERR("MGL Error: glCompressedTexSubImage1D: no compressed format Metal supports has a 1D layout\n");

    ERROR_RETURN(GL_INVALID_ENUM);
}

#pragma mark copy tex

// Everything a framebuffer copy writes into has to exist first.
GLenum mglCheckFramebufferStatus(GLMContext ctx, GLenum target);
GLsizei mglFramebufferSamples(Framebuffer *fbo);

// The read framebuffer has what a copy into this kind of format reads.
// GL 4.6 8.6, read to the letter, rejects read buffer NONE for every format.
// MGL follows Mesa's _mesa_source_buffer_exists instead, as the desktop
// drivers do: the copy is defined as a ReadPixels, and a ReadPixels of
// DEPTH_COMPONENT or STENCIL_INDEX ignores the read buffer (18.2). So a colour
// copy needs a read buffer, not NONE; a depth or stencil copy needs the depth
// or stencil buffer, whatever the read buffer is.
static bool copySourceExists(GLMContext ctx, MGLFormatKind kind)
{
    Framebuffer *rfb = ctx->state.readbuffer;
    bool need_d = kind == MGL_FMT_DEPTH || kind == MGL_FMT_DEPTH_STENCIL;
    bool need_s = kind == MGL_FMT_STENCIL || kind == MGL_FMT_DEPTH_STENCIL;

    if (!need_d && !need_s)
        return (rfb ? rfb->read_buffer : STATE(default_read_buffer)) != GL_NONE;

    if (rfb)
        return (!need_d || rfb->depth.texture) && (!need_s || rfb->stencil.texture);

    return (!need_d || ctx->depth_format.mtl_pixel_format) && (!need_s || ctx->stencil_format.mtl_pixel_format);
}

// zoffset is the layer of an array, the slice of a 3D texture, or for a cube
// map the face its target named
static bool copyTexSubImage(GLMContext ctx, Texture *tex, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLint x, GLint y, GLsizei width, GLsizei height)
{
    TextureLevel *lvl;
    GLuint face = tex && tex->target == GL_TEXTURE_CUBE_MAP ? (GLuint)zoffset : 0;

    ERROR_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, false);
    ERROR_CHECK_RETURN_VALUE(level >= 0 && level <= maxLevelFor(ctx, tex->target), GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(width >= 0 && height >= 0, GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(xoffset >= 0 && yoffset >= 0 && zoffset >= 0, GL_INVALID_VALUE, false);

    // there has to be a complete framebuffer to read from, of single samples
    ERROR_CHECK_RETURN_VALUE(mglCheckFramebufferStatus(ctx, GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
                             GL_INVALID_FRAMEBUFFER_OPERATION, false);
    ERROR_CHECK_RETURN_VALUE(mglFramebufferSamples(ctx->state.readbuffer) <= 1, GL_INVALID_OPERATION, false);
    ERROR_CHECK_RETURN_VALUE(copySourceExists(ctx, mglFormatDesc(tex->internalformat)->kind), GL_INVALID_OPERATION, false);

    ERROR_CHECK_RETURN_VALUE(face < 6 && texLevelDefined(tex, face, level), GL_INVALID_OPERATION, false);

    lvl = &tex->faces[face].levels[level];

    ERROR_CHECK_RETURN_VALUE(xoffset + width <= (GLint)lvl->width, GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(yoffset + height <= (GLint)(lvl->height ? lvl->height : 1), GL_INVALID_VALUE, false);

    if (tex->target == GL_TEXTURE_3D)
        ERROR_CHECK_RETURN_VALUE(zoffset < (GLint)(lvl->depth ? lvl->depth : 1), GL_INVALID_VALUE, false);
    else if (tex->target == GL_TEXTURE_2D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP_ARRAY)
        ERROR_CHECK_RETURN_VALUE(zoffset < (GLint)(tex->depth ? tex->depth : 1), GL_INVALID_VALUE, false);

    ctx->mtl_funcs.mtlCopyTexSubImage(ctx, tex, level, xoffset, yoffset, zoffset, x, y, width, height);

    return true;
}

// glCopyTexImage defines the level as well as filling it, so it needs a
// client format to size the storage with. The format table names one.
static bool copyTexImageLevel(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLenum internalformat, GLsizei width, GLsizei height)
{
    const MGLFormatDesc *desc;

    ERROR_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, false);

    desc = mglFormatDesc(mglFormatSizedForBase(internalformat));

    ERROR_CHECK_RETURN_VALUE(desc->gl_format, GL_INVALID_ENUM, false);
    ERROR_CHECK_RETURN_VALUE(desc->kind != MGL_FMT_COMPRESSED, GL_INVALID_OPERATION, false);

    // a colour copy needs a read buffer, a depth or stencil one that image
    // in the framebuffer it reads, and a depth-stencil one both
    ERROR_CHECK_RETURN_VALUE(copySourceExists(ctx, desc->kind), GL_INVALID_OPERATION, false);
    ERROR_CHECK_RETURN_VALUE(checkInternalFormatForMetal(ctx, internalformat), GL_INVALID_OPERATION, false);

    // an empty level, sized and formatted, for the blit to land in
    if (createTextureLevel(ctx, tex, face, level, false, internalformat,
                           width, height, 1,
                           desc->upload_format, desc->upload_type, NULL, false) == false)
        return false;

    return true;
}

void mglCopyTexImage1D(GLMContext ctx, GLenum target, GLint level, GLenum internalformat, GLint x, GLint y, GLsizei width, GLint border)
{
#ifdef MGL_COMPAT_CONTEXTS
    internalformat = legacyComponents(ctx, internalformat);
#endif

    Texture *tex;

    switch(target)
    {
        case GL_TEXTURE_1D:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(border == 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(level >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(width >= 0, GL_INVALID_VALUE);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    if (copyTexImageLevel(ctx, tex, 0, level, internalformat, width, 1) == false)
        return;

    copyTexSubImage(ctx, tex, level, 0, 0, 0, x, y, width, 1);
}

void mglCopyTexImage2D(GLMContext ctx, GLenum target, GLint level, GLenum internalformat, GLint x, GLint y, GLsizei width, GLsizei height, GLint border)
{
#ifdef MGL_COMPAT_CONTEXTS
    internalformat = legacyComponents(ctx, internalformat);
#endif

    Texture *tex;
    GLuint face;

    face = 0;

    switch(target)
    {
        case GL_TEXTURE_2D:
        case GL_TEXTURE_1D_ARRAY:
        case GL_TEXTURE_RECTANGLE:
            break;

        case GL_TEXTURE_CUBE_MAP_POSITIVE_X:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_X:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Y:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Y:
        case GL_TEXTURE_CUBE_MAP_POSITIVE_Z:
        case GL_TEXTURE_CUBE_MAP_NEGATIVE_Z:
            face = target - GL_TEXTURE_CUBE_MAP_POSITIVE_X;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    ERROR_CHECK_RETURN(border == 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(level >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(width >= 0 && height >= 0, GL_INVALID_VALUE);
    if (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z)
        ERROR_CHECK_RETURN(width == height, GL_INVALID_VALUE);
    {
        GLuint most = target == GL_TEXTURE_2D || target == GL_TEXTURE_1D_ARRAY ? STATE_VAR(max_texture_size) :
                      target == GL_TEXTURE_RECTANGLE ? STATE_VAR(max_rectangle_texture_size) :
                      STATE_VAR(max_cube_map_texture_size);

        GLuint most_high = target == GL_TEXTURE_1D_ARRAY ? STATE_VAR(max_array_texture_layers) : most >> level;

        ERROR_CHECK_RETURN(level <= (GLint)ilog2(most) && (GLuint)width <= most >> level &&
                           (GLuint)height <= most_high, GL_INVALID_VALUE);
    }

    ERROR_CHECK_RETURN(internalformat != 0 && mglFormatDesc(internalformat)->gl_format != 0, GL_INVALID_ENUM);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    if (copyTexImageLevel(ctx, tex, face, level, internalformat, width, height) == false)
        return;

    copyTexSubImage(ctx, tex, level, 0, 0, face, x, y, width, height);
}

void mglCopyTexSubImage1D(GLMContext ctx, GLenum target, GLint level, GLint xoffset, GLint x, GLint y, GLsizei width)
{
    Texture *tex;

    switch(target)
    {
        case GL_TEXTURE_1D:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    copyTexSubImage(ctx, tex, level, xoffset, 0, 0, x, y, width, 1);
}

void mglCopyTexSubImage2D(GLMContext ctx, GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint x, GLint y, GLsizei width, GLsizei height)
{
    Texture *tex;

    switch(normalizeTextureTarget(target))
    {
        case GL_TEXTURE_2D:
        case GL_TEXTURE_1D_ARRAY:
        case GL_TEXTURE_RECTANGLE:
        case GL_TEXTURE_CUBE_MAP:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    GLint face = (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z)
               ? (GLint)(target - GL_TEXTURE_CUBE_MAP_POSITIVE_X) : 0;

    copyTexSubImage(ctx, tex, level, xoffset, yoffset, face, x, y, width, height);
}

void mglCopyTexSubImage3D(GLMContext ctx, GLenum target, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLint x, GLint y, GLsizei width, GLsizei height)
{
    Texture *tex;

    switch(target)
    {
        case GL_TEXTURE_3D:
        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);


    copyTexSubImage(ctx, tex, level, xoffset, yoffset, zoffset, x, y, width, height);
}

void mglCopyTextureSubImage1D(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLint x, GLint y, GLsizei width)
{
    Texture *tex;

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(tex->target == GL_TEXTURE_1D, GL_INVALID_OPERATION);

    copyTexSubImage(ctx, tex, level, xoffset, 0, 0, x, y, width, 1);
}

void mglCopyTextureSubImage2D(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLint x, GLint y, GLsizei width, GLsizei height)
{
    Texture *tex;

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(tex->target == GL_TEXTURE_2D || tex->target == GL_TEXTURE_1D_ARRAY ||
                       tex->target == GL_TEXTURE_RECTANGLE, GL_INVALID_OPERATION);

    copyTexSubImage(ctx, tex, level, xoffset, yoffset, 0, x, y, width, height);
}

void mglCopyTextureSubImage3D(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLint x, GLint y, GLsizei width, GLsizei height)
{
    Texture *tex;

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    // a cube map's faces count as its layers here
    ERROR_CHECK_RETURN(tex->target == GL_TEXTURE_3D || tex->target == GL_TEXTURE_2D_ARRAY ||
                       tex->target == GL_TEXTURE_CUBE_MAP_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP,
                       GL_INVALID_OPERATION);

    copyTexSubImage(ctx, tex, level, xoffset, yoffset, zoffset, x, y, width, height);
}

#pragma mark get tex image

// Readback works off the level's own size, and a level that was never
// defined has nothing to hand back.
// GL 4.6 section 8.11.4: the client format has to agree with the texture's
// base internal format on the two things Metal cannot reinterpret -- whether
// the values are integers, and whether they are depth or stencil.
bool mglClientFormatIsInteger(GLenum format)
{
    switch (format)
    {
        case GL_RED_INTEGER:
        case GL_GREEN_INTEGER:
        case GL_BLUE_INTEGER:
        case GL_RG_INTEGER:
        case GL_RGB_INTEGER:
        case GL_RGBA_INTEGER:
        case GL_BGR_INTEGER:
        case GL_BGRA_INTEGER:
            return true;
    }

    return false;
}

bool mglReadbackFormatAgrees(GLenum internalformat, GLenum format)
{
    uint8_t kind = mglFormatKind(internalformat);
    bool want_int = (kind == MGL_FMT_COLOR_INT || kind == MGL_FMT_COLOR_UINT);
    bool is_depth = (kind == MGL_FMT_DEPTH || kind == MGL_FMT_DEPTH_STENCIL);
    bool is_stencil = (kind == MGL_FMT_STENCIL || kind == MGL_FMT_DEPTH_STENCIL);

    switch (format)
    {
        case GL_DEPTH_COMPONENT:  return is_depth;
        case GL_STENCIL_INDEX:    return is_stencil;
        case GL_DEPTH_STENCIL:    return kind == MGL_FMT_DEPTH_STENCIL;
    }

    if (is_depth || is_stencil)
        return false;

    return mglClientFormatIsInteger(format) == want_int;
}

// face picks one face of a cube map; -1 reads all of them, one after another
// the formats and types glGetTexImage takes at all, GL 4.6 tables 8.3 and 8.5
static bool readFormatEnum(GLenum f)
{
    switch (f)
    {
        case GL_STENCIL_INDEX: case GL_DEPTH_COMPONENT: case GL_DEPTH_STENCIL:
        case GL_RED: case GL_GREEN: case GL_BLUE: case GL_RG: case GL_RGB: case GL_RGBA:
        case GL_BGR: case GL_BGRA: case GL_RED_INTEGER: case GL_GREEN_INTEGER: case GL_BLUE_INTEGER:
        case GL_RG_INTEGER: case GL_RGB_INTEGER: case GL_RGBA_INTEGER: case GL_BGR_INTEGER:
        case GL_BGRA_INTEGER:
            return true;
    }

    return false;
}

static bool readTypeEnum(GLenum t)
{
    switch (t)
    {
        case GL_UNSIGNED_BYTE: case GL_BYTE: case GL_UNSIGNED_SHORT: case GL_SHORT:
        case GL_UNSIGNED_INT: case GL_INT: case GL_HALF_FLOAT: case GL_FLOAT:
        case GL_UNSIGNED_BYTE_3_3_2: case GL_UNSIGNED_BYTE_2_3_3_REV:
        case GL_UNSIGNED_SHORT_5_6_5: case GL_UNSIGNED_SHORT_5_6_5_REV:
        case GL_UNSIGNED_SHORT_4_4_4_4: case GL_UNSIGNED_SHORT_4_4_4_4_REV:
        case GL_UNSIGNED_SHORT_5_5_5_1: case GL_UNSIGNED_SHORT_1_5_5_5_REV:
        case GL_UNSIGNED_INT_8_8_8_8: case GL_UNSIGNED_INT_8_8_8_8_REV:
        case GL_UNSIGNED_INT_10_10_10_2: case GL_UNSIGNED_INT_2_10_10_10_REV:
        case GL_UNSIGNED_INT_24_8: case GL_UNSIGNED_INT_10F_11F_11F_REV:
        case GL_UNSIGNED_INT_5_9_9_9_REV: case GL_FLOAT_32_UNSIGNED_INT_24_8_REV:
            return true;
    }

    return false;
}

static bool getTexImageLevel(GLMContext ctx, Texture *tex, GLint level, GLint face, GLenum format, GLenum type, GLsizei bufSize, GLboolean check_size, void *pixels)
{
    TextureLevel *lvl;
    size_t pixel_size, bytes_per_row;

    // With a pixel pack buffer bound, the pointer is an offset into it, and a
    // NULL pointer means offset zero rather than an error.
    if (STATE(buffers[_PIXEL_PACK_BUFFER]))
    {
        Buffer *pbo = STATE(buffers[_PIXEL_PACK_BUFFER]);
        mglBufferFinishReads(ctx, pbo);
        uintptr_t offset = (uintptr_t)pixels;

        // a persistent map may stay while the buffer is used (GL 4.6 section 6.3.2)
        ERROR_CHECK_RETURN_VALUE(pbo->mapped == GL_FALSE || (pbo->access_flags & GL_MAP_PERSISTENT_BIT),
                                 GL_INVALID_OPERATION, false);
        ERROR_CHECK_RETURN_VALUE(pbo->data.buffer_data, GL_INVALID_OPERATION, false);
        ERROR_CHECK_RETURN_VALUE(offset <= (uintptr_t)pbo->size, GL_INVALID_OPERATION, false);

        pixels = (void *)((uint8_t *)(uintptr_t)pbo->data.buffer_data + offset);
    }

    ERROR_CHECK_RETURN_VALUE(pixels, GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, false);
    ERROR_CHECK_RETURN_VALUE(level >= 0, GL_INVALID_VALUE, false);

    // a view has no levels of its own; its level is one of the original's
    Texture *store = tex->view_of ? tex->view_of : tex;
    GLint slevel = level + (tex->view_of ? (GLint)tex->view_min_level : 0);

    ERROR_CHECK_RETURN_VALUE((GLuint)slevel < store->mipmap_levels, GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(texLevelDefined(store, 0, slevel), GL_INVALID_OPERATION, false);

    // GL reads a compressed texture back as plain pixels; RGTC is unpacked on
    // the CPU and the rest by a shader (readCompressed in MGLRenderer.m)

    // a bad enum first, then a pair that does not go together
#ifdef MGL_COMPAT_CONTEXTS
    // a compatibility context also reads back the old one- and two-channel formats
    bool legacy = ctx->compat && (format == GL_LUMINANCE || format == GL_LUMINANCE_ALPHA || format == GL_ALPHA);
#else
    bool legacy = false;
#endif

    ERROR_CHECK_RETURN_VALUE((readFormatEnum(format) || legacy) && readTypeEnum(type), GL_INVALID_ENUM, false);

    ERROR_CHECK_RETURN_VALUE(mglReadbackFormatAgrees(tex->internalformat, format),
                             GL_INVALID_OPERATION, false);

    ERROR_CHECK_RETURN_VALUE(mglFormatTypeAgrees(format, type), GL_INVALID_OPERATION, false);

    pixel_size = sizeForFormatType(format, type);

    ERROR_CHECK_RETURN_VALUE(pixel_size, GL_INVALID_OPERATION, false);

    lvl = &store->faces[0].levels[slevel];

    GLsizei width = lvl->width ? (GLsizei)lvl->width : 1;
    GLsizei height = lvl->height ? (GLsizei)lvl->height : 1;
    GLsizei depth = lvl->depth ? (GLsizei)lvl->depth : 1;

    GLsizei first = 0;

    // an array keeps the same number of layers at every level
    if (tex->target == GL_TEXTURE_2D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP_ARRAY)
        depth = tex->depth ? (GLsizei)tex->depth : 1;
    else if (tex->target == GL_TEXTURE_CUBE_MAP)
    {
        first = face >= 0 ? face : 0;
        depth = face >= 0 ? 1 : 6;
    }
    else if (tex->target == GL_TEXTURE_1D_ARRAY)
    {
        // GL puts the layer count in height here, and one layer is one row
        depth = tex->height ? (GLsizei)tex->height : 1;
        height = 1;
    }

    // GetTexImage honours the pack modes exactly like ReadPixels does
    bytes_per_row = mglPixelStoreRowPitch(&ctx->state.pack, width, pixel_size);

    // SKIP_IMAGES only counts for a target that holds more than one image
    if (tex->target == GL_TEXTURE_3D || tex->target == GL_TEXTURE_2D_ARRAY ||
        tex->target == GL_TEXTURE_1D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP_ARRAY)
        pixels = (GLubyte *)pixels + mglPixelStoreSkipBytes(&ctx->state.pack, height, pixel_size, bytes_per_row);
    else
        pixels = (GLubyte *)pixels + mglPixelStoreSkipBytes2D(&ctx->state.pack, pixel_size, bytes_per_row);

    if (check_size)
    {
        ERROR_CHECK_RETURN_VALUE(bufSize >= 0, GL_INVALID_VALUE, false);
        ERROR_CHECK_RETURN_VALUE(bytes_per_row * height * depth <= (size_t)bufSize, GL_INVALID_OPERATION, false);
    }

    Buffer *pack = STATE(buffers[_PIXEL_PACK_BUFFER]);
    uintptr_t pack_used = 0;

    // and it still has to fit in what is left of the pack buffer
    if (STATE(buffers[_PIXEL_PACK_BUFFER]))
    {
        Buffer *pbo = STATE(buffers[_PIXEL_PACK_BUFFER]);
        mglBufferFinishReads(ctx, pbo);
        uintptr_t used = (uintptr_t)pixels - (uintptr_t)pbo->data.buffer_data;
        pack_used = used;

        ERROR_CHECK_RETURN_VALUE(used + bytes_per_row * height * depth <= (size_t)pbo->size,
                                 GL_INVALID_OPERATION, false);

        // a type wider than a byte has to land on its own size
        size_t align = sizeForFormatType(GL_RED, type);

        ERROR_CHECK_RETURN_VALUE(align == 0 || (used % align) == 0, GL_INVALID_OPERATION, false);
    }

    // An array or 3D level is more than one image, and GL wants them back to
    // back. Reading only slice zero left the rest of the caller's buffer
    // holding whatever was already in it.
    size_t image_bytes = bytes_per_row * (size_t)height;

    if (ctx->state.pack.image_height > 0)
        image_bytes = bytes_per_row * (size_t)ctx->state.pack.image_height;

    // An RGTC level is unpacked from MGL's own copy: the Metal texture holds
    // blocks, and a blit would hand back blocks too. Other compressed formats
    // are decoded by mtlGetTexImage.
    GLuint channels = 0;
    GLboolean is_signed = GL_FALSE;

    if (mglFormatIsRGTC(tex->internalformat, &channels, &is_signed))
    {
        MGLNativeFormat nf = mglRGTCNativeFormat(tex->internalformat);
        size_t plain_pitch;
        GLubyte *plain;
        bool ok;

        plain_pitch = (size_t)width * channels;
        plain = (GLubyte *)calloc(plain_pitch ? plain_pitch : 1, (size_t)(height ? height : 1));

        ERROR_CHECK_RETURN_VALUE(plain, GL_OUT_OF_MEMORY, false);

        // the decode writes straight into the pack buffer: nothing recorded
        // may still read or write those bytes
        if (pack)
        {
            mglBufferPrepareCPUWrite(ctx, pack, (size_t)pack_used,
                                     (size_t)pack_used + bytes_per_row * (size_t)height);
            pixels = (GLubyte *)(uintptr_t)pack->data.buffer_data + pack_used;
        }

        ok = mglDecompressRGTC((const void *)levelData(tex, 0, level), tex->internalformat,
                               width, height, plain, plain_pitch) == GL_TRUE;

        if (ok)
            ok = mglConvertPixels(plain, plain_pitch, nf, pixels, (GLuint)bytes_per_row,
                                  format, type, width, height, GL_FALSE) == GL_TRUE;

        free(plain);

        ERROR_CHECK_RETURN_VALUE(ok, GL_INVALID_OPERATION, false);

        if (ctx->state.pack.swap_bytes)
            mglSwapPixelBytes(pixels, (GLuint)bytes_per_row, format, type, width, height);

        if (pack)
            mglBufferCPUWrote(ctx, pack);

        return true;
    }

    for (GLsizei slice = 0; slice < depth; slice++)
    {
        // mtlGetTexImage realises the Metal texture itself, uploading whatever
        // the CPU side holds, so an image that never reached the GPU still reads back
        ctx->mtl_funcs.mtlGetTexImage(ctx, tex, (GLubyte *)pixels + (size_t)slice * image_bytes,
                                      (GLuint)bytes_per_row, format, type,
                                      0, 0, width, height, level, (GLuint)(first + slice));

        if (ctx->state.pack.swap_bytes)
            mglSwapPixelBytes((GLubyte *)pixels + (size_t)slice * image_bytes,
                              bytes_per_row, format, type, width, height);
    }

    // mtlGetTexImage waited for all earlier work; caches keyed on the
    // contents still have to see the new bytes
    if (pack)
        mglBufferCPUWrote(ctx, pack);

    return true;
}

// The bound texture, without getTex's habit of inventing one.
static Texture *boundTexture(GLMContext ctx, GLenum target)
{
    GLuint index;

    index = textureIndexFromTarget(ctx, target);

    ERROR_CHECK_RETURN_VALUE(index != _MAX_TEXTURE_TYPES, GL_INVALID_ENUM, NULL);

    return currentTexture(ctx, index);
}

void mglGetTexImage(GLMContext ctx, GLenum target, GLint level, GLenum format, GLenum type, void *pixels)
{
    Texture *tex;

    tex = boundTexture(ctx, target);

    if (tex == NULL)
    {
        // target itself was fine; there is just nothing bound to read
        if (textureIndexFromTarget(ctx, target) != _MAX_TEXTURE_TYPES)
        {
            MGL_ERR("MGL Error: glGetTexImage: no texture bound to target 0x%x\n", target);
            ERROR_RETURN(GL_INVALID_OPERATION);
        }

        return;
    }

    GLint face = (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z)
               ? (GLint)(target - GL_TEXTURE_CUBE_MAP_POSITIVE_X) : -1;

    getTexImageLevel(ctx, tex, level, face, format, type, 0, GL_FALSE, pixels);
}

void mglGetTextureImage(GLMContext ctx, GLuint texture, GLint level, GLenum format, GLenum type, GLsizei bufSize, void *pixels)
{
    Texture *tex;

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    // a buffer texture has no levels or parameters for this to reach
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_BUFFER, GL_INVALID_OPERATION);

    // a rectangle has no levels past the first
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_RECTANGLE || level == 0, GL_INVALID_VALUE);

    // nor can a multisample image be read back a texel at a time
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_2D_MULTISAMPLE &&
                       tex->target != GL_TEXTURE_2D_MULTISAMPLE_ARRAY, GL_INVALID_OPERATION);

    // a whole cube comes back only when its six faces make one
    if (tex->target == GL_TEXTURE_CUBE_MAP && level >= 0 && texLevelDefined(tex, 0, level))
    {
        TextureLevel *first = &tex->faces[0].levels[level];

        for (int f = 1; f < 6; f++)
        {
            ERROR_CHECK_RETURN(texLevelDefined(tex, f, level), GL_INVALID_OPERATION);

            TextureLevel *l = &tex->faces[f].levels[level];

            ERROR_CHECK_RETURN(l->width == first->width && l->height == first->height &&
                               l->mtl_format == first->mtl_format, GL_INVALID_OPERATION);
        }
    }

    getTexImageLevel(ctx, tex, level, -1, format, type, bufSize, GL_TRUE, pixels);
}

// Where a sub-image read may reach, GL 4.6 section 8.11.4: a 1D image has
// one row and one slice, a 2D one a single slice, and nothing reads past
// the level's edges
static GLenum subImageRegionError(Texture *tex, GLint level, GLint xoffset, GLint yoffset, GLint zoffset,
                                  GLsizei width, GLsizei height, GLsizei depth)
{
    TextureLevel *lvl = &tex->faces[0].levels[level];
    GLint lw = lvl->width ? (GLint)lvl->width : 1;
    GLint lh = lvl->height ? (GLint)lvl->height : 1;
    GLint ld = 1;

    if (width < 0 || height < 0 || depth < 0 || xoffset < 0 || yoffset < 0 || zoffset < 0)
        return GL_INVALID_VALUE;

    switch (tex->target)
    {
        case GL_TEXTURE_1D:
            if (yoffset != 0 || height != 1)
                return GL_INVALID_VALUE;
            // fall through
        case GL_TEXTURE_1D_ARRAY:
        case GL_TEXTURE_2D:
        case GL_TEXTURE_RECTANGLE:
            if (zoffset != 0 || depth != 1)
                return GL_INVALID_VALUE;
            break;

        case GL_TEXTURE_3D:
            ld = lvl->depth ? (GLint)lvl->depth : 1;
            break;

        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            ld = tex->depth ? (GLint)tex->depth : 1;
            break;

        case GL_TEXTURE_CUBE_MAP:
            ld = 6;
            break;
    }

    if ((GLint64)xoffset + width > lw || (GLint64)yoffset + height > lh || (GLint64)zoffset + depth > ld)
        return GL_INVALID_VALUE;

    return GL_NO_ERROR;
}

void mglGetTextureSubImage(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLenum type, GLsizei bufSize, void *pixels)
{
    Texture *tex;
    size_t pixel_size, bytes_per_row;

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    // a buffer texture has no levels or parameters for this to reach
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_BUFFER, GL_INVALID_OPERATION);
    // with a pack buffer bound the pointer is an offset, and NULL is offset zero
    ERROR_CHECK_RETURN(pixels || STATE(buffers[_PIXEL_PACK_BUFFER]), GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(level >= 0, GL_INVALID_VALUE);
    // nor can a multisample image be read back a texel at a time
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_2D_MULTISAMPLE &&
                       tex->target != GL_TEXTURE_2D_MULTISAMPLE_ARRAY, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(texLevelDefined(tex, 0, level), GL_INVALID_OPERATION);

    GLenum region = subImageRegionError(tex, level, xoffset, yoffset, zoffset, width, height, depth);

    ERROR_CHECK_RETURN(region == GL_NO_ERROR, region);

    pixel_size = sizeForFormatType(format, type);

    ERROR_CHECK_RETURN(pixel_size, GL_INVALID_ENUM);

    bytes_per_row = mglPixelStoreRowPitch(&ctx->state.pack, width, pixel_size);

    // a 1D array's layers are its rows, one image each
    bool rows_are_layers = tex->target == GL_TEXTURE_1D_ARRAY;
    GLsizei images = rows_are_layers ? height : depth;
    GLsizei rows = rows_are_layers ? 1 : height;
    size_t image_bytes = bytes_per_row * (size_t)(rows ? rows : 1);

    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);

    // with a pack buffer bound the pointer is an offset into it
    if (STATE(buffers[_PIXEL_PACK_BUFFER]))
    {
        Buffer *pbo = STATE(buffers[_PIXEL_PACK_BUFFER]);
        mglBufferFinishReads(ctx, pbo);
        uintptr_t offset = (uintptr_t)pixels;

        // a persistent map may stay while the buffer is used (GL 4.6 section 6.3.2)
        ERROR_CHECK_RETURN(pbo->mapped == GL_FALSE || (pbo->access_flags & GL_MAP_PERSISTENT_BIT), GL_INVALID_OPERATION);
        ERROR_CHECK_RETURN(pbo->data.buffer_data, GL_INVALID_OPERATION);
        ERROR_CHECK_RETURN(offset + image_bytes * (size_t)images <= (uintptr_t)pbo->size, GL_INVALID_OPERATION);

        pixels = (void *)((uint8_t *)(uintptr_t)pbo->data.buffer_data + offset);
    }
    else
    {
        ERROR_CHECK_RETURN(image_bytes * (size_t)images <= (size_t)bufSize, GL_INVALID_OPERATION);
    }

    if (width == 0 || height == 0 || depth == 0)
        return;

    for (GLsizei i = 0; i < images; i++)
    {
        GLint slice = rows_are_layers ? yoffset + i : zoffset + i;

        ctx->mtl_funcs.mtlGetTexImage(ctx, tex, (uint8_t *)pixels + (size_t)i * image_bytes, (GLuint)bytes_per_row,
                                      format, type, xoffset, rows_are_layers ? 0 : yoffset, width, rows,
                                      level, (GLuint)slice);
    }

    if (STATE(buffers[_PIXEL_PACK_BUFFER]))
        mglBufferCPUWrote(ctx, STATE(buffers[_PIXEL_PACK_BUFFER]));
}

// Hands back the stored blocks of a compressed level.
//
// A texture that is not compressed, or not there at all, is left alone rather
// than raised as GL_INVALID_OPERATION: texture_query.compressed_texture_stubs
// pins that behaviour, and this is the one spot where the suite and the spec
// disagree.
//
// face picks one face of a cube map; -1 asks for all six, as the DSA call does.
static void getCompressedTexImage(GLMContext ctx, Texture *tex, GLint face, GLint level, GLsizei bufSize, GLboolean check_size, void *pixels)
{
    TextureLevel *lvl;
    size_t image_size;
    Buffer *pbo = STATE(buffers[_PIXEL_PACK_BUFFER]);
    uintptr_t pbo_offset = 0;

    if (pbo)
        mglBufferFinishReads(ctx, pbo);

    // with a pack buffer bound the pointer is an offset into it, not memory
    if (pbo)
    {
        pbo_offset = (uintptr_t)pixels;

        // a persistent map may stay while the buffer is used (GL 4.6 section 6.3.2)
        ERROR_CHECK_RETURN(pbo->mapped == GL_FALSE || (pbo->access_flags & GL_MAP_PERSISTENT_BIT), GL_INVALID_OPERATION);
        ERROR_CHECK_RETURN(pbo->data.buffer_data, GL_INVALID_OPERATION);
        ERROR_CHECK_RETURN(pbo_offset <= (uintptr_t)pbo->size, GL_INVALID_OPERATION);

        pixels = (void *)((uint8_t *)(uintptr_t)pbo->data.buffer_data + pbo_offset);
    }

    // a level no texture can have is a bad value; one this texture lacks is not
    ERROR_CHECK_RETURN(level >= 0 && level <= (GLint)ilog2(STATE_VAR(max_texture_size)), GL_INVALID_VALUE);

    if (tex == NULL || pixels == NULL || texLevelDefined(tex, face > 0 ? (GLuint)face : 0, level) == false)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    if (mglFormatIsCompressed(tex->internalformat) == false)
    {
        MGL_ERR("MGL Warning: glGetCompressedTexImage: texture %u holds 0x%x, which is not compressed\n",
                tex->name, tex->internalformat);
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    lvl = &tex->faces[face > 0 ? face : 0].levels[level];

    bool cube = tex->target == GL_TEXTURE_CUBE_MAP;

    image_size = mglFormatImageSize(tex->internalformat,
                                    lvl->width ? lvl->width : 1,
                                    lvl->height ? lvl->height : 1,
                                    lvl->depth ? lvl->depth : 1) * (cube && face < 0 ? 6 : 1);

    if (check_size)
        ERROR_CHECK_RETURN(image_size <= (size_t)bufSize, GL_INVALID_OPERATION);

    // the blocks still have to fit in what is left of the pack buffer
    if (pbo)
        ERROR_CHECK_RETURN(pbo_offset + image_size <= (uintptr_t)pbo->size, GL_INVALID_OPERATION);

    // an array's layers, or a view's, may not lie one after another: a cube
    // map original keeps each face apart
    bool layered = tex->target == GL_TEXTURE_1D_ARRAY || tex->target == GL_TEXTURE_2D_ARRAY ||
                   tex->target == GL_TEXTURE_CUBE_MAP_ARRAY || (cube && face < 0);
    GLuint images = !layered ? 1 : cube ? 6 : tex->target == GL_TEXTURE_1D_ARRAY ? lvl->height : lvl->depth;
    size_t one = image_size / (images ? images : 1);
    GLubyte *staged = NULL, *out = pixels;

    if (images == 0)
        images = 1;

    for (GLuint i = 0; i < images; i++)
        ERROR_CHECK_RETURN(imageData(tex, level, layered ? i : cube ? (GLuint)face : 0), GL_INVALID_OPERATION);

    if (pbo)
    {
        staged = (GLubyte *)malloc(image_size ? image_size : 1);
        ERROR_CHECK_RETURN(staged, GL_OUT_OF_MEMORY);
        out = staged;
    }

    if (layered)
        for (GLuint i = 0; i < images; i++)
            memcpy(out + i * one, (const void *)imageData(tex, level, i), one);
    else
        memcpy(out, (const void *)imageData(tex, level, cube ? (GLuint)face : 0), image_size);

    // into a pack buffer it is ordered after the GPU work recorded so far
    if (pbo)
    {
        mglBufferWriteBytes(ctx, pbo, (size_t)pbo_offset, image_size, staged);
        free(staged);
    }
}

// a cube map face target names its face; any other target the first image
static GLint cubeFaceOf(GLenum target)
{
    if (target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z)
        return (GLint)(target - GL_TEXTURE_CUBE_MAP_POSITIVE_X);
    return 0;
}

void mglGetCompressedTexImage(GLMContext ctx, GLenum target, GLint level, void *img)
{
    Texture *tex;

    tex = boundTexture(ctx, target);

    if (textureIndexFromTarget(ctx, target) == _MAX_TEXTURE_TYPES)
        return;

    getCompressedTexImage(ctx, tex, cubeFaceOf(target), level, 0, GL_FALSE, img);
}

void mglGetnCompressedTexImage(GLMContext ctx, GLenum target, GLint lod, GLsizei bufSize, void *pixels)
{
    Texture *tex;

    tex = boundTexture(ctx, target);

    if (textureIndexFromTarget(ctx, target) == _MAX_TEXTURE_TYPES)
        return;

    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);

    getCompressedTexImage(ctx, tex, cubeFaceOf(target), lod, bufSize, GL_TRUE, pixels);
}

void mglGetCompressedTextureSubImage(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLsizei bufSize, void *pixels)
{
    Texture *tex;
    const MGLFormatDesc *desc;
    TextureLevel *lvl;

    Buffer *pbo = STATE(buffers[_PIXEL_PACK_BUFFER]);

    tex = findTexture(ctx, texture);

    // with a pack buffer bound the pointer is an offset into it, and NULL is
    // offset zero
    if (tex == NULL || (pixels == NULL && pbo == NULL) || texLevelDefined(tex, 0, level) == false ||
        mglFormatIsCompressed(tex->internalformat) == false)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);

    GLenum region = subImageRegionError(tex, level, xoffset, yoffset, zoffset, width, height, depth);

    ERROR_CHECK_RETURN(region == GL_NO_ERROR, region);

    desc = mglFormatDesc(tex->internalformat);
    lvl = &tex->faces[0].levels[level];

    if ((xoffset % desc->block_w) || (yoffset % desc->block_h))
        ERROR_RETURN(GL_INVALID_OPERATION);

    size_t image_size = mglFormatImageSize(tex->internalformat, width, height ? height : 1, depth ? depth : 1);
    uintptr_t pbo_offset = (uintptr_t)pixels;

    // into a pack buffer the blocks have to fit in what is left of it, as for
    // glGetTextureSubImage; into memory, in bufSize
    if (pbo)
    {
        mglBufferFinishReads(ctx, pbo);

        // a persistent map may stay while the buffer is used (GL 4.6 section 6.3.2)
        ERROR_CHECK_RETURN(pbo->mapped == GL_FALSE || (pbo->access_flags & GL_MAP_PERSISTENT_BIT), GL_INVALID_OPERATION);
        ERROR_CHECK_RETURN(pbo->data.buffer_data, GL_INVALID_OPERATION);
        ERROR_CHECK_RETURN(pbo_offset <= (uintptr_t)pbo->size &&
                           image_size <= (uintptr_t)pbo->size - pbo_offset, GL_INVALID_OPERATION);
    }
    else
    {
        ERROR_CHECK_RETURN(image_size <= (size_t)bufSize, GL_INVALID_OPERATION);
    }

    // a cube map, an array or a view of either keeps each image apart; a 3D
    // level stacks its slices in one
    bool by_image = tex->target != GL_TEXTURE_3D;

    if (width == 0 || height == 0 || depth == 0)
        return;

    for (GLsizei z = 0; z < depth; z++)
        ERROR_CHECK_RETURN(imageData(tex, level, by_image ? (GLuint)(zoffset + z) : 0), GL_INVALID_OPERATION);

    size_t src_pitch = lvl->pitch;
    size_t dst_pitch = mglFormatBytesPerRow(tex->internalformat, width);
    size_t block_rows = ((size_t)(height > 0 ? height : 1) + desc->block_h - 1) / desc->block_h;
    size_t slice_pitch = src_pitch * (((lvl->height ? lvl->height : 1) + desc->block_h - 1) / desc->block_h);
    size_t slices = (size_t)(depth > 0 ? depth : 1);
    GLubyte *staged = NULL;

    // the blocks are gathered first and written into the pack buffer in one
    // ordered write, after the GPU work recorded so far
    if (pbo)
    {
        staged = (GLubyte *)malloc(dst_pitch * block_rows * slices);
        ERROR_CHECK_RETURN(staged, GL_OUT_OF_MEMORY);
        pixels = staged;
    }

    for (size_t z = 0; z < slices; z++)
    {
        const GLubyte *src = (const GLubyte *)imageData(tex, level, by_image ? (GLuint)zoffset + (GLuint)z : 0)
                           + (by_image ? 0 : ((size_t)zoffset + z) * slice_pitch)
                           + ((size_t)yoffset / desc->block_h) * src_pitch
                           + ((size_t)xoffset / desc->block_w) * desc->bytes_per_block;

        GLubyte *dst = (GLubyte *)pixels + z * dst_pitch * block_rows;

        for (size_t row = 0; row < block_rows; row++)
            memcpy(dst + row * dst_pitch, src + row * src_pitch, dst_pitch);
    }

    if (pbo)
    {
        mglBufferWriteBytes(ctx, pbo, (size_t)pbo_offset, dst_pitch * block_rows * slices, staged);
        free(staged);
    }
}

// GL 4.6 table 8.22: the formats in one class may view each other's storage.
// A format in no class may only view itself.
static int viewClass(GLenum f)
{
    switch (f)
    {
        case GL_RGBA32F: case GL_RGBA32UI: case GL_RGBA32I:
            return 1;

        case GL_RGB32F: case GL_RGB32UI: case GL_RGB32I:
            return 2;

        case GL_RGBA16F: case GL_RG32F: case GL_RGBA16UI: case GL_RG32UI:
        case GL_RGBA16I: case GL_RG32I: case GL_RGBA16: case GL_RGBA16_SNORM:
            return 3;

        case GL_RGB16: case GL_RGB16_SNORM: case GL_RGB16F: case GL_RGB16UI: case GL_RGB16I:
            return 4;

        case GL_RG16F: case GL_R11F_G11F_B10F: case GL_R32F: case GL_RGB10_A2UI:
        case GL_RGBA8UI: case GL_RG16UI: case GL_R32UI: case GL_RGBA8I: case GL_RG16I:
        case GL_R32I: case GL_RGB10_A2: case GL_RGBA8: case GL_RG16: case GL_RGBA8_SNORM:
        case GL_RG16_SNORM: case GL_SRGB8_ALPHA8: case GL_RGB9_E5:
            return 5;

        case GL_RGB8: case GL_RGB8_SNORM: case GL_SRGB8: case GL_RGB8UI: case GL_RGB8I:
            return 6;

        case GL_R16F: case GL_RG8UI: case GL_R16UI: case GL_RG8I: case GL_R16I:
        case GL_RG8: case GL_R16: case GL_RG8_SNORM: case GL_R16_SNORM:
            return 7;

        case GL_R8UI: case GL_R8I: case GL_R8: case GL_R8_SNORM:
            return 8;

        case GL_COMPRESSED_RED_RGTC1: case GL_COMPRESSED_SIGNED_RED_RGTC1:
            return 9;

        case GL_COMPRESSED_RG_RGTC2: case GL_COMPRESSED_SIGNED_RG_RGTC2:
            return 10;

        case GL_COMPRESSED_RGBA_BPTC_UNORM: case GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM:
            return 11;

        case GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT: case GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT:
            return 12;
    }

    return 0;
}

// GL 4.6 table 8.21: what an original of one target may be viewed as
static bool viewTargetAllowed(GLenum orig, GLenum view)
{
    switch (orig)
    {
        case GL_TEXTURE_1D:
        case GL_TEXTURE_1D_ARRAY:
            return view == GL_TEXTURE_1D || view == GL_TEXTURE_1D_ARRAY;

        case GL_TEXTURE_2D:
            return view == GL_TEXTURE_2D || view == GL_TEXTURE_2D_ARRAY;

        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_CUBE_MAP:
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            return view == GL_TEXTURE_2D || view == GL_TEXTURE_2D_ARRAY ||
                   view == GL_TEXTURE_CUBE_MAP || view == GL_TEXTURE_CUBE_MAP_ARRAY;

        case GL_TEXTURE_3D:
        case GL_TEXTURE_RECTANGLE:
            return view == orig;

        case GL_TEXTURE_2D_MULTISAMPLE:
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
            return view == GL_TEXTURE_2D_MULTISAMPLE || view == GL_TEXTURE_2D_MULTISAMPLE_ARRAY;
    }

    return false;
}

// How many layers a texture has as GL counts them: a cube map's faces, and
// every face of every cube in a cube array
static GLuint textureLayers(const Texture *tex)
{
    if (tex->view_of)
        return tex->view_num_layers;

    switch (tex->target)
    {
        case GL_TEXTURE_1D_ARRAY:             return tex->height;
        case GL_TEXTURE_2D_ARRAY:
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
        case GL_TEXTURE_CUBE_MAP_ARRAY:       return tex->depth;
        case GL_TEXTURE_CUBE_MAP:             return 6;
    }

    return 1;
}

// The state glGetTexParameter reports about the texture object itself rather
// than its sampling
bool mglTextureObjectParam(const Texture *tex, GLenum pname, GLint *out)
{
    bool immutable = tex->immutable_storage != 0;

    if (mglSparseTexObjectParam(tex, pname, out))
        return true;

    switch (pname)
    {
        case GL_TEXTURE_IMMUTABLE_FORMAT:
            *out = immutable ? GL_TRUE : GL_FALSE;
            return true;

        // a view keeps its original's count, not its own
        case GL_TEXTURE_IMMUTABLE_LEVELS:
            *out = !immutable ? 0 : tex->view_of ? (GLint)tex->view_of->mipmap_levels
                                                 : (GLint)tex->mipmap_levels;
            return true;

        case GL_TEXTURE_VIEW_MIN_LEVEL:
            *out = (GLint)tex->view_min_level;
            return true;

        case GL_TEXTURE_VIEW_NUM_LEVELS:
            *out = immutable ? (GLint)tex->mipmap_levels : 0;
            return true;

        case GL_TEXTURE_VIEW_MIN_LAYER:
            *out = (GLint)tex->view_min_layer;
            return true;

        case GL_TEXTURE_VIEW_NUM_LAYERS:
            *out = immutable ? (GLint)textureLayers(tex) : 0;
            return true;

        // MGL matches image formats by texel size
        case GL_IMAGE_FORMAT_COMPATIBILITY_TYPE:
            *out = GL_IMAGE_FORMAT_COMPATIBILITY_BY_SIZE;
            return true;
    }

    return false;
}

void mglTextureView(GLMContext ctx, GLuint texture, GLenum target, GLuint origtexture, GLenum internalformat, GLuint minlevel, GLuint numlevels, GLuint minlayer, GLuint numlayers)
{
    Texture *view, *orig, *root;
    GLuint orig_levels, orig_layers, root_level;
    TextureLevel *base;

    ERROR_CHECK_RETURN(texture != 0, GL_INVALID_VALUE);

    // a name glGenTextures handed out and nothing has bound yet
    ERROR_CHECK_RETURN(texture < SHARED(texture_table).current_name &&
                       !isFreeName(&SHARED(texture_table), texture) &&
                       findTexture(ctx, texture) == NULL, GL_INVALID_OPERATION);

    orig = findTexture(ctx, origtexture);
    ERROR_CHECK_RETURN(orig && origtexture != 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(orig->immutable_storage, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(viewTargetAllowed(orig->target, target), GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(internalformat == orig->internalformat ||
                       (viewClass(internalformat) && viewClass(internalformat) == viewClass(orig->internalformat)),
                       GL_INVALID_OPERATION);

    orig_levels = orig->mipmap_levels;
    orig_layers = textureLayers(orig);

    ERROR_CHECK_RETURN(minlevel < orig_levels && minlayer < orig_layers, GL_INVALID_VALUE);

    switch (target)
    {
        case GL_TEXTURE_CUBE_MAP:
            ERROR_CHECK_RETURN(numlayers == 6, GL_INVALID_VALUE);
            break;

        case GL_TEXTURE_CUBE_MAP_ARRAY:
            ERROR_CHECK_RETURN(numlayers % 6 == 0, GL_INVALID_VALUE);
            break;

        case GL_TEXTURE_1D: case GL_TEXTURE_2D: case GL_TEXTURE_3D:
        case GL_TEXTURE_RECTANGLE: case GL_TEXTURE_2D_MULTISAMPLE:
            ERROR_CHECK_RETURN(numlayers == 1, GL_INVALID_VALUE);
            break;
    }

    root = orig->view_of ? orig->view_of : orig;
    root_level = minlevel + orig->view_min_level;
    base = &root->faces[0].levels[root_level];

    // a cube's faces have to be square
    if (target == GL_TEXTURE_CUBE_MAP || target == GL_TEXTURE_CUBE_MAP_ARRAY)
        ERROR_CHECK_RETURN(base->width == base->height, GL_INVALID_OPERATION);

    // past the end of the original the view simply stops
    numlevels = MIN(numlevels, orig_levels - minlevel);
    numlayers = MIN(numlayers, orig_layers - minlayer);
    ERROR_CHECK_RETURN(numlevels > 0 && numlayers > 0, GL_INVALID_VALUE);

    view = getTexture(ctx, target, texture);
    ERROR_CHECK_RETURN(view, GL_OUT_OF_MEMORY);

    view->view_of = root;
    view->view_min_level = root_level;
    view->view_min_layer = minlayer + orig->view_min_layer;
    view->view_num_layers = numlayers;
    view->internalformat = internalformat;
    view->samples = root->samples;
    view->is_array = target == GL_TEXTURE_1D_ARRAY || target == GL_TEXTURE_2D_ARRAY ||
                     target == GL_TEXTURE_CUBE_MAP_ARRAY || target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY;
    view->mipmap_levels = numlevels;
    view->num_levels = numlevels;
    view->mipmapped = numlevels > 1;
    view->immutable_storage = BUFFER_IMMUTABLE_STORAGE_FLAG;
    view->access = root->access;

    // the levels say how big each one is; the pixels stay with the original
    for (int face = 0; face < _CUBE_MAP_MAX_FACE; face++)
    {
        view->faces[face].levels = (TextureLevel *)calloc(numlevels, sizeof(TextureLevel));
        ERROR_CHECK_RETURN(view->faces[face].levels, GL_OUT_OF_MEMORY);

        for (GLuint l = 0; l < numlevels; l++)
        {
            const TextureLevel *src = &root->faces[0].levels[root_level + l];
            TextureLevel *dst = &view->faces[face].levels[l];

            dst->width = src->width;
            dst->height = target == GL_TEXTURE_1D_ARRAY ? numlayers :
                          (target == GL_TEXTURE_1D ? 1 : src->height);
            dst->depth = target == GL_TEXTURE_3D ? src->depth : (view->is_array && target != GL_TEXTURE_1D_ARRAY ? numlayers : 1);
            dst->pitch = src->pitch;
            dst->mtl_format = src->mtl_format;
            dst->complete = true;
        }
    }

    view->width = view->faces[0].levels[0].width;
    view->height = view->faces[0].levels[0].height;
    view->depth = view->faces[0].levels[0].depth;
    view->complete = true;

    // the original has to be made so Metal can view it in another format
    root->format_view = GL_TRUE;
    root->view_count++;

    view->dirty_bits |= DIRTY_TEXTURE_LEVEL;
    STATE(dirty_bits) |= DIRTY_TEX;
}

// TextureBuffer moved to texture_buffer.c

// TextureBufferRange moved to texture_buffer.c

void mglCompressedTextureSubImage1D(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLsizei width, GLenum format, GLsizei imageSize, const void *data)
{
    Texture *tex;

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    // a buffer texture has no levels or parameters for this to reach
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_BUFFER, GL_INVALID_OPERATION);

    MGL_ERR("MGL Error: glCompressedTextureSubImage1D: no compressed format Metal supports has a 1D layout\n");

    ERROR_RETURN(GL_INVALID_ENUM);
}

void mglCompressedTextureSubImage2D(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLsizei width, GLsizei height, GLenum format, GLsizei imageSize, const void *data)
{
    Texture *tex;

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    // a buffer texture has no levels or parameters for this to reach
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_BUFFER, GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(checkCompressedFormat(ctx, format), 0);

    compressedTexSubLevel(ctx, tex, 0, level, xoffset, yoffset, 0, width, height, 1, format, imageSize, data);
}

void mglCompressedTextureSubImage3D(GLMContext ctx, GLuint texture, GLint level, GLint xoffset, GLint yoffset, GLint zoffset, GLsizei width, GLsizei height, GLsizei depth, GLenum format, GLsizei imageSize, const void *data)
{
    Texture *tex;

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    // a buffer texture has no levels or parameters for this to reach
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_BUFFER, GL_INVALID_OPERATION);

    ERROR_CHECK_RETURN(checkCompressedFormat(ctx, format), 0);

    // GL 4.6 section 8.7: a cube map takes its faces as zoffset and depth
    if (tex->target == GL_TEXTURE_CUBE_MAP)
    {
        size_t face_bytes = mglFormatImageSize(format, width, height, 1);

        ERROR_CHECK_RETURN(level >= 0 && width >= 0 && height >= 0 && depth >= 0 && zoffset >= 0,
                           GL_INVALID_VALUE);
        ERROR_CHECK_RETURN(zoffset + depth <= 6, GL_INVALID_VALUE);
        ERROR_CHECK_RETURN((size_t)imageSize == face_bytes * (size_t)depth, GL_INVALID_VALUE);

        for (GLsizei f = 0; f < depth; f++)
            if (!compressedTexSubLevel(ctx, tex, (GLuint)(zoffset + f), level, xoffset, yoffset, 0, width, height,
                                       1, format, (GLsizei)face_bytes,
                                       (const GLubyte *)data + (size_t)f * face_bytes))
                return;
        return;
    }

    compressedTexSubLevel(ctx, tex, 0, level, xoffset, yoffset, zoffset, width, height, depth, format, imageSize, data);
}

void mglGetCompressedTextureImage(GLMContext ctx, GLuint texture, GLint level, GLsizei bufSize, void *pixels)
{
    Texture *tex;

    // an unknown name is left alone here for the same reason as
    // glGetCompressedTextureSubImage: the suite pins it
    tex = findTexture(ctx, texture);

    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);

    getCompressedTexImage(ctx, tex, -1, level, bufSize, GL_TRUE, pixels);
}

// Level queries read the level, not a guess from the base size. A level the
// texture never got is out of range.
static bool levelParamName(GLenum pname)
{
    switch (pname)
    {
        case GL_TEXTURE_WIDTH:
        case GL_TEXTURE_HEIGHT:
        case GL_TEXTURE_DEPTH:
        case GL_TEXTURE_INTERNAL_FORMAT:
        case GL_TEXTURE_SAMPLES:
        case GL_TEXTURE_FIXED_SAMPLE_LOCATIONS:
        case GL_TEXTURE_COMPRESSED:
        case GL_TEXTURE_COMPRESSED_IMAGE_SIZE:
        case GL_TEXTURE_BUFFER_OFFSET:
        case GL_TEXTURE_BUFFER_SIZE:
        case GL_TEXTURE_BUFFER_DATA_STORE_BINDING:
        case GL_TEXTURE_RED_SIZE:
        case GL_TEXTURE_GREEN_SIZE:
        case GL_TEXTURE_BLUE_SIZE:
        case GL_TEXTURE_ALPHA_SIZE:
        case GL_TEXTURE_DEPTH_SIZE:
        case GL_TEXTURE_STENCIL_SIZE:
        case GL_TEXTURE_SHARED_SIZE:
        case GL_TEXTURE_RED_TYPE:
        case GL_TEXTURE_GREEN_TYPE:
        case GL_TEXTURE_BLUE_TYPE:
        case GL_TEXTURE_ALPHA_TYPE:
        case GL_TEXTURE_DEPTH_TYPE:
            return true;

        default:
            return false;
    }
}

static bool getTextureLevelParam(GLMContext ctx, Texture *tex, GLint level, GLenum pname, GLint *out)
{
    TextureLevel *lvl;

    // a name that is not a level parameter at all is wrong whatever the
    // level says, so it is answered first
    if (levelParamName(pname) == false)
    {
        MGL_ERR("MGL Error: glGetTextureLevelParameter: pname 0x%x is not a level parameter\n", pname);
        ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
    }

    ERROR_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, false);
    ERROR_CHECK_RETURN_VALUE(level >= 0, GL_INVALID_VALUE, false);

    // a buffer texture's one level is the range it views
    if (tex->target == GL_TEXTURE_BUFFER)
    {
        ERROR_CHECK_RETURN_VALUE(level == 0, GL_INVALID_VALUE, false);

        if (mglBufferTextureLevelParam(ctx, tex, pname, out))
            return true;

        ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
    }

    ERROR_CHECK_RETURN_VALUE((GLuint)level < tex->num_levels, GL_INVALID_VALUE, false);

    lvl = &tex->faces[0].levels[level];

    switch (pname)
    {
        case GL_TEXTURE_WIDTH:           *out = lvl->width; return true;
        case GL_TEXTURE_HEIGHT:          *out = lvl->height; return true;
        case GL_TEXTURE_DEPTH:           *out = lvl->depth; return true;
        case GL_TEXTURE_INTERNAL_FORMAT: *out = tex->internalformat; return true;
        case GL_TEXTURE_SAMPLES:         *out = tex->samples; return true;

        case GL_TEXTURE_FIXED_SAMPLE_LOCATIONS:
            *out = !tex->variable_sample_locations;
            return true;

        case GL_TEXTURE_COMPRESSED:
            *out = mglFormatIsCompressed(tex->internalformat) ? GL_TRUE : GL_FALSE;
            return true;

        case GL_TEXTURE_COMPRESSED_IMAGE_SIZE:
            // only a compressed image has a compressed size to ask about
            ERROR_CHECK_RETURN_VALUE(mglFormatIsCompressed(tex->internalformat), GL_INVALID_OPERATION, false);
            *out = (GLint)mglFormatImageSize(tex->internalformat,
                                             lvl->width ? lvl->width : 1,
                                             lvl->height ? lvl->height : 1,
                                             lvl->depth ? lvl->depth : 1);
            return true;

        case GL_TEXTURE_BUFFER_OFFSET:
        case GL_TEXTURE_BUFFER_SIZE:
        case GL_TEXTURE_BUFFER_DATA_STORE_BINDING:
            *out = 0;
            return true;

        case GL_TEXTURE_RED_SIZE:
            *out = mglFormatComponentBits(tex->internalformat, GL_RED); return true;
        case GL_TEXTURE_GREEN_SIZE:
            *out = mglFormatComponentBits(tex->internalformat, GL_GREEN); return true;
        case GL_TEXTURE_BLUE_SIZE:
            *out = mglFormatComponentBits(tex->internalformat, GL_BLUE); return true;
        case GL_TEXTURE_ALPHA_SIZE:
            *out = mglFormatComponentBits(tex->internalformat, GL_ALPHA); return true;
        case GL_TEXTURE_DEPTH_SIZE:
            *out = mglFormatComponentBits(tex->internalformat, GL_DEPTH_COMPONENT); return true;
        case GL_TEXTURE_STENCIL_SIZE:
            *out = mglFormatComponentBits(tex->internalformat, GL_STENCIL_INDEX); return true;
        case GL_TEXTURE_SHARED_SIZE:
            *out = tex->internalformat == GL_RGB9_E5 ? 5 : 0; return true;

        // a channel the format does not have answers GL_NONE, and the rest
        // answer how the format stores them
        case GL_TEXTURE_RED_TYPE:
            *out = mglFormatComponentBits(tex->internalformat, GL_RED)
                 ? (GLint)mglFormatComponentType(tex->internalformat) : GL_NONE;
            return true;
        case GL_TEXTURE_GREEN_TYPE:
            *out = mglFormatComponentBits(tex->internalformat, GL_GREEN)
                 ? (GLint)mglFormatComponentType(tex->internalformat) : GL_NONE;
            return true;
        case GL_TEXTURE_BLUE_TYPE:
            *out = mglFormatComponentBits(tex->internalformat, GL_BLUE)
                 ? (GLint)mglFormatComponentType(tex->internalformat) : GL_NONE;
            return true;
        case GL_TEXTURE_ALPHA_TYPE:
            *out = mglFormatComponentBits(tex->internalformat, GL_ALPHA)
                 ? (GLint)mglFormatComponentType(tex->internalformat) : GL_NONE;
            return true;
        case GL_TEXTURE_DEPTH_TYPE:
            *out = mglFormatComponentBits(tex->internalformat, GL_DEPTH_COMPONENT)
                 ? (GLint)mglFormatComponentType(tex->internalformat) : GL_NONE;
            return true;

        default:
            MGL_ERR("MGL Error: glGetTextureLevelParameter: pname 0x%x is not a level parameter\n", pname);
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
    }
}

void mglGetTextureLevelParameteriv(GLMContext ctx, GLuint texture, GLint level, GLenum pname, GLint *params)
{
    Texture *tex;
    GLint value = 0;

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    tex = findTexture(ctx, texture);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    if (getTextureLevelParam(ctx, tex, level, pname, &value))
        *params = value;
}

void mglGetTextureLevelParameterfv(GLMContext ctx, GLuint texture, GLint level, GLenum pname, GLfloat *params)
{
    GLint iparams = 0;

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    mglGetTextureLevelParameteriv(ctx, texture, level, pname, &iparams);

    *params = (GLfloat)iparams;
}

// One reader for every scalar texture parameter, so the DSA getters do not
// have to reach into tex_param.c. Border colour is four values and is read
// by the callers directly.
static bool texParamValue(TextureParameter *p, GLenum pname, GLint *iv, GLfloat *fv)
{
    GLint i = 0;
    GLfloat f = 0.0f;
    bool is_float = false;

    switch(pname)
    {
        case GL_DEPTH_STENCIL_TEXTURE_MODE: i = p->depth_stencil_mode; break;
        case GL_TEXTURE_BASE_LEVEL:         i = p->base_level; break;
        case GL_TEXTURE_MAX_LEVEL:          i = p->max_level; break;
        case GL_TEXTURE_COMPARE_FUNC:       i = p->compare_func; break;
        case GL_TEXTURE_COMPARE_MODE:       i = p->compare_mode; break;
        case GL_TEXTURE_MIN_FILTER:         i = p->min_filter; break;
        case GL_TEXTURE_MAG_FILTER:         i = p->mag_filter; break;
        case GL_TEXTURE_SWIZZLE_R:          i = p->swizzle_r; break;
        case GL_TEXTURE_SWIZZLE_G:          i = p->swizzle_g; break;
        case GL_TEXTURE_SWIZZLE_B:          i = p->swizzle_b; break;
        case GL_TEXTURE_SWIZZLE_A:          i = p->swizzle_a; break;
        case GL_TEXTURE_WRAP_S:             i = p->wrap_s; break;
        case GL_TEXTURE_WRAP_T:             i = p->wrap_t; break;
        case GL_TEXTURE_WRAP_R:             i = p->wrap_r; break;

        case GL_TEXTURE_LOD_BIAS:           f = p->lod_bias; is_float = true; break;
        case GL_TEXTURE_MIN_LOD:            f = p->min_lod; is_float = true; break;
        case GL_TEXTURE_MAX_LOD:            f = p->max_lod; is_float = true; break;
        case GL_TEXTURE_MAX_ANISOTROPY:     f = p->max_anisotropy; is_float = true; break;

        default:
            return false;
    }

    if (is_float)
        i = (GLint)f;
    else
        f = (GLfloat)i;

    if (iv) *iv = i;
    if (fv) *fv = f;

    return true;
}

// GL_TEXTURE_SWIZZLE_RGBA is the one parameter besides the border colour that
// answers four values
static bool swizzleRGBA(TextureParameter *p, GLenum pname, GLint *iv, GLfloat *fv)
{
    if (pname != GL_TEXTURE_SWIZZLE_RGBA)
        return false;

    GLint v[4] = { p->swizzle_r, p->swizzle_g, p->swizzle_b, p->swizzle_a };

    for (int i = 0; i < 4; i++)
    {
        if (iv) iv[i] = v[i];
        if (fv) fv[i] = (GLfloat)v[i];
    }

    return true;
}

// The integer forms hand back the border colour verbatim; everything else
// reads the same values the float and int forms do.
static bool getTexParamIiv(GLMContext ctx, Texture *tex, GLenum pname, GLint *params)
{
    if (mglTextureObjectParam(tex, pname, params))
        return true;

    if (pname == GL_TEXTURE_BORDER_COLOR)
    {
        memcpy(params, tex->params.border_color_i, 4 * sizeof(GLint));
        return true;
    }

    if (swizzleRGBA(&tex->params, pname, params, NULL))
        return true;

    if (pname == GL_IMAGE_FORMAT_COMPATIBILITY_TYPE)
    {
        *params = GL_IMAGE_FORMAT_COMPATIBILITY_BY_SIZE;
        return true;
    }

    if (texParamValue(&tex->params, pname, params, NULL) == false)
    {
        MGL_ERR("MGL Error: glGetTexParameterIiv: unknown pname 0x%x\n", pname);
        ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
    }

    return true;
}

void mglGetTextureParameterfv(GLMContext ctx, GLuint texture, GLenum pname, GLfloat *params)
{
    Texture *tex;

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    // a buffer texture has no levels or parameters for this to reach
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_BUFFER, GL_INVALID_OPERATION);

    if (pname == GL_TEXTURE_BORDER_COLOR)
    {
        memcpy(params, tex->params.border_color, 4 * sizeof(GLfloat));
        return;
    }

    if (swizzleRGBA(&tex->params, pname, NULL, params))
        return;

    {
        GLint v;

        if (mglTextureObjectParam(tex, pname, &v))
        {
            *params = (GLfloat)v;
            return;
        }
    }

    if (texParamValue(&tex->params, pname, NULL, params) == false)
    {
        MGL_ERR("MGL Error: glGetTextureParameterfv: unknown pname 0x%x\n", pname);
        ERROR_RETURN(GL_INVALID_ENUM);
    }
}

void mglGetTextureParameteriv(GLMContext ctx, GLuint texture, GLenum pname, GLint *params)
{
    Texture *tex;

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    // a buffer texture has no levels or parameters for this to reach
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_BUFFER, GL_INVALID_OPERATION);

    if (swizzleRGBA(&tex->params, pname, params, NULL))
        return;

    if (mglTextureObjectParam(tex, pname, params))
        return;

    if (texParamValue(&tex->params, pname, params, NULL) == false)
    {
        MGL_ERR("MGL Error: glGetTextureParameteriv: unknown pname 0x%x\n", pname);
        ERROR_RETURN(GL_INVALID_ENUM);
    }
}

void mglGetTextureParameterIiv(GLMContext ctx, GLuint texture, GLenum pname, GLint *params)
{
    Texture *tex;

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    // a buffer texture has no levels or parameters for this to reach
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_BUFFER, GL_INVALID_OPERATION);

    getTexParamIiv(ctx, tex, pname, params);
}

void mglGetTextureParameterIuiv(GLMContext ctx, GLuint texture, GLenum pname, GLuint *params)
{
    Texture *tex;

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    tex = getTex(ctx, texture, 0);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    // a buffer texture has no levels or parameters for this to reach
    ERROR_CHECK_RETURN(tex->target != GL_TEXTURE_BUFFER, GL_INVALID_OPERATION);

    if (pname == GL_TEXTURE_BORDER_COLOR)
    {
        memcpy(params, tex->params.border_color_ui, 4 * sizeof(GLuint));
        return;
    }

    getTexParamIiv(ctx, tex, pname, (GLint *)params);
}

void mglGetTexParameterIiv(GLMContext ctx, GLenum target, GLenum pname, GLint *params)
{
    Texture *tex;

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(mglTexParamTarget(target), GL_INVALID_ENUM);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    getTexParamIiv(ctx, tex, pname, params);
}

void mglGetTexParameterIuiv(GLMContext ctx, GLenum target, GLenum pname, GLuint *params)
{
    Texture *tex;

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    ERROR_CHECK_RETURN(mglTexParamTarget(target), GL_INVALID_ENUM);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(tex, GL_INVALID_OPERATION);

    if (pname == GL_TEXTURE_BORDER_COLOR)
    {
        memcpy(params, tex->params.border_color_ui, 4 * sizeof(GLuint));
        return;
    }

    getTexParamIiv(ctx, tex, pname, (GLint *)params);
}

void mglSampleCoverage(GLMContext ctx, GLfloat value, GLboolean invert)
{
    // GL defines no error here. The fraction turns into a sample mask at draw
    // time, which is the only form Metal has for it.
    if (value < 0.0f) value = 0.0f;
    if (value > 1.0f) value = 1.0f;

    STATE_VAR(sample_coverage_value) = value;
    STATE_VAR(sample_coverage_invert) = invert ? GL_TRUE : GL_FALSE;

    STATE(dirty_bits) |= DIRTY_STATE | DIRTY_RENDER_STATE;
}


void mglGetTexLevelParameteriv(GLMContext ctx, GLenum target, GLint level, GLenum pname, GLint *params);

void mglGetnTexImage(GLMContext ctx, GLenum target, GLint level, GLenum format, GLenum type, GLsizei bufSize, void *pixels)
{
    GLuint pixel_bytes;

    ERROR_CHECK_RETURN(bufSize >= 0, GL_INVALID_VALUE);

    pixel_bytes = sizeForFormatType(format, type);

    if (pixel_bytes)
    {
        GLint w = 0, h = 0;

        mglGetTexLevelParameteriv(ctx, target, level, GL_TEXTURE_WIDTH, &w);
        mglGetTexLevelParameteriv(ctx, target, level, GL_TEXTURE_HEIGHT, &h);

        if (h == 0)
            h = 1;

        ERROR_CHECK_RETURN((GLint64)w * h * pixel_bytes <= (GLint64)bufSize, GL_INVALID_OPERATION);
    }

    mglGetTexImage(ctx, target, level, format, type, pixels);
}

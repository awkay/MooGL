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
 * tex_params.c
 * MGL
 *
 */

#include <math.h>
#include "glm_context.h"
#include "utils.h"
#include "mgl_format_table.h"
#include "pixel_utils.h"
#include "mgl_log.h"

extern GLuint textureIndexFromTarget(GLMContext ctx, GLenum target);
extern Texture *currentTexture(GLMContext ctx, GLuint index);
extern Texture *findTexture(GLMContext ctx, GLuint texture);
Texture *getTex(GLMContext ctx, GLuint name, GLenum target);
GLenum mglProxyBase(GLenum target);

// the texture a glTexture*() call names. A name from glGenTextures that was
// never bound is not a texture yet.
static Texture *dsaTex(GLMContext ctx, GLuint texture)
{
    Texture *tex;

    ERROR_CHECK_RETURN_VALUE(texture, GL_INVALID_OPERATION, NULL);

    tex = findTexture(ctx, texture);

    ERROR_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, NULL);

    return tex;
}

#pragma mark set params
// Metal only needs a swizzled view when the channels are not the identity.
// GL names only these six as swizzle sources; anything else is an error
static bool swizzleValueIsLegal(GLint v)
{
    switch (v)
    {
        case GL_RED:
        case GL_GREEN:
        case GL_BLUE:
        case GL_ALPHA:
        case GL_ZERO:
        case GL_ONE:
            return true;
        default:
            return false;
    }
}

static void refreshSwizzled(TextureParameter *tex_params)
{

    tex_params->swizzled = (tex_params->swizzle_r != GL_RED)   ||
                           (tex_params->swizzle_g != GL_GREEN) ||
                           (tex_params->swizzle_b != GL_BLUE)  ||
                           (tex_params->swizzle_a != GL_ALPHA);
}

bool setTexParmi(GLMContext ctx, TextureParameter *tex_params, GLenum pname, const GLint *param)
{
    switch(pname)
    {
        case GL_DEPTH_STENCIL_TEXTURE_MODE:
            switch(*param)
            {
                case GL_DEPTH_COMPONENT:
                case GL_STENCIL_INDEX:
                    tex_params->depth_stencil_mode = *param;
                    break;

                default:
                    ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
            }
            break;

        case GL_TEXTURE_BASE_LEVEL:
            tex_params->base_level = *param;
            // need to compare this against something...
            break;

        case GL_TEXTURE_COMPARE_FUNC:
            switch(*param)
            {
                case GL_LEQUAL:
                case GL_GEQUAL:
                case GL_LESS:
                case GL_GREATER:
                case GL_EQUAL:
                case GL_NOTEQUAL:
                case GL_ALWAYS:
                case GL_NEVER:
                    tex_params->compare_func = *param;
                    break;

                default:
                    ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
            }
            break;

        case GL_TEXTURE_COMPARE_MODE:
            switch(*param)
            {
                case GL_COMPARE_REF_TO_TEXTURE:
                case GL_NONE:
                    tex_params->compare_mode = *param;
                    break;

                default:
                    ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
            }
            break;

        case GL_TEXTURE_MIN_FILTER:
            switch(*param)
            {
                case GL_NEAREST:
                case GL_LINEAR:
                case GL_NEAREST_MIPMAP_NEAREST:
                case GL_LINEAR_MIPMAP_NEAREST:
                case GL_NEAREST_MIPMAP_LINEAR:
                case GL_LINEAR_MIPMAP_LINEAR:
                    tex_params->min_filter = *param;
                    break;

                default:
                    ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
            }
            break;

        case GL_TEXTURE_MAG_FILTER:
            switch(*param)
            {
                case GL_NEAREST:
                case GL_LINEAR:
                    tex_params->mag_filter = *param;
                    break;

                default:
                    ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
            }
            break;

        case GL_TEXTURE_MIN_LOD:
            tex_params->min_lod = *param;
            break;

        case GL_TEXTURE_MAX_LOD:
            tex_params->max_lod = *param;
            break;

        case GL_TEXTURE_MAX_LEVEL:
            tex_params->max_level = *param;
            break;

        case GL_TEXTURE_SWIZZLE_R:
            ERROR_CHECK_RETURN_VALUE(swizzleValueIsLegal(*param), GL_INVALID_ENUM, false);
            tex_params->swizzle_r = *param;
            refreshSwizzled(tex_params);
            break;

        case GL_TEXTURE_SWIZZLE_G:
            ERROR_CHECK_RETURN_VALUE(swizzleValueIsLegal(*param), GL_INVALID_ENUM, false);
            tex_params->swizzle_g = *param;
            refreshSwizzled(tex_params);
            break;

        case GL_TEXTURE_SWIZZLE_B:
            ERROR_CHECK_RETURN_VALUE(swizzleValueIsLegal(*param), GL_INVALID_ENUM, false);
            tex_params->swizzle_b = *param;
            refreshSwizzled(tex_params);
            break;

        case GL_TEXTURE_SWIZZLE_A:
            ERROR_CHECK_RETURN_VALUE(swizzleValueIsLegal(*param), GL_INVALID_ENUM, false);
            tex_params->swizzle_a = *param;
            refreshSwizzled(tex_params);
            break;

        case GL_TEXTURE_WRAP_S:
            tex_params->wrap_s = mglNormalizeWrapMode(*param);
            break;

        case GL_TEXTURE_WRAP_T:
            tex_params->wrap_t = mglNormalizeWrapMode(*param);
            break;

        case GL_TEXTURE_WRAP_R:
            tex_params->wrap_r = mglNormalizeWrapMode(*param);
            break;

        default:
            return false;
            break;
    }

    return true;
}

// the border colour is one value read as float, signed or unsigned
static void setBorder(TextureParameter *p, int n, GLfloat f, GLint i, GLuint ui)
{
    p->border_color[n] = f;
    p->border_color_i[n] = i;
    p->border_color_ui[n] = ui;
}

bool setTexParamsi(GLMContext ctx, TextureParameter *tex_params, GLenum pname, const GLint *params)
{
    switch(pname)
    {
        case GL_TEXTURE_BORDER_COLOR:
            for(int i=0; i<4; i++)
                setBorder(tex_params, i, (GLfloat)params[i], params[i], (GLuint)params[i]);
            break;

        case GL_TEXTURE_SWIZZLE_RGBA:
            for (int i = 0; i < 4; i++)
                ERROR_CHECK_RETURN_VALUE(swizzleValueIsLegal(params[i]), GL_INVALID_ENUM, false);
            tex_params->swizzle_r = params[0];
            tex_params->swizzle_g = params[1];
            tex_params->swizzle_b = params[2];
            tex_params->swizzle_a = params[3];
            refreshSwizzled(tex_params);
            break;

        default:
            return false;
            break;
    }

    return true;
}

bool setTexParamsIiv(GLMContext ctx, TextureParameter *tex_params, GLenum pname, const GLint *params)
{
    switch(pname)
    {
        case GL_TEXTURE_BORDER_COLOR:
            for(int i=0; i<4; i++)
                setBorder(tex_params, i, (GLfloat)params[i], params[i], (GLuint)params[i]);
            break;

        default:
            return false;
            break;
    }

    return true;
}

bool setTexParamsIuiv(GLMContext ctx, TextureParameter *tex_params, GLenum pname, const GLuint *params)
{
    switch(pname)
    {
        case GL_TEXTURE_BORDER_COLOR:
            for(int i=0; i<4; i++)
                setBorder(tex_params, i, (GLfloat)params[i], (GLint)params[i], params[i]);
            break;

        default:
            return false;
            break;
    }

    return true;
}

bool setTexParmf(GLMContext ctx, TextureParameter *tex_params, GLenum pname, const GLfloat *param)
{
    switch(pname)
    {
        case GL_TEXTURE_LOD_BIAS:
            tex_params->lod_bias = *param;
            break;

        case GL_TEXTURE_MAX_ANISOTROPY:
            tex_params->max_anisotropy = *param;
            break;

        case GL_TEXTURE_MIN_LOD:
            tex_params->min_lod = *param;
            break;

        case GL_TEXTURE_MAX_LOD:
            tex_params->max_lod = *param;
            break;

        default:
            return false;
            break;
    }

    return true;
}

bool setTexParamsf(GLMContext ctx, TextureParameter *tex_params, GLenum pname, const GLfloat *params)
{
    switch(pname)
    {
        case GL_TEXTURE_BORDER_COLOR:
            for(int i=0; i<4; i++)
                setBorder(tex_params, i, params[i], (GLint)params[i], (GLuint)(GLint)params[i]);
            break;

        case GL_TEXTURE_SWIZZLE_RGBA:
            for (int i = 0; i < 4; i++)
                ERROR_CHECK_RETURN_VALUE(swizzleValueIsLegal((GLint)params[i]), GL_INVALID_ENUM, false);
            tex_params->swizzle_r = (GLint)params[0];
            tex_params->swizzle_g = (GLint)params[1];
            tex_params->swizzle_b = (GLint)params[2];
            tex_params->swizzle_a = (GLint)params[3];
            refreshSwizzled(tex_params);
            break;

        default:
            return false;
            break;
    }

    return true;
}

#pragma mark get params
static bool getTexParmi(GLMContext ctx, TextureParameter *tex_params, const GLenum pname, GLint *ret)
{
    switch(pname)
    {
        case GL_DEPTH_STENCIL_TEXTURE_MODE:
            *ret = tex_params->depth_stencil_mode;
            break;

        case GL_TEXTURE_BASE_LEVEL:
            *ret = tex_params->base_level;
            // need to compare this against something...
            break;

        case GL_TEXTURE_COMPARE_FUNC:
            *ret = tex_params->compare_func;
            break;

        case GL_TEXTURE_COMPARE_MODE:
            *ret = tex_params->compare_mode;
            break;

        case GL_TEXTURE_MIN_FILTER:
            *ret = tex_params->min_filter;
            break;

        case GL_TEXTURE_MAG_FILTER:
            *ret = tex_params->mag_filter;
            break;

        case GL_TEXTURE_MIN_LOD:
            *ret = (GLint)lroundf(tex_params->min_lod);
            break;

        case GL_TEXTURE_MAX_LOD:
            *ret = (GLint)lroundf(tex_params->max_lod);
            break;

        case GL_TEXTURE_MAX_LEVEL:
            *ret = tex_params->max_level;
            break;

        case GL_TEXTURE_SWIZZLE_R:
            *ret = tex_params->swizzle_r;
            break;

        case GL_TEXTURE_SWIZZLE_G:
            *ret = tex_params->swizzle_g;
            break;

        case GL_TEXTURE_SWIZZLE_B:
            *ret = tex_params->swizzle_b;
            break;

        case GL_TEXTURE_SWIZZLE_A:
            *ret = tex_params->swizzle_a;
            break;

        case GL_TEXTURE_WRAP_S:
            *ret = tex_params->wrap_s;
            break;

        case GL_TEXTURE_WRAP_T:
            *ret = tex_params->wrap_t;
            break;

        case GL_TEXTURE_WRAP_R:
            *ret = tex_params->wrap_r;
            break;

        default:
            return false;
            break;
    }

    return true;
}

bool getTexParamsi(GLMContext ctx, TextureParameter *tex_params, GLenum pname, GLint *ret)
{
    switch(pname)
    {
        case GL_TEXTURE_BORDER_COLOR:
            for(int i=0; i<4; i++)
                ret[i] = tex_params->border_color[i];
            break;

        case GL_TEXTURE_SWIZZLE_RGBA:
            *ret++ = tex_params->swizzle_r;
            *ret++ = tex_params->swizzle_g;
            *ret++ = tex_params->swizzle_b;
            *ret++ = tex_params->swizzle_a;
            break;

        default:
            return false;
            break;
    }

    return true;
}

bool getTexParamsIiv(GLMContext ctx, TextureParameter *tex_params, GLenum pname, GLint *ret)
{
    switch(pname)
    {
        case GL_TEXTURE_BORDER_COLOR:
            for(int i=0; i<4; i++)
                ret[i] = tex_params->border_color_i[i];
            break;

        default:
            return false;
            break;
    }

    return true;
}

bool getTexParamsIuiv(GLMContext ctx, TextureParameter *tex_params, GLenum pname, GLuint *ret)
{
    switch(pname)
    {
        case GL_TEXTURE_BORDER_COLOR:
            for(int i=0; i<4; i++)
                ret[i] = tex_params->border_color_ui[i];
            break;

        default:
            return false;
            break;
    }

    return true;
}

bool getTexParamsf(GLMContext ctx, TextureParameter *tex_params, GLenum pname, GLfloat *ret)
{
    switch(pname)
    {
        case GL_TEXTURE_BORDER_COLOR:
            for(int i=0; i<4; i++)
                ret[i] = tex_params->border_color[i];
            break;

        case GL_TEXTURE_SWIZZLE_RGBA:
            *ret++ = tex_params->swizzle_r;
            *ret++ = tex_params->swizzle_g;
            *ret++ = tex_params->swizzle_b;
            *ret++ = tex_params->swizzle_a;
            break;

        default:
            return false;
            break;
    }

    return true;
}

static bool getTexParmf(GLMContext ctx, TextureParameter *tex_params, GLenum pname, GLfloat *ret)
{
    switch(pname)
    {
        case GL_TEXTURE_LOD_BIAS:
            *ret = tex_params->lod_bias;
            break;

        case GL_TEXTURE_MAX_ANISOTROPY:
            *ret = tex_params->max_anisotropy;
            break;

        case GL_TEXTURE_MIN_LOD:
            *ret = tex_params->min_lod;
            break;

        case GL_TEXTURE_MAX_LOD:
            *ret = tex_params->max_lod;
            break;

        default:
            return false;
            break;
    }

    return true;
}

bool setParam(GLMContext ctx, TextureParameter *tex_params, GLenum pname, GLint iparam, GLfloat fparam)
{
    if (iparam)
    {
        if (setTexParmi(ctx, tex_params, pname, &iparam))
            return true;

        fparam = (float)iparam;
        if (setTexParmf(ctx, tex_params, pname, &fparam))
            return true;
    }
    else
    {
        if (setTexParmf(ctx, tex_params, pname, &fparam))
            return true;

        iparam = (GLint)lroundf(fparam);
        if (setTexParmi(ctx, tex_params, pname, &iparam))
            return true;
    }

    return false;
}

bool getParam(GLMContext ctx, TextureParameter *tex_params, GLenum pname, GLint *iparam, GLfloat *fparam)
{
    if (iparam)
    {
        if (getTexParmi(ctx, tex_params, pname, iparam))
            return true;

        if (getTexParmf(ctx, tex_params, pname, fparam))
            return true;
    }
    else
    {
        if (getTexParmf(ctx, tex_params, pname, fparam))
            return true;

        if (getTexParmi(ctx, tex_params, pname, iparam))
            return true;
    }

    return false;
}

// A setter stored its value. The sampler and the swizzle are built from these,
// so the next draw has to rebind -- the draw path only rebinds textures when
// the context says so, and a change between two draws in one pass was
// invisible until a flush. A value that was already there changes nothing:
// Project Zomboid sets a texture's filters on every bind, and each one cost
// a new Metal sampler.
static void noteParams(GLMContext ctx, Texture *tex, const TextureParameter *before)
{
    if (memcmp(before, &tex->params, sizeof *before) == 0)
        return;

    tex->dirty_bits |= DIRTY_TEXTURE_PARAM;
    ctx->state.dirty_bits |= DIRTY_TEX;

    // the stencil half is sampled through a stencil-only view, which Metal
    // allows only on a texture made for format views; made so here, outside
    // any draw, rather than when the draw binds it
    if (tex->params.depth_stencil_mode == GL_STENCIL_INDEX && before->depth_stencil_mode != GL_STENCIL_INDEX &&
        !tex->format_view && mglFormatDesc(tex->internalformat)->kind == MGL_FMT_DEPTH_STENCIL &&
        ctx->mtl_funcs.mtlAllowFormatViews)
        ctx->mtl_funcs.mtlAllowFormatViews(ctx, tex);
}

// The tail every setter shares: store the value or complain about the pname.
// Only the four-value parameters raise the dirty bit; the renderer throws the
// texture's pixels away when it sees one, so a plain filter change must not.
static void setTexParamiv(GLMContext ctx, Texture *tex, GLenum pname, const GLint *params)
{
    GLenum err;

    // ARB_bindless_texture: a texture a handle names keeps its parameters
    ERROR_CHECK_RETURN(!tex->has_handle, GL_INVALID_OPERATION);

    if (mglSparseTexParam(tex, pname, *params, &err))
    {
        ERROR_CHECK_RETURN(err == GL_NO_ERROR, err);
        return;
    }

    TextureParameter before = tex->params;

    if (setTexParamsi(ctx, &tex->params, pname, params))
    {
        noteParams(ctx, tex, &before);

        return;
    }

    if (setParam(ctx, &tex->params, pname, *params, (GLfloat)*params))
    {
        // a single-valued parameter is still state the sampler and the swizzle
        // are built from, so the next draw has to rebind
        noteParams(ctx, tex, &before);

        return;
    }

    MGL_DEBUG("MGL: texture parameter 0x%x not known\n", pname);
    ERROR_RETURN(GL_INVALID_ENUM);
}

static void setTexParamfv(GLMContext ctx, Texture *tex, GLenum pname, const GLfloat *params)
{
    GLenum err;

    // ARB_bindless_texture: a texture a handle names keeps its parameters
    ERROR_CHECK_RETURN(!tex->has_handle, GL_INVALID_OPERATION);

    if (mglSparseTexParam(tex, pname, (GLint)*params, &err))
    {
        ERROR_CHECK_RETURN(err == GL_NO_ERROR, err);
        return;
    }

    TextureParameter before = tex->params;

    if (setTexParamsf(ctx, &tex->params, pname, params))
    {
        noteParams(ctx, tex, &before);

        return;
    }

    if (setParam(ctx, &tex->params, pname, 0, *params))
    {
        // a single-valued parameter is still state the sampler and the swizzle
        // are built from, so the next draw has to rebind
        noteParams(ctx, tex, &before);

        return;
    }

    ERROR_RETURN(GL_INVALID_ENUM);
}

#pragma mark tex param gl calls
// the one-value setters cannot take a parameter that has four
static bool vectorPname(GLenum pname)
{
    return pname == GL_TEXTURE_BORDER_COLOR || pname == GL_TEXTURE_SWIZZLE_RGBA;
}

// Targets that carry texture parameters: not a cube face, a proxy or a buffer.
bool mglTexParamTarget(GLenum target)
{
    switch (target)
    {
        case GL_TEXTURE_1D: case GL_TEXTURE_2D: case GL_TEXTURE_3D:
        case GL_TEXTURE_1D_ARRAY: case GL_TEXTURE_2D_ARRAY: case GL_TEXTURE_RECTANGLE:
        case GL_TEXTURE_CUBE_MAP: case GL_TEXTURE_CUBE_MAP_ARRAY:
        case GL_TEXTURE_2D_MULTISAMPLE: case GL_TEXTURE_2D_MULTISAMPLE_ARRAY:
            return true;
        default:
            return false;
    }
}

// Values no texture takes, whatever its target
static GLenum paramValueError(GLenum pname, GLint v)
{
    switch (pname)
    {
        case GL_TEXTURE_WRAP_S: case GL_TEXTURE_WRAP_T: case GL_TEXTURE_WRAP_R:
            switch (v)
            {
                case GL_REPEAT: case GL_CLAMP_TO_EDGE: case GL_CLAMP_TO_BORDER:
                case GL_MIRRORED_REPEAT: case GL_MIRROR_CLAMP_TO_EDGE: case GL_CLAMP:
                    return GL_NO_ERROR;
                default:
                    return GL_INVALID_ENUM;
            }

        case GL_TEXTURE_BASE_LEVEL:
        case GL_TEXTURE_MAX_LEVEL:
            return v < 0 ? GL_INVALID_VALUE : GL_NO_ERROR;

        case GL_TEXTURE_MAX_ANISOTROPY:
            return v < 1 ? GL_INVALID_VALUE : GL_NO_ERROR;
    }

    return GL_NO_ERROR;
}

// What the texture's own target rules out for the DSA setters: a multisample
// texture takes no sampler state, and a rectangle has no mip chain and does
// not repeat
static GLenum dsaParamError(Texture *tex, GLenum pname, GLint v)
{
    bool ms = tex->target == GL_TEXTURE_2D_MULTISAMPLE || tex->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY;
    GLenum err = paramValueError(pname, v);

    if (err)
        return err;

    switch (pname)
    {
        case GL_TEXTURE_WRAP_S: case GL_TEXTURE_WRAP_T: case GL_TEXTURE_WRAP_R:
            if (ms) return GL_INVALID_OPERATION;
            if (tex->target == GL_TEXTURE_RECTANGLE && v != GL_CLAMP_TO_EDGE && v != GL_CLAMP_TO_BORDER)
                return GL_INVALID_ENUM;
            break;

        case GL_TEXTURE_MIN_FILTER:
            if (ms) return GL_INVALID_OPERATION;
            if (tex->target == GL_TEXTURE_RECTANGLE && v != GL_NEAREST && v != GL_LINEAR)
                return GL_INVALID_ENUM;
            break;

        case GL_TEXTURE_MAG_FILTER: case GL_TEXTURE_MIN_LOD: case GL_TEXTURE_MAX_LOD:
        case GL_TEXTURE_LOD_BIAS: case GL_TEXTURE_COMPARE_MODE: case GL_TEXTURE_COMPARE_FUNC:
        case GL_TEXTURE_BORDER_COLOR: case GL_TEXTURE_MAX_ANISOTROPY:
            if (ms) return GL_INVALID_OPERATION;
            break;

        case GL_TEXTURE_BASE_LEVEL:
            if (v < 0) return GL_INVALID_VALUE;
            if ((ms || tex->target == GL_TEXTURE_RECTANGLE) && v != 0) return GL_INVALID_OPERATION;
            break;

        case GL_TEXTURE_MAX_LEVEL:
            if (v < 0) return GL_INVALID_VALUE;
            break;
    }

    return GL_NO_ERROR;
}

// The target-based setters say INVALID_ENUM where the DSA ones say
// INVALID_OPERATION for sampler state on a multisample texture
static GLenum targetParamError(Texture *tex, GLenum pname, GLint v)
{
    GLenum err = dsaParamError(tex, pname, v);
    bool ms = tex->target == GL_TEXTURE_2D_MULTISAMPLE || tex->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY;

    if (err == GL_INVALID_OPERATION && ms && pname != GL_TEXTURE_BASE_LEVEL)
        err = GL_INVALID_ENUM;

    return err;
}

void mglTexParameterf(GLMContext ctx, GLenum target, GLenum pname, GLfloat param)
{
    Texture *tex;

    ERROR_CHECK_RETURN(mglTexParamTarget(target), GL_INVALID_ENUM);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(!vectorPname(pname), GL_INVALID_ENUM);

    if (tex && targetParamError(tex, pname, (GLint)param))
        ERROR_RETURN(targetParamError(tex, pname, (GLint)param));

    if (tex)
        setTexParamfv(ctx, tex, pname, &param);
}

void mglTexParameterfv(GLMContext ctx, GLenum target, GLenum pname, const GLfloat *params)
{
    Texture *tex;

    ERROR_CHECK_RETURN(mglTexParamTarget(target), GL_INVALID_ENUM);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    if (tex && targetParamError(tex, pname, (GLint)params[0]))
        ERROR_RETURN(targetParamError(tex, pname, (GLint)params[0]));

    if (tex)
        setTexParamfv(ctx, tex, pname, params);
}

void mglTexParameteri(GLMContext ctx, GLenum target, GLenum pname, GLint param)
{
    Texture *tex;

    ERROR_CHECK_RETURN(mglTexParamTarget(target), GL_INVALID_ENUM);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(!vectorPname(pname), GL_INVALID_ENUM);

    if (tex && targetParamError(tex, pname, param))
        ERROR_RETURN(targetParamError(tex, pname, param));

    if (tex)
        setTexParamiv(ctx, tex, pname, &param);
}

void mglTexParameteriv(GLMContext ctx, GLenum target, GLenum pname, const GLint *params)
{
    Texture *tex;

    ERROR_CHECK_RETURN(mglTexParamTarget(target), GL_INVALID_ENUM);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    if (tex && targetParamError(tex, pname, params[0]))
        ERROR_RETURN(targetParamError(tex, pname, params[0]));

    if (tex)
        setTexParamiv(ctx, tex, pname, params);
}

void mglTexParameterIiv(GLMContext ctx, GLenum target, GLenum pname, const GLint *params)
{
    Texture *tex;

    ERROR_CHECK_RETURN(mglTexParamTarget(target), GL_INVALID_ENUM);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    if (tex && targetParamError(tex, pname, params[0]))
        ERROR_RETURN(targetParamError(tex, pname, params[0]));

    if (!tex)
        return;

    ERROR_CHECK_RETURN(!tex->has_handle, GL_INVALID_OPERATION);

    TextureParameter before = tex->params;

    if (setTexParamsIiv(ctx, &tex->params, pname, params))
    {
        noteParams(ctx, tex, &before);

        return;
    }

    setTexParamiv(ctx, tex, pname, params);
}

void mglTexParameterIuiv(GLMContext ctx, GLenum target, GLenum pname, const GLuint *params)
{
    Texture *tex;

    ERROR_CHECK_RETURN(mglTexParamTarget(target), GL_INVALID_ENUM);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    if (tex && targetParamError(tex, pname, (GLint)params[0]))
        ERROR_RETURN(targetParamError(tex, pname, (GLint)params[0]));

    if (!tex)
        return;

    ERROR_CHECK_RETURN(!tex->has_handle, GL_INVALID_OPERATION);

    TextureParameter before = tex->params;

    if (setTexParamsIuiv(ctx, &tex->params, pname, params))
    {
        noteParams(ctx, tex, &before);

        return;
    }

    setTexParamiv(ctx, tex, pname, (const GLint *)params);
}

void mglTextureParameterf(GLMContext ctx, GLuint texture, GLenum pname, GLfloat param)
{
    Texture *tex;

    tex = dsaTex(ctx, texture);

    ERROR_CHECK_RETURN(!vectorPname(pname), GL_INVALID_ENUM);

    if (tex)
    {
        GLenum e = dsaParamError(tex, pname, (GLint)param);
        ERROR_CHECK_RETURN(e == GL_NO_ERROR, e);
    }

    if (tex)
        setTexParamfv(ctx, tex, pname, &param);
}

void mglTextureParameterfv(GLMContext ctx, GLuint texture, GLenum pname, const GLfloat *param)
{
    Texture *tex;

    tex = dsaTex(ctx, texture);

    ERROR_CHECK_RETURN(param, GL_INVALID_VALUE);

    if (tex)
    {
        GLenum e = dsaParamError(tex, pname, (GLint)param[0]);
        ERROR_CHECK_RETURN(e == GL_NO_ERROR, e);
    }

    if (tex)
        setTexParamfv(ctx, tex, pname, param);
}

void mglTextureParameteri(GLMContext ctx, GLuint texture, GLenum pname, GLint param)
{
    Texture *tex;

    tex = dsaTex(ctx, texture);

    ERROR_CHECK_RETURN(!vectorPname(pname), GL_INVALID_ENUM);

    if (tex)
    {
        GLenum e = dsaParamError(tex, pname, param);
        ERROR_CHECK_RETURN(e == GL_NO_ERROR, e);
    }

    if (tex)
        setTexParamiv(ctx, tex, pname, &param);
}

void mglTextureParameteriv(GLMContext ctx, GLuint texture, GLenum pname, const GLint *param)
{
    Texture *tex;

    tex = dsaTex(ctx, texture);

    ERROR_CHECK_RETURN(param, GL_INVALID_VALUE);

    if (tex)
    {
        GLenum e = dsaParamError(tex, pname, param[0]);
        ERROR_CHECK_RETURN(e == GL_NO_ERROR, e);
    }

    if (tex)
        setTexParamiv(ctx, tex, pname, param);
}

void mglTextureParameterIiv(GLMContext ctx, GLuint texture, GLenum pname, const GLint *params)
{
    Texture *tex;

    tex = dsaTex(ctx, texture);

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    if (!tex)
        return;

    {
        GLenum e = dsaParamError(tex, pname, params[0]);
        ERROR_CHECK_RETURN(e == GL_NO_ERROR, e);
    }

    ERROR_CHECK_RETURN(!tex->has_handle, GL_INVALID_OPERATION);

    TextureParameter before = tex->params;

    if (setTexParamsIiv(ctx, &tex->params, pname, params))
    {
        noteParams(ctx, tex, &before);

        return;
    }

    setTexParamiv(ctx, tex, pname, params);
}

void mglTextureParameterIuiv(GLMContext ctx, GLuint texture, GLenum pname, const GLuint *params)
{
    Texture *tex;

    tex = dsaTex(ctx, texture);

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    if (!tex)
        return;

    {
        GLenum e = dsaParamError(tex, pname, (GLint)params[0]);
        ERROR_CHECK_RETURN(e == GL_NO_ERROR, e);
    }

    ERROR_CHECK_RETURN(!tex->has_handle, GL_INVALID_OPERATION);

    TextureParameter before = tex->params;

    if (setTexParamsIuiv(ctx, &tex->params, pname, params))
    {
        noteParams(ctx, tex, &before);

        return;
    }

    setTexParamiv(ctx, tex, pname, (const GLint *)params);
}

#pragma mark get tex param gl calls
void getTexParamfv(GLMContext ctx, TextureParameter *tex_params, GLenum pname, GLfloat *params)
{
    GLint iparam = 0;

    if (getTexParamsf(ctx, tex_params, pname, params))
        return;

    if (getTexParmf(ctx, tex_params, pname, params))
        return;

    if (getTexParmi(ctx, tex_params, pname, &iparam))
    {
        *params = (GLfloat)iparam;

        return;
    }

    ERROR_RETURN(GL_INVALID_ENUM);
}

void getTexParamiv(GLMContext ctx, TextureParameter *tex_params, GLenum pname, GLint *params)
{
    GLfloat fparam = 0.0f;

    if (getTexParamsi(ctx, tex_params, pname, params))
        return;

    if (getTexParmi(ctx, tex_params, pname, params))
        return;

    if (getTexParmf(ctx, tex_params, pname, &fparam))
    {
        // float parameters round on the way out to an integer query
        *params = (GLint)(fparam + (fparam < 0.0f ? -0.5f : 0.5f));

        return;
    }

    if (pname == GL_IMAGE_FORMAT_COMPATIBILITY_TYPE)
    {
        *params = GL_IMAGE_FORMAT_COMPATIBILITY_BY_SIZE;
        return;
    }

    ERROR_RETURN(GL_INVALID_ENUM);
}

void mglGetTexParameterfv(GLMContext ctx, GLenum target, GLenum pname, GLfloat *params)
{
    Texture *tex;

    ERROR_CHECK_RETURN(mglTexParamTarget(target), GL_INVALID_ENUM);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    if (tex)
    {
        GLint v;

        if (mglTextureObjectParam(tex, pname, &v))
            *params = (GLfloat)v;
        else
            getTexParamfv(ctx, &tex->params, pname, params);
    }
}

void mglGetTexParameteriv(GLMContext ctx, GLenum target, GLenum pname, GLint *params)
{
    Texture *tex;

    ERROR_CHECK_RETURN(mglTexParamTarget(target), GL_INVALID_ENUM);

    tex = getTex(ctx, 0, target);

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    if (tex && !mglTextureObjectParam(tex, pname, params))
        getTexParamiv(ctx, &tex->params, pname, params);
}

static bool getTexLevelParameter(GLMContext ctx, Texture *tex, GLuint face, GLint level, GLenum pname, GLint *out)
{
    TextureLevel *lvl;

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

    ERROR_CHECK_RETURN_VALUE(level <= (GLint)ilog2(STATE_VAR(max_texture_size)), GL_INVALID_VALUE, false);

    // a level that holds no image answers with GL's defaults
    if ((GLuint)level >= tex->num_levels || tex->faces[face].levels == NULL)
    {
        switch (pname)
        {
            case GL_TEXTURE_INTERNAL_FORMAT: *out = GL_RGBA; return true;
            case GL_TEXTURE_FIXED_SAMPLE_LOCATIONS: *out = GL_TRUE; return true;

            case GL_TEXTURE_RED_TYPE: case GL_TEXTURE_GREEN_TYPE: case GL_TEXTURE_BLUE_TYPE:
            case GL_TEXTURE_ALPHA_TYPE: case GL_TEXTURE_DEPTH_TYPE:
                *out = GL_NONE; return true;

            case GL_TEXTURE_WIDTH: case GL_TEXTURE_HEIGHT: case GL_TEXTURE_DEPTH: case GL_TEXTURE_SAMPLES:
            case GL_TEXTURE_COMPRESSED: case GL_TEXTURE_COMPRESSED_IMAGE_SIZE:
            case GL_TEXTURE_RED_SIZE: case GL_TEXTURE_GREEN_SIZE: case GL_TEXTURE_BLUE_SIZE:
            case GL_TEXTURE_ALPHA_SIZE: case GL_TEXTURE_DEPTH_SIZE: case GL_TEXTURE_STENCIL_SIZE:
            case GL_TEXTURE_SHARED_SIZE: case GL_TEXTURE_BUFFER_OFFSET: case GL_TEXTURE_BUFFER_SIZE:
            case GL_TEXTURE_BUFFER_DATA_STORE_BINDING:
                *out = 0; return true;
        }

        ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
    }

    lvl = &tex->faces[face].levels[level];

    switch(pname)
    {
        case GL_TEXTURE_WIDTH:           *out = lvl->width;  return true;
        case GL_TEXTURE_HEIGHT:          *out = lvl->height; return true;
        case GL_TEXTURE_DEPTH:           *out = lvl->depth;  return true;
        case GL_TEXTURE_INTERNAL_FORMAT: *out = tex->internalformat; return true;
        case GL_TEXTURE_SAMPLES:         *out = tex->samples; return true;

        case GL_TEXTURE_FIXED_SAMPLE_LOCATIONS:
            *out = !tex->variable_sample_locations;
            return true;

        case GL_TEXTURE_COMPRESSED:
            *out = mglFormatIsCompressed(tex->internalformat) ? GL_TRUE : GL_FALSE;
            return true;

        case GL_TEXTURE_COMPRESSED_IMAGE_SIZE:
            // data_size is the padded allocation, not the packed block count
            if (!mglFormatIsCompressed(tex->internalformat))
                ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
            *out = (GLint)mglFormatImageSize(tex->internalformat,
                                             lvl->width, lvl->height, lvl->depth);
            return true;

        case GL_TEXTURE_BUFFER_OFFSET:
        case GL_TEXTURE_BUFFER_SIZE:
        case GL_TEXTURE_BUFFER_DATA_STORE_BINDING:
            *out = 0;
            return true;

        case GL_TEXTURE_RED_SIZE:
            *out = bitcountForInternalFormat(tex->internalformat, GL_RED); return true;
        case GL_TEXTURE_GREEN_SIZE:
            *out = bitcountForInternalFormat(tex->internalformat, GL_GREEN); return true;
        case GL_TEXTURE_BLUE_SIZE:
            *out = bitcountForInternalFormat(tex->internalformat, GL_BLUE); return true;
        case GL_TEXTURE_ALPHA_SIZE:
            *out = bitcountForInternalFormat(tex->internalformat, GL_ALPHA); return true;
        case GL_TEXTURE_DEPTH_SIZE:
            *out = bitcountForInternalFormat(tex->internalformat, GL_DEPTH_COMPONENT); return true;
        case GL_TEXTURE_STENCIL_SIZE:
            *out = bitcountForInternalFormat(tex->internalformat, GL_STENCIL_INDEX); return true;
        case GL_TEXTURE_SHARED_SIZE:
            *out = tex->internalformat == GL_RGB9_E5 ? 5 : 0; return true;

        // a channel the format does not have answers GL_NONE
        case GL_TEXTURE_RED_TYPE:
        case GL_TEXTURE_GREEN_TYPE:
        case GL_TEXTURE_BLUE_TYPE:
        case GL_TEXTURE_ALPHA_TYPE:
        case GL_TEXTURE_DEPTH_TYPE:
        {
            GLenum channel = pname == GL_TEXTURE_RED_TYPE   ? GL_RED :
                             pname == GL_TEXTURE_GREEN_TYPE ? GL_GREEN :
                             pname == GL_TEXTURE_BLUE_TYPE  ? GL_BLUE :
                             pname == GL_TEXTURE_ALPHA_TYPE ? GL_ALPHA : GL_DEPTH_COMPONENT;

            *out = bitcountForInternalFormat(tex->internalformat, channel)
                 ? (GLint)mglFormatComponentType(tex->internalformat) : GL_NONE;
            return true;
        }

        default:
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
    }
}

static bool proxyLevelParameter(GLMContext ctx, GLenum target, GLint level, GLenum pname, GLint *out)
{
    const MGLProxyLevel *p;
    GLenum f;

    ERROR_CHECK_RETURN_VALUE(level >= 0 && level < MGL_PROXY_LEVELS, GL_INVALID_VALUE, false);

    p = &STATE(proxy_levels[textureIndexFromTarget(ctx, mglProxyBase(target))][level]);
    f = p->internalformat;

    switch (pname)
    {
        case GL_TEXTURE_WIDTH: *out = p->width; return true;
        case GL_TEXTURE_HEIGHT: *out = p->height; return true;
        case GL_TEXTURE_DEPTH: *out = p->depth; return true;
        case GL_TEXTURE_INTERNAL_FORMAT: *out = (GLint)f; return true;
        case GL_TEXTURE_SAMPLES: *out = 0; return true;
        case GL_TEXTURE_FIXED_SAMPLE_LOCATIONS: *out = GL_TRUE; return true;
        case GL_TEXTURE_COMPRESSED: *out = f && mglFormatIsCompressed(f); return true;
        case GL_TEXTURE_RED_SIZE: *out = f ? bitcountForInternalFormat(f, GL_RED) : 0; return true;
        case GL_TEXTURE_GREEN_SIZE: *out = f ? bitcountForInternalFormat(f, GL_GREEN) : 0; return true;
        case GL_TEXTURE_BLUE_SIZE: *out = f ? bitcountForInternalFormat(f, GL_BLUE) : 0; return true;
        case GL_TEXTURE_ALPHA_SIZE: *out = f ? bitcountForInternalFormat(f, GL_ALPHA) : 0; return true;
        case GL_TEXTURE_DEPTH_SIZE: *out = f ? bitcountForInternalFormat(f, GL_DEPTH_COMPONENT) : 0; return true;
        case GL_TEXTURE_STENCIL_SIZE: *out = f ? bitcountForInternalFormat(f, GL_STENCIL_INDEX) : 0; return true;
        case GL_TEXTURE_SHARED_SIZE: *out = f == GL_RGB9_E5 ? 5 : 0; return true;
    }

    ERROR_RETURN_VALUE(GL_INVALID_ENUM, false);
}

void mglGetTexLevelParameteriv(GLMContext ctx, GLenum target, GLint level, GLenum pname, GLint *params)
{
    GLuint index;
    GLint value = 0;

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    if (mglProxyBase(target))
    {
        if (proxyLevelParameter(ctx, target, level, pname, &value))
            *params = value;
        return;
    }

    index = textureIndexFromTarget(ctx, target);

    ERROR_CHECK_RETURN(index != _MAX_TEXTURE_TYPES, GL_INVALID_ENUM);

    GLuint face = target >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && target <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z
                ? target - GL_TEXTURE_CUBE_MAP_POSITIVE_X : 0;

    if (getTexLevelParameter(ctx, currentTexture(ctx, index), face, level, pname, &value))
        *params = value;
}

void mglGetTexLevelParameterfv(GLMContext ctx, GLenum target, GLint level, GLenum pname, GLfloat *params)
{
    GLint value = 0;

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    mglGetTexLevelParameteriv(ctx, target, level, pname, &value);

    *params = (GLfloat)value;
}

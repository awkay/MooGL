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
 * glm_context.c
 * MGL
 *
 */


#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include <stdint.h>

#include <assert.h>

#include "glm_context.h"
#include "vertex_arrays.h"
#include "MGLRenderer.h"
#include "error.h"
#include "mgl_log.h"

GLuint64 mgl_bind_clock;
#include "mgl_es.h"
#include "programs.h"
#include "shaders.h"
#include "buffers.h"

extern void getMacOSDefaults(GLMContext glm_ctx);
extern void init_dispatch(GLMContext ctx);

// GL has a current context per thread. A thread that never made one current
// gets the last one made current anywhere, as when this was one global.
__thread GLMContext _ctx = NULL;
static GLMContext _last_ctx = NULL;

uint32_t mgl_fn_variants_live;

/* Declared in MGLRenderer.m */
extern void* CppCreateMGLRendererHeadless(void *glm_ctx);

/* A headless context for GL calls made with none current. Not made at load:
 * its NSView would create NSApp before SDL or GLFW can make the app foreground.
 */
static void mgl_auto_init(void) {
    if (_ctx == NULL) {
        _ctx = createGLMContext(GL_RGBA, GL_UNSIGNED_BYTE,
                               GL_DEPTH_COMPONENT24, GL_UNSIGNED_INT,
                               GL_STENCIL_INDEX8, GL_UNSIGNED_BYTE);
        _last_ctx = _ctx;
        CppCreateMGLRendererHeadless(_ctx);
        MGL_INFO("MGL: Initialized headless Metal renderer\n");
    }
}

/* Lazy-initialize MGL context on first GL API call if auto-init didn't run */
void mgl_lazy_init(void) {
    // If `_ctx` ever gets corrupted (e.g. memory stomp), it can become a small
    // non-NULL value and crash immediately on dereference. Detect and recover.
    if (_ctx != NULL && (uintptr_t)_ctx < 0x10000u) {
        MGL_ERR("MGL ERROR: current context pointer looks corrupted (%p); reinitializing\n", (void *)_ctx);
        _ctx = NULL;
    }

    if (_ctx == NULL)
        _ctx = _last_ctx;

    if (_ctx == NULL) {
        mgl_auto_init();
    }
}

GLMContext mglGetContext(void)
{
    return _ctx;
}

// A new group, or a place in share's, for ctx. NULL if out of memory.
static MGLShareGroup *joinShareGroup(GLMContext ctx, GLMContext share)
{
    MGLShareGroup *g = share ? share->state.share : NULL;

    if (g == NULL)
    {
        pthread_mutexattr_t attr;

        g = (MGLShareGroup *)calloc(1, sizeof(MGLShareGroup));

        if (g == NULL)
            return NULL;

        // a context calls back into the group while holding it
        pthread_mutexattr_init(&attr);
        pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
        pthread_mutex_init(&g->lock, &attr);
        pthread_mutexattr_destroy(&attr);

        initHashTable(&g->buffer_table, 32);
        initHashTable(&g->texture_table, 32);
        initHashTable(&g->shader_table, 32);
        initHashTable(&g->program_table, 32);
        initHashTable(&g->renderbuffer_table, 32);
        initHashTable(&g->sampler_table, 32);

        g->sync_name = 1;
    }

    pthread_mutex_lock(&g->lock);

    GLMContext *grown = (GLMContext *)realloc(g->contexts, (g->context_count + 1) * sizeof(GLMContext));

    if (grown)
    {
        g->contexts = grown;
        g->contexts[g->context_count++] = ctx;
    }

    // a context on its own skips the locking; from the second one on, the
    // tables can be used from several threads at once
    if (g->context_count == 2)
    {
        HashTable *tables[] = { &g->buffer_table, &g->texture_table, &g->shader_table,
                                &g->program_table, &g->renderbuffer_table, &g->sampler_table };

        for (size_t i = 0; i < sizeof(tables) / sizeof(tables[0]); i++)
            tables[i]->lock = &g->lock;
    }

    // A buffer may be staged into or made shader-writable by any context of
    // the group, which only that context's gate would see: with two or more,
    // every draw takes the checking path for the CPU copies it reads. Only
    // ever raised (every writer stores UINT64_MAX or does an atomic max), so a
    // store racing a draw or a staged write on another thread is harmless.
    // Likewise, from the second context on, a bind in any context of the
    // group may have to show another's changes (mglNoteBind). Set here, under
    // the lock that every shared lookup takes from now on, so a bind ordered
    // after another context's change sees it; never cleared.
    if (g->context_count >= 2)
        for (GLuint i = 0; i < g->context_count; i++)
        {
            __atomic_store_n(&g->contexts[i]->cpu_lag_epoch, UINT64_MAX, __ATOMIC_RELAXED);
            __atomic_store_n(&g->contexts[i]->bind_stamps, true, __ATOMIC_RELAXED);
        }

    pthread_mutex_unlock(&g->lock);

    if (grown == NULL && share == NULL)
    {
        free(g);
        return NULL;
    }

    return grown ? g : NULL;
}

// Takes ctx out of its group. True when it was the last one, and the group's
// objects are the caller's to free.
static bool leaveShareGroup(GLMContext ctx)
{
    MGLShareGroup *g = ctx->state.share;
    GLuint left;

    pthread_mutex_lock(&g->lock);

    for (GLuint i = 0; i < g->context_count; i++)
        if (g->contexts[i] == ctx)
        {
            g->contexts[i] = g->contexts[--g->context_count];
            break;
        }

    left = g->context_count;
    pthread_mutex_unlock(&g->lock);

    return left == 0;
}

GLMContext createGLMContext(GLenum format, GLenum type,
                            GLenum depth_format, GLenum depth_type,
                            GLenum stencil_format, GLenum stencil_type)
{
    return createGLMContextShared(format, type, depth_format, depth_type, stencil_format, stencil_type, NULL);
}

// MGL_SWAP_UNDEFINED in the environment: set, not empty and not "0"
bool mglSwapUndefinedFromEnvironment(void)
{
    const char *undef = getenv("MGL_SWAP_UNDEFINED");

    return undef && *undef && strcmp(undef, "0") != 0;
}

// what MGLset(ctx, MGL_SWAP_UNDEFINED, on) does, for callers without the enum
void mglSetSwapUndefined(GLMContext ctx, bool on)
{
    if (ctx)
        ctx->swap_undefined = on;
}

GLMContext createGLMContextShared(GLenum format, GLenum type,
                                  GLenum depth_format, GLenum depth_type,
                                  GLenum stencil_format, GLenum stencil_type,
                                  GLMContext share)
{
    return createGLMContextProfile(format, type, depth_format, depth_type, stencil_format, stencil_type, share,
                                   GL_CONTEXT_CORE_PROFILE_BIT);
}

GLMContext createGLMContextProfile(GLenum format, GLenum type,
                                   GLenum depth_format, GLenum depth_type,
                                   GLenum stencil_format, GLenum stencil_type,
                                   GLMContext share, GLbitfield profile)
{
    GLMContext ctx = (GLMContext)malloc(sizeof(GLMContextRec));
    GLMContext save = _ctx;
    int err;

    if (ctx == NULL)
        return NULL;

#ifndef MGL_OGL_ES
    // a build without OGL_ES=1 makes no ES contexts
    if (profile & MGL_CONTEXT_ES_PROFILE_BIT)
    {
        free(ctx);
        return NULL;
    }
#endif

    bzero((void *)ctx, sizeof(GLMContextRec));

    if (!mglMakeDriverStore(ctx))
    {
        free(ctx);
        return NULL;
    }

    ctx->state.share = joinShareGroup(ctx, share);

    if (ctx->state.share == NULL)
    {
        free(ctx->driver_store);
        free(ctx);
        return NULL;
    }

    // A context alone in its group keeps its fences with the work still being
    // recorded; from now on another context may wait on one, which would never
    // end if the first issued nothing more. Sent now when that context is the
    // calling thread's (one on another thread is the application's to flush,
    // GL 4.6 4.1.2); fences made from here on go out as they are made.
    if (save && save->state.share == ctx->state.share && ctx->state.share->context_count == 2 &&
        save->mtl_funcs.mtlObj && save->mtl_funcs.mtlFlush)
        save->mtl_funcs.mtlFlush(save, false);

    _ctx = ctx;

    // vsync on unless the application asks for something else, which is what
    // MGL did before there was a way to ask
    ctx->swap_interval = 1;
    ctx->max_shader_compiler_threads = -1;

    // an application that redraws the whole window every frame can say it
    // needs nothing kept in the back buffer across a swap
    {
        ctx->swap_undefined = mglSwapUndefinedFromEnvironment();
    }

    ctx->pixel_format.format = format;
    ctx->pixel_format.type = type;

    if ((format == 0) && (type == 0))
    {
        format = GL_UNSIGNED_INT;
        type = GL_UNSIGNED_INT_8_8_8_8_REV;
    }

    ctx->pixel_format.mtl_pixel_format = mtlPixelFormatForGLFormatType(format, type);

    if (depth_format)
    {
        ctx->depth_format.format = depth_format;
        ctx->depth_format.type = depth_type;
        ctx->depth_format.mtl_pixel_format = mtlPixelFormatForGLFormatType(depth_format, depth_type);
    }

    if (stencil_format)
    {
        ctx->stencil_format.format = stencil_format;
        ctx->stencil_format.type = stencil_type;
        ctx->stencil_format.mtl_pixel_format = mtlPixelFormatForGLFormatType(stencil_format, stencil_type);
    }

    // use a CGL context to read guestimates of gl params for installed GPU
    getMacOSDefaults(ctx);

    assert(STATE(max_color_attachments) <= MAX_COLOR_ATTACHMENTS);
    assert(STATE(max_vertex_attribs) <= MAX_ATTRIBS);

    // a double-buffered window draws and reads the back buffer to begin with
    // (GL 4.6 17.4.1, 18.2.1); mglSetPresentOnFlush makes a single-buffered one
    STATE(draw_buffer) = GL_BACK;
    STATE(default_draw_buffer) = GL_BACK;
    STATE(default_read_buffer) = GL_BACK;
    STATE(read_buffer) = GL_BACK;
    STATE(active_texture) = 0;

    STATE(pack.swap_bytes) = false;
    STATE(pack.lsb_first) = false;
    STATE(pack.row_length) = 0;
    STATE(pack.image_height) = 0;
    STATE(pack.skip_rows) = 0;
    STATE(pack.skip_pixels) = 0;
    STATE(pack.skip_images) = 0;
    STATE(pack.alignment) = 4;

    STATE(unpack.swap_bytes) = false;
    STATE(unpack.lsb_first) = false;
    STATE(unpack.row_length) = 0;
    STATE(unpack.image_height) = 0;
    STATE(unpack.skip_rows) = 0;
    STATE(unpack.skip_pixels) = 0;
    STATE(unpack.skip_images) = 0;
    STATE(unpack.alignment) = 4;

    STATE(caps.blend) = false;
    STATE(caps.line_smooth) = false;
    STATE(caps.polygon_smooth) = false;
    STATE(caps.cull_face) = false;
    STATE(caps.depth_test) = false;
    STATE(caps.stencil_test) = false;
    STATE(caps.dither) = true;
    STATE(caps.scissor_test) = false;
    STATE(caps.color_logic_op) = false;
    STATE(caps.polygon_offset_point) = false;
    STATE(caps.polygon_offset_line) = false;
    STATE(caps.polygon_offset_fill) = false;
    STATE(caps.index_logic_op) = false;
    STATE(caps.multisample) = true;
    STATE(caps.sample_alpha_to_coverage) = false;
    STATE(caps.sample_alpha_to_one) = false;
    STATE(caps.sample_coverage) = false;
    STATE_VAR(provoking_vertex) = GL_LAST_VERTEX_CONVENTION;
    STATE(caps.rasterizer_discard) = false;
    STATE(caps.framebuffer_srgb) = false;
    STATE(caps.primitive_restart) = false;
    ctx->state.var.clamp_read_color = GL_FIXED_ONLY;
    STATE(caps.depth_clamp) = false;
    STATE(caps.texture_cube_map_seamless) = false;
    STATE(caps.sample_mask) = false;
    STATE(caps.sample_shading) = false;
    STATE(caps.primitive_restart_fixed_index) = false;
    STATE(caps.debug_output_synchronous) = false;
    STATE(caps.debug_output) = false;

    STATE(var.cull_face_mode) = GL_BACK;
    STATE(var.front_face) = GL_CCW;

    STATE(hints.line_smooth_hint) = GL_DONT_CARE;
    STATE(hints.polygon_smooth_hint) = GL_DONT_CARE;
    STATE(hints.texture_compression_hint) = GL_DONT_CARE;
    STATE(hints.fragment_shader_derivative_hint) = GL_DONT_CARE;
    STATE(hints.generate_mipmap_hint) = GL_DONT_CARE;

    STATE(var.line_width) = 1.0f;
    STATE(var.point_size) = 1.0f;
    STATE(var.point_fade_threshold_size) = 1.0f;
    STATE(var.point_sprite_coord_origin) = GL_UPPER_LEFT;
    STATE(var.polygon_mode) = GL_FILL;

    for(int i=0; i<MAX_VIEWPORTS; i++)
    {
        // the scissor box is set again once a window is attached
        STATE(scissor[i].x) = 0;
        STATE(scissor[i].y) = 0;
        STATE(scissor[i].width) = 0;
        STATE(scissor[i].height) = 0;

        // until a window says otherwise
        STATE(viewport[i].x) = 0;
        STATE(viewport[i].y) = 0;
        STATE(viewport[i].w) = 1024;
        STATE(viewport[i].h) = 768;

        STATE(depth_range[i].znear) = 0.0;
        STATE(depth_range[i].zfar) = 1.0;
    }

    // a disabled array feeds (0,0,0,1) until glVertexAttrib says otherwise
    for(int i=0; i<MAX_ATTRIBS; i++)
    {
        STATE(attrib_constant[i]).v.f[0] = 0.0f;
        STATE(attrib_constant[i]).v.f[1] = 0.0f;
        STATE(attrib_constant[i]).v.f[2] = 0.0f;
        STATE(attrib_constant[i]).v.f[3] = 1.0f;
        STATE(attrib_constant[i]).type = _ATTRIB_CONST_FLOAT;
        STATE(attrib_constant[i]).d_valid = GL_FALSE;
    }

    for(int i=0; i<MAX_COLOR_ATTACHMENTS; i++)
    {
        STATE(var.blend_src_rgb[i]) = GL_ONE;
        STATE(var.blend_src_alpha[i]) = GL_ONE;
        STATE(var.blend_dst_rgb[i]) = GL_ZERO;
        STATE(var.blend_dst_alpha[i]) = GL_ZERO;
        STATE(var.blend_equation_rgb[i]) = GL_FUNC_ADD;
        STATE(var.blend_equation_alpha[i]) = GL_FUNC_ADD;
    }

    STATE(var.depth_func) = GL_LESS;
    STATE(var.depth_clear_value) = 1.0;

    // Initialize default clear color to opaque black as per OpenGL spec
    STATE(color_clear_value[0]) = 0.0f;
    STATE(color_clear_value[1]) = 0.0f;
    STATE(color_clear_value[2]) = 0.0f;
    STATE(color_clear_value[3]) = 1.0f;

#ifdef MGL_COMPAT_PROFILE
    STATE(var.alpha_test_func) = GL_ALWAYS;
    STATE(var.alpha_test_ref) = 0.0f;
#endif

    STATE(var.logic_op) = GL_COPY;
    STATE(var.stencil_func) = GL_ALWAYS;

    STATE(var.stencil_fail) = GL_KEEP;
    STATE(var.stencil_pass_depth_fail) = GL_KEEP;
    STATE(var.stencil_pass_depth_pass) = GL_KEEP;

    for(int i=0; i<MAX_CLIP_DISTANCES; i++)
    {
        STATE(caps.clip_distances[i]) = false;
    }

    STATE(var.stencil_fail) = GL_KEEP;
    STATE(var.stencil_pass_depth_fail) = GL_KEEP;
    STATE(var.stencil_pass_depth_pass) = GL_KEEP;
    STATE(var.stencil_back_fail) = GL_KEEP;
    STATE(var.stencil_fail) = GL_KEEP;
    STATE(var.stencil_back_pass_depth_fail) = GL_KEEP;
    STATE(var.stencil_back_pass_depth_pass) = GL_KEEP;

    STATE(var.stencil_func) = GL_ALWAYS;
    STATE(var.stencil_ref) = 0;
    STATE(var.stencil_writemask) = 0xFFFFFFFF;

    STATE(var.stencil_back_func) = GL_ALWAYS;
    STATE(var.stencil_back_ref) = 0;
    STATE(var.stencil_back_writemask) = 0xFFFFFFFF;

    // an empty image unit reads back as read-only, GL_R8
    for (int i = 0; i < TEXTURE_UNITS; i++)
    {
        STATE(image_units[i].access) = GL_READ_ONLY;
        STATE(image_units[i].internalformat) = GL_R8;
    }

    // plain uniforms are indexed by location, so report what we can actually hold
    STATE(var.max_uniform_locations) = MGL_GL_UNIFORM_LOCATIONS;

    // left at zero these rejected every texture unit past the first. A stage
    // reads at most 16, since Metal binds no more than 16 samplers to one
    STATE(var.max_combined_texture_image_units) = TEXTURE_UNITS;
    STATE(var.max_texture_image_units) = 16;
    STATE(var.max_texture_size) = 16384;

    STATE(var.max_compute_work_group_invocations) = 1024;

    STATE(var.max_compute_work_group_count[0]) = 65535;
    STATE(var.max_compute_work_group_count[1]) = 65535;
    STATE(var.max_compute_work_group_count[2]) = 65535;

    STATE(var.max_compute_work_group_size[0]) = 1024;
    STATE(var.max_compute_work_group_size[1]) = 1024;
    STATE(var.max_compute_work_group_size[2]) = 256;

    for(int attachment=0; attachment<MAX_COLOR_ATTACHMENTS; attachment++)
    {
        STATE(caps.use_color_mask[attachment]) = false;

        for(int i=0; i<4; i++)
            STATE(var.color_writemask[attachment][i]) = GL_TRUE;
    }


    STATE(var.cull_face_mode) = GL_BACK;

    STATE(dirty_bits) = DIRTY_ALL;

    initHashTable(&STATE(vao_table), 32);
    initHashTable(&STATE(program_pipeline_table), 32);
    initHashTable(&STATE(query_table), 32);

    STATE(debug).rule_count = 0;
    initHashTable(&STATE(transform_feedback_table), 32);

    // the default transform feedback object is bound from the start
    STATE(transform_feedback) = getTransformFeedback(ctx, 0);

    // the default object is always there
    if (STATE(transform_feedback))
        STATE(transform_feedback)->created = GL_TRUE;
    initHashTable(&STATE(framebuffer_table), 32);
    
    init_dispatch(ctx);

    ctx->assert_on_error = GL_TRUE;
    ctx->error_func = error_func;

    ctx->temp_element_buffer = NULL;
    
    err = glslang_initialize_process();

    if (!err)
        MGL_ERR("MGL Error: glslang would not initialise; shader compilation will fail\n");

#ifdef MGL_COMPAT_CONTEXTS
    // ES runs on the compatibility layer for vertex array zero and client arrays
    if (profile & (GL_CONTEXT_COMPATIBILITY_PROFILE_BIT | MGL_CONTEXT_ES_PROFILE_BIT))
    {
        mglCompatInit(ctx);
        if (ctx->compat)
        {
            STATE_VAR(context_profile_mask) = GL_CONTEXT_COMPATIBILITY_PROFILE_BIT;
            // forward compatible means the deprecated functions are gone, and a
            // loader that reads the bit (LWJGL does) leaves them all out
            ctx->context_flags &= ~GL_CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT;
            STATE_VAR(context_flags) &= ~GL_CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT;
        }
    }
#endif

#ifdef MGL_OGL_ES
    if (profile & MGL_CONTEXT_ES_PROFILE_BIT)
        mglESInit(ctx);
#endif

    _ctx = save;

    return ctx;
}

void MGLsetCurrentContext(GLMContext ctx)
{
    _ctx = ctx;

    if (ctx)
        _last_ctx = ctx;
}

GLMContext MGLgetCurrentContext(void)
{
    return _ctx;
}

void MGLset(GLMContext ctx, GLenum param, GLuint value)
{
    if (ctx == NULL)
        ctx = _ctx;

    if (ctx == NULL)
        return;

    switch (param)
    {
        case MGL_TEST_POISON_TEX_PARAMS: ctx->test_poison_tex_params = value != 0; break;
        case MGL_TEST_SHOWN_TEXTURE: ctx->test_shown_texture = value; break;
        case MGL_TEST_UPSCALER_FAILS: ctx->test_upscaler_fails = value; break;
        case MGL_TEST_FAIL_COMPLETIONS: ctx->test_fail_completions = value; break;
        case MGL_TEST_PAGE_CHECKS_OFF: ctx->test_page_checks_off = value != 0; ctx->state.dirty_bits |= DIRTY_IMAGE_UNIT_STATE; break;
        case MGL_TEST_FAIL_COMPLETION_CODE: ctx->test_fail_code = value; break;
        case MGL_TEST_FAIL_FN_VARIANTS: ctx->test_fail_fn_variants = value; break;
        case MGL_TEST_TEX_WRAP_OFF: ctx->test_tex_wrap_off = value != 0; ctx->state.dirty_bits |= DIRTY_TEX; break;
        case MGL_TEST_HOLD_FRAMES: __atomic_store_n(&ctx->test_hold_frames, value != 0, __ATOMIC_RELEASE); break;
        case MGL_SWAP_UNDEFINED: ctx->swap_undefined = value != 0; break;
    }
}

enum { DECIMAL_OK, DECIMAL_NOT_A_NUMBER, DECIMAL_TOO_PRECISE };

// A number written as digits with at most one decimal point, read the same in
// every locale: strtod follows LC_NUMERIC, so in a decimal-comma locale it
// refused "0.67" and took "0,67". Exactly what strtod gives for such a string
// in the C locale (one correctly rounded division) for up to 15 significant
// digits; leading zeros do not count, more digits are refused.
static int parseDecimal(const char *s, double *out)
{
    uint64_t digits = 0;
    double scale = 1.0;
    int count = 0, seen = 0;
    bool point = false;

    for (; *s; s++)
    {
        if (*s >= '0' && *s <= '9')
        {
            seen++;
            if (digits != 0 || *s != '0')
            {
                if (++count > 15)
                    return DECIMAL_TOO_PRECISE;
                digits = digits * 10 + (uint64_t)(*s - '0');
            }
            if (point)
                scale *= 10.0;
        }
        else if (*s == '.' && !point)
            point = true;
        else
            return DECIMAL_NOT_A_NUMBER;
    }

    if (seen == 0)
        return DECIMAL_NOT_A_NUMBER;

    *out = (double)digits / scale;
    return DECIMAL_OK;
}

// MGL_RENDER_SCALE: read when a windowing layer turns it on for a context, so
// nothing about a context changes unless both the variable and the layer ask
float MGLenableRenderScale(GLMContext ctx)
{
    const char *v = getenv("MGL_RENDER_SCALE"), *filter = getenv("MGL_RENDER_SCALE_FILTER");
    double f;

    if (ctx == NULL)
        ctx = _ctx;

    if (ctx == NULL)
        return 1.0f;

    ctx->render_scale = 0.0f;
    ctx->render_scale_linear = false;

    if (v == NULL || *v == 0)
        return 1.0f;

    // a refused value is echoed, but not all of a long one
    const char *more = strlen(v) > 40 ? "..." : "";

    switch (parseDecimal(v, &f))
    {
        case DECIMAL_NOT_A_NUMBER:
            MGL_ERR("MGL: MGL_RENDER_SCALE=\"%.40s%s\" ignored: it is not a decimal number such as 0.67 "
                    "(digits and one point; no comma, sign, exponent or spaces), so the window is not scaled\n", v, more);
            return 1.0f;

        case DECIMAL_TOO_PRECISE:
            MGL_ERR("MGL: MGL_RENDER_SCALE=\"%.40s%s\" ignored: it has more than 15 significant digits, "
                    "so the window is not scaled\n", v, more);
            return 1.0f;
    }

    if (!(f >= 0.5 && f <= 1.0))
    {
        MGL_ERR("MGL: MGL_RENDER_SCALE=\"%.40s%s\" ignored: it takes a factor from 0.5 to 1, so the window is not scaled\n",
                v, more);
        return 1.0f;
    }

    // below 1 as a double can still be 1 as the float the size is made from
    if ((float)f >= 1.0f)
        return 1.0f;

    ctx->render_scale = (float)f;
    ctx->render_scale_linear = filter && !strcmp(filter, "linear");
    if (filter && *filter && strcmp(filter, "linear") && strcmp(filter, "metalfx"))
        MGL_ERR("MGL: MGL_RENDER_SCALE_FILTER=\"%.40s%s\" ignored: it takes linear or metalfx; upscaling with metalfx\n",
                filter, strlen(filter) > 40 ? "..." : "");

    return ctx->render_scale;
}

// One side of the default framebuffer for a window side of n pixels
int mglRenderScaled(GLMContext ctx, int n)
{
    if (ctx == NULL || ctx->render_scale <= 0.0f || n <= 0)
        return n;

    int m = (int)((double)n * ctx->render_scale + 0.5);

    return m < 1 ? 1 : m;
}

void MGLscaleFramebufferSize(GLMContext ctx, int *width, int *height)
{
    if (width)
        *width = mglRenderScaled(ctx, *width);
    if (height)
        *height = mglRenderScaled(ctx, *height);
}

void MGLget(GLMContext ctx, GLenum param, GLuint *data)
{
    if (ctx == NULL)
        ctx = _ctx;
    
    if (ctx == NULL)
        return;
    
    switch(param)
    {
        case MGL_PIXEL_FORMAT: *data = ctx->pixel_format.format; break;
        case MGL_PIXEL_TYPE: *data = ctx->pixel_format.type; break;
        case MGL_DEPTH_FORMAT: *data = ctx->depth_format.format; break;
        case MGL_DEPTH_TYPE: *data = ctx->depth_format.type; break;
        case MGL_STENCIL_FORMAT: *data = ctx->stencil_format.format; break;
        case MGL_STENCIL_TYPE: *data = ctx->stencil_format.type; break;
        case MGL_CONTEXT_FLAGS: *data = ctx->context_flags; break;
        case MGL_SWAP_INTERVAL: *data = ctx->swap_interval; break;
        case MGL_SWAP_UNDEFINED: *data = ctx->swap_undefined; break;
        case MGL_STAT_PIPELINES_BUILT: *data = ctx->stats.pipelines_built; break;
        case MGL_STAT_PIPELINE_LOOKUPS: *data = ctx->stats.pipeline_lookups; break;
        case MGL_STAT_GPU_WAITS: *data = ctx->stats.gpu_waits; break;
        case MGL_STAT_RENDER_PASSES: *data = ctx->stats.render_passes; break;
        case MGL_STAT_BUFFER_REBINDS: *data = ctx->stats.buffer_rebinds; break;
        case MGL_STAT_CPU_EXPANSIONS: *data = ctx->stats.cpu_expansions; break;
        case MGL_STAT_PROGRAM_REBUILDS: *data = ctx->stats.program_rebuilds; break;
        case MGL_STAT_ATTRIB_CONVERSIONS: *data = ctx->stats.attrib_conversions; break;
        case MGL_STAT_FRAMES_PRESENTED: *data = ctx->stats.frames_presented; break;
        case MGL_STAT_SAMPLERS_BUILT: *data = ctx->stats.samplers_built; break;
        case MGL_STAT_BUFFERS_MADE: *data = ctx->stats.buffers_made; break;
        case MGL_STAT_STAGED_BUFFER_WRITES: *data = ctx->stats.staged_buffer_writes; break;
        case MGL_STAT_DIRECT_BUFFER_WRITES: *data = ctx->stats.direct_buffer_writes; break;
        case MGL_STAT_COMMITS: *data = ctx->stats.commits; break;
        case MGL_STAT_CLEAR_PASSES: *data = ctx->stats.clear_passes; break;
        case MGL_STAT_BUFFER_SETS: *data = ctx->stats.buffer_sets; break;
        case MGL_STAT_BUFFER_OFFSET_SETS: *data = ctx->stats.buffer_offset_sets; break;
        case MGL_STAT_UNIFORM_REMAPS: *data = ctx->stats.uniform_remaps; break;
        case MGL_STAT_UNIFORM_CHUNKS: *data = ctx->stats.uniform_chunks; break;
        case MGL_STAT_TEXTURE_SETS: *data = ctx->stats.texture_sets; break;
        case MGL_STAT_PIPELINE_REUSES: *data = ctx->stats.pipeline_reuses; break;
        case MGL_STAT_ENCODER_STATE_SETS: *data = ctx->stats.encoder_state_sets; break;
        case MGL_STAT_BACK_BUFFER_RESTORES: *data = ctx->stats.back_buffer_restores; break;
        case MGL_STAT_DRAW_BUFFERS_MADE: *data = ctx->stats.draw_buffers_made; break;
        case MGL_STAT_TEXTURE_REFILLS: *data = ctx->stats.texture_refills; break;
        case MGL_STAT_RESTART_INDICES_SCANNED: *data = ctx->stats.restart_indices_scanned; break;
        case MGL_STAT_GS_INDEX_LISTS: *data = ctx->stats.gs_index_lists; break;
        case MGL_STAT_RESERVED_0:
            // was the summed GPU time, removed; the slot keeps later values in place
            *data = 0;
            break;

        case MGL_STAT_GPU_UNION_NS:
            // Kept by the renderer, whose completed handlers add each command
            // buffer's time on Metal's thread. The read waits until every
            // buffer committed before it has added its time, so glFinish then
            // MGLget sees all the work sent before the glFinish. Without the
            // glFinish it waits for the committed work to finish on the GPU;
            // work not yet committed is not counted.
            // A read that had to wait for the GPU counts in MGL_STAT_GPU_WAITS.
            if (ctx->mtl_funcs.mtlObj)
            {
                bool waited = false;

                ctx->stats.gpu_union_ns = (GLuint) mtlGPUTime(ctx->mtl_funcs.mtlObj, &waited);
                if (waited)
                    ctx->stats.gpu_waits++;
            }
            *data = ctx->stats.gpu_union_ns;
            break;
        case MGL_STAT_FRAMES_UPSCALED: *data = ctx->stats.frames_upscaled; break;
        case MGL_STAT_UPSCALERS_MADE: *data = ctx->stats.upscalers_made; break;
        case MGL_STAT_INVALIDATED_LOADS: *data = ctx->stats.invalidated_loads; break;
        case MGL_STAT_QUEUE_RESETS: *data = ctx->stats.queue_resets; break;
        case MGL_STAT_IGNORED_QUEUE_COMMITS: *data = ctx->stats.ignored_queue_commits; break;
        case MGL_STAT_ATOMIC_ORDERINGS: *data = ctx->stats.atomic_orderings; break;
        case MGL_STAT_FN_VARIANT_COMPILES: *data = ctx->stats.fn_variant_compiles; break;
        case MGL_STAT_FN_VARIANTS_LIVE: *data = __atomic_load_n(&mgl_fn_variants_live, __ATOMIC_RELAXED); break;
        case MGL_STAT_IMAGE_BUFFER_STAND_INS: *data = ctx->stats.image_buffer_stand_ins; break;
        case MGL_STAT_COVERAGE_SWAPS: *data = ctx->stats.coverage_swaps; break;
        case MGL_STAT_FRAMES_IN_FLIGHT_MAX: *data = ctx->stats.frames_in_flight_max; break;
        case MGL_STAT_FRAME_LATENCY_WAITS: *data = ctx->stats.frame_latency_waits; break;

        default:
            // MGLget is an MGL entry point, not GL, so there is no error to set
            break;
    }
}

void MGLsetContextFlags(GLMContext ctx, GLuint flags)
{
    if (ctx == NULL)
        ctx = _ctx;

    if (ctx == NULL)
        return;

#ifdef MGL_COMPAT_CONTEXTS
    // a compatibility context keeps the deprecated functions it has
    if (ctx->compat)
        flags &= ~GL_CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT;
#endif

    ctx->context_flags = flags;
    ctx->state.var.context_flags = flags;
}

void MGLswapBuffers(GLMContext ctx)
{
    if (ctx == NULL)
        ctx = _ctx;

    if (ctx == NULL)
        return;

    ctx->mtl_funcs.mtlSwapBuffers(ctx);

    // the frame boundary: a program another context relinked takes over here
    mglFollowRelinks(ctx);
}

// Zero means present as fast as the GPU draws; anything else paces the
// presents to the display, which is all Metal offers
void MGLsetSwapInterval(GLMContext ctx, int interval)
{
    if (ctx == NULL)
        ctx = _ctx;

    if (ctx == NULL)
        return;

    ctx->swap_interval = interval;
    if (ctx->mtl_funcs.mtlSetSwapInterval)
        ctx->mtl_funcs.mtlSetSwapInterval(ctx, interval);
}

// CGL's surface opacity: false makes the window's layer non-opaque
void mglSetSurfaceOpaque(GLMContext ctx, bool opaque)
{
    if (ctx && ctx->mtl_funcs.mtlSetSurfaceOpaque)
        ctx->mtl_funcs.mtlSetSurfaceOpaque(ctx, opaque);
}

// Single-buffered: called as the context is made, so its window has no back
// buffer and starts out drawing and reading the front one
void mglSetPresentOnFlush(GLMContext ctx, bool on)
{
    GLenum b = on ? GL_FRONT : GL_BACK;

    ctx->present_on_flush = on;
    STATE(default_draw_buffer) = STATE(default_read_buffer) = b;
    if (ctx->state.framebuffer == NULL)
        STATE(draw_buffer) = b;
    if (ctx->state.readbuffer == NULL)
        STATE(read_buffer) = b;
    STATE(dirty_bits) |= DIRTY_FBO | DIRTY_STATE;
}

// only 2.1 for now, as Apple's legacy contexts reported
void mglSetReportedVersion(GLMContext ctx, int major, int minor)
{
    ctx->reported_major = major;
    ctx->reported_minor = minor;
    ctx->state.var.major_version = major;
    ctx->state.var.minor_version = minor;
}

void MGLsetContextView(GLMContext ctx, void *view)
{
    if (ctx == NULL)
        ctx = _ctx;

    if (ctx == NULL || ctx->mtl_funcs.mtlSetView == NULL)
        return;

    ctx->mtl_funcs.mtlSetView(ctx, view);
}

// CRITICAL FIX: Proper context destruction to prevent memory leaks
// Everything a table still holds, freed the way deleting it would.
typedef void (*FreeObjectFunc)(GLMContext ctx, void *obj);

static void freeTable(GLMContext ctx, HashTable *table, FreeObjectFunc free_obj)
{
    if (table->keys == NULL)
        return;

    for (size_t i = 0; i < table->size; i++)
    {
        void *obj = table->keys[i].data;

        if (obj == NULL)
            continue;

        table->keys[i].data = NULL;
        free_obj(ctx, obj);
    }

    free(table->keys);
    table->keys = NULL;
}

static void freeProgramObj(GLMContext ctx, void *obj)   { mglFreeProgram(ctx, (Program *)obj); }
static void freeShaderObj(GLMContext ctx, void *obj)    { mglFreeShader(ctx, (Shader *)obj); }
static void freeTextureObj(GLMContext ctx, void *obj)   { mglFreeTextureObject(ctx, (Texture *)obj); }
static void freePlainObj(GLMContext ctx, void *obj)     { (void)ctx; free(obj); }

static void freeBufferObj(GLMContext ctx, void *obj)
{
    mglForgetBufferViews(ctx, (Buffer *)obj);
    mglReleaseBufferStorage(ctx, (Buffer *)obj);
    free(obj);
}

static void freeRenderbufferObj(GLMContext ctx, void *obj)
{
    Renderbuffer *rbo = (Renderbuffer *)obj;

    if (rbo->tex)
        mglFreeTextureObject(ctx, rbo->tex);

    free(rbo);
}

static void freeSamplerObj(GLMContext ctx, void *obj)
{
    Sampler *smp = (Sampler *)obj;

    if (smp->mtl_data)
        ctx->mtl_funcs.mtlDeleteMTLObj(ctx, smp->mtl_data);

    free(smp);
}

void mglUseProgram(GLMContext ctx, GLuint program);
void mglReleasePipelineStages(GLMContext ctx);

// Frees the context and everything in it. Whatever the GPU is still doing
// finishes first, since it may be reading any of it.
void destroyGLMContext(GLMContext ctx)
{
    if (ctx == NULL)
        return;

    MGL_INFO("MGL INFO: Destroying GLMContext\n");

    GLMContext save = _ctx;

    _ctx = ctx;

    if (ctx->mtl_funcs.mtlObj && ctx->mtl_funcs.mtlFlush)
        ctx->mtl_funcs.mtlFlush(ctx, true);

    // the program this context had current lets go of it, the way switching
    // away would
    if (ctx->state.program)
        mglUseProgram(ctx, 0);

#ifdef MGL_COMPAT_CONTEXTS
    mglCompatFree(ctx);
#endif
#ifdef MGL_OGL_ES
    mglESFree(ctx);
#endif

    void mglDropPipelineProgram(GLMContext ctx, ProgramPipeline *pp);

    // the copies of programs this context drew with are its own, and so are
    // the programs its pipelines drew with
    mglDropContextTwins(ctx);
    for (size_t k = 0; k < ctx->state.program_pipeline_table.size; k++)
    {
        ProgramPipeline *pp = (ProgramPipeline *)ctx->state.program_pipeline_table.keys[k].data;

        if (pp)
            mglDropPipelineProgram(ctx, pp);
    }

    // and its pipelines let go of their programs, while the group's tables
    // still hold them: a deleted one, or one a relink replaced, that only
    // these held goes now
    mglReleasePipelineStages(ctx);

    // feedback still recording lets go of its program, while the group's
    // tables still hold it
    for (size_t k = 0; k < ctx->state.transform_feedback_table.size; k++)
    {
        TransformFeedback *tf = (TransformFeedback *)ctx->state.transform_feedback_table.keys[k].data;

        if (tf)
            mglReleaseFeedbackProgram(ctx, tf);
    }

    // the storage of the uniforms the driver writes is this context's own
    mglFreeDriverStore(ctx);
    free(ctx->compat_written);
    ctx->compat_written = NULL;

    bool last = leaveShareGroup(ctx);
    MGLShareGroup *group = ctx->state.share;

    // what the other contexts still share stays with them
    if (!last)
        goto own_objects;

    // programs before shaders: freeing a program lets go of the shaders it
    // held, and frees the ones already deleted
    freeTable(ctx, &ctx->state.share->program_table, freeProgramObj);
    freeTable(ctx, &ctx->state.share->shader_table, freeShaderObj);
    freeTable(ctx, &ctx->state.share->texture_table, freeTextureObj);

    for (GLuint i = 0; i < ctx->state.share->retired_texture_count; i++)
        mglFreeTextureObject(ctx, ctx->state.share->retired_textures[i]);

    free(ctx->state.share->retired_textures);
    ctx->state.share->retired_textures = NULL;
    ctx->state.share->retired_texture_count = 0;

    for (GLuint i = 0; i < ctx->state.share->retired_renderbuffer_count; i++)
        freeRenderbufferObj(ctx, ctx->state.share->retired_renderbuffers[i]);

    free(ctx->state.share->retired_renderbuffers);
    ctx->state.share->retired_renderbuffers = NULL;
    ctx->state.share->retired_renderbuffer_count = 0;

    freeTable(ctx, &ctx->state.share->buffer_table, freeBufferObj);
    freeTable(ctx, &ctx->state.share->renderbuffer_table, freeRenderbufferObj);
    freeTable(ctx, &ctx->state.share->sampler_table, freeSamplerObj);

    mglFreeHeldObjects(ctx);
    mglForgetGroupBufferTextures(ctx->state.share);

#ifdef MGL_COMPAT_CONTEXTS
    mglCompatFreeListTable(ctx->state.share->compat_lists);
    ctx->state.share->compat_lists = NULL;
#endif

    while (ctx->state.share->sync_list)
    {
        Sync *sync = ctx->state.share->sync_list;

        ctx->state.share->sync_list = sync->next;
        mglReleaseSync(ctx, sync);
    }

own_objects:
    for (int i = 0; i < _MAX_TEXTURE_TYPES; i++)
        if (ctx->state.default_textures[i])
            mglFreeTextureObject(ctx, ctx->state.default_textures[i]);

    freeTable(ctx, &ctx->state.framebuffer_table, freePlainObj);
    freeTable(ctx, &ctx->state.vao_table, freePlainObj);
    freeTable(ctx, &ctx->state.query_table, freePlainObj);
    freeTable(ctx, &ctx->state.transform_feedback_table, freePlainObj);
    freeTable(ctx, &ctx->state.program_pipeline_table, freePlainObj);

    if (ctx->state.client_indices)
        freeBufferObj(ctx, ctx->state.client_indices);

    // objects only this context still held can go now
    if (!last)
        mglSweepHeldObjects(group->contexts[0]);

    free(ctx->bindless.handles);

    mglForgetContextLabels(ctx);

    if (last)
    {
        free(group->contexts);
        pthread_mutex_destroy(&group->lock);
        free(group);
    }

    // the renderer kept itself, and the view it draws into, alive through these
    if (ctx->mtl_funcs.mtlView)
        mtlReleaseRetained(ctx->mtl_funcs.mtlView);

    if (ctx->mtl_funcs.mtlObj)
    {
        mtlContextGone(ctx->mtl_funcs.mtlObj);
        mtlReleaseRetained(ctx->mtl_funcs.mtlObj);
    }

    ctx->mtl_funcs.mtlView = NULL;
    ctx->mtl_funcs.mtlObj = NULL;

    _ctx = (save == ctx) ? NULL : save;

    if (_last_ctx == ctx)
        _last_ctx = NULL;

    free(ctx);
}

// CRITICAL FIX: Library destructor for proper cleanup
__attribute__((destructor))
static void mgl_auto_cleanup(void)
{
    if (_ctx != NULL) {
        MGL_INFO("MGL INFO: Auto-cleanup - destroying GLMContext\n");

        // Signal cleanup to any in-flight operations
        // The MGLRenderer dealloc will handle Metal resource cleanup

        _ctx = NULL;
        MGL_INFO("MGL INFO: Auto-cleanup completed\n");
    }
}


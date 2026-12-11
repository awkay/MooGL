/*
 * Copyright (C) The MooGL Project
 *
 * test_compat_profile.c
 * MGL
 *
 * A compatibility profile context: immediate mode, the matrix stacks,
 * client arrays, quads, fixed-function lighting and texturing, display
 * lists, selection and the raster operations. A core context keeps
 * refusing all of it.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"
#include "legacy_gl.h"

extern void *CppCreateMGLRendererHeadless(void *glm_ctx);

// A core context, which every build makes
GPU_TEST(compat_profile, core_context_refuses_legacy_calls)
{
    mgl_drain_errors();
    glBegin(GL_TRIANGLES);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);
    glMatrixMode(GL_MODELVIEW);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);
}

GPU_TEST(compat_profile, core_context_stays_forward_compatible)
{
    GLint flags = 0;
    GLMContext prev = MGLgetCurrentContext();
    // a new one: other tests change the shared context's flags
    GLMContext c = createGLMContextProfile(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, GL_DEPTH_COMPONENT, GL_FLOAT,
                                           GL_STENCIL_INDEX8, GL_UNSIGNED_BYTE, NULL, GL_CONTEXT_CORE_PROFILE_BIT);

    CHECK(c != NULL);
    if (!c)
        return;

    MGLsetCurrentContext(c);
    CppCreateMGLRendererHeadless(c);
    glGetIntegerv(GL_CONTEXT_FLAGS, &flags);
    MGLsetCurrentContext(prev);
    destroyGLMContext(c);

    CHECK_MSG(flags & GL_CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT, "flags 0x%x", flags);
}

GPU_TEST(compat_profile, core_clear_refuses_the_accumulation_buffer_bit)
{
    mgl_drain_errors();
    glClear(GL_COLOR_BUFFER_BIT | GL_ACCUM_BUFFER_BIT);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_VALUE);
}

// GL 4.6 core E.2.2 took the component counts 1 to 4 off the internal formats,
// and 8.5 makes an internal format that is none of the valid ones
// INVALID_VALUE. It was INVALID_OPERATION.
GPU_TEST(compat_profile, core_context_refuses_component_count_internal_formats)
{
    unsigned char px[16] = {0};
    GLuint tex;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    mgl_drain_errors();

    for (GLint n = 1; n <= 4; n++)
    {
        glTexImage2D(GL_TEXTURE_2D, 0, n, 1, 1, 0, GL_RED, GL_UNSIGNED_BYTE, px);
        GLenum e = mgl_drain_errors();
        CHECK_MSG(e == GL_INVALID_VALUE, "internal format %d: 0x%x", n, e);
    }

    glBindTexture(GL_TEXTURE_2D, 0);
    glDeleteTextures(1, &tex);
}

/*
 * What a core context accepts though GL 4.6 core appendix E.2.2 removed it.
 * Each is deliberate: old programs that make a core context call these and
 * get on with it on other drivers, and the conformance baseline passes with
 * them accepted. docs/ai/core-profile-leniency.md lists them, with the
 * section and the reason, and what making a core context refuse them would
 * take. These tests are guards: they hold today's behaviour, so neither the
 * acceptance nor its removal happens by accident. Changing one is the
 * owner's decision; update that table with it.
 */

// The removed names, by value: the core headers no longer carry them
#define LGL_ALPHA_TEST          0x0BC0
#define LGL_ALPHA_TEST_FUNC     0x0BC1
#define LGL_CLAMP               0x2900
#define LGL_LUMINANCE           0x1909
#define LGL_LUMINANCE_ALPHA     0x190A
#define LGL_LUMINANCE8          0x8040
#define LGL_ALPHA8              0x803C
#define LGL_INTENSITY8          0x804B

extern void glAlphaFunc(GLenum func, GLfloat ref);

static GLMContext core_was;

// A core context of its own: its share group is new, so names bound in it
// grow no table the rest of the suite uses
static GLMContext openCore(void)
{
    GLMContext c;

    core_was = MGLgetCurrentContext();
    c = createGLMContextProfile(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, GL_DEPTH_COMPONENT, GL_FLOAT,
                                GL_STENCIL_INDEX8, GL_UNSIGNED_BYTE, NULL, GL_CONTEXT_CORE_PROFILE_BIT);
    if (c == NULL)
        return NULL;

    MGLsetCurrentContext(c);
    CppCreateMGLRendererHeadless(c);
    mgl_drain_errors();
    return c;
}

static void closeCore(GLMContext c)
{
    MGLsetCurrentContext(core_was);
    destroyGLMContext(c);
}

// The alpha test (E.2.2 "Alpha test"): kept in every context for shipped
// games, and the fixed-function texture enables ("Texture enables"), which
// do nothing and read back off
GPU_TEST(compat_profile, core_context_keeps_alpha_test_and_texture_enables)
{
    GLMContext c = openCore();
    static const GLenum tex_caps[] = { GL_TEXTURE_2D, GL_TEXTURE_3D, GL_TEXTURE_CUBE_MAP };

    CHECK(c != NULL);
    if (!c)
        return;

#ifndef MGL_NO_COMPAT_PROFILE
    GLint func = 0;

    glEnable(LGL_ALPHA_TEST);
    glAlphaFunc(GL_GREATER, 0.5f);
    glGetIntegerv(LGL_ALPHA_TEST_FUNC, &func);
    CHECK_EQ_INT(glIsEnabled(LGL_ALPHA_TEST), GL_TRUE);
    glDisable(LGL_ALPHA_TEST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(func, GL_GREATER);
#endif

    for (unsigned i = 0; i < sizeof tex_caps / sizeof *tex_caps; i++)
    {
        GLint v = -1;

        glEnable(tex_caps[i]);
        GLenum e_enable = mgl_drain_errors();
        // enabling did nothing, and it says so without an error
        GLboolean on = glIsEnabled(tex_caps[i]);
        GLenum e_ask = mgl_drain_errors();
        glGetIntegerv(tex_caps[i], &v);
        GLenum e_get = mgl_drain_errors();
        glDisable(tex_caps[i]);
        GLenum e_disable = mgl_drain_errors();

        CHECK_MSG(e_enable == GL_NO_ERROR && e_disable == GL_NO_ERROR, "cap 0x%x: 0x%x 0x%x",
                  tex_caps[i], e_enable, e_disable);
        CHECK_MSG(on == GL_FALSE && e_ask == GL_NO_ERROR, "IsEnabled(0x%x): %d, 0x%x", tex_caps[i], on, e_ask);
        CHECK_MSG(v == 0 && e_get == GL_NO_ERROR, "GetIntegerv(0x%x): %d, 0x%x", tex_caps[i], v, e_get);
    }

    closeCore(c);
}

// "Token names and queries" (E.2.2): the removed glGet names answer. The
// *_BITS ones answer what the bound framebuffer has; they read 0.
GPU_TEST(compat_profile, core_context_answers_removed_queries)
{
    static const GLenum gone[] = {
        0x0BA0 /* MATRIX_MODE */, 0x0B32 /* LIST_BASE */, 0x0BB0 /* ATTRIB_STACK_DEPTH */,
        0x0D58 /* ACCUM_RED_BITS */, 0x0C00 /* AUX_BUFFERS */, 0x0B54 /* SHADE_MODEL */,
        0x0C40 /* RENDER_MODE */, 0x8192 /* GENERATE_MIPMAP_HINT */, 0x846D /* ALIASED_POINT_SIZE_RANGE */,
    };
    static const struct { GLenum bits, attachment, size; } bits[] = {
        { 0x0D52 /* RED_BITS */, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_RED_SIZE },
        { 0x0D53 /* GREEN_BITS */, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_GREEN_SIZE },
        { 0x0D54 /* BLUE_BITS */, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_BLUE_SIZE },
        { 0x0D55 /* ALPHA_BITS */, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_ALPHA_SIZE },
        { 0x0D56 /* DEPTH_BITS */, GL_DEPTH_ATTACHMENT, GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE },
        { 0x0D57 /* STENCIL_BITS */, GL_STENCIL_ATTACHMENT, GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE },
    };
    GLint v[16];
    MGLTestTarget t;

    mgl_drain_errors();

    for (unsigned i = 0; i < sizeof gone / sizeof *gone; i++)
    {
        glGetIntegerv(gone[i], v);
        GLenum e = mgl_drain_errors();
        CHECK_MSG(e == GL_NO_ERROR, "glGetIntegerv(0x%x): 0x%x", gone[i], e);
    }

    CHECK(mgl_target_create(&t, 4, 4, GL_RGBA8, 1));
    mgl_target_bind(&t);

    for (unsigned i = 0; i < sizeof bits / sizeof *bits; i++)
    {
        GLint want = -1, got = -1;

        glGetFramebufferAttachmentParameteriv(GL_DRAW_FRAMEBUFFER, bits[i].attachment, bits[i].size, &want);
        glGetIntegerv(bits[i].bits, &got);
        CHECK_MSG(got == want && want > 0, "glGetIntegerv(0x%x) = %d, the attachment has %d", bits[i].bits, got, want);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    mgl_target_destroy(&t);
}

// E.2.1 (wide lines in a forward compatible context) and E.2.2 ("Clamp
// wrap mode"): taken without an error. A core context draws the line one
// pixel wide; only a compatibility context draws it wider.
GPU_TEST(compat_profile, core_context_takes_wide_lines_and_clamp)
{
    GLMContext c = openCore();
    GLuint tex = 0;

    CHECK(c != NULL);
    if (!c)
        return;

    glLineWidth(2.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glLineWidth(1.0f);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, LGL_CLAMP);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

#ifndef MGL_NO_COMPAT_PROFILE
    GLuint samp = 0;

    glGenSamplers(1, &samp);
    glSamplerParameteri(samp, GL_TEXTURE_WRAP_T, LGL_CLAMP);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteSamplers(1, &samp);
#endif

    glDeleteTextures(1, &tex);
    closeCore(c);
}

// "Legacy pixel formats" (E.2.2): the luminance, alpha and intensity
// formats are taken as internal and as external formats, and sample as the
// compatibility profile says
GPU_TEST(compat_profile, core_context_takes_legacy_pixel_formats)
{
    GLMContext c = openCore();
    unsigned char px[16] = { 0x40, 0x80 }, back[16];
    GLuint tex = 0, rbo = 0;

    CHECK(c != NULL);
    if (!c)
        return;

    static const GLint internals[] = { GL_ALPHA, LGL_LUMINANCE, LGL_LUMINANCE_ALPHA,
                                       LGL_LUMINANCE8, LGL_ALPHA8, LGL_INTENSITY8 };

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);

    for (unsigned i = 0; i < sizeof internals / sizeof *internals; i++)
    {
        glTexImage2D(GL_TEXTURE_2D, 0, internals[i], 1, 1, 0, GL_RED, GL_UNSIGNED_BYTE, px);
        GLenum e = mgl_drain_errors();
        CHECK_MSG(e == GL_NO_ERROR, "internal format 0x%x: 0x%x", internals[i], e);
    }

    // a luminance upload to RGBA8 is grey (compatibility 8.4.4.4)
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, LGL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE, px);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    memset(back, 0, sizeof back);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, back);
    CHECK_MSG(back[0] == 0x40 && back[1] == 0x40 && back[2] == 0x40 && back[3] == 0x80,
              "LUMINANCE_ALPHA into RGBA8 reads back %u %u %u %u", back[0], back[1], back[2], back[3]);

    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_ALPHA, GL_UNSIGNED_BYTE, px);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteTextures(1, &tex);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, LGL_LUMINANCE8, 1, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteTextures(1, &tex);

    glGenRenderbuffers(1, &rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, rbo);
    glRenderbufferStorage(GL_RENDERBUFFER, LGL_LUMINANCE8, 1, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteRenderbuffers(1, &rbo);

    glReadPixels(0, 0, 1, 1, LGL_LUMINANCE, GL_UNSIGNED_BYTE, back);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    closeCore(c);
}

// "Application-generated object names" (E.2.2): textures, framebuffers,
// renderbuffers and indexed buffer bindings take a name no Gen* returned.
// glBindBuffer, samplers, vertex arrays, pipelines and transform feedback
// objects refuse one, as core says.
GPU_TEST(compat_profile, core_context_binds_some_names_it_never_generated)
{
    GLMContext c = openCore();
    const GLuint never = 900;

    CHECK(c != NULL);
    if (!c)
        return;

    glBindTexture(GL_TEXTURE_2D, never);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(glIsTexture(never), GL_TRUE);
    glBindFramebuffer(GL_FRAMEBUFFER, never + 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glBindRenderbuffer(GL_RENDERBUFFER, never + 2);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, never + 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_ARRAY_BUFFER, never + 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glBindSampler(0, never + 5);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glBindVertexArray(never + 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glBindBufferBase(GL_UNIFORM_BUFFER, 0, 0);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
    closeCore(c);
}

// "Shading language 1.10 and 1.20" (E.2.2): compiled as GLSL 3.30 core, so
// what 1.10 and 1.20 share with it works (attributes, gl_FragColor,
// gl_FragData). The fixed-function built-ins (gl_Vertex, ftransform,
// gl_ModelViewMatrix) fail to compile, with a log saying so.
GPU_TEST(compat_profile, core_context_compiles_old_glsl_it_can)
{
    static const char *kept[] = {
        "#version 110\nvoid main() { gl_FragColor = vec4(1.0); }\n",
        "#version 120\nvoid main() { gl_FragData[0] = vec4(1.0); }\n",
        "void main() { gl_FragColor = vec4(1.0); }\n",
    };
    GLMContext c = openCore();

    CHECK(c != NULL);
    if (!c)
        return;

    for (unsigned i = 0; i < sizeof kept / sizeof *kept; i++)
    {
        GLuint sh = glCreateShader(GL_FRAGMENT_SHADER);
        GLint ok = -1;

        glShaderSource(sh, 1, &kept[i], NULL);
        glCompileShader(sh);
        glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        CHECK_MSG(ok == GL_TRUE, "shader %u did not compile", i);
        glDeleteShader(sh);
    }

    const char *fixed = "#version 110\nvoid main() { gl_Position = ftransform(); }\n";
    GLuint vs = glCreateShader(GL_VERTEX_SHADER);
    GLint ok = -1;

    glShaderSource(vs, 1, &fixed, NULL);
    glCompileShader(vs);
    glGetShaderiv(vs, GL_COMPILE_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_FALSE);
    glDeleteShader(vs);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    closeCore(c);
}

// A compatibility context, which a core-only library (make MGL_NO_COMPAT=1)
// does not make: it has none of the code these tests reach
#ifndef MGL_NO_COMPAT_PROFILE

#define W 32
#define H 32

static GLMContext was;

static GLMContext openCompat(MGLTestTarget *t)
{
    GLMContext c;

    was = MGLgetCurrentContext();
    c = createGLMContextProfile(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, GL_DEPTH_COMPONENT, GL_FLOAT,
                                GL_STENCIL_INDEX8, GL_UNSIGNED_BYTE, NULL, GL_CONTEXT_COMPATIBILITY_PROFILE_BIT);
    if (c == NULL)
        return NULL;

    MGLsetCurrentContext(c);
    CppCreateMGLRendererHeadless(c);

    if (!mgl_target_create(t, W, H, GL_RGBA8, 1))
    {
        MGLsetCurrentContext(was);
        destroyGLMContext(c);
        return NULL;
    }

    glViewport(0, 0, W, H);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    return c;
}

static void closeCompat(GLMContext c, MGLTestTarget *t)
{
    mgl_target_destroy(t);
    MGLsetCurrentContext(was);
    destroyGLMContext(c);
}

static void pixel(const MGLTestTarget *t, int x, int y, unsigned char out[4])
{
    unsigned char *px = mgl_read_rgba8(t);

    memset(out, 0, 4);
    if (px)
        mgl_pixel_at(px, t, x, y, out);
    free(px);
}

#define NEAR(a, b) (abs((int)(a) - (int)(b)) <= 3)
#define IS(p, r, g, b) (NEAR((p)[0], r) && NEAR((p)[1], g) && NEAR((p)[2], b))

GPU_TEST(compat_profile, immediate_mode_draws_a_coloured_triangle)
{
    MGLTestTarget t;
    unsigned char p[4];
    GLMContext c = openCompat(&t);
    GLint mask = 0;

    CHECK(c != NULL);
    if (!c)
        return;

    glGetIntegerv(GL_CONTEXT_PROFILE_MASK, &mask);
    CHECK_EQ_INT(mask, GL_CONTEXT_COMPATIBILITY_PROFILE_BIT);

    glBegin(GL_TRIANGLES);
    glColor3f(1, 0, 0);
    glVertex2f(-1, -1);
    glVertex2f(3, -1);
    glVertex2f(-1, 3);
    glEnd();

    pixel(&t, W / 2, H / 2, p);
    CHECK_MSG(IS(p, 255, 0, 0), "centre %d %d %d", p[0], p[1], p[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}

GPU_TEST(compat_profile, matrix_stack_places_geometry)
{
    MGLTestTarget t;
    unsigned char in[4], out[4], back[4];
    GLMContext c = openCompat(&t);
    GLint depth = 0;

    CHECK(c != NULL);
    if (!c)
        return;

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, W, 0, H, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glPushMatrix();
    glTranslatef(16, 0, 0);
    glGetIntegerv(GL_MODELVIEW_STACK_DEPTH, &depth);
    CHECK_EQ_INT(depth, 2);
    glColor3f(0, 1, 0);
    // the right half only, once translated
    glRectf(0, 0, 16, 32);
    glPopMatrix();

    glColor3f(0, 0, 1);
    // back at the origin, a strip along the bottom-left
    glRectf(0, 0, 4, 4);

    pixel(&t, 24, 16, in);
    pixel(&t, 8, 16, out);
    pixel(&t, 1, 1, back);
    CHECK_MSG(IS(in, 0, 255, 0), "right half %d %d %d", in[0], in[1], in[2]);
    CHECK_MSG(IS(out, 0, 0, 0), "left half %d %d %d", out[0], out[1], out[2]);
    CHECK_MSG(IS(back, 0, 0, 255), "corner %d %d %d", back[0], back[1], back[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}

GPU_TEST(compat_profile, client_arrays_and_quads_draw)
{
    MGLTestTarget t;
    unsigned char a[4], b[4];
    GLMContext c = openCompat(&t);
    static const GLfloat verts[] = { -1, -1,  0, -1,  0, 1,  -1, 1 };
    static const GLubyte colors[] = { 255, 255, 0, 255,  255, 255, 0, 255,  255, 255, 0, 255,  255, 255, 0, 255 };
    static const GLushort idx[] = { 0, 1, 2, 3 };

    CHECK(c != NULL);
    if (!c)
        return;

    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);
    glVertexPointer(2, GL_FLOAT, 0, verts);
    glColorPointer(4, GL_UNSIGNED_BYTE, 0, colors);
    glDrawArrays(GL_QUADS, 0, 4);

    pixel(&t, 8, 16, a);
    CHECK_MSG(IS(a, 255, 255, 0), "left quad %d %d %d", a[0], a[1], a[2]);

    // the same quad again, mirrored, through client indices
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glScalef(-1, 1, 1);
    glDisableClientState(GL_COLOR_ARRAY);
    glColor3f(1, 0, 1);
    glDrawElements(GL_QUADS, 4, GL_UNSIGNED_SHORT, idx);

    pixel(&t, 24, 16, b);
    CHECK_MSG(IS(b, 255, 0, 255), "right quad %d %d %d", b[0], b[1], b[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}


// a 2x2 texture: red, green / blue, white
static GLuint checker(void)
{
    static const GLubyte px[16] = { 255,0,0,255,  0,255,0,255,  0,0,255,255,  255,255,255,255 };
    GLuint tex;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return tex;
}

static void texturedQuad(void)
{
    glBegin(GL_QUADS);
    glTexCoord2f(0, 0); glVertex2f(-1, -1);
    glTexCoord2f(1, 0); glVertex2f(1, -1);
    glTexCoord2f(1, 1); glVertex2f(1, 1);
    glTexCoord2f(0, 1); glVertex2f(-1, 1);
    glEnd();
}

GPU_TEST(compat_profile, lighting_shades_by_the_normal)
{
    MGLTestTarget t;
    unsigned char lit[4], dark[4];
    GLMContext c = openCompat(&t);
    static const GLfloat dir[4] = { 0, 0, 1, 0 };

    CHECK(c != NULL);
    if (!c)
        return;

    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glLightfv(GL_LIGHT0, GL_POSITION, dir);

    // facing the light: diffuse 0.8 plus ambient 0.2 x 0.2
    glNormal3f(0, 0, 1);
    glRectf(-1, -1, 0, 1);
    // facing away: the ambient term alone
    glNormal3f(0, 0, -1);
    glRectf(0, -1, 1, 1);

    pixel(&t, 8, 16, lit);
    pixel(&t, 24, 16, dark);
    CHECK_MSG(NEAR(lit[0], 214) && NEAR(lit[1], 214) && NEAR(lit[2], 214), "lit %d %d %d", lit[0], lit[1], lit[2]);
    CHECK_MSG(NEAR(dark[0], 10) && NEAR(dark[2], 10), "unlit %d %d %d", dark[0], dark[1], dark[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}

GPU_TEST(compat_profile, texture_environment_combines)
{
    MGLTestTarget t;
    unsigned char mod[4], rep[4], lum[4];
    GLMContext c = openCompat(&t);
    static const GLubyte grey[1] = { 128 };
    GLuint tex, ltex;

    CHECK(c != NULL);
    if (!c)
        return;

    tex = checker();
    glEnable(GL_TEXTURE_2D);

    // modulate: the white texel times a half-grey vertex colour
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
    glColor3f(0.5f, 0.5f, 0.5f);
    texturedQuad();
    pixel(&t, 24, 24, mod);
    CHECK_MSG(NEAR(mod[0], 128) && NEAR(mod[1], 128) && NEAR(mod[2], 128), "modulate %d %d %d", mod[0], mod[1], mod[2]);

    // replace: the texel alone
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    texturedQuad();
    pixel(&t, 8, 8, rep);
    CHECK_MSG(IS(rep, 255, 0, 0), "replace %d %d %d", rep[0], rep[1], rep[2]);

    // a luminance texture reads the same in every colour channel
    glGenTextures(1, &ltex);
    glBindTexture(GL_TEXTURE_2D, ltex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE, 1, 1, 0, GL_LUMINANCE, GL_UNSIGNED_BYTE, grey);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    texturedQuad();
    pixel(&t, 16, 16, lum);
    CHECK_MSG(IS(lum, 128, 128, 128), "luminance %d %d %d", lum[0], lum[1], lum[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDeleteTextures(1, &tex);
    glDeleteTextures(1, &ltex);
    closeCompat(c, &t);
}

// SFML leaves GL_TEXTURE_2D on with nothing bound
GPU_TEST(compat_profile, an_incomplete_texture_leaves_the_vertex_colour)
{
    MGLTestTarget t;
    unsigned char none[4], mip[4];
    GLMContext c = openCompat(&t);
    static const GLubyte white[4] = { 255, 255, 255, 255 };
    GLuint tex;

    CHECK(c != NULL);
    if (!c)
        return;

    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, 0);
    glColor3f(0, 1, 0);
    texturedQuad();
    pixel(&t, 16, 16, none);
    CHECK_MSG(IS(none, 0, 255, 0), "no texture %d %d %d", none[0], none[1], none[2]);

    // a mipmapped filter with only level 0 is incomplete too
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, white);
    glColor3f(0, 0, 1);
    texturedQuad();
    pixel(&t, 16, 16, mip);
    CHECK_MSG(IS(mip, 0, 0, 255), "incomplete %d %d %d", mip[0], mip[1], mip[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, fog_blends_toward_its_colour)
{
    MGLTestTarget t;
    unsigned char p[4];
    GLMContext c = openCompat(&t);
    static const GLfloat blue[4] = { 0, 0, 1, 1 };

    CHECK(c != NULL);
    if (!c)
        return;

    glEnable(GL_FOG);
    glFogi(GL_FOG_MODE, GL_LINEAR);
    glFogf(GL_FOG_START, 0.0f);
    glFogf(GL_FOG_END, 2.0f);
    glFogfv(GL_FOG_COLOR, blue);

    // eye depth 1 is half way through the fog
    glMatrixMode(GL_MODELVIEW);
    glTranslatef(0, 0, -1);
    glColor3f(1, 0, 0);
    glRectf(-1, -1, 1, 1);

    pixel(&t, 16, 16, p);
    CHECK_MSG(NEAR(p[0], 128) && NEAR(p[1], 0) && NEAR(p[2], 128), "fogged %d %d %d", p[0], p[1], p[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}

// Fixed-function values are only sent again when something changed them, so a
// change with nothing else between two draws has to reach the second
GPU_TEST(compat_profile, a_new_fog_colour_reaches_the_next_draw)
{
    MGLTestTarget t;
    unsigned char p[4];
    GLMContext c = openCompat(&t);
    static const GLfloat blue[4] = { 0, 0, 1, 1 }, green[4] = { 0, 1, 0, 1 };

    CHECK(c != NULL);
    if (!c)
        return;

    glEnable(GL_FOG);
    glFogi(GL_FOG_MODE, GL_LINEAR);
    glFogf(GL_FOG_START, 0.0f);
    glFogf(GL_FOG_END, 0.5f);
    glFogfv(GL_FOG_COLOR, blue);
    // eye depth 1 is past the end of the fog, so only its colour shows
    glMatrixMode(GL_MODELVIEW);
    glTranslatef(0, 0, -1);
    glColor3f(1, 0, 0);
    glRectf(-1, -1, 1, 1);
    pixel(&t, 16, 16, p);
    CHECK_MSG(NEAR(p[2], 255) && NEAR(p[1], 0), "first draw %d %d %d, want blue", p[0], p[1], p[2]);

    glFogfv(GL_FOG_COLOR, green);
    glRectf(-1, -1, 1, 1);
    pixel(&t, 16, 16, p);
    CHECK_MSG(NEAR(p[1], 255) && NEAR(p[2], 0), "second draw %d %d %d, want green", p[0], p[1], p[2]);

    // and a pop that puts the old colour back
    glPushAttrib(GL_FOG_BIT);
    glFogfv(GL_FOG_COLOR, blue);
    glPopAttrib();
    glRectf(-1, -1, 1, 1);
    pixel(&t, 16, 16, p);
    CHECK_MSG(NEAR(p[1], 255) && NEAR(p[2], 0), "after the pop %d %d %d, want green", p[0], p[1], p[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}

GPU_TEST(compat_profile, push_and_pop_attrib_restore_state)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    GLfloat color[4];
    GLint mode = 0;

    CHECK(c != NULL);
    if (!c)
        return;

    glColor3f(1, 0, 0);
    glShadeModel(GL_SMOOTH);
    glPushAttrib(GL_CURRENT_BIT | GL_ENABLE_BIT | GL_LIGHTING_BIT);
    glColor3f(0, 1, 0);
    glEnable(GL_LIGHTING);
    glEnable(GL_DEPTH_TEST);
    glShadeModel(GL_FLAT);
    glPopAttrib();

    glGetFloatv(GL_CURRENT_COLOR, color);
    glGetIntegerv(GL_SHADE_MODEL, &mode);
    CHECK(color[0] == 1.0f && color[1] == 0.0f);
    CHECK(!glIsEnabled(GL_LIGHTING));
    CHECK(!glIsEnabled(GL_DEPTH_TEST));
    CHECK_EQ_INT(mode, GL_SMOOTH);

    // a group that was not pushed keeps its new value
    glPushAttrib(GL_CURRENT_BIT);
    glEnable(GL_LIGHTING);
    glPopAttrib();
    CHECK(glIsEnabled(GL_LIGHTING));

    glPushAttrib(GL_ALL_ATTRIB_BITS);
    glPopAttrib();
    glPopAttrib();
    CHECK_EQ_UINT(glGetError(), GL_STACK_UNDERFLOW);

    closeCompat(c, &t);
}

GPU_TEST(compat_profile, front_and_back_rasterise_differently)
{
    MGLTestTarget t;
    unsigned char front_mid[4], back_mid[4], back_edge[4];
    GLMContext c = openCompat(&t);

    CHECK(c != NULL);
    if (!c)
        return;

    glPolygonMode(GL_FRONT, GL_FILL);
    glPolygonMode(GL_BACK, GL_LINE);
    glColor3f(1, 1, 1);

    // counter-clockwise, so front facing: filled
    glBegin(GL_QUADS);
    glVertex2f(-1, -1); glVertex2f(-0.1f, -1); glVertex2f(-0.1f, 1); glVertex2f(-1, 1);
    glEnd();
    // clockwise, so back facing: an outline
    glBegin(GL_QUADS);
    glVertex2f(0.1f, -0.9f); glVertex2f(0.1f, 0.9f); glVertex2f(0.9f, 0.9f); glVertex2f(0.9f, -0.9f);
    glEnd();

    pixel(&t, 8, 16, front_mid);
    pixel(&t, 24, 16, back_mid);
    pixel(&t, 17, 16, back_edge);
    CHECK_MSG(IS(front_mid, 255, 255, 255), "front %d", front_mid[0]);
    CHECK_MSG(IS(back_mid, 0, 0, 0), "back interior %d", back_mid[0]);
    CHECK_MSG(back_edge[0] > 0, "back edge %d", back_edge[0]);

    glEdgeFlag(GL_FALSE);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}

GPU_TEST(compat_profile, display_lists_record_and_replay)
{
    MGLTestTarget t;
    unsigned char a[4], b[4], none[4];
    GLMContext c = openCompat(&t);
    GLuint base, nested;
    GLubyte order[2] = { 0, 1 };

    CHECK(c != NULL);
    if (!c)
        return;

    glMatrixMode(GL_PROJECTION);
    glOrtho(0, W, 0, H, -1, 1);
    glMatrixMode(GL_MODELVIEW);

    base = glGenLists(2);
    CHECK(base != 0 && glIsList(base) && glIsList(base + 1));

    // a red square, recorded and not drawn
    glNewList(base, GL_COMPILE);
    glColor3f(1, 0, 0);
    glRectf(0, 0, 8, 8);
    glEndList();

    // a translate, then the first list again
    glNewList(base + 1, GL_COMPILE);
    glTranslatef(16, 16, 0);
    glCallList(base);
    glEndList();

    pixel(&t, 4, 4, none);
    CHECK_MSG(IS(none, 0, 0, 0), "compiled only %d", none[0]);

    glColor3f(0, 1, 0);
    glListBase(base);
    glCallLists(2, GL_UNSIGNED_BYTE, order);

    pixel(&t, 4, 4, a);
    pixel(&t, 20, 20, b);
    CHECK_MSG(IS(a, 255, 0, 0), "first %d %d %d", a[0], a[1], a[2]);
    CHECK_MSG(IS(b, 255, 0, 0), "nested %d %d %d", b[0], b[1], b[2]);

    // compile and execute draws as it records
    nested = glGenLists(1);
    glLoadIdentity();
    glNewList(nested, GL_COMPILE_AND_EXECUTE);
    glColor3f(0, 0, 1);
    glRectf(24, 0, 32, 8);
    glEndList();
    pixel(&t, 28, 4, a);
    CHECK_MSG(IS(a, 0, 0, 255), "compile and execute %d %d %d", a[0], a[1], a[2]);

    glDeleteLists(base, 2);
    CHECK(!glIsList(base));
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}

GPU_TEST(compat_profile, selection_reports_what_is_hit)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    GLuint buf[64];
    GLint hits;

    CHECK(c != NULL);
    if (!c)
        return;

    glSelectBuffer(64, buf);
    glRenderMode(GL_SELECT);
    glInitNames();
    glPushName(0);

    // the view volume covers x in [-1, 0] only
    glMatrixMode(GL_PROJECTION);
    glOrtho(-1, 0, -1, 1, -1, 1);
    glMatrixMode(GL_MODELVIEW);

    glLoadName(7);
    glRectf(-0.9f, -0.5f, -0.5f, 0.5f);
    glLoadName(9);
    glRectf(0.5f, -0.5f, 0.9f, 0.5f);

    hits = glRenderMode(GL_RENDER);
    CHECK_EQ_INT(hits, 1);
    if (hits == 1)
    {
        CHECK_EQ_UINT(buf[0], 1);
        CHECK_EQ_UINT(buf[3], 7);
    }

    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, raster_operations_reach_the_framebuffer)
{
    MGLTestTarget t;
    unsigned char drawn[4], bit_on[4], bit_off[4], copied[4];
    GLMContext c = openCompat(&t);
    GLubyte red[4 * 4 * 4];
    // an 8x8 glyph, its left half lit
    static const GLubyte glyph[8] = { 0xF0, 0xF0, 0xF0, 0xF0, 0xF0, 0xF0, 0xF0, 0xF0 };
    GLfloat pos[4];

    CHECK(c != NULL);
    if (!c)
        return;

    for (int i = 0; i < 16; i++)
    {
        red[i * 4] = 255; red[i * 4 + 1] = 0; red[i * 4 + 2] = 0; red[i * 4 + 3] = 255;
    }

    // an array buffer the application left bound has nothing to do with it
    {
        GLuint vbo;
        static const GLfloat junk[16] = { 0 };

        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof junk, junk, GL_STATIC_DRAW);
    }

    glWindowPos2i(2, 2);
    glDrawPixels(4, 4, GL_RGBA, GL_UNSIGNED_BYTE, red);
    pixel(&t, 3, 3, drawn);
    CHECK_MSG(IS(drawn, 255, 0, 0), "drawn %d %d %d", drawn[0], drawn[1], drawn[2]);

    // the bitmap takes the colour current at glRasterPos time, and moves it on
    glColor3f(0, 1, 0);
    glWindowPos2i(16, 16);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glBitmap(8, 8, 0, 0, 10, 0, glyph);
    pixel(&t, 17, 17, bit_on);
    pixel(&t, 22, 17, bit_off);
    CHECK_MSG(IS(bit_on, 0, 255, 0), "bitmap on %d %d %d", bit_on[0], bit_on[1], bit_on[2]);
    CHECK_MSG(IS(bit_off, 0, 0, 0), "bitmap off %d %d %d", bit_off[0], bit_off[1], bit_off[2]);
    glGetFloatv(GL_CURRENT_RASTER_POSITION, pos);
    CHECK(pos[0] == 26.0f && pos[1] == 16.0f);

    // the red block copied up and to the right
    glWindowPos2i(24, 2);
    glCopyPixels(2, 2, 4, 4, GL_COLOR);
    pixel(&t, 25, 3, copied);
    CHECK_MSG(IS(copied, 255, 0, 0), "copied %d %d %d", copied[0], copied[1], copied[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}

GPU_TEST(compat_profile, point_sprites_size_and_texture)
{
    MGLTestTarget t;
    unsigned char low[4], high[4], outside[4];
    GLMContext c = openCompat(&t);
    GLuint tex;

    CHECK(c != NULL);
    if (!c)
        return;

    tex = checker();
    glEnable(GL_TEXTURE_2D);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glEnable(GL_POINT_SPRITE);
    glTexEnvi(GL_POINT_SPRITE, GL_COORD_REPLACE, GL_TRUE);
    glPointSize(16.0f);

    glBegin(GL_POINTS);
    glVertex2f(0, 0);
    glEnd();

    // the sprite's coordinates run top to bottom, so its top row is texel row 0
    pixel(&t, 12, 20, high);
    pixel(&t, 12, 12, low);
    pixel(&t, 2, 2, outside);
    CHECK_MSG(IS(high, 255, 0, 0), "top left %d %d %d", high[0], high[1], high[2]);
    CHECK_MSG(IS(low, 0, 0, 255), "bottom left %d %d %d", low[0], low[1], low[2]);
    CHECK_MSG(IS(outside, 0, 0, 0), "outside %d %d %d", outside[0], outside[1], outside[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, multitexture_is_advertised)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    const char *ext;
    GLint units = 0;

    CHECK(c != NULL);
    if (!c)
        return;

    ext = (const char *)glGetString(GL_EXTENSIONS);
    CHECK(ext && strstr(ext, "GL_ARB_multitexture "));
    glGetIntegerv(GL_MAX_TEXTURE_UNITS, &units);
    CHECK(units >= 2);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}

// what SFML checks before it uses shaders, and the calls it then makes
GPU_TEST(compat_profile, arb_shader_objects_build_and_draw)
{
    MGLTestTarget t;
    unsigned char px[4];
    GLMContext c = openCompat(&t);
    const char *vs = "void main() { gl_Position = gl_Vertex; }";
    const char *fs = "uniform vec4 colour; void main() { gl_FragColor = colour; }";
    GLint ok = 0, type = 0;
    GLuint buf = 0;

    CHECK(c != NULL);
    if (!c)
        return;

    const char *ext = (const char *)glGetString(GL_EXTENSIONS);
    CHECK(ext && strstr(ext, "GL_ARB_shader_objects ") && strstr(ext, "GL_ARB_vertex_shader ") &&
          strstr(ext, "GL_ARB_fragment_shader ") && strstr(ext, "GL_ARB_shading_language_100 "));

    GLhandleARB v = glCreateShaderObjectARB(GL_VERTEX_SHADER);
    GLhandleARB f = glCreateShaderObjectARB(GL_FRAGMENT_SHADER);
    glShaderSourceARB(v, 1, &vs, NULL);
    glShaderSourceARB(f, 1, &fs, NULL);
    glCompileShaderARB(v);
    glCompileShaderARB(f);
    glGetObjectParameterivARB(f, 0x8B81 /* GL_OBJECT_COMPILE_STATUS_ARB */, &ok);
    CHECK(ok == GL_TRUE);
    glGetObjectParameterivARB(f, 0x8B4E /* GL_OBJECT_TYPE_ARB */, &type);
    CHECK_EQ_UINT((GLuint)type, 0x8B48 /* GL_SHADER_OBJECT_ARB */);

    GLhandleARB p = glCreateProgramObjectARB();
    glAttachObjectARB(p, v);
    glAttachObjectARB(p, f);
    glLinkProgramARB(p);
    glGetObjectParameterivARB(p, 0x8B82 /* GL_OBJECT_LINK_STATUS_ARB */, &ok);
    CHECK(ok == GL_TRUE);

    glUseProgramObjectARB(p);
    CHECK(glGetHandleARB(0x8B40 /* GL_PROGRAM_OBJECT_ARB */) == p);
    glUniform4fARB(glGetUniformLocationARB(p, "colour"), 1, 0, 1, 1);
    glRectf(-1, -1, 1, 1);
    pixel(&t, 16, 16, px);
    CHECK_MSG(IS(px, 255, 0, 255), "drawn %d %d %d", px[0], px[1], px[2]);

    glGenBuffersARB(1, &buf);
    glBindBufferARB(GL_ARRAY_BUFFER, buf);
    CHECK(glIsBuffer(buf));

    glUseProgramObjectARB(NULL);
    glDeleteObjectARB(p);
    glDeleteObjectARB(v);
    glDeleteObjectARB(f);
    glDeleteBuffers(1, &buf);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}

GPU_TEST(compat_profile, old_glsl_reads_the_fixed_function_state)
{
    MGLTestTarget t;
    unsigned char left[4], right[4];
    GLMContext c = openCompat(&t);
    // the shape of SFML's and many GLUT programs' shaders
    static const char *vs =
        "void main() {\n"
        "    gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex;\n"
        "    gl_TexCoord[0] = gl_TextureMatrix[0] * gl_MultiTexCoord0;\n"
        "    gl_FrontColor = gl_Color;\n"
        "}\n";
    static const char *fs =
        "#version 120\n"
        "uniform sampler2D texture;\n"
        "varying vec4 unused;\n"
        "void main() {\n"
        "    gl_FragColor = gl_Color * texture2D(texture, gl_TexCoord[0].xy);\n"
        "}\n";
    char log[1024] = "";
    GLuint tex, prog;

    CHECK(c != NULL);
    if (!c)
        return;

    prog = mgl_build_program(vs, fs, log, sizeof(log));
    CHECK_MSG(prog != 0, "build: %s", log);
    if (!prog)
    {
        closeCompat(c, &t);
        return;
    }

    tex = checker();
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "texture"), 0);

    // only the left column of texels, through the texture matrix
    glMatrixMode(GL_TEXTURE);
    glScalef(0.5f, 1.0f, 1.0f);
    glMatrixMode(GL_PROJECTION);
    glOrtho(0, 2, 0, 2, -1, 1);
    glMatrixMode(GL_MODELVIEW);

    glColor3f(1, 1, 1);
    glBegin(GL_QUADS);
    glTexCoord2f(0, 0); glVertex2f(0, 0);
    glTexCoord2f(1, 0); glVertex2f(2, 0);
    glTexCoord2f(1, 1); glVertex2f(2, 2);
    glTexCoord2f(0, 1); glVertex2f(0, 2);
    glEnd();

    // texel 0 of the bottom row is red; the scaled coordinate never reaches texel 1
    pixel(&t, 4, 4, left);
    pixel(&t, 28, 4, right);
    CHECK_MSG(IS(left, 255, 0, 0), "left %d %d %d", left[0], left[1], left[2]);
    CHECK_MSG(IS(right, 255, 0, 0), "right %d %d %d", right[0], right[1], right[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

static GLuint compiled(GLenum type, const char *src);

// A program in use whose relink fails keeps running its old executable (GL
// 4.6 7.3), and that executable still reads the fixed-function matrices: a
// program first drawn after the failed relink is fed them
GPU_TEST(compat_profile, a_program_first_drawn_after_a_failed_relink_reads_the_matrices)
{
    MGLTestTarget t;
    unsigned char left[4], right[4];
    GLMContext c = openCompat(&t);
    static const char *vs =
        "void main() { gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex; }\n";
    static const char *fs = "void main() { gl_FragColor = vec4(0, 1, 0, 1); }\n";
    GLuint prog, v, f, f2;
    GLint ok = GL_TRUE;

    CHECK(c != NULL);
    if (!c)
        return;

    prog = glCreateProgram();
    v = compiled(GL_VERTEX_SHADER, vs);
    f = compiled(GL_FRAGMENT_SHADER, fs);
    glAttachShader(prog, v);
    glAttachShader(prog, f);
    glLinkProgram(prog);
    glUseProgram(prog);

    // a second main: the relink fails, and prog keeps its executable
    f2 = compiled(GL_FRAGMENT_SHADER, fs);
    glAttachShader(prog, f2);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_FALSE);
    while (glGetError() != GL_NO_ERROR)
        ;

    // the left half, through the projection
    glMatrixMode(GL_PROJECTION);
    glOrtho(0, 2, 0, 2, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glBegin(GL_QUADS);
    glVertex2f(0, 0);
    glVertex2f(1, 0);
    glVertex2f(1, 2);
    glVertex2f(0, 2);
    glEnd();

    pixel(&t, 4, 4, left);
    pixel(&t, 28, 4, right);
    CHECK_MSG(IS(left, 0, 255, 0), "left %d %d %d, want green", left[0], left[1], left[2]);
    CHECK_MSG(IS(right, 0, 0, 0), "right %d %d %d, want black", right[0], right[1], right[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteShader(v);
    glDeleteShader(f);
    glDeleteShader(f2);
    closeCompat(c, &t);
}

// a full-screen quad of position, texture coordinate and colour at locations
// 0, 1 and 2, the way a game that set its own attributes up would feed it
static GLuint attribQuad(void)
{
    static const GLfloat v[] = {
        -1, -1, 0, 0, 1, 1, 1, 1,
         1, -1, 1, 0, 1, 1, 1, 1,
        -1,  1, 0, 1, 1, 1, 1, 1,
         1,  1, 1, 1, 1, 1, 1, 1,
    };
    GLuint buf;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8 * sizeof(GLfloat), (void *)0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 8 * sizeof(GLfloat), (void *)(2 * sizeof(GLfloat)));
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, 8 * sizeof(GLfloat), (void *)(4 * sizeof(GLfloat)));
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glEnableVertexAttribArray(2);
    return buf;
}

GPU_TEST(compat_profile, compatibility_context_is_not_forward_compatible)
{
    MGLTestTarget t;
    GLint flags = -1;
    GLMContext c = openCompat(&t);

    CHECK(c != NULL);
    if (!c)
        return;

    // a forward-compatible context has none of the deprecated functions, so a
    // loader that reads this bit (LWJGL does) drops glAlphaFunc and the rest
    glGetIntegerv(GL_CONTEXT_FLAGS, &flags);
    CHECK_MSG(!(flags & GL_CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT), "flags 0x%x", flags);

    // asking for it later does not make a compatibility context lose them
    MGLsetContextFlags(c, GL_CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT | GL_CONTEXT_FLAG_DEBUG_BIT);
    glGetIntegerv(GL_CONTEXT_FLAGS, &flags);
    CHECK_MSG(!(flags & GL_CONTEXT_FLAG_FORWARD_COMPATIBLE_BIT), "flags 0x%x", flags);
    CHECK_MSG(flags & GL_CONTEXT_FLAG_DEBUG_BIT, "flags 0x%x", flags);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}

GPU_TEST(compat_profile, clear_takes_the_accumulation_buffer_bit)
{
    MGLTestTarget t;
    unsigned char p[4];
    GLMContext c = openCompat(&t);

    CHECK(c != NULL);
    if (!c)
        return;

    // there is no accumulation buffer to clear, so its bit is a no-op, but
    // the other buffers named with it are still cleared
    mgl_drain_errors();
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT | GL_ACCUM_BUFFER_BIT);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    pixel(&t, W / 2, H / 2, p);
    CHECK_MSG(IS(p, 0, 0, 255), "centre %d %d %d", p[0], p[1], p[2]);

    closeCompat(c, &t);
}

GPU_TEST(compat_profile, glsl_330_may_use_the_old_texture_and_output_names)
{
    MGLTestTarget t;
    unsigned char bl[4], br[4], tl[4];
    GLMContext c = openCompat(&t);
    // the shape of Project Zomboid's default shader: a 3.30 shader with no
    // profile, which a compatibility context's drivers take with texture2D,
    // its bias argument and gl_FragColor
    static const char *vs =
        "#version 330\n"
        "layout (location = 0) in vec2 vPos;\n"
        "layout (location = 1) in vec2 vUV;\n"
        "layout (location = 2) in vec4 vCol;\n"
        "out vec4 col;\n"
        "out vec2 texCoord;\n"
        "void main() {\n"
        "    gl_Position = vec4(vPos, 0, 1);\n"
        "    texCoord = vUV;\n"
        "    col = vCol;\n"
        "}\n";
    static const char *fs =
        "#version 330\n"
        "uniform sampler2D DIFFUSE;\n"
        "uniform int useTexture = 1;\n"
        "in vec4 col;\n"
        "in vec2 texCoord;\n"
        "void main() {\n"
        "    vec4 c = vec4(1.0);\n"
        "    if (useTexture == 1)\n"
        "        c = texture2D(DIFFUSE, texCoord.st, 0.0);\n"
        "    c *= col;\n"
        "    if (c.a == 0.0)\n"
        "        discard;\n"
        "    gl_FragColor = c;\n"
        "}\n";
    char log[1024] = "";
    GLuint tex, prog, buf;

    CHECK(c != NULL);
    if (!c)
        return;

    prog = mgl_build_program(vs, fs, log, sizeof(log));
    CHECK_MSG(prog != 0, "build: %s", log);
    if (!prog)
    {
        closeCompat(c, &t);
        return;
    }

    tex = checker();
    buf = attribQuad();
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "DIFFUSE"), 0);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    // red, green / blue, white, stretched over the target
    pixel(&t, 4, 4, bl);
    pixel(&t, W - 4, 4, br);
    pixel(&t, 4, H - 4, tl);
    CHECK_MSG(IS(bl, 255, 0, 0), "bottom left %d %d %d", bl[0], bl[1], bl[2]);
    CHECK_MSG(IS(br, 0, 255, 0), "bottom right %d %d %d", br[0], br[1], br[2]);
    CHECK_MSG(IS(tl, 0, 0, 255), "top left %d %d %d", tl[0], tl[1], tl[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, glsl_150_core_may_use_texture2D)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    // the shape of Project Zomboid's world shader; Mesa takes the old lookup
    // functions below GLSL 4.20 whatever profile the shader names
    static const char *vs =
        "#version 150 core\n"
        "in vec4 in_Position;\n"
        "in vec2 in_TextureCoord;\n"
        "out vec2 pass_TextureCoord;\n"
        "void main() {\n"
        "    gl_Position = in_Position;\n"
        "    pass_TextureCoord = in_TextureCoord;\n"
        "}\n";
    static const char *fs =
        "\xEF\xBB\xBF#version 150 core\n"
        "uniform sampler2D texture_diffuse;\n"
        "in vec2 pass_TextureCoord;\n"
        "out vec4 out_Color;\n"
        "void main() {\n"
        "    out_Color = vec4(texture2D(texture_diffuse, pass_TextureCoord).xyz, 1.0);\n"
        "}\n";
    char log[1024] = "";
    GLuint prog;

    CHECK(c != NULL);
    if (!c)
        return;

    prog = mgl_build_program(vs, fs, log, sizeof(log));
    CHECK_MSG(prog != 0, "build: %s", log);
    if (prog)
        glDeleteProgram(prog);

    closeCompat(c, &t);
}

GPU_TEST(compat_profile, texture2D_reads_integer_samplers)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    // the shape of Project Zomboid's imposter shader: texture2D on an
    // unsigned sampler, which NVIDIA's compiler takes
    static const char *vs =
        "#version 330\n"
        "layout (location = 0) in vec2 pos;\n"
        "out vec2 texcoord;\n"
        "void main() { texcoord = pos; gl_Position = vec4(pos, 0, 1); }\n";
    static const char *fs =
        "#version 330\n"
        "uniform sampler2D tex;\n"
        "uniform usampler2D stencil;\n"
        "uniform isampler2D counts;\n"
        "in vec2 texcoord;\n"
        "layout (location = 0) out vec4 colour;\n"
        "void main() {\n"
        "    uint s = texture2D(stencil, texcoord, 0.0).r;\n"
        "    int n = texture2D(counts, texcoord).r;\n"
        "    colour = texture2D(tex, texcoord, 0.0) * float(s) * float(n);\n"
        "}\n";
    char log[1024] = "";
    GLuint prog;

    CHECK(c != NULL);
    if (!c)
        return;

    prog = mgl_build_program(vs, fs, log, sizeof(log));
    CHECK_MSG(prog != 0, "build: %s", log);
    if (prog)
        glDeleteProgram(prog);

    closeCompat(c, &t);
}

static GLuint compiled(GLenum type, const char *src)
{
    GLuint sh = glCreateShader(type);
    GLint ok = GL_FALSE;
    char log[1024] = "";

    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    glGetShaderInfoLog(sh, sizeof log, NULL, log);
    CHECK_MSG(ok == GL_TRUE, "compile: %s", log);
    return sh;
}

GPU_TEST(compat_profile, old_glsl_helper_units_link_into_a_330_stage_twice)
{
    MGLTestTarget t;
    unsigned char p[4];
    GLMContext c = openCompat(&t);
    // the shape of Project Zomboid's shaders: a 3.30 main declares what its
    // #include pasted in, and helper units in older GLSL hold the bodies; a
    // second program links the same helpers again
    static const char *vs =
        "#version 330\n"
        "layout (location = 0) in vec2 vPos;\n"
        "void main() { gl_Position = vec4(vPos, 0, 1); }\n";
    static const char *fs_main =
        "#version 330\n"
        "uniform float amount;\n"
        "vec3 rgb2hsv(vec3 c);\n"
        "vec3 hueShift(vec3 col, float amount);\n"
        "void main() {\n"
        "    gl_FragColor = vec4(hueShift(vec3(1.0, 0.0, 0.5), amount), 1.0);\n"
        "}\n";
    static const char *fs_math =
        "#version 110\n"
        "vec3 rgb2hsv(vec3 c) { return c.zyx; }\n"
        "vec3 hsv2rgb(vec3 c) { return c.zyx; }\n";
    static const char *fs_hue =
        "#version 120\n"
        "vec3 rgb2hsv(vec3 c);\n"
        "vec3 hueShift(vec3 col, float amount) { return rgb2hsv(col) * amount; }\n";
    GLuint v, f, math, hue, buf;

    CHECK(c != NULL);
    if (!c)
        return;

    v = compiled(GL_VERTEX_SHADER, vs);
    f = compiled(GL_FRAGMENT_SHADER, fs_main);
    math = compiled(GL_FRAGMENT_SHADER, fs_math);
    hue = compiled(GL_FRAGMENT_SHADER, fs_hue);
    buf = attribQuad();

    for (int i = 0; i < 2; i++)
    {
        GLuint prog = glCreateProgram();
        GLint ok = GL_FALSE;
        char log[1024] = "";

        glAttachShader(prog, v);
        glAttachShader(prog, f);
        glAttachShader(prog, math);
        glAttachShader(prog, hue);
        glLinkProgram(prog);
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        glGetProgramInfoLog(prog, sizeof log, NULL, log);
        CHECK_MSG(ok == GL_TRUE, "program %d link: %s", i, log);

        if (ok)
        {
            glClear(GL_COLOR_BUFFER_BIT);
            glUseProgram(prog);
            glUniform1f(glGetUniformLocation(prog, "amount"), 1.0f);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

            // (1, 0, 0.5) reversed by the helper
            pixel(&t, W / 2, H / 2, p);
            CHECK_MSG(IS(p, 128, 0, 255), "program %d drew %d %d %d", i, p[0], p[1], p[2]);
            glUseProgram(0);
        }

        glDeleteProgram(prog);
    }

    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDeleteShader(v);
    glDeleteShader(f);
    glDeleteShader(math);
    glDeleteShader(hue);
    glDeleteBuffers(1, &buf);
    closeCompat(c, &t);
}

// a program of one vertex unit and several fragment units, drawn over the
// whole target; 0 when it does not link
static GLuint linkUnits(const char *vs, const char **fs, int nfs)
{
    GLuint prog = glCreateProgram(), units[8];
    GLint ok = GL_FALSE;
    char log[2048] = "";

    units[0] = compiled(GL_VERTEX_SHADER, vs);
    for (int i = 0; i < nfs; i++)
        units[i + 1] = compiled(GL_FRAGMENT_SHADER, fs[i]);
    for (int i = 0; i <= nfs; i++)
        glAttachShader(prog, units[i]);

    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(prog, sizeof log, NULL, log);
    CHECK_MSG(ok == GL_TRUE, "link: %s", log);

    for (int i = 0; i <= nfs; i++)
        glDeleteShader(units[i]);

    if (!ok)
    {
        glDeleteProgram(prog);
        return 0;
    }

    return prog;
}

static const char *posOnly =
    "#version 330\n"
    "layout (location = 0) in vec2 vPos;\n"
    "void main() { gl_Position = vec4(vPos, 0, 1); }\n";

GPU_TEST(compat_profile, old_glsl_units_of_one_stage_may_each_use_texture2D)
{
    MGLTestTarget t;
    unsigned char p[4];
    GLMContext c = openCompat(&t);
    // each unit gets the old lookups' replacements; two of one stage must not
    // both define them for the link
    const char *fs[2] = {
        "#version 120\n"
        "uniform sampler2D tex;\n"
        "vec4 corner();\n"
        "void main() { gl_FragColor = texture2D(tex, vec2(0.25, 0.25)) + corner(); }\n",
        "#version 120\n"
        "uniform sampler2D tex;\n"
        "vec4 corner() { return texture2D(tex, vec2(0.75, 0.75)) * vec4(0.0, 0.0, 1.0, 0.0); }\n",
    };
    GLuint tex, buf, prog;

    CHECK(c != NULL);
    if (!c)
        return;

    tex = checker();
    buf = attribQuad();
    prog = linkUnits(posOnly, fs, 2);

    if (prog)
    {
        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog, "tex"), 0);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

        // red from the first texel, and the blue of white's from the last
        pixel(&t, W / 2, H / 2, p);
        CHECK_MSG(IS(p, 255, 0, 255), "drew %d %d %d", p[0], p[1], p[2]);

        glUseProgram(0);
        glDeleteProgram(prog);
    }

    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, old_glsl_may_redefine_a_built_in_function)
{
    MGLTestTarget t;
    unsigned char p[4];
    GLMContext c = openCompat(&t);
    // the shape of Project Zomboid's util/math: GLSL 1.10 lets a shader
    // define clamp, min and max of its own, and its calls then use those.
    // Metal has functions of the same names, which must not collide; the
    // early returns keep the helper from being inlined
    const char *fs[2] = {
        "#version 330\n"
        "uniform vec3 v;\n"
        "vec3 clamp(vec3 a, float min, float max);\n"
        "float min(float a, float b);\n"
        "void main() { gl_FragColor = vec4(clamp(v, 0.0, 1.0).xy, min(v.z, 1.0), 1.0); }\n",
        "#version 110\n"
        "float min(float a, float b) { return b; }\n"
        "float max(float a, float b) { return a; }\n"
        "float clamp(float a, float min, float max) {\n"
        "    if (a > max) return max;\n"
        "    if (a < min) return min;\n"
        "    return max;\n"
        "}\n"
        "vec3 clamp(vec3 a, float min, float max) {\n"
        "    vec3 result;\n"
        "    result.x = clamp(a.x, min, max);\n"
        "    result.y = clamp(a.y, min, max);\n"
        "    result.z = clamp(a.z, min, max);\n"
        "    return result;\n"
        "}\n",
    };
    GLuint buf, prog;

    CHECK(c != NULL);
    if (!c)
        return;

    buf = attribQuad();
    prog = linkUnits(posOnly, fs, 2);

    if (prog)
    {
        glUseProgram(prog);
        glUniform3f(glGetUniformLocation(prog, "v"), 0.25f, 0.5f, 0.0f);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

        // the shader's own clamp gives its maximum for a value inside the
        // range, and its min the second value
        pixel(&t, W / 2, H / 2, p);
        CHECK_MSG(IS(p, 255, 255, 255), "drew %d %d %d", p[0], p[1], p[2]);

        glUseProgram(0);
        glDeleteProgram(prog);
    }

    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    glDeleteBuffers(1, &buf);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, a_name_the_shader_defines_is_its_own)
{
    MGLTestTarget t;
    unsigned char p[4];
    GLMContext c = openCompat(&t);
    // ported shaders often map the old lookup to the new one themselves; the
    // rewrite of gl_FragColor must leave their macro working
    const char *fs[1] = {
        "#version 330\n"
        "#define texture2D texture\n"
        "uniform sampler2D tex;\n"
        "void main() { gl_FragColor = texture2D(tex, vec2(0.25, 0.25)); }\n",
    };
    GLuint tex, buf, prog;

    CHECK(c != NULL);
    if (!c)
        return;

    tex = checker();
    buf = attribQuad();
    prog = linkUnits(posOnly, fs, 1);

    if (prog)
    {
        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog, "tex"), 0);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

        pixel(&t, W / 2, H / 2, p);
        CHECK_MSG(IS(p, 255, 0, 0), "drew %d %d %d", p[0], p[1], p[2]);

        glUseProgram(0);
        glDeleteProgram(prog);
    }

    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

// draws the checker's red corner through fs and says what came out
static void checkerCorner(const char *fs, int r, int g, int b)
{
    MGLTestTarget t;
    unsigned char p[4];
    GLMContext c = openCompat(&t);
    GLuint tex, buf, prog;

    CHECK(c != NULL);
    if (!c)
        return;

    tex = checker();
    buf = attribQuad();
    prog = linkUnits(posOnly, &fs, 1);

    if (prog)
    {
        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog, "tex"), 0);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

        pixel(&t, W / 2, H / 2, p);
        CHECK_MSG(IS(p, r, g, b), "drew %d %d %d", p[0], p[1], p[2]);

        glUseProgram(0);
        glDeleteProgram(prog);
    }

    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, a_lookup_the_shader_writes_itself_is_its_own)
{
    // GLSL lets a shader define a function a built-in has the name of; this
    // one swaps red and blue, so it shows which of the two was called
    checkerCorner("#version 330\n"
                  "uniform sampler2D tex;\n"
                  "vec4 texture2D(sampler2D s, vec2 c) { return texture(s, c).bgra; }\n"
                  "void main() { gl_FragColor = texture2D(tex, vec2(0.25, 0.25)); }\n",
                  0, 0, 255);
}

GPU_TEST(compat_profile, a_330_shader_may_name_a_variable_sample)
{
    // sample, patch, subroutine and precise are names until GLSL 4.00, and
    // the rewrite hands glslang a 4.10 shader
    checkerCorner("#version 330\n"
                  "uniform sampler2D tex;\n"
                  "vec4 tint(vec4 patch) { return patch; }\n"
                  "void main() { vec4 sample = texture2D(tex, vec2(0.25, 0.25)); gl_FragColor = tint(sample); }\n",
                  255, 0, 0);
}

GPU_TEST(compat_profile, a_uniform_named_sample_keeps_its_name)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    // a name the application asks for cannot be changed under it; this
    // shader does not compile, as before
    const char *fs =
        "#version 330\n"
        "uniform vec4 sample;\n"
        "void main() { gl_FragColor = sample; }\n";
    GLuint sh;
    GLint ok = GL_TRUE;

    CHECK(c != NULL);
    if (!c)
        return;

    sh = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(sh, 1, &fs, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    CHECK(ok == GL_FALSE);

    glDeleteShader(sh);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, glsl_430_without_a_profile_may_use_texture2D)
{
    MGLTestTarget t;
    unsigned char p[4];
    GLMContext c = openCompat(&t);
    // the shape of Project Zomboid's blitSimple; its 4.30 features stay
    const char *fs[1] = {
        "#version 430\n"
        "layout (binding = 0) uniform sampler2D Tex;\n"
        "layout (location = 0) out vec4 colour;\n"
        "void main() { colour = texture2D(Tex, vec2(0.25, 0.25), 1.0); }\n",
    };
    GLuint tex, buf, prog;

    CHECK(c != NULL);
    if (!c)
        return;

    tex = checker();
    buf = attribQuad();
    prog = linkUnits(posOnly, fs, 1);

    if (prog)
    {
        glUseProgram(prog);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

        pixel(&t, W / 2, H / 2, p);
        CHECK_MSG(IS(p, 255, 0, 0), "drew %d %d %d", p[0], p[1], p[2]);

        glUseProgram(0);
        glDeleteProgram(prog);
    }

    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, glsl_330_without_old_names_is_left_alone)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    static const char *fs =
        "#version 330\n"
        "uniform sampler2D tex;\n"
        "in vec2 uv;\n"
        "out vec4 colour;\n"
        "void main() {\n"
        "    colour = texture(tex, uv);\n"
        "}\n";
    char back[1024] = "";
    GLuint sh;

    CHECK(c != NULL);
    if (!c)
        return;

    sh = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(sh, 1, &fs, NULL);
    glGetShaderSource(sh, sizeof back, NULL, back);
    CHECK_STR_EQ(back, fs);
    glDeleteShader(sh);

    closeCompat(c, &t);
}

/*
 * GL 4.6 7.14: SHADER_SOURCE_LENGTH is the length of the concatenation of the
 * strings given to glShaderSource, null included, and glGetShaderSource gives
 * back that concatenation. The compatibility rewrite of old built-ins
 * (gl_Vertex here) used to replace the stored text, so both queries answered
 * with the rewritten shader, and glmark2, which checks the length, rejected
 * every shader. The shader still compiles from the rewritten text.
 */
GPU_TEST(compat_profile, the_source_queries_give_back_the_strings_as_given)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    static const char *vs =
        "#version 120\n"
        "attribute vec3 position;\n"
        "void main() {\n"
        "    gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex + vec4(position, 0.0);\n"
        "}\n";
    const GLint len = (GLint)strlen(vs);
    char back[1024], log[1024] = "";
    GLint v = -1;
    GLsizei got = -1;
    GLuint sh;

    CHECK(c != NULL);
    if (!c)
        return;

    sh = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(sh, 1, &vs, NULL);
    glGetShaderiv(sh, GL_SHADER_SOURCE_LENGTH, &v);
    CHECK_EQ_INT(v, len + 1);

    memset(back, 'x', sizeof back);
    glGetShaderSource(sh, sizeof back, &got, back);
    CHECK_EQ_INT(got, len);
    CHECK_STR_EQ(back, vs);

    // exactly the reported length fits it all; one less drops the last character
    memset(back, 'x', sizeof back);
    glGetShaderSource(sh, len + 1, &got, back);
    CHECK_EQ_INT(got, len);
    CHECK(memcmp(back, vs, (size_t)len) == 0 && back[len] == 0);
    memset(back, 'x', sizeof back);
    glGetShaderSource(sh, len, &got, back);
    CHECK_EQ_INT(got, len - 1);
    CHECK(memcmp(back, vs, (size_t)len - 1) == 0 && back[len - 1] == 0);

    // compiling is untouched: it still takes the rewritten text
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &v);
    glGetShaderInfoLog(sh, sizeof log, NULL, log);
    CHECK_MSG(v == GL_TRUE, "compile: %s", log);
    glGetShaderiv(sh, GL_SHADER_SOURCE_LENGTH, &v);
    CHECK_EQ_INT(v, len + 1);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDeleteShader(sh);
    closeCompat(c, &t);
}

/*
 * GL 4.6 7.1 and 7.14: the strings are concatenated as given, a part with a
 * length taking exactly that many bytes (embedded nulls too) and a part with
 * a negative length ending at its null; a second glShaderSource replaces the
 * text the queries give, whatever was compiled before it. Before the fix the
 * rewrite stopped at the embedded null and the queries gave its output.
 */
GPU_TEST(compat_profile, the_source_queries_give_back_several_strings_as_given)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    static const char part0[] = "#version 120\nvoid main() { gl_Position = gl_Vertex; }\n";
    static const char part1[] = "// a\0b comment";
    static const char part2[] = "\n";
    const GLchar *parts[3] = { part0, part1, part2 };
    const GLint lens[3] = { -1, (GLint)sizeof part1 - 1, 1 };
    const size_t n0 = strlen(part0), n1 = sizeof part1 - 1;
    const char *second = "#version 120\nvoid main() { gl_Position = ftransform(); }\n";
    char want[256], back[256];
    GLint v = -1;
    GLsizei got = -1;
    GLuint sh;

    CHECK(c != NULL);
    if (!c)
        return;

    memcpy(want, part0, n0);
    memcpy(want + n0, part1, n1);
    want[n0 + n1] = '\n';

    sh = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(sh, 3, parts, lens);
    glGetShaderiv(sh, GL_SHADER_SOURCE_LENGTH, &v);
    CHECK_EQ_INT(v, (GLint)(n0 + n1 + 1) + 1);
    memset(back, 'x', sizeof back);
    glGetShaderSource(sh, sizeof back, &got, back);
    CHECK_EQ_INT(got, (GLint)(n0 + n1 + 1));
    CHECK(memcmp(back, want, n0 + n1 + 1) == 0 && back[n0 + n1 + 1] == 0);

    // replaced after a compile: the queries give the new text
    glShaderSource(sh, 1, &second, NULL);
    glCompileShader(sh);
    glShaderSource(sh, 1, &parts[0], NULL);
    glGetShaderiv(sh, GL_SHADER_SOURCE_LENGTH, &v);
    CHECK_EQ_INT(v, (GLint)n0 + 1);
    glGetShaderSource(sh, sizeof back, NULL, back);
    CHECK_STR_EQ(back, part0);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &v);
    CHECK_EQ_INT(v, GL_TRUE);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDeleteShader(sh);
    closeCompat(c, &t);
}

static void twoQuads(void)
{
    // green on the left, the same value given for every vertex
    glBegin(GL_QUADS);
    glColor3f(0, 1, 0); glVertex2f(-1, -1);
    glColor3f(0, 1, 0); glVertex2f(0, -1);
    glColor3f(0, 1, 0); glVertex2f(0, 1);
    glColor3f(0, 1, 0); glVertex2f(-1, 1);
    glEnd();

    // blue on the right, its alpha different on each vertex
    glBegin(GL_QUADS);
    glColor4f(0, 0, 1, 1.0f);  glVertex2f(0, -1);
    glColor4f(0, 0, 1, 0.9f);  glVertex2f(1, -1);
    glColor4f(0, 0, 1, 0.8f);  glVertex2f(1, 1);
    glColor4f(0, 0, 1, 0.7f);  glVertex2f(0, 1);
    glEnd();
}

// Each glEnd swapped in its own program and vertex array and back again, and
// every glColor marked all state dirty, so every draw rebuilt the Metal
// pipeline descriptor to look its pipeline up.
GPU_TEST(compat_profile, glbegin_draws_reuse_the_pipeline)
{
    MGLTestTarget t;
    unsigned char left[4], right[4];
    GLMContext c = openCompat(&t);
    GLuint before = 0, after = 0;

    CHECK(c != NULL);
    if (!c)
        return;

    twoQuads();

    MGLget(NULL, MGL_STAT_PIPELINE_LOOKUPS, &before);
    for (int i = 0; i < 10; i++)
        twoQuads();
    MGLget(NULL, MGL_STAT_PIPELINE_LOOKUPS, &after);

    CHECK_EQ_UINT(after - before, 0);

    pixel(&t, 8, 16, left);
    pixel(&t, 24, 16, right);
    CHECK_MSG(IS(left, 0, 255, 0), "left %d %d %d", left[0], left[1], left[2]);
    CHECK_MSG(IS(right, 0, 0, 255), "right %d %d %d", right[0], right[1], right[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}

// Half-Life's masked textures: texels with alpha 0 are dropped by the alpha
// test, depth and all, so what is behind shows through and a later
// GL_EQUAL pass does not land there.
GPU_TEST(compat_profile, alpha_test_drops_clear_texels)
{
    static const GLubyte px[8] = { 0, 255, 0, 0,  0, 255, 0, 255 };
    MGLTestTarget t;
    unsigned char left[4], right[4];
    GLMContext c = openCompat(&t);
    GLuint tex;

    CHECK(c != NULL);
    if (!c)
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glEnable(GL_TEXTURE_2D);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);

    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_ALPHA_TEST);
    glAlphaFunc(GL_GREATER, 0.25f);
    texturedQuad();

    // the lightmap pass after it: only where the first pass left its depth,
    // multiplying by black
    glDisable(GL_ALPHA_TEST);
    glDisable(GL_TEXTURE_2D);
    glDepthFunc(GL_EQUAL);
    glDepthMask(GL_FALSE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ZERO, GL_SRC_COLOR);
    glColor3f(0, 0, 0);
    texturedQuad();
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
    glDisable(GL_DEPTH_TEST);

    pixel(&t, 8, 16, left);
    pixel(&t, 24, 16, right);
    CHECK_MSG(IS(left, 255, 0, 0), "clear half %d %d %d", left[0], left[1], left[2]);
    CHECK_MSG(IS(right, 0, 0, 0), "solid half, after the second pass, %d %d %d", right[0], right[1], right[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDisable(GL_ALPHA_TEST);
    glDisable(GL_TEXTURE_2D);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

// An untextured draw, then an alpha-tested textured one, through the same
// immediate-mode vertex array: the second program's uniforms, which hold the
// alpha test, have to be bound for it. Done twice, as the first time the
// vertex layout is still settling.
GPU_TEST(compat_profile, alpha_test_after_another_program)
{
    static const GLubyte px[8] = { 0, 255, 0, 0,  0, 255, 0, 255 };
    MGLTestTarget t;
    unsigned char left[4], right[4];
    GLMContext c = openCompat(&t);
    GLuint tex;

    CHECK(c != NULL);
    if (!c)
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
    glAlphaFunc(GL_GREATER, 0.25f);

    for (int pass = 0; pass < 2; pass++)
    {
        glClearColor(1, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);

        glDisable(GL_TEXTURE_2D);
        glDisable(GL_ALPHA_TEST);
        glColor3f(0, 0, 1);
        texturedQuad();

        glEnable(GL_TEXTURE_2D);
        glEnable(GL_ALPHA_TEST);
        glColor3f(1, 1, 1);
        texturedQuad();
    }

    pixel(&t, 8, 16, left);
    pixel(&t, 24, 16, right);
    CHECK_MSG(IS(left, 0, 0, 255), "clear half %d %d %d", left[0], left[1], left[2]);
    CHECK_MSG(IS(right, 0, 255, 0), "solid half %d %d %d", right[0], right[1], right[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDisable(GL_ALPHA_TEST);
    glDisable(GL_TEXTURE_2D);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

// Client vertices and client indices from one draw both go into the driver's
// stream buffer. When the indices did not fit, the buffer took new storage and
// the vertices copied just before were left in the old one. Each draw here
// streams about 1.1 MB, so the fourth one runs out of room part way.
GPU_TEST(compat_profile, a_full_stream_keeps_the_whole_draw)
{
    enum { VERTS = 65536, INDICES = 150000 };
    static const GLfloat colours[6][3] = { {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 0}, {0, 1, 1}, {1, 0, 1} };
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    GLfloat *verts = (GLfloat *)calloc(VERTS * 2, sizeof(GLfloat));
    GLuint *idx = (GLuint *)calloc(INDICES, sizeof(GLuint));

    CHECK(c != NULL && verts && idx);
    if (!c || !verts || !idx)
    {
        free(verts);
        free(idx);
        if (c)
            closeCompat(c, &t);
        return;
    }

    // a quad over the whole target; the last triangle only reaches the last
    // vertex, so the whole array is read
    static const GLfloat quad[8] = { -1, -1,  1, -1,  1, 1,  -1, 1 };
    static const GLuint tris[6] = { 0, 1, 2,  0, 2, 3 };
    memcpy(verts, quad, sizeof quad);
    memcpy(idx, tris, sizeof tris);
    idx[6] = idx[7] = idx[8] = VERTS - 1;

    glEnableClientState(GL_VERTEX_ARRAY);
    glVertexPointer(2, GL_FLOAT, 0, verts);

    for (int d = 0; d < 6; d++)
    {
        unsigned char px[4];

        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glColor3f(colours[d][0], colours[d][1], colours[d][2]);
        glDrawElements(GL_TRIANGLES, INDICES, GL_UNSIGNED_INT, idx);

        pixel(&t, 16, 16, px);
        CHECK_MSG(IS(px, (int)(colours[d][0] * 255), (int)(colours[d][1] * 255), (int)(colours[d][2] * 255)),
                  "draw %d: %d %d %d", d, px[0], px[1], px[2]);
    }
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDisableClientState(GL_VERTEX_ARRAY);
    free(verts);
    free(idx);
    closeCompat(c, &t);
}

// QuickTime's 4:2:2 frames: a red pair of pixels and a blue pair, in both
// byte orders, come out as RGB.
GPU_TEST(compat_profile, ycbcr_422_textures_read_as_rgb)
{
    // Y, Cb, Cr: red is (81, 90, 240), blue (41, 240, 110)
    static const GLubyte vuy2[8] = { 90, 81, 240, 81,  240, 41, 110, 41 };   // Cb Y0 Cr Y1
    static const GLubyte yuvs[8] = { 81, 90, 81, 240,  41, 240, 41, 110 };   // Y0 Cb Y1 Cr
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    GLuint tex;

    CHECK(c != NULL);
    if (!c)
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glEnable(GL_TEXTURE_2D);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);

    for (int order = 0; order < 2; order++)
    {
        unsigned char left[4], right[4];

        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, 4, 1, 0, GL_YCBCR_422_APPLE,
                     order ? GL_UNSIGNED_SHORT_8_8_APPLE : GL_UNSIGNED_SHORT_8_8_REV_APPLE,
                     order ? yuvs : vuy2);
        texturedQuad();

        pixel(&t, 4, 16, left);
        pixel(&t, 28, 16, right);
        CHECK_MSG(IS(left, 255, 0, 0), "order %d, red pair: %d %d %d", order, left[0], left[1], left[2]);
        CHECK_MSG(IS(right, 0, 0, 255), "order %d, blue pair: %d %d %d", order, right[0], right[1], right[2]);
    }
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDisable(GL_TEXTURE_2D);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

// The client-storage switch and the texture range are kept and answered;
// the extensions that name them are listed.
GPU_TEST(compat_profile, apple_texture_storage_hints)
{
    static GLubyte memory[64];
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    GLboolean on = GL_FALSE;
    GLint length = 0, hint = 0;
    void *range = NULL;
    GLuint tex;

    CHECK(c != NULL);
    if (!c)
        return;

    const char *ext = (const char *)glGetString(GL_EXTENSIONS);
    CHECK(ext && strstr(ext, "GL_APPLE_client_storage") && strstr(ext, "GL_APPLE_texture_range") &&
          strstr(ext, "GL_APPLE_ycbcr_422") && strstr(ext, "GL_APPLE_packed_pixels") &&
          strstr(ext, "GL_EXT_texture_rectangle"));

    glPixelStorei(GL_UNPACK_CLIENT_STORAGE_APPLE, GL_TRUE);
    glGetBooleanv(GL_UNPACK_CLIENT_STORAGE_APPLE, &on);
    CHECK(on == GL_TRUE);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_RECTANGLE_EXT, tex);
    glTextureRangeAPPLE(GL_TEXTURE_RECTANGLE_EXT, sizeof memory, memory);
    glTexParameteri(GL_TEXTURE_RECTANGLE_EXT, GL_TEXTURE_STORAGE_HINT_APPLE, GL_STORAGE_SHARED_APPLE);
    glTexImage2D(GL_TEXTURE_RECTANGLE_EXT, 0, GL_RGBA8, 4, 4, 0, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, memory);

    glGetTexParameteriv(GL_TEXTURE_RECTANGLE_EXT, GL_TEXTURE_RANGE_LENGTH_APPLE, &length);
    glGetTexParameteriv(GL_TEXTURE_RECTANGLE_EXT, GL_TEXTURE_STORAGE_HINT_APPLE, &hint);
    glGetTexParameterPointervAPPLE(GL_TEXTURE_RECTANGLE_EXT, GL_TEXTURE_RANGE_POINTER_APPLE, &range);
    CHECK_EQ_INT(length, (GLint)sizeof memory);
    CHECK_EQ_INT(hint, GL_STORAGE_SHARED_APPLE);
    CHECK(range == (void *)memory);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glTexParameteri(GL_TEXTURE_RECTANGLE_EXT, GL_TEXTURE_STORAGE_HINT_APPLE, GL_RGBA);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_ENUM);

    glPixelStorei(GL_UNPACK_CLIENT_STORAGE_APPLE, GL_FALSE);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

// a flat patch over the whole viewport, z = 0, facing +z
static void fullScreenPatch(void)
{
    static const GLfloat corners[2][2][3] = {
        { { -1, -1, 0 }, { -1, 1, 0 } },
        { {  1, -1, 0 }, {  1, 1, 0 } },
    };

    glMap2f(GL_MAP2_VERTEX_3, 0, 1, 6, 2, 0, 1, 3, 2, &corners[0][0][0]);
}

GPU_TEST(compat_profile, evaluators_draw_a_bezier_patch)
{
    // red rises and falls across u: 0, 1, 0 as a quadratic, 0.5 in the middle
    static const GLfloat reds[3][4] = { { 0, 0, 0, 1 }, { 1, 0, 0, 1 }, { 0, 0, 0, 1 } };
    MGLTestTarget t;
    unsigned char mid[4], edge[4];
    GLfloat current[4];
    GLint order[2] = { 0, 0 };
    GLMContext c = openCompat(&t);

    CHECK(c != NULL);
    if (!c)
        return;

    glColor3f(0, 0, 1);
    fullScreenPatch();
    glMap2f(GL_MAP2_COLOR_4, 0, 1, 4, 3, 0, 1, 4, 1, &reds[0][0]);
    glEnable(GL_MAP2_VERTEX_3);
    glEnable(GL_MAP2_COLOR_4);
    glMapGrid2f(16, 0, 1, 16, 0, 1);
    glEvalMesh2(GL_FILL, 0, 16, 0, 16);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    pixel(&t, 16, 16, mid);
    pixel(&t, 1, 16, edge);
    CHECK_MSG(abs(mid[0] - 127) <= 6 && mid[1] == 0 && mid[2] == 0, "middle %d %d %d", mid[0], mid[1], mid[2]);
    CHECK_MSG(abs(edge[0] - 22) <= 6, "edge red %d", edge[0]);

    // the evaluated colour went with the vertices only
    glGetFloatv(GL_CURRENT_COLOR, current);
    CHECK(current[0] == 0 && current[2] == 1);

    glGetMapiv(GL_MAP2_COLOR_4, GL_ORDER, order);
    CHECK(order[0] == 3 && order[1] == 1);

    glPushAttrib(GL_EVAL_BIT);
    glDisable(GL_MAP2_VERTEX_3);
    CHECK(!glIsEnabled(GL_MAP2_VERTEX_3));
    glPopAttrib();
    CHECK(glIsEnabled(GL_MAP2_VERTEX_3));
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDisable(GL_MAP2_VERTEX_3);
    glDisable(GL_MAP2_COLOR_4);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, evaluators_in_a_list_use_the_map_at_call_time)
{
    static const GLfloat blue[4] = { 0, 0, 1, 1 };
    MGLTestTarget t;
    unsigned char before[4], after[4];
    GLMContext c = openCompat(&t);
    GLuint list;

    CHECK(c != NULL);
    if (!c)
        return;

    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    fullScreenPatch();

    list = glGenLists(1);
    glNewList(list, GL_COMPILE);
    glEnable(GL_MAP2_VERTEX_3);
    glEnable(GL_MAP2_COLOR_4);
    glMapGrid2f(2, 0, 1, 2, 0, 1);
    glEvalMesh2(GL_FILL, 0, 2, 0, 2);
    glEndList();
    pixel(&t, 16, 16, before);

    glMap2f(GL_MAP2_COLOR_4, 0, 1, 4, 1, 0, 1, 4, 1, blue);
    glCallList(list);
    pixel(&t, 16, 16, after);

    CHECK_MSG(IS(before, 255, 0, 0), "compiling drew %d %d %d", before[0], before[1], before[2]);
    CHECK_MSG(IS(after, 0, 0, 255), "after glCallList %d %d %d", after[0], after[1], after[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDisable(GL_MAP2_VERTEX_3);
    glDisable(GL_MAP2_COLOR_4);
    glDeleteLists(list, 1);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, auto_normal_lights_an_evaluated_patch)
{
    MGLTestTarget t;
    unsigned char lit[4];
    GLMContext c = openCompat(&t);

    CHECK(c != NULL);
    if (!c)
        return;

    // facing away, so only GL_AUTO_NORMAL's normal can light it
    glNormal3f(0, 0, -1);
    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    glEnable(GL_AUTO_NORMAL);
    fullScreenPatch();
    glEnable(GL_MAP2_VERTEX_3);
    glMapGrid2f(1, 0, 1, 1, 0, 1);
    glEvalMesh2(GL_FILL, 0, 1, 0, 1);

    pixel(&t, 16, 16, lit);
    CHECK_MSG(lit[0] > 180, "lit %d %d %d", lit[0], lit[1], lit[2]);

    glDisable(GL_MAP2_VERTEX_3);
    glDisable(GL_AUTO_NORMAL);
    glDisable(GL_LIGHTING);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, copy_tex_image_from_a_cube_face_into_luminance)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    GLuint src, fbo, dst;
    GLubyte red[16], back[16] = { 0 };

    CHECK(c != NULL);
    if (!c)
        return;

    glGenTextures(1, &src);
    glBindTexture(GL_TEXTURE_CUBE_MAP, src);
    for (int f = 0; f < 6; f++)
    {
        for (int i = 0; i < 16; i++)
            red[i] = (GLubyte)(40 * f + 20);
        glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, GL_R8, 4, 4, 0, GL_RED, GL_UNSIGNED_BYTE, red);
    }
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP_NEGATIVE_X, src, 0);

    glGenTextures(1, &dst);
    glBindTexture(GL_TEXTURE_2D, dst);
    glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE, 0, 0, 4, 4, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // NEGATIVE_X is face 1, and luminance samples as (L, L, L, 1)
    glGetTexImage(GL_TEXTURE_2D, 0, GL_LUMINANCE, GL_UNSIGNED_BYTE, back);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(back[0] == 60 && back[15] == 60, "luminance reads %d", back[0]);

    mgl_target_bind(&t);
    {
        char log[512];
        GLuint vbo = 0, vao, p = mgl_build_program(
            "#version 330 core\nlayout(location = 0) in vec2 pos;\n"
            "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n",
            "#version 330 core\nuniform sampler2D s;\nout vec4 c;\n"
            "void main() { c = texture(s, vec2(0.5)); }\n", log, sizeof log);
        unsigned char px[4];

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glUseProgram(p);
        vao = mgl_fullscreen_quad(&vbo);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        pixel(&t, 16, 16, px);
        CHECK_MSG(NEAR(px[0], 60) && NEAR(px[1], 60) && NEAR(px[2], 60) && px[3] == 255,
                  "sampled %d %d %d %d", px[0], px[1], px[2], px[3]);
        glUseProgram(0);
        glDeleteProgram(p);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &src);
    glDeleteTextures(1, &dst);
    mgl_target_bind(&t);
    closeCompat(c, &t);
}

// the centre of tex as a shader samples it
static void sampled(MGLTestTarget *t, GLuint tex, unsigned char out[4])
{
    char log[512];
    GLuint vbo = 0, vao, p = mgl_build_program(
        "#version 330 core\nlayout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n",
        "#version 330 core\nuniform sampler2D s;\nout vec4 c;\n"
        "void main() { c = texture(s, vec2(0.5)); }\n", log, sizeof log);

    mgl_target_bind(t);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glUseProgram(p);
    vao = mgl_fullscreen_quad(&vbo);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    pixel(t, 16, 16, out);
    glUseProgram(0);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
}

GPU_TEST(compat_profile, copy_tex_image_into_alpha_formats_takes_alpha)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    GLuint src, fbo, la, a;
    GLubyte texel[16 * 4];
    unsigned char px[4];

    CHECK(c != NULL);
    if (!c)
        return;

    for (int i = 0; i < 16; i++)
    {
        texel[i * 4 + 0] = 50;
        texel[i * 4 + 1] = 100;
        texel[i * 4 + 2] = 150;
        texel[i * 4 + 3] = 200;
    }

    glGenTextures(1, &src);
    glBindTexture(GL_TEXTURE_2D, src);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, src, 0);

    glGenTextures(1, &la);
    glBindTexture(GL_TEXTURE_2D, la);
    glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE_ALPHA, 0, 0, 4, 4, 0);
    glGenTextures(1, &a);
    glBindTexture(GL_TEXTURE_2D, a);
    glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_ALPHA, 0, 0, 4, 4, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    sampled(&t, la, px);
    CHECK_MSG(NEAR(px[0], 50) && NEAR(px[1], 50) && NEAR(px[2], 50) && NEAR(px[3], 200),
              "luminance alpha %d %d %d %d", px[0], px[1], px[2], px[3]);
    sampled(&t, a, px);
    CHECK_MSG(px[0] == 0 && px[1] == 0 && px[2] == 0 && NEAR(px[3], 200),
              "alpha %d %d %d %d", px[0], px[1], px[2], px[3]);

    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &src);
    glDeleteTextures(1, &la);
    glDeleteTextures(1, &a);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, integer_attributes_from_client_memory)
{
    MGLTestTarget t;
    unsigned char a[4];
    GLMContext c = openCompat(&t);
    static const GLfloat verts[] = { -1, -1,  1, -1,  -1, 1,  1, 1 };
    static const GLubyte level[] = { 200, 200, 200, 200 };
    static const char *VS =
        "#version 330 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "layout(location = 1) in uint level;\n"
        "flat out uint v;\n"
        "void main() { v = level; gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 330 core\n"
        "flat in uint v;\n"
        "out vec4 color;\n"
        "void main() { color = vec4(float(v) / 255.0, 0.0, 0.0, 1.0); }\n";
    char log[1024] = "";
    GLuint prog;

    CHECK(c != NULL);
    if (!c)
        return;

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "program did not build: %s", log);

    if (prog)
    {
        glUseProgram(prog);

        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, verts);
        glVertexAttribIPointer(1, 1, GL_UNSIGNED_BYTE, 0, level);
        CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

        pixel(&t, 16, 16, a);
        CHECK_MSG(NEAR(a[0], 200), "drew %d %d %d", a[0], a[1], a[2]);

        glDisableVertexAttribArray(0);
        glDisableVertexAttribArray(1);
        glUseProgram(0);
        glDeleteProgram(prog);
    }

    closeCompat(c, &t);
}


// Metal lines are one pixel; wider ones are drawn as quads
GPU_TEST(compat_profile, wide_lines_draw_wide)
{
    MGLTestTarget t;
    unsigned char in[4], edge[4], out[4];
    GLfloat range[2] = { 0, 0 };
    GLMContext c = openCompat(&t);

    CHECK(c != NULL);
    if (!c)
        return;

    glGetFloatv(GL_ALIASED_LINE_WIDTH_RANGE, range);
    CHECK_MSG(range[1] >= 16.0f, "widest line %f", range[1]);

    // across the middle, five rows from 13 to 17
    glLineWidth(5.0f);
    glBegin(GL_LINES);
    glColor3f(1, 0, 0);
    glVertex2f(-1, 0);
    glVertex2f(1, 0);
    glEnd();

    pixel(&t, W / 2, 13, edge);
    pixel(&t, W / 2, 17, in);
    pixel(&t, W / 2, 19, out);
    CHECK_MSG(IS(edge, 255, 0, 0) && IS(in, 255, 0, 0), "rows 13 and 17: %d %d", edge[0], in[0]);
    CHECK_MSG(IS(out, 0, 0, 0), "row 19: %d", out[0]);

    // a long line passing beside the eye, one end behind it, stays five pixels across
    glClear(GL_COLOR_BUFFER_BIT);
    glMatrixMode(GL_PROJECTION);
    glFrustum(-1, 1, -1, 1, 1, 100);
    glBegin(GL_LINES);
    glColor3f(0, 1, 0);
    glVertex3f(-50, -0.5f, -50);
    glVertex3f(50, -0.5f, 10);
    glEnd();
    glLoadIdentity();

    unsigned char *px = mgl_read_rgba8(&t);
    int lit = 0;

    for (int i = 0; px && i < W * H; i++)
        lit += px[i * 4 + 1] > 128;
    free(px);
    // five rows across the target
    CHECK_MSG(abs(lit - 5 * W) <= W / 2, "%d pixels lit", lit);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    closeCompat(c, &t);
}

// The copy of a program MGL draws wide lines with is its own (GL 4.6 section
// 7.3): it takes no program or shader name, a stale name stays free, and
// deleting the stale name is an error that leaves the next wide line alone.
GPU_TEST(compat_profile, wide_lines_take_no_name)
{
    MGLTestTarget t;
    unsigned char in[4];
    GLboolean was_program[256], was_shader[256];
    int extra = 0, extra_shaders = 0;
    GLMContext c = openCompat(&t);

    CHECK(c != NULL);
    if (!c)
        return;

    // one pixel wide first, so whatever the fixed function makes is made
    glBegin(GL_LINES);
    glColor3f(1, 0, 0);
    glVertex2f(-1, 0);
    glVertex2f(1, 0);
    glEnd();

    GLuint stale = glCreateProgram();

    glDeleteProgram(stale);

    for (GLuint n = 1; n < 256; n++)
    {
        was_program[n] = glIsProgram(n);
        was_shader[n] = glIsShader(n);
    }

    for (int k = 0; k < 2; k++)
    {
        glClear(GL_COLOR_BUFFER_BIT);
        glLineWidth(5.0f);
        glBegin(GL_LINES);
        glColor3f(1, 0, 0);
        glVertex2f(-1, 0);
        glVertex2f(1, 0);
        glEnd();
        glLineWidth(1.0f);

        pixel(&t, W / 2, 13, in);
        CHECK_MSG(IS(in, 255, 0, 0), "wide line %d: row 13 reads %d %d %d", k, in[0], in[1], in[2]);

        if (k == 0)
        {
            for (GLuint n = 1; n < 256; n++)
            {
                extra += glIsProgram(n) && !was_program[n];
                extra_shaders += glIsShader(n) && !was_shader[n];
            }

            CHECK_MSG(extra == 0, "%d program names the application never made are programs", extra);
            CHECK_MSG(extra_shaders == 0, "%d shader names the application never made are shaders", extra_shaders);
            CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

            glDeleteProgram(stale);
            CHECK_EQ_UINT(glGetError(), GL_INVALID_VALUE);
        }
    }

    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    closeCompat(c, &t);
}

// Wide lines draw through a twin of the program with a generated geometry
// stage (wide_lines.c). Its fragment stage takes the alpha test's coverage
// variant like any other (drawNeedsCoverage in MGLRenderer.m): switched on
// between two wide lines of one program it discards the second, and switched
// off again it keeps the third. Both orders; the fresh context's first wide
// line is the one that needs the variant.
GPU_TEST(compat_profile, alpha_test_switched_between_wide_lines)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    static const float rows[3] = { -0.5f, 0.0f, 0.5f };    // pixel rows 8, 16, 24

    CHECK(c != NULL);
    if (!c)
        return;

    glAlphaFunc(GL_GREATER, 0.5f);
    glLineWidth(5.0f);

    for (int order = 1; order >= 0; order--)
    {
        unsigned char got[3][4];

        glClear(GL_COLOR_BUFFER_BIT);

        for (int i = 0; i < 3; i++)
        {
            // order 0: off, on, off; order 1: on, off, on
            if ((i == 1) != (order == 1))
                glEnable(GL_ALPHA_TEST);
            else
                glDisable(GL_ALPHA_TEST);

            glBegin(GL_LINES);
            glColor4f(1, 0, 0, 0.25f);
            glVertex2f(-1, rows[i]);
            glVertex2f(1, rows[i]);
            glEnd();
        }

        for (int i = 0; i < 3; i++)
        {
            bool tested = (i == 1) != (order == 1);

            pixel(&t, W / 2, 8 + 8 * i, got[i]);
            CHECK_MSG(tested ? IS(got[i], 0, 0, 0) : IS(got[i], 255, 0, 0),
                      "order %d line %d (test %s): %d %d %d", order, i, tested ? "on" : "off",
                      got[i][0], got[i][1], got[i][2]);
        }
    }

    glDisable(GL_ALPHA_TEST);
    glLineWidth(1.0f);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, wide_lines_from_a_geometry_shader)
{
    static const char *src[3] = {
        "#version 330\n"
        "layout(location = 0) in vec4 p;\n"
        "void main() { gl_Position = p; }\n",
        "#version 330\n"
        "layout(points) in;\n"
        "layout(line_strip, max_vertices = 2) out;\n"
        "void main() {\n"
        "    gl_Position = vec4(-1.0, gl_in[0].gl_Position.y, 0.0, 1.0); EmitVertex();\n"
        "    gl_Position = vec4(1.0, gl_in[0].gl_Position.y, 0.0, 1.0); EmitVertex();\n"
        "    EndPrimitive();\n"
        "}\n",
        "#version 330\n"
        "out vec4 o;\n"
        "void main() { o = vec4(1.0, 0.0, 0.0, 1.0); }\n",
    };
    static const GLenum type[3] = { GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER };
    MGLTestTarget t;
    unsigned char edge[4], in[4], out[4];
    GLMContext c = openCompat(&t);
    GLint ok = 0;

    CHECK(c != NULL);
    if (!c)
        return;

    GLuint prog = glCreateProgram();

    for (int i = 0; i < 3; i++)
    {
        GLuint sh = glCreateShader(type[i]);

        glShaderSource(sh, 1, &src[i], NULL);
        glCompileShader(sh);
        glAttachShader(prog, sh);
        glDeleteShader(sh);
    }

    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_MSG(ok, "the geometry program did not link");

    if (ok)
    {
        glUseProgram(prog);

        // across the middle, five rows from 13 to 17
        glLineWidth(5.0f);
        glBegin(GL_POINTS);
        glVertex2f(0, 0);
        glEnd();

        pixel(&t, W / 2, 13, edge);
        pixel(&t, W / 2, 17, in);
        pixel(&t, W / 2, 19, out);
        CHECK_MSG(IS(edge, 255, 0, 0) && IS(in, 255, 0, 0), "width 5: rows 13 and 17: %d %d", edge[0], in[0]);
        CHECK_MSG(IS(out, 0, 0, 0), "width 5: row 19: %d", out[0]);

        glClear(GL_COLOR_BUFFER_BIT);
        glLineWidth(1.0f);
        glBegin(GL_POINTS);
        glVertex2f(0, 0);
        glEnd();

        pixel(&t, W / 2, 13, edge);
        CHECK_MSG(IS(edge, 0, 0, 0), "width 1: row 13: %d", edge[0]);

        glUseProgram(0);
    }

    glDeleteProgram(prog);

    // isolines go through a geometry stage MGL makes, and widen the same way
    static const char *iso[3] = {
        "#version 400\n"
        "layout(location = 0) in vec4 p;\n"
        "void main() { gl_Position = p; }\n",
        "#version 400\n"
        "layout(isolines) in;\n"
        "void main() { gl_Position = mix(gl_in[0].gl_Position, gl_in[1].gl_Position, gl_TessCoord.x); }\n",
        "#version 400\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n",
    };
    static const GLenum iso_type[3] = { GL_VERTEX_SHADER, GL_TESS_EVALUATION_SHADER, GL_FRAGMENT_SHADER };
    static const GLfloat ends[4] = { -1, 0, 1, 0 };

    prog = glCreateProgram();

    for (int i = 0; i < 3; i++)
    {
        GLuint sh = glCreateShader(iso_type[i]);

        glShaderSource(sh, 1, &iso[i], NULL);
        glCompileShader(sh);
        glAttachShader(prog, sh);
        glDeleteShader(sh);
    }

    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_MSG(ok, "the isoline program did not link");

    if (ok)
    {
        glUseProgram(prog);
        glClear(GL_COLOR_BUFFER_BIT);
        glLineWidth(5.0f);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, ends);
        glPatchParameteri(GL_PATCH_VERTICES, 2);
        glDrawArrays(GL_PATCHES, 0, 2);
        glDisableVertexAttribArray(0);

        pixel(&t, W / 2, 13, edge);
        pixel(&t, W / 2, 17, in);
        pixel(&t, W / 2, 19, out);
        CHECK_MSG(IS(edge, 0, 255, 0) && IS(in, 0, 255, 0), "isolines: rows 13 and 17: %d %d", edge[1], in[1]);
        CHECK_MSG(IS(out, 0, 0, 0), "isolines: row 19: %d", out[1]);

        glUseProgram(0);
    }

    glDeleteProgram(prog);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, wide_lines_keep_a_programs_varyings_and_uniforms)
{
    static const char *VS =
        "#version 120\n"
        "attribute vec2 pos;\n"
        "varying vec4 c;\n"
        "void main() { c = vec4(0.0, 1.0, 0.0, 1.0); gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 120\n"
        "uniform vec4 tint;\n"
        "varying vec4 c;\n"
        "void main() { gl_FragColor = c * tint; }\n";
    static const GLfloat verts[] = { 0, -1, 0, 1 };
    MGLTestTarget t;
    unsigned char in[4], out[4];
    char log[512];
    GLMContext c = openCompat(&t);

    CHECK(c != NULL);
    if (!c)
        return;

    GLuint prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "program did not build: %s", log);

    if (prog)
    {
        glUseProgram(prog);
        glUniform4f(glGetUniformLocation(prog, "tint"), 1.0f, 0.5f, 1.0f, 1.0f);

        // lines are never culled, whichever way the quads would face
        glEnable(GL_CULL_FACE);
        glFrontFace(GL_CW);

        GLint pos = glGetAttribLocation(prog, "pos");
        glEnableVertexAttribArray((GLuint)pos);
        glVertexAttribPointer((GLuint)pos, 2, GL_FLOAT, GL_FALSE, 0, verts);
        glLineWidth(5.0f);
        glDrawArrays(GL_LINES, 0, 2);

        pixel(&t, 13, H / 2, in);
        pixel(&t, 19, H / 2, out);
        CHECK_MSG(IS(in, 0, 128, 0), "column 13: %d %d %d", in[0], in[1], in[2]);
        CHECK_MSG(IS(out, 0, 0, 0), "column 19: %d %d %d", out[0], out[1], out[2]);
        CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

        GLint face = 0;
        glGetIntegerv(GL_FRONT_FACE, &face);
        CHECK_EQ_INT(face, GL_CW);

        glDisableVertexAttribArray((GLuint)pos);
        glUseProgram(0);
        glDeleteProgram(prog);
    }

    closeCompat(c, &t);
}

GPU_TEST(compat_profile, wide_lines_draw_polygon_mode_edges)
{
    MGLTestTarget t;
    unsigned char a[4], b[4], inside[4], outside[4];
    GLMContext c = openCompat(&t);

    CHECK(c != NULL);
    if (!c)
        return;

    // the left edge sits on column 8; five wide covers 6 to 9
    glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
    glLineWidth(5.0f);
    glEnable(GL_CULL_FACE);
    for (int pass = 0; pass < 2; pass++)
    {
        glClear(GL_COLOR_BUFFER_BIT);
        // the second pass makes the triangle face the back, which is culled
        glFrontFace(pass ? GL_CW : GL_CCW);
        glBegin(GL_TRIANGLES);
        glColor3f(1, 0, 0);
        glVertex2f(-0.5f, -0.5f);
        glVertex2f(0.5f, -0.5f);
        glVertex2f(-0.5f, 0.5f);
        glEnd();

        pixel(&t, 6, 16, a);
        pixel(&t, 9, 16, b);
        pixel(&t, 12, 16, inside);
        pixel(&t, 3, 16, outside);

        if (pass == 0)
        {
            CHECK_MSG(IS(a, 255, 0, 0) && IS(b, 255, 0, 0), "edge: %d %d", a[0], b[0]);
            CHECK_MSG(IS(inside, 0, 0, 0) && IS(outside, 0, 0, 0), "inside %d, outside %d", inside[0], outside[0]);
        }
        else
            CHECK_MSG(IS(a, 0, 0, 0), "culled triangle drew %d", a[0]);
    }

    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    closeCompat(c, &t);
}

// GL draws a quad's or polygon's outline in line mode, not the diagonals
// it is split into triangles along
GPU_TEST(compat_profile, edge_flags_hide_wireframe_edges)
{
    // the flag before a vertex marks the edge that starts there; the third hides the left edge
    static const GLfloat tri[] = { -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, 0.5f };
    static const GLboolean flags[] = { GL_TRUE, GL_TRUE, GL_FALSE };
    MGLTestTarget t;
    unsigned char a[4], b[4];
    GLMContext c = openCompat(&t);

    CHECK(c != NULL);
    if (!c)
        return;

    glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
    glColor3f(1, 0, 0);

    for (int width = 1; width <= 3; width += 2)
    {
        glLineWidth((GLfloat)width);

        glClear(GL_COLOR_BUFFER_BIT);
        glBegin(GL_TRIANGLES);
        glVertex2f(-0.5f, -0.5f);
        glEdgeFlag(GL_FALSE);
        glVertex2f(0.5f, -0.5f);
        glEdgeFlag(GL_TRUE);
        glVertex2f(-0.5f, 0.5f);
        glEnd();

        pixel(&t, 15, 16, a);
        pixel(&t, 16, 16, b);
        CHECK_MSG(IS(a, 0, 0, 0) && IS(b, 0, 0, 0), "begin width %d: hidden diagonal %d %d", width, a[0], b[0]);
        pixel(&t, 12, 7, a);
        pixel(&t, 12, 8, b);
        CHECK_MSG(IS(a, 255, 0, 0) || IS(b, 255, 0, 0), "begin width %d: bottom edge %d %d", width, a[0], b[0]);

        glClear(GL_COLOR_BUFFER_BIT);
        glEnableClientState(GL_VERTEX_ARRAY);
        glEnableClientState(GL_EDGE_FLAG_ARRAY);
        glVertexPointer(2, GL_FLOAT, 0, tri);
        glEdgeFlagPointer(0, flags);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glDisableClientState(GL_EDGE_FLAG_ARRAY);
        glDisableClientState(GL_VERTEX_ARRAY);

        pixel(&t, 7, 12, a);
        pixel(&t, 8, 12, b);
        CHECK_MSG(IS(a, 0, 0, 0) && IS(b, 0, 0, 0), "array width %d: hidden left edge %d %d", width, a[0], b[0]);
        pixel(&t, 12, 7, a);
        pixel(&t, 12, 8, b);
        CHECK_MSG(IS(a, 255, 0, 0) || IS(b, 255, 0, 0), "array width %d: bottom edge %d %d", width, a[0], b[0]);
    }

    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, polygon_mode_quads_leave_out_their_diagonals)
{
    static const GLfloat strip[] = { -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, 0, 0.5f, 0, -0.5f, 0.5f, 0.5f, 0.5f };
    MGLTestTarget t;
    unsigned char edge[4], mid[4], lower[4], upper[4];
    GLMContext c = openCompat(&t);

    CHECK(c != NULL);
    if (!c)
        return;

    glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);
    glColor3f(1, 0, 0);

    for (int width = 1; width <= 3; width += 2)
    {
        glLineWidth((GLfloat)width);

        for (int m = 0; m < 2; m++)
        {
            glClear(GL_COLOR_BUFFER_BIT);
            glBegin(m ? GL_POLYGON : GL_QUADS);
            glVertex2f(-0.5f, -0.5f);
            glVertex2f(0.5f, -0.5f);
            glVertex2f(0.5f, 0.5f);
            glVertex2f(-0.5f, 0.5f);
            glEnd();

            // a 1 pixel edge on a pixel boundary lands on either side of it
            pixel(&t, 16, 16, mid);
            pixel(&t, 7, 16, edge);
            pixel(&t, 8, 16, upper);
            CHECK_MSG(IS(edge, 255, 0, 0) || IS(upper, 255, 0, 0), "%s width %d: outline %d %d",
                      m ? "polygon" : "quad", width, edge[0], upper[0]);
            CHECK_MSG(IS(mid, 0, 0, 0), "%s width %d: diagonal %d", m ? "polygon" : "quad", width, mid[0]);
        }

        // two quads from client arrays: the edge they share is drawn, their diagonals are not
        glClear(GL_COLOR_BUFFER_BIT);
        glEnableClientState(GL_VERTEX_ARRAY);
        glVertexPointer(2, GL_FLOAT, 0, strip);
        glDrawArrays(GL_QUAD_STRIP, 0, 6);
        glDisableClientState(GL_VERTEX_ARRAY);

        pixel(&t, 16, 12, lower);
        pixel(&t, 16, 20, upper);
        CHECK_MSG(IS(lower, 0, 0, 0) && IS(upper, 0, 0, 0), "width %d: strip diagonals %d %d", width, lower[0],
                  upper[0]);
        pixel(&t, 20, 15, lower);
        pixel(&t, 20, 16, upper);
        CHECK_MSG(IS(lower, 255, 0, 0) || IS(upper, 255, 0, 0), "width %d: shared edge %d %d", width, lower[0],
                  upper[0]);
    }

    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    closeCompat(c, &t);
}

// The alpha test's function and reference change between draws that use the
// same fixed-function program, and each draw tests against its own.
GPU_TEST(compat_profile, alpha_func_and_ref_change_between_draws_of_one_program)
{
    // half alpha on the left, opaque on the right
    static const GLubyte px[8] = { 0, 255, 0, 128,  0, 255, 0, 255 };
    static const struct { GLboolean on; GLenum func; GLfloat ref; int left_green, right_green; } steps[] = {
        { GL_TRUE, GL_GREATER, 0.25f, 1, 1 },
        { GL_TRUE, GL_GREATER, 0.75f, 0, 1 },
        { GL_TRUE, GL_LESS, 0.75f, 1, 0 },
        { GL_FALSE, GL_LESS, 0.75f, 1, 1 },
        { GL_TRUE, GL_GREATER, 0.75f, 0, 1 },
    };
    MGLTestTarget t;
    unsigned char left[4], right[4];
    GLMContext c = openCompat(&t);
    GLuint tex;

    CHECK(c != NULL);
    if (!c)
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glEnable(GL_TEXTURE_2D);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    glClearColor(1, 0, 0, 1);

    for (unsigned i = 0; i < sizeof steps / sizeof steps[0]; i++)
    {
        glClear(GL_COLOR_BUFFER_BIT);
        if (steps[i].on)
            glEnable(GL_ALPHA_TEST);
        else
            glDisable(GL_ALPHA_TEST);
        glAlphaFunc(steps[i].func, steps[i].ref);
        texturedQuad();

        pixel(&t, 8, 16, left);
        pixel(&t, 24, 16, right);
        CHECK_MSG(steps[i].left_green ? IS(left, 0, 255, 0) : IS(left, 255, 0, 0),
                  "step %u left %d %d %d", i, left[0], left[1], left[2]);
        CHECK_MSG(steps[i].right_green ? IS(right, 0, 255, 0) : IS(right, 255, 0, 0),
                  "step %u right %d %d %d", i, right[0], right[1], right[2]);
    }
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDisable(GL_ALPHA_TEST);
    glDisable(GL_TEXTURE_2D);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

// Two GLSL programs drawn in turn, each with a reference of its own: the
// alpha test each draw sees is the one set for it, not the other program's.
GPU_TEST(compat_profile, two_programs_alternate_alpha_refs)
{
    static const char *vs = "#version 120\nvoid main() { gl_Position = gl_Vertex; }\n";
    static const char *fs_green = "#version 120\nvoid main() { gl_FragColor = vec4(0.0, 1.0, 0.0, 0.5); }\n";
    static const char *fs_blue = "#version 120\nvoid main() { gl_FragColor = vec4(0.0, 0.0, 1.0, 0.5); }\n";
    // per round, per quarter: the program and its reference
    static const struct { int blue; GLfloat ref; } rounds[2][4] = {
        { { 0, 0.25f }, { 1, 0.75f }, { 0, 0.75f }, { 1, 0.25f } },
        { { 0, 0.75f }, { 1, 0.25f }, { 0, 0.25f }, { 1, 0.75f } },
    };
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    GLuint prog[2];

    CHECK(c != NULL);
    if (!c)
        return;

    prog[0] = linkUnits(vs, &fs_green, 1);
    prog[1] = linkUnits(vs, &fs_blue, 1);
    CHECK(prog[0] && prog[1]);
    if (!prog[0] || !prog[1])
    {
        closeCompat(c, &t);
        return;
    }

    glClearColor(1, 0, 0, 1);
    glEnable(GL_ALPHA_TEST);

    for (int r = 0; r < 2; r++)
    {
        glClear(GL_COLOR_BUFFER_BIT);

        for (int q = 0; q < 4; q++)
        {
            glUseProgram(prog[rounds[r][q].blue]);
            glAlphaFunc(GL_GREATER, rounds[r][q].ref);
            glRectf(-1.0f + 0.5f * (GLfloat)q, -1.0f, -0.5f + 0.5f * (GLfloat)q, 1.0f);
        }

        for (int q = 0; q < 4; q++)
        {
            unsigned char p[4];
            int kept = rounds[r][q].ref < 0.5f;

            pixel(&t, 4 + 8 * q, 16, p);
            if (!kept)
                CHECK_MSG(IS(p, 255, 0, 0), "round %d quarter %d dropped, got %d %d %d", r, q, p[0], p[1], p[2]);
            else if (rounds[r][q].blue)
                CHECK_MSG(IS(p, 0, 0, 255), "round %d quarter %d blue, got %d %d %d", r, q, p[0], p[1], p[2]);
            else
                CHECK_MSG(IS(p, 0, 255, 0), "round %d quarter %d green, got %d %d %d", r, q, p[0], p[1], p[2]);
        }
    }
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDisable(GL_ALPHA_TEST);
    glUseProgram(0);
    glDeleteProgram(prog[0]);
    glDeleteProgram(prog[1]);
    closeCompat(c, &t);
}

// A GLSL program reading the old built-in matrices: a draw that changes none
// of them, then a matrix change, and the next draw has to see it.
GPU_TEST(compat_profile, builtin_matrices_follow_a_change_after_an_unchanged_draw)
{
    static const char *vs =
        "#version 120\n"
        "void main() { gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex; gl_FrontColor = gl_Color; }\n";
    static const char *fs = "#version 120\nvoid main() { gl_FragColor = gl_Color; }\n";
    MGLTestTarget t;
    unsigned char left[4], right[4];
    GLMContext c = openCompat(&t);
    GLuint prog;

    CHECK(c != NULL);
    if (!c)
        return;

    prog = linkUnits(vs, &fs, 1);
    CHECK(prog != 0);
    if (!prog)
    {
        closeCompat(c, &t);
        return;
    }

    glUseProgram(prog);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, W, 0, H, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    glColor3f(0, 1, 0);
    glRectf(0, 0, 16, 32);
    // nothing changed for this one
    glRectf(0, 0, 16, 32);

    glTranslatef(16, 0, 0);
    glColor3f(0, 0, 1);
    glRectf(0, 0, 16, 32);

    pixel(&t, 8, 16, left);
    pixel(&t, 24, 16, right);
    CHECK_MSG(IS(left, 0, 255, 0), "left %d %d %d", left[0], left[1], left[2]);
    CHECK_MSG(IS(right, 0, 0, 255), "right, translated %d %d %d", right[0], right[1], right[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    closeCompat(c, &t);
}

// Two GLSL programs reading different built-ins, both drawn between two
// moves of the modelview, one of them twice: every draw lands where the
// matrices of its moment put it. A guard: it
// passed before the built-ins moved into each context's storage, which the
// two programs now share there, each remembered as written (or not) for the
// matrices of its moment (mglCompatWriteBuiltins).
GPU_TEST(compat_profile, two_programs_reading_different_builtins_follow_the_matrices_in_turn)
{
    static const char *vs_mvp =
        "#version 120\n"
        "void main() { gl_Position = gl_ModelViewProjectionMatrix * gl_Vertex; gl_FrontColor = gl_Color; }\n";
    static const char *vs_split =
        "#version 120\n"
        "void main() { gl_Position = gl_ProjectionMatrix * (gl_ModelViewMatrix * gl_Vertex); gl_FrontColor = gl_Color; }\n";
    static const char *fs = "#version 120\nvoid main() { gl_FragColor = gl_Color; }\n";
    static const struct { int prog; float r, g, b; } draws[] = {
        { 0, 0, 1, 0 }, { 1, 0, 0, 1 }, { 0, 1, 0, 0 }, { 1, 1, 1, 0 },
    };
    MGLTestTarget t;
    unsigned char px[4];
    GLMContext c = openCompat(&t);
    GLuint prog[2];

    CHECK(c != NULL);
    if (!c)
        return;

    prog[0] = linkUnits(vs_mvp, &fs, 1);
    prog[1] = linkUnits(vs_split, &fs, 1);
    CHECK(prog[0] != 0 && prog[1] != 0);
    if (!prog[0] || !prog[1])
    {
        closeCompat(c, &t);
        return;
    }

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, W, 0, H, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    // in each column the other program draws white first, then the column's
    // own twice, the second with nothing changed; then one column on
    for (int i = 0; i < 4; i++)
    {
        glUseProgram(prog[!draws[i].prog]);
        glColor3f(1, 1, 1);
        glRectf(0, 0, W / 4, H);
        glUseProgram(prog[draws[i].prog]);
        glColor3f(draws[i].r, draws[i].g, draws[i].b);
        glRectf(0, 0, W / 4, H);
        glRectf(0, 0, W / 4, H);
        glTranslatef(W / 4, 0, 0);
    }

    for (int i = 0; i < 4; i++)
    {
        pixel(&t, i * W / 4 + W / 8, H / 2, px);
        CHECK_MSG(IS(px, (int)draws[i].r * 255, (int)draws[i].g * 255, (int)draws[i].b * 255),
                  "column %d drew %d %d %d", i, px[0], px[1], px[2]);
    }
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog[0]);
    glDeleteProgram(prog[1]);
    closeCompat(c, &t);
}

// gl_TextureMatrix is a built-in too: loading, multiplying and popping the
// texture stack between draws of one program each reach the next draw.
GPU_TEST(compat_profile, texture_matrix_changes_reach_a_glsl_program)
{
    static const char *vs =
        "#version 120\n"
        "void main() { gl_Position = gl_Vertex; gl_FrontColor = vec4(gl_TextureMatrix[0][3].xyz, 1.0); }\n";
    static const char *fs = "#version 120\nvoid main() { gl_FragColor = gl_Color; }\n";
    MGLTestTarget t;
    unsigned char p[4];
    GLMContext c = openCompat(&t);
    GLuint prog;

    CHECK(c != NULL);
    if (!c)
        return;

    prog = linkUnits(vs, &fs, 1);
    CHECK(prog != 0);
    if (!prog)
    {
        closeCompat(c, &t);
        return;
    }

    glUseProgram(prog);
    glMatrixMode(GL_TEXTURE);
    glLoadIdentity();

    glRectf(-1, -1, 1, 1);
    glRectf(-1, -1, 1, 1);
    pixel(&t, 16, 16, p);
    CHECK_MSG(IS(p, 0, 0, 0), "identity %d %d %d", p[0], p[1], p[2]);

    glTranslatef(0, 1, 0);
    glRectf(-1, -1, 1, 1);
    pixel(&t, 16, 16, p);
    CHECK_MSG(IS(p, 0, 255, 0), "translated %d %d %d", p[0], p[1], p[2]);

    glPushMatrix();
    glTranslatef(1, -1, 0);
    glRectf(-1, -1, 1, 1);
    pixel(&t, 16, 16, p);
    CHECK_MSG(IS(p, 255, 0, 0), "pushed and translated %d %d %d", p[0], p[1], p[2]);

    glPopMatrix();
    glRectf(-1, -1, 1, 1);
    pixel(&t, 16, 16, p);
    CHECK_MSG(IS(p, 0, 255, 0), "popped %d %d %d", p[0], p[1], p[2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
    glUseProgram(0);
    glDeleteProgram(prog);
    closeCompat(c, &t);
}

// glDrawPixels and glBitmap borrow unit 0 for their own texture; afterwards
// GL_TEXTURE_BINDING_2D still names what the active unit holds (§8.1), and
// binding the same texture again keeps it so.
GPU_TEST(compat_profile, raster_operations_leave_the_texture_binding_queries_alone)
{
    static const GLubyte rgba[16] = { 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255 };
    static const GLubyte glyph[2] = { 0xC0, 0xC0 };
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    GLuint tex[2];
    GLint v = -1;

    CHECK(c != NULL);
    if (!c)
        return;

    glGenTextures(2, tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glActiveTexture(GL_TEXTURE3);
    glBindTexture(GL_TEXTURE_2D, tex[1]);

    glWindowPos2i(2, 2);
    glDrawPixels(2, 2, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &v);
    CHECK_MSG((GLuint)v == tex[1], "after glDrawPixels on unit 3 the binding reads %d, want %u", v, tex[1]);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &v);
    CHECK_MSG((GLuint)v == tex[1], "binding the same texture again reads %d, want %u", v, tex[1]);

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glBitmap(2, 2, 0, 0, 0, 0, glyph);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &v);
    CHECK_MSG((GLuint)v == tex[1], "after glBitmap on unit 3 the binding reads %d, want %u", v, tex[1]);

    glWindowPos2i(8, 8);
    glCopyPixels(2, 2, 2, 2, GL_COLOR);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &v);
    CHECK_MSG((GLuint)v == tex[1], "after glCopyPixels on unit 3 the binding reads %d, want %u", v, tex[1]);

    glActiveTexture(GL_TEXTURE0);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &v);
    CHECK_MSG((GLuint)v == tex[0], "unit 0 reads %d, want %u", v, tex[0]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDeleteTextures(2, tex);
    closeCompat(c, &t);
}

static GLuint compatProgram(const char *vs, const char *fs)
{
    const char *src[2] = { vs, fs };
    const GLenum type[2] = { GL_VERTEX_SHADER, GL_FRAGMENT_SHADER };
    GLuint p = glCreateProgram();
    GLint ok = 0;

    for (int i = 0; i < 2; i++)
    {
        GLuint sh = glCreateShader(type[i]);

        glShaderSource(sh, 1, &src[i], NULL);
        glCompileShader(sh);
        glAttachShader(p, sh);
        glDeleteShader(sh);
    }
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok)
    {
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

// gl_FrontColor and gl_TexCoord[] reach the fragment stage when the program
// draws through a geometry stage MGL adds: for lines wider than a pixel, and
// for a vertex stage writing cull distances.
GPU_TEST(compat_profile, front_color_and_tex_coords_pass_through_an_added_geometry_stage)
{
    static const char *fs = "#version 120\nvoid main() { gl_FragColor = gl_Color + gl_TexCoord[0]; }\n";
    static const char *wide_vs =
        "#version 120\n"
        "void main() { gl_Position = gl_Vertex; gl_FrontColor = vec4(1, 0, 0, 1); gl_TexCoord[0] = vec4(0, 1, 0, 0); }\n";
    static const char *cull_vs =
        "#version 450 compatibility\n"
        "out float gl_CullDistance[1];\n"
        "void main() { gl_Position = gl_Vertex; gl_FrontColor = vec4(1, 0, 0, 1); gl_TexCoord[0] = vec4(0, 1, 0, 0);\n"
        "  gl_CullDistance[0] = 1.0; }\n";
    MGLTestTarget t;
    unsigned char in[4];
    GLMContext c = openCompat(&t);

    CHECK(c != NULL);
    if (!c)
        return;

    GLuint wide = compatProgram(wide_vs, fs), cull = compatProgram(cull_vs, fs);

    CHECK(wide != 0 && cull != 0);

    glUseProgram(wide);
    glLineWidth(5.0f);
    glBegin(GL_LINES);
    glVertex2f(-1, 0);
    glVertex2f(1, 0);
    glEnd();
    glLineWidth(1.0f);
    pixel(&t, W / 2, 14, in);
    CHECK_MSG(IS(in, 255, 255, 0), "wide line: %d %d %d, want yellow", in[0], in[1], in[2]);

    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(cull);
    glBegin(GL_TRIANGLES);
    glVertex2f(-1, -1);
    glVertex2f(3, -1);
    glVertex2f(-1, 3);
    glEnd();
    pixel(&t, W / 2, H / 2, in);
    CHECK_MSG(IS(in, 255, 255, 0), "culling program: %d %d %d, want yellow", in[0], in[1], in[2]);

    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    glUseProgram(0);
    glDeleteProgram(wide);
    glDeleteProgram(cull);
    closeCompat(c, &t);
}

// A wide line drawn by a program whose vertex stage is two shader objects:
// the copy MGL widens it with links both.
GPU_TEST(compat_profile, wide_lines_from_a_vertex_stage_of_two_shader_objects)
{
    static const char *vs_main =
        "#version 120\n"
        "vec4 place(vec4 v);\n"
        "void main() { gl_FrontColor = vec4(0, 1, 0, 1); gl_Position = place(gl_Vertex); }\n";
    static const char *vs_place =
        "#version 120\n"
        "vec4 place(vec4 v) { return v; }\n";
    static const char *fs = "#version 120\nvoid main() { gl_FragColor = gl_Color; }\n";
    const char *src[3] = { vs_main, vs_place, fs };
    const GLenum type[3] = { GL_VERTEX_SHADER, GL_VERTEX_SHADER, GL_FRAGMENT_SHADER };
    MGLTestTarget t;
    unsigned char in[4], out[4];
    GLMContext c = openCompat(&t);
    GLint ok = 0;

    CHECK(c != NULL);
    if (!c)
        return;

    GLuint prog = glCreateProgram();

    for (int i = 0; i < 3; i++)
    {
        GLuint sh = glCreateShader(type[i]);

        glShaderSource(sh, 1, &src[i], NULL);
        glCompileShader(sh);
        glAttachShader(prog, sh);
        glDeleteShader(sh);
    }
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);

    if (ok)
    {
        glUseProgram(prog);
        glLineWidth(5.0f);
        glBegin(GL_LINES);
        glVertex2f(0, -1);
        glVertex2f(0, 1);
        glEnd();
        glLineWidth(1.0f);

        pixel(&t, 13, H / 2, in);
        pixel(&t, 19, H / 2, out);
        CHECK_MSG(IS(in, 0, 255, 0), "column 13: %d %d %d, want green", in[0], in[1], in[2]);
        CHECK_MSG(IS(out, 0, 0, 0), "column 19: %d %d %d", out[0], out[1], out[2]);
        CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
        glUseProgram(0);
    }

    glDeleteProgram(prog);
    closeCompat(c, &t);
}

// --- multi-draws: one call to the backend unless the layer rewrites the draws ---

// Four triangles, one a quadrant, every vertex its own colour
typedef struct {
    GLfloat x, y;
    GLubyte c[4];
} MdVertex;

static const MdVertex MD_TRIS[12] = {
    { -0.9f, -0.9f, { 255, 0, 0, 255 } },   { -0.1f, -0.9f, { 0, 255, 0, 255 } },   { -0.9f, -0.1f, { 0, 0, 255, 255 } },
    { 0.1f, -0.9f, { 255, 255, 0, 255 } },  { 0.9f, -0.9f, { 0, 255, 255, 255 } },  { 0.1f, -0.1f, { 255, 0, 255, 255 } },
    { -0.9f, 0.1f, { 128, 0, 0, 255 } },    { -0.1f, 0.1f, { 0, 128, 0, 255 } },    { -0.9f, 0.9f, { 0, 0, 128, 255 } },
    { 0.1f, 0.1f, { 255, 128, 0, 255 } },   { 0.9f, 0.1f, { 0, 128, 255, 255 } },   { 0.1f, 0.9f, { 128, 0, 255, 255 } },
};
static const GLint MD_FIRST[4] = { 0, 3, 6, 9 };
static const GLsizei MD_COUNT[4] = { 3, 3, 3, 3 };
static const GLushort MD_INDEX[12] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };

// The vertices in a buffer, through the fixed-function arrays
static GLuint mdBuffer(const void *data, GLsizeiptr size)
{
    GLuint b;

    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, size, data, GL_STATIC_DRAW);
    glEnableClientState(GL_VERTEX_ARRAY);
    glVertexPointer(2, GL_FLOAT, sizeof(MdVertex), (const void *)offsetof(MdVertex, x));
    glEnableClientState(GL_COLOR_ARRAY);
    glColorPointer(4, GL_UNSIGNED_BYTE, sizeof(MdVertex), (const void *)offsetof(MdVertex, c));
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    return b;
}

// The same four index lists in an element buffer: byte offsets
static GLuint mdIndexBuffer(const void *indices[4])
{
    GLuint b;

    glGenBuffers(1, &b);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof MD_INDEX, MD_INDEX, GL_STATIC_DRAW);
    for (int i = 0; i < 4; i++)
        indices[i] = (const void *)(uintptr_t)(MD_FIRST[i] * sizeof(GLushort));
    return b;
}

// The whole frame drawn by the multi-draw is the one its draws make one by one
static void mdSame(unsigned char *whole, unsigned char *single, const char *what)
{
    int lit = 0, differ = 0;

    CHECK(whole != NULL && single != NULL);
    if (whole && single)
        for (int i = 0; i < W * H; i++)
        {
            lit += single[i * 4] || single[i * 4 + 1] || single[i * 4 + 2];
            differ += memcmp(whole + i * 4, single + i * 4, 4) != 0;
        }
    CHECK_MSG(lit > 0, "%s: the single draws drew nothing", what);
    CHECK_MSG(differ == 0, "%s: %d of %d pixels differ from the single draws", what, differ, W * H);
    free(whole);
    free(single);
}

static void mdArrays(const MGLTestTarget *t, GLenum mode, const GLint *first, const GLsizei *count, int n,
                     const char *what)
{
    unsigned char *whole, *single;

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glMultiDrawArrays(mode, first, count, n);
    whole = mgl_read_rgba8(t);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    for (int i = 0; i < n; i++)
        glDrawArrays(mode, first[i], count[i]);
    single = mgl_read_rgba8(t);
    mdSame(whole, single, what);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
}

static void mdElements(const MGLTestTarget *t, GLenum mode, const GLsizei *count, const void *const *indices, int n,
                       const char *what)
{
    unsigned char *whole, *single;

    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glMultiDrawElements(mode, count, GL_UNSIGNED_SHORT, indices, n);
    whole = mgl_read_rgba8(t);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    for (int i = 0; i < n; i++)
        glDrawElements(mode, count[i], GL_UNSIGNED_SHORT, indices[i]);
    single = mgl_read_rgba8(t);
    mdSame(whole, single, what);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
}

static GLuint mdProgram(const char *vs, const char *fs)
{
    GLuint p = glCreateProgram();
    const char *src[2] = { vs, fs };
    const GLenum type[2] = { GL_VERTEX_SHADER, GL_FRAGMENT_SHADER };
    GLint ok = 0;

    for (int i = 0; i < 2; i++)
    {
        GLuint s = glCreateShader(type[i]);

        glShaderSource(s, 1, &src[i], NULL);
        glCompileShader(s);
        glAttachShader(p, s);
        glDeleteShader(s);
    }
    glBindAttribLocation(p, 0, "pos");
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    CHECK(ok);
    return p;
}

// A multi-draw of an ordinary program reaches the backend as one call, which
// numbers its draws: split into single draws, every one saw gl_DrawID 0. The
// counters cannot tell the two apart (nothing changes between the draws).
GPU_TEST(compat_profile, a_multi_draw_of_a_program_reaches_the_backend_whole)
{
    static const char *vs = "#version 460\n"
                            "layout(location = 0) in vec2 pos;\n"
                            "out vec4 col;\n"
                            "void main() {\n"
                            "    col = vec4(gl_DrawID == 0 || gl_DrawID == 3, gl_DrawID == 1 || gl_DrawID == 3,\n"
                            "               gl_DrawID == 2 || gl_DrawID == 3, 1.0);\n"
                            "    gl_Position = vec4(pos, 0.0, 1.0);\n"
                            "}\n";
    static const char *fs = "#version 460\n"
                            "in vec4 col;\n"
                            "layout(location = 0) out vec4 o;\n"
                            "void main() { o = col; }\n";
    static const int at[4][2] = { { 6, 6 }, { 22, 6 }, { 6, 22 }, { 22, 22 } };
    static const unsigned char want[4][3] = { { 255, 0, 0 }, { 0, 255, 0 }, { 0, 0, 255 }, { 255, 255, 255 } };
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    const void *indices[4];
    GLuint vao, vbo, ibo, prog;
    unsigned char p[4];

    CHECK(c != NULL);
    if (!c)
        return;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof MD_TRIS, MD_TRIS, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(MdVertex), (const void *)offsetof(MdVertex, x));
    ibo = mdIndexBuffer(indices);
    prog = mdProgram(vs, fs);
    glUseProgram(prog);

    for (int form = 0; form < 2; form++)
    {
        // a fifth draw of no vertices draws nothing
        static const GLint first[5] = { 0, 3, 6, 9, 0 };
        static const GLsizei count[5] = { 3, 3, 3, 3, 0 };
        const void *ix[5] = { indices[0], indices[1], indices[2], indices[3], indices[0] };

        glClear(GL_COLOR_BUFFER_BIT);
        if (form == 0)
            glMultiDrawArrays(GL_TRIANGLES, first, count, 5);
        else
            glMultiDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_SHORT, ix, 5);

        for (int d = 0; d < 4; d++)
        {
            pixel(&t, at[d][0], at[d][1], p);
            CHECK_MSG(IS(p, want[d][0], want[d][1], want[d][2]), "%s draw %d: %d %d %d",
                      form ? "elements" : "arrays", d, p[0], p[1], p[2]);
        }
    }
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    glDeleteVertexArrays(1, &vao);
    closeCompat(c, &t);
}

// The multi-draws the layer still splits, because it rewrites each draw, and
// the fixed-function ones it does not need to: each draws what its draws make
// one at a time. Fixed function and the alpha test go to the backend whole
// (their state is the same for every draw of the call); those two are guards.

GPU_TEST(compat_profile, a_multi_draw_from_client_arrays_draws_its_draws)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    const void *indices[4];

    CHECK(c != NULL);
    if (!c)
        return;

    glEnableClientState(GL_VERTEX_ARRAY);
    glVertexPointer(2, GL_FLOAT, sizeof(MdVertex), &MD_TRIS[0].x);
    glEnableClientState(GL_COLOR_ARRAY);
    glColorPointer(4, GL_UNSIGNED_BYTE, sizeof(MdVertex), MD_TRIS[0].c);
    for (int i = 0; i < 4; i++)
        indices[i] = MD_INDEX + MD_FIRST[i];

    mdArrays(&t, GL_TRIANGLES, MD_FIRST, MD_COUNT, 4, "client arrays");
    mdElements(&t, GL_TRIANGLES, MD_COUNT, indices, 4, "client arrays and indices");
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, a_multi_draw_with_indices_in_client_memory_draws_its_draws)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    const void *indices[4];
    GLuint vbo;

    CHECK(c != NULL);
    if (!c)
        return;

    vbo = mdBuffer(MD_TRIS, sizeof MD_TRIS);
    for (int i = 0; i < 4; i++)
        indices[i] = MD_INDEX + MD_FIRST[i];

    mdElements(&t, GL_TRIANGLES, MD_COUNT, indices, 4, "client indices");
    glDeleteBuffers(1, &vbo);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, a_multi_draw_of_quads_draws_its_draws)
{
    static const GLint first[2] = { 0, 4 };
    static const GLsizei count[2] = { 4, 4 };
    MdVertex quads[8];
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    const void *indices[2] = { (const void *)0, (const void *)(4 * sizeof(GLushort)) };
    GLuint vbo, ibo;

    CHECK(c != NULL);
    if (!c)
        return;

    // the first two triangles' corners and a fourth, as two quads
    for (int q = 0; q < 2; q++)
    {
        quads[q * 4 + 0] = MD_TRIS[q * 3 + 0];
        quads[q * 4 + 1] = MD_TRIS[q * 3 + 1];
        quads[q * 4 + 2] = MD_TRIS[q * 3 + 1];
        quads[q * 4 + 2].y = MD_TRIS[q * 3 + 2].y;
        quads[q * 4 + 3] = MD_TRIS[q * 3 + 2];
    }
    vbo = mdBuffer(quads, sizeof quads);
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof MD_INDEX, MD_INDEX, GL_STATIC_DRAW);

    mdArrays(&t, GL_QUADS, first, count, 2, "quads");
    mdElements(&t, GL_QUADS, count, indices, 2, "indexed quads");
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, a_multi_draw_through_fixed_function_and_the_alpha_test_draws_its_draws)
{
    MdVertex tris[12];
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    const void *indices[4];
    GLuint vbo, ibo;

    CHECK(c != NULL);
    if (!c)
        return;

    // the alpha test cuts each triangle short of its third corner
    memcpy(tris, MD_TRIS, sizeof tris);
    for (int i = 2; i < 12; i += 3)
        tris[i].c[3] = 0;
    vbo = mdBuffer(tris, sizeof tris);
    ibo = mdIndexBuffer(indices);

    mdArrays(&t, GL_TRIANGLES, MD_FIRST, MD_COUNT, 4, "fixed function");
    glEnable(GL_ALPHA_TEST);
    glAlphaFunc(GL_GREATER, 0.5f);
    mdArrays(&t, GL_TRIANGLES, MD_FIRST, MD_COUNT, 4, "alpha test");
    mdElements(&t, GL_TRIANGLES, MD_COUNT, indices, 4, "alpha test, indexed");
    glDisable(GL_ALPHA_TEST);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    closeCompat(c, &t);
}

// Metal takes a flat input from a primitive's first vertex, GL from its last:
// the layer rotates each draw's indices
GPU_TEST(compat_profile, a_multi_draw_with_a_flat_input_takes_each_triangles_last_vertex)
{
    static const char *vs = "#version 460\n"
                            "layout(location = 0) in vec2 pos;\n"
                            "layout(location = 1) in vec4 colour;\n"
                            "flat out vec4 col;\n"
                            "void main() { col = colour; gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *fs = "#version 460\n"
                            "flat in vec4 col;\n"
                            "layout(location = 0) out vec4 o;\n"
                            "void main() { o = col; }\n";
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    const void *indices[4];
    GLuint vao, vbo, ibo, prog;
    unsigned char p[4];

    CHECK(c != NULL);
    if (!c)
        return;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof MD_TRIS, MD_TRIS, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(MdVertex), (const void *)offsetof(MdVertex, x));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(MdVertex), (const void *)offsetof(MdVertex, c));
    ibo = mdIndexBuffer(indices);
    prog = mdProgram(vs, fs);
    glUseProgram(prog);

    mdArrays(&t, GL_TRIANGLES, MD_FIRST, MD_COUNT, 4, "flat");
    mdElements(&t, GL_TRIANGLES, MD_COUNT, indices, 4, "flat, indexed");

    // the first triangle's last vertex is blue
    glClear(GL_COLOR_BUFFER_BIT);
    glMultiDrawArrays(GL_TRIANGLES, MD_FIRST, MD_COUNT, 4);
    pixel(&t, 6, 6, p);
    CHECK_MSG(IS(p, 0, 0, 255), "first triangle %d %d %d", p[0], p[1], p[2]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    glDeleteVertexArrays(1, &vao);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, a_multi_draw_in_a_display_list_draws_its_draws)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    unsigned char *listed, *single;
    GLuint vbo, list;

    CHECK(c != NULL);
    if (!c)
        return;

    vbo = mdBuffer(MD_TRIS, sizeof MD_TRIS);
    list = glGenLists(1);

    // compiling draws nothing
    glClear(GL_COLOR_BUFFER_BIT);
    glNewList(list, GL_COMPILE);
    glMultiDrawArrays(GL_TRIANGLES, MD_FIRST, MD_COUNT, 4);
    glEndList();
    {
        unsigned char *none = mgl_read_rgba8(&t);
        int lit = 0;

        for (int i = 0; none && i < W * H * 4; i += 4)
            lit += none[i] || none[i + 1] || none[i + 2];
        CHECK_EQ_INT(lit, 0);
        free(none);
    }

    glCallList(list);
    listed = mgl_read_rgba8(&t);
    glClear(GL_COLOR_BUFFER_BIT);
    for (int i = 0; i < 4; i++)
        glDrawArrays(GL_TRIANGLES, MD_FIRST[i], MD_COUNT[i]);
    single = mgl_read_rgba8(&t);
    mdSame(listed, single, "display list");
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDeleteLists(list, 1);
    glDeleteBuffers(1, &vbo);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, a_multi_draw_with_a_polygon_mode_a_face_draws_its_draws)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    const void *indices[4];
    MdVertex tris[12];
    GLuint vbo, ibo;

    CHECK(c != NULL);
    if (!c)
        return;

    // the second and fourth triangles wound the other way: back faces
    memcpy(tris, MD_TRIS, sizeof tris);
    for (int i = 3; i < 12; i += 6)
    {
        MdVertex v = tris[i + 1];

        tris[i + 1] = tris[i + 2];
        tris[i + 2] = v;
    }
    vbo = mdBuffer(tris, sizeof tris);
    ibo = mdIndexBuffer(indices);
    glPolygonMode(GL_FRONT, GL_LINE);
    glPolygonMode(GL_BACK, GL_FILL);

    mdArrays(&t, GL_TRIANGLES, MD_FIRST, MD_COUNT, 4, "front lines");
    mdElements(&t, GL_TRIANGLES, MD_COUNT, indices, 4, "front lines, indexed");

    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    closeCompat(c, &t);
}

GPU_TEST(compat_profile, a_wireframe_multi_draw_leaves_out_the_edges_flagged_off)
{
    static GLboolean flags[12];
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    GLuint vbo;

    CHECK(c != NULL);
    if (!c)
        return;

    // every triangle's edge from its second vertex, the diagonal, left out
    for (int i = 0; i < 12; i++)
        flags[i] = i % 3 != 1;
    vbo = mdBuffer(MD_TRIS, sizeof MD_TRIS);
    glEnableClientState(GL_EDGE_FLAG_ARRAY);
    glEdgeFlagPointer(0, flags);
    glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);

    mdArrays(&t, GL_TRIANGLES, MD_FIRST, MD_COUNT, 4, "edge flags");

    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
    glDisableClientState(GL_EDGE_FLAG_ARRAY);
    glDeleteBuffers(1, &vbo);
    closeCompat(c, &t);
}

// A guard: the layer drops the restart index from points itself, and so does
// the backend, so the whole call draws the same.
GPU_TEST(compat_profile, a_multi_draw_of_points_with_restart_draws_its_draws)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    const void *indices[4];
    GLuint vbo, ibo;

    CHECK(c != NULL);
    if (!c)
        return;

    vbo = mdBuffer(MD_TRIS, sizeof MD_TRIS);
    ibo = mdIndexBuffer(indices);
    glPointSize(3.0f);
    glEnable(GL_PRIMITIVE_RESTART);
    glPrimitiveRestartIndex(4);

    mdElements(&t, GL_POINTS, MD_COUNT, indices, 4, "points with a restart");

    // vertex 4, the restart index, is no point
    {
        unsigned char p[4];

        glClear(GL_COLOR_BUFFER_BIT);
        glMultiDrawElements(GL_POINTS, MD_COUNT, GL_UNSIGNED_SHORT, indices, 4);
        pixel(&t, 30, 1, p);
        CHECK_MSG(IS(p, 0, 0, 0), "restart vertex drawn: %d %d %d", p[0], p[1], p[2]);
        pixel(&t, 1, 1, p);
        CHECK_MSG(!IS(p, 0, 0, 0), "vertex 0 not drawn");
    }

    glDisable(GL_PRIMITIVE_RESTART);
    glPointSize(1.0f);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    closeCompat(c, &t);
}

// Nothing drawn: no pixel of the frame differs from the clear (black)
static int mdLit(const MGLTestTarget *t)
{
    unsigned char *px = mgl_read_rgba8(t);
    int lit = 0;

    for (int i = 0; px && i < W * H; i++)
        lit += px[i * 4] || px[i * 4 + 1] || px[i * 4 + 2];
    free(px);
    return lit;
}

// Between glBegin and glEnd a multi-draw is INVALID_OPERATION and draws
// nothing (compatibility 10.7.5); the backend knows nothing of glBegin.
GPU_TEST(compat_profile, a_multi_draw_inside_begin_and_end_is_an_error_and_draws_nothing)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    const void *indices[4];
    GLuint vbo, ibo;

    CHECK(c != NULL);
    if (!c)
        return;

    vbo = mdBuffer(MD_TRIS, sizeof MD_TRIS);
    ibo = mdIndexBuffer(indices);
    for (int i = 0; i < 2; i++)
    {
        glClear(GL_COLOR_BUFFER_BIT);
        glBegin(GL_TRIANGLES);
        if (i)
            glMultiDrawElements(GL_TRIANGLES, MD_COUNT, GL_UNSIGNED_SHORT, indices, 4);
        else
            glMultiDrawArrays(GL_TRIANGLES, MD_FIRST, MD_COUNT, 4);
        glEnd();
        CHECK_MSG(glGetError() == GL_INVALID_OPERATION, "%s inside glBegin raised no INVALID_OPERATION",
                  i ? "glMultiDrawElements" : "glMultiDrawArrays");
        CHECK_MSG(mdLit(&t) == 0, "%s inside glBegin drew", i ? "glMultiDrawElements" : "glMultiDrawArrays");
        mgl_drain_errors();
    }
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &vbo);
    closeCompat(c, &t);
}

// In selection mode a multi-draw records a hit for each draw's name and
// draws no pixels (compatibility 21.2)
GPU_TEST(compat_profile, a_multi_draw_in_selection_mode_records_a_hit_and_draws_nothing)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    const void *indices[4];
    GLuint vbo, ibo, buf[64];

    CHECK(c != NULL);
    if (!c)
        return;

    vbo = mdBuffer(MD_TRIS, sizeof MD_TRIS);
    ibo = mdIndexBuffer(indices);
    for (int i = 0; i < 2; i++)
    {
        GLint hits;

        memset(buf, 0, sizeof buf);
        glClear(GL_COLOR_BUFFER_BIT);
        glSelectBuffer(64, buf);
        glRenderMode(GL_SELECT);
        glInitNames();
        glPushName(5 + i);
        if (i)
            glMultiDrawElements(GL_TRIANGLES, MD_COUNT, GL_UNSIGNED_SHORT, indices, 4);
        else
            glMultiDrawArrays(GL_TRIANGLES, MD_FIRST, MD_COUNT, 4);
        hits = glRenderMode(GL_RENDER);
        CHECK_MSG(hits == 1 && buf[0] == 1 && buf[3] == (GLuint)(5 + i), "%s: %d hits, name %u, want 1 hit of %d",
                  i ? "glMultiDrawElements" : "glMultiDrawArrays", hits, buf[3], 5 + i);
        CHECK_MSG(mdLit(&t) == 0, "%s in selection mode drew", i ? "glMultiDrawElements" : "glMultiDrawArrays");
    }
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &vbo);
    closeCompat(c, &t);
}

// In feedback mode a multi-draw draws no pixels (compatibility 21.3). What it
// returns is not checked: feedback mode returns nothing for any draw (README,
// "Known limits").
GPU_TEST(compat_profile, a_multi_draw_in_feedback_mode_draws_nothing)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    const void *indices[4];
    GLuint vbo, ibo;
    GLfloat fb[64];

    CHECK(c != NULL);
    if (!c)
        return;

    vbo = mdBuffer(MD_TRIS, sizeof MD_TRIS);
    ibo = mdIndexBuffer(indices);
    for (int i = 0; i < 2; i++)
    {
        glClear(GL_COLOR_BUFFER_BIT);
        glFeedbackBuffer(64, GL_2D, fb);
        glRenderMode(GL_FEEDBACK);
        if (i)
            glMultiDrawElements(GL_TRIANGLES, MD_COUNT, GL_UNSIGNED_SHORT, indices, 4);
        else
            glMultiDrawArrays(GL_TRIANGLES, MD_FIRST, MD_COUNT, 4);
        glRenderMode(GL_RENDER);
        CHECK_MSG(mdLit(&t) == 0, "%s in feedback mode drew", i ? "glMultiDrawElements" : "glMultiDrawArrays");
    }
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &vbo);
    closeCompat(c, &t);
}

// GL 4.6 compatibility 8.14.1, equation 8.9: the level of detail is biased by
// the texture's TEXTURE_LOD_BIAS plus the unit's (glTexEnv with
// TEXTURE_FILTER_CONTROL), clamped together, for every lookup, a GLSL
// program's as much as fixed function's.

// 8x8 red, 4x4 green, 2x2 blue, 1x1 white
static GLuint biasLevels(void)
{
    static GLubyte lv[4][64 * 4];
    static const GLubyte rgb[4][3] = { { 255, 0, 0 }, { 0, 255, 0 }, { 0, 0, 255 }, { 255, 255, 255 } };
    GLuint tex;

    for (int l = 0; l < 4; l++)
        for (int i = 0; i < 64; i++)
        {
            memcpy(&lv[l][i * 4], rgb[l], 3);
            lv[l][i * 4 + 3] = 255;
        }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    for (int l = 0; l < 4; l++)
        glTexImage2D(GL_TEXTURE_2D, l, GL_RGBA8, 8 >> l, 8 >> l, 0, GL_RGBA, GL_UNSIGNED_BYTE, lv[l]);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return tex;
}

// pixels slot * 8 to slot * 8 + 7 across, 0 to 7 up, a texel a pixel
static void biasQuad(int slot)
{
    GLfloat x0 = slot * 8 / (GLfloat)W * 2 - 1, x1 = (slot + 1) * 8 / (GLfloat)W * 2 - 1;
    GLfloat y0 = -1, y1 = 8 / (GLfloat)H * 2 - 1;

    glBegin(GL_QUADS);
    glTexCoord2f(0, 0); glVertex2f(x0, y0);
    glTexCoord2f(1, 0); glVertex2f(x1, y0);
    glTexCoord2f(1, 1); glVertex2f(x1, y1);
    glTexCoord2f(0, 1); glVertex2f(x0, y1);
    glEnd();
}

// unit bias 1, 0, 1, then 1 with a texture bias of 1, drawn in one pass:
// levels 1, 0, 1 and 2
static void unitBiasCheck(const MGLTestTarget *t, const char *what)
{
    static const unsigned char want[4][3] = { { 0, 255, 0 }, { 255, 0, 0 }, { 0, 255, 0 }, { 0, 0, 255 } };
    unsigned char *px = mgl_read_rgba8(t), got[4];

    for (int i = 0; i < 4; i++)
    {
        memset(got, 0, sizeof got);
        if (px)
            mgl_pixel_at(px, t, i * 8 + 3, 3, got);
        CHECK_MSG(IS(got, want[i][0], want[i][1], want[i][2]), "%s, draw %d read %d %d %d, want %d %d %d", what, i,
                  got[0], got[1], got[2], want[i][0], want[i][1], want[i][2]);
    }
    free(px);
}

GPU_TEST(compat_profile, the_unit_lod_bias_applies_to_glsl_programs)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    static const char *vs =
        "#version 120\n"
        "void main() { gl_Position = gl_Vertex; gl_TexCoord[0] = gl_MultiTexCoord0; }\n";
    static const char *fs =
        "#version 120\n"
        "uniform sampler2D tex;\n"
        "void main() { gl_FragColor = texture2D(tex, gl_TexCoord[0].xy); }\n";
    char log[1024] = "";
    GLuint tex, prog;

    CHECK(c != NULL);
    if (!c)
        return;

    prog = mgl_build_program(vs, fs, log, sizeof(log));
    CHECK_MSG(prog != 0, "build: %s", log);
    if (!prog)
    {
        closeCompat(c, &t);
        return;
    }

    tex = biasLevels();
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "tex"), 0);
    for (int i = 0; i < 4; i++)
    {
        static const GLfloat unit[4] = { 1, 0, 1, 1 };

        glTexEnvf(GL_TEXTURE_FILTER_CONTROL, GL_TEXTURE_LOD_BIAS, unit[i]);
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, i == 3 ? 1.0f : 0.0f);
        biasQuad(i);
    }
    unitBiasCheck(&t, "GLSL program");
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

// fixed function had the unit's bias in its shader; it must not be applied
// twice now that the texture parameters carry it
GPU_TEST(compat_profile, the_unit_lod_bias_applies_once_in_fixed_function)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    GLuint tex;

    CHECK(c != NULL);
    if (!c)
        return;

    tex = biasLevels();
    glEnable(GL_TEXTURE_2D);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    for (int i = 0; i < 4; i++)
    {
        static const GLfloat unit[4] = { 1, 0, 1, 1 };

        glTexEnvf(GL_TEXTURE_FILTER_CONTROL, GL_TEXTURE_LOD_BIAS, unit[i]);
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, i == 3 ? 1.0f : 0.0f);
        biasQuad(i);
    }
    unitBiasCheck(&t, "fixed function");
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDisable(GL_TEXTURE_2D);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

// a program drawing wide lines is drawn through a twin with a geometry stage;
// the twin's fragment stage takes the wrapper when the texture needs it:
// clamp to edge, clamp to a border Metal cannot hold, clamp to edge, in one
// pass
GPU_TEST(compat_profile, wide_lines_take_the_texture_wrapper_when_needed)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    static const char *vs =
        "#version 120\n"
        "void main() { gl_Position = gl_Vertex; }\n";
    static const char *fs =
        "#version 120\n"
        "uniform sampler2D tex;\n"
        "void main() { gl_FragColor = texture2DLod(tex, vec2(2.5), 0.0); }\n";
    static const GLfloat border[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
    char log[1024] = "";
    unsigned char *px, got[3][4];
    GLuint tex, prog;

    CHECK(c != NULL);
    if (!c)
        return;

    prog = mgl_build_program(vs, fs, log, sizeof(log));
    CHECK_MSG(prog != 0, "build: %s", log);
    if (!prog)
    {
        closeCompat(c, &t);
        return;
    }

    tex = biasLevels();
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "tex"), 0);
    glLineWidth(5.0f);
    for (int i = 0; i < 3; i++)
    {
        GLfloat y = (4 + i * 10) / (GLfloat)H * 2 - 1;
        GLenum wrap = i == 1 ? GL_CLAMP_TO_BORDER : GL_CLAMP_TO_EDGE;

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap);
        glBegin(GL_LINES);
        glVertex2f(-1, y);
        glVertex2f(1, y);
        glEnd();
    }
    glLineWidth(1.0f);

    px = mgl_read_rgba8(&t);
    for (int i = 0; i < 3; i++)
    {
        memset(got[i], 0, 4);
        if (px)
            mgl_pixel_at(px, &t, W / 2, 4 + i * 10 + 1, got[i]);
    }
    free(px);

    CHECK_MSG(IS(got[0], 255, 0, 0), "first line, clamped to the edge, read %d %d %d", got[0][0], got[0][1], got[0][2]);
    CHECK_MSG(IS(got[1], 64, 128, 191), "second line, clamped to the border, read %d %d %d",
              got[1][0], got[1][1], got[1][2]);
    CHECK_MSG(IS(got[2], 255, 0, 0), "third line, clamped to the edge, read %d %d %d", got[2][0], got[2][1], got[2][2]);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    closeCompat(c, &t);
}

// A compatibility context takes names it never generated where its spec has
// no error for one: glBindBuffer ("Buffer objects created by binding an
// unused name to any of the valid targets are formally equivalent") and
// glBeginQuery ("If id is an unused query object name, the name is marked as
// used and associated with a new query object"), GL 4.6 compatibility 6.1
// and 4.2.2. Both refused one. Samplers, pipelines and transform feedback
// objects refuse one in that spec too. It still takes the component counts
// as internal formats.
GPU_TEST(compat_profile, compat_context_binds_names_it_never_generated)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    // the context's tables are its own, and grow to the largest name bound
    const GLuint never = 800;
    unsigned char px[16] = {0};
    GLuint tex = 0;

    CHECK(c != NULL);
    if (!c)
        return;

    mgl_drain_errors();
    glBindBuffer(GL_ARRAY_BUFFER, never);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(glIsBuffer(never), GL_TRUE);
    glBufferData(GL_ARRAY_BUFFER, 16, NULL, GL_STATIC_DRAW);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    glBeginQuery(GL_SAMPLES_PASSED, never + 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glEndQuery(GL_SAMPLES_PASSED);
    CHECK_EQ_INT(glIsQuery(never + 1), GL_TRUE);
    glQueryCounter(never + 2, GL_TIMESTAMP);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindSampler(0, never + 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glBindProgramPipeline(never + 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, never + 5);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    for (GLint n = 1; n <= 4; n++)
    {
        glTexImage2D(GL_TEXTURE_2D, 0, n, 1, 1, 0, GL_RED, GL_UNSIGNED_BYTE, px);
        GLenum e = mgl_drain_errors();
        CHECK_MSG(e == GL_NO_ERROR, "internal format %d: 0x%x", n, e);
    }
    glBindTexture(GL_TEXTURE_2D, 0);
    glDeleteTextures(1, &tex);

    GLuint names[3] = { never, never + 1, never + 2 };

    glDeleteBuffers(1, &names[0]);
    glDeleteQueries(2, &names[1]);
    closeCompat(c, &t);
}

// --- fixed-function flat shading: the provoking vertex (compatibility 13.6) ---

// One shape per mode, in pixels of the W x H target, and per primitive a
// pixel inside it with the vertex Table 13.2 makes provoking under each
// convention (vertices counted from 0). Quads follow the last-vertex rule
// whatever the convention (QUADS_FOLLOW_PROVOKING_VERTEX_CONVENTION is FALSE),
// and a polygon's is its first.
typedef struct {
    int x, y, first, last;
} FlatPrim;

typedef struct {
    GLenum mode;
    const char *name;
    int n;
    GLfloat v[10][2];
    int prims;
    FlatPrim p[4];
} FlatShape;

static const FlatShape FLAT_SHAPES[] = {
    { GL_TRIANGLES, "triangles", 6, { { 2, 2 }, { 14, 2 }, { 2, 14 }, { 18, 18 }, { 30, 18 }, { 18, 30 } },
      2, { { 6, 6, 0, 2 }, { 22, 22, 3, 5 } } },
    { GL_TRIANGLE_STRIP, "a triangle strip", 5, { { 2, 4 }, { 2, 28 }, { 14, 4 }, { 14, 28 }, { 26, 4 } },
      3, { { 6, 12, 0, 2 }, { 10, 20, 1, 3 }, { 18, 12, 2, 4 } } },
    { GL_TRIANGLE_FAN, "a triangle fan", 5, { { 16, 2 }, { 2, 20 }, { 10, 30 }, { 22, 30 }, { 30, 20 } },
      3, { { 9, 17, 1, 2 }, { 16, 20, 2, 3 }, { 22, 17, 3, 4 } } },
    { GL_QUADS, "quads", 8,
      { { 2, 2 }, { 14, 2 }, { 14, 14 }, { 2, 14 }, { 18, 18 }, { 30, 18 }, { 30, 30 }, { 18, 30 } },
      2, { { 8, 8, 3, 3 }, { 24, 24, 7, 7 } } },
    { GL_QUAD_STRIP, "a quad strip", 6, { { 2, 2 }, { 2, 30 }, { 14, 2 }, { 14, 30 }, { 28, 2 }, { 28, 30 } },
      2, { { 8, 16, 3, 3 }, { 21, 16, 5, 5 } } },
    { GL_POLYGON, "a polygon", 5, { { 16, 2 }, { 30, 12 }, { 24, 30 }, { 8, 30 }, { 2, 12 } },
      1, { { 16, 17, 0, 0 } } },
    { GL_LINES, "lines", 4, { { 2.5f, 8.5f }, { 29.5f, 8.5f }, { 2.5f, 24.5f }, { 29.5f, 24.5f } },
      2, { { 15, 8, 0, 1 }, { 15, 24, 2, 3 } } },
    { GL_LINE_STRIP, "a line strip", 3, { { 4.5f, 6.5f }, { 27.5f, 6.5f }, { 27.5f, 27.5f } },
      2, { { 15, 6, 0, 1 }, { 27, 16, 1, 2 } } },
    { GL_LINE_LOOP, "a line loop", 4, { { 4.5f, 4.5f }, { 27.5f, 4.5f }, { 27.5f, 27.5f }, { 4.5f, 27.5f } },
      4, { { 15, 4, 0, 1 }, { 27, 15, 1, 2 }, { 15, 27, 2, 3 }, { 4, 15, 3, 0 } } },
};

static void flatColour(int k, GLubyte c[4])
{
    c[0] = (GLubyte)(20 + 25 * k);
    c[1] = (GLubyte)(230 - 20 * k);
    c[2] = (GLubyte)(60 + 17 * k);
    c[3] = 255;
}

// how: 0 glDrawArrays from a buffer, 1 glDrawElements with an element buffer,
// 2 glMultiDrawArrays, 3 glBegin and glEnd
static void flatDraw(const FlatShape *s, int how)
{
    MdVertex v[10];
    GLushort ix[10];
    GLuint vbo, ibo;
    const GLint first = 0;
    const GLsizei count = s->n;

    for (int k = 0; k < s->n; k++)
    {
        v[k].x = s->v[k][0] / (W / 2) - 1.0f;
        v[k].y = s->v[k][1] / (H / 2) - 1.0f;
        flatColour(k, v[k].c);
        ix[k] = (GLushort)k;
    }

    if (how == 3)
    {
        glBegin(s->mode);
        for (int k = 0; k < s->n; k++)
        {
            glColor4ub(v[k].c[0], v[k].c[1], v[k].c[2], v[k].c[3]);
            glVertex2f(v[k].x, v[k].y);
        }
        glEnd();
        return;
    }

    vbo = mdBuffer(v, (GLsizeiptr)(sizeof v[0] * (size_t)s->n));
    if (how == 1)
    {
        glGenBuffers(1, &ibo);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(sizeof ix[0] * (size_t)s->n), ix, GL_STATIC_DRAW);
        glDrawElements(s->mode, s->n, GL_UNSIGNED_SHORT, NULL);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
        glDeleteBuffers(1, &ibo);
    }
    else if (how == 2)
        glMultiDrawArrays(s->mode, &first, &count, 1);
    else
        glDrawArrays(s->mode, 0, s->n);
    glDisableClientState(GL_VERTEX_ARRAY);
    glDisableClientState(GL_COLOR_ARRAY);
    glDeleteBuffers(1, &vbo);
}

// GL_FLAT gives every primitive the colour of its provoking vertex: by default
// the last (GL_LAST_VERTEX_CONVENTION), with glProvokingVertex the first
// (Table 13.2). Metal takes a primitive's first, so the last-vertex rule, and
// a fan under the first-vertex rule, need the vertices put in another order.
GPU_TEST(compat_profile, fixed_function_flat_shading_takes_each_primitives_provoking_vertex)
{
    static const char *path[4] = { "glDrawArrays", "glDrawElements", "glMultiDrawArrays", "glBegin" };
    MGLTestTarget t;
    GLMContext c = openCompat(&t);

    CHECK(c != NULL);
    if (!c)
        return;

    glShadeModel(GL_FLAT);
    for (int conv = 0; conv < 2; conv++)
    {
        glProvokingVertex(conv ? GL_FIRST_VERTEX_CONVENTION : GL_LAST_VERTEX_CONVENTION);
        for (size_t m = 0; m < sizeof FLAT_SHAPES / sizeof FLAT_SHAPES[0]; m++)
        {
            const FlatShape *s = &FLAT_SHAPES[m];

            for (int how = 0; how < 4; how++)
            {
                unsigned char *px;

                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
                flatDraw(s, how);
                px = mgl_read_rgba8(&t);
                for (int i = 0; px && i < s->prims; i++)
                {
                    const FlatPrim *p = &s->p[i];
                    int want = conv ? p->first : p->last;
                    GLubyte w[4];
                    unsigned char got[4];

                    flatColour(want, w);
                    mgl_pixel_at(px, &t, p->x, p->y, got);
                    CHECK_MSG(abs(got[0] - w[0]) <= 2 && abs(got[1] - w[1]) <= 2 && abs(got[2] - w[2]) <= 2,
                              "%s, %s convention, %s: primitive %d is %d,%d,%d, want vertex %d's %d,%d,%d",
                              s->name, conv ? "first" : "last", path[how], i, got[0], got[1], got[2], want,
                              w[0], w[1], w[2]);
                }
                free(px);
            }
        }
    }
    glProvokingVertex(GL_LAST_VERTEX_CONVENTION);
    glShadeModel(GL_SMOOTH);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    closeCompat(c, &t);
}

// A program's flat input takes the provoking vertex's value the same way. glEnd
// hands quads, quad strips, polygons and fans over already as triangles in
// provoking order, and they were put in that order a second time: in glBegin
// quads the program read vertex 2 instead of 3.
GPU_TEST(compat_profile, a_programs_flat_input_takes_each_primitives_provoking_vertex)
{
    static const char *vs =
        "#version 330 compatibility\n"
        "flat out vec4 c;\n"
        "void main() { c = gl_Color; gl_Position = gl_Vertex; }\n";
    static const char *fs =
        "#version 330 compatibility\n"
        "flat in vec4 c;\n"
        "out vec4 o;\n"
        "void main() { o = c; }\n";
    static const char *path[4] = { "glDrawArrays", "glDrawElements", "glMultiDrawArrays", "glBegin" };
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    char log[2048] = "";
    GLuint prog;

    CHECK(c != NULL);
    if (!c)
        return;

    prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
    {
        closeCompat(c, &t);
        return;
    }

    glUseProgram(prog);
    for (int conv = 0; conv < 2; conv++)
    {
        glProvokingVertex(conv ? GL_FIRST_VERTEX_CONVENTION : GL_LAST_VERTEX_CONVENTION);
        for (size_t m = 0; m < sizeof FLAT_SHAPES / sizeof FLAT_SHAPES[0]; m++)
        {
            const FlatShape *s = &FLAT_SHAPES[m];

            for (int how = 0; how < 4; how++)
            {
                unsigned char *px;

                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
                flatDraw(s, how);
                px = mgl_read_rgba8(&t);
                for (int i = 0; px && i < s->prims; i++)
                {
                    const FlatPrim *p = &s->p[i];
                    int want = conv ? p->first : p->last;
                    GLubyte w[4];
                    unsigned char got[4];

                    flatColour(want, w);
                    mgl_pixel_at(px, &t, p->x, p->y, got);
                    CHECK_MSG(abs(got[0] - w[0]) <= 2 && abs(got[1] - w[1]) <= 2 && abs(got[2] - w[2]) <= 2,
                              "%s, %s convention, %s: primitive %d is %d,%d,%d, want vertex %d's %d,%d,%d",
                              s->name, conv ? "first" : "last", path[how], i, got[0], got[1], got[2], want,
                              w[0], w[1], w[2]);
                }
                free(px);
            }
        }
    }
    glProvokingVertex(GL_LAST_VERTEX_CONVENTION);
    glUseProgram(0);
    glDeleteProgram(prog);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    closeCompat(c, &t);
}

// Quads keep the last-vertex rule under either convention, which the query
// QUADS_FOLLOW_PROVOKING_VERTEX_CONVENTION answers with FALSE (13.6)
GPU_TEST(compat_profile, quads_say_they_do_not_follow_the_provoking_vertex_convention)
{
    MGLTestTarget t;
    GLMContext c = openCompat(&t);
    GLboolean follows = GL_TRUE;

    CHECK(c != NULL);
    if (!c)
        return;

    glGetBooleanv(GL_QUADS_FOLLOW_PROVOKING_VERTEX_CONVENTION, &follows);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    CHECK_EQ_INT(follows, GL_FALSE);
    closeCompat(c, &t);
}
#endif /* MGL_NO_COMPAT_PROFILE */

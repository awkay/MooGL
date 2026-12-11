/*
 * test_tex_sampler_params.c
 * MGL
 *
 * Texture and sampler parameter setters, including the integer variants.
 */

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <stdbool.h>
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

/* ---------- glCreateSamplers, glBindSamplers ---------- */

GPU_TEST(tex_sampler_params, create_and_bind_samplers)
{
    GLuint s[3] = { 0 };

    glCreateSamplers(3, s);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(s[0] != 0 && s[1] != 0 && s[2] != 0);
    CHECK(s[0] != s[1] && s[1] != s[2] && s[0] != s[2]);

    CHECK_EQ_INT(glIsSampler(s[0]), GL_TRUE);

    // bind all three at once
    glBindSamplers(0, 3, s);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    for (int i = 0; i < 3; i++)
    {
        GLint bound = -1;
        glGetIntegeri_v(GL_SAMPLER_BINDING, i, &bound);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_EQ_INT(bound, (GLint)s[i]);
    }

    // unbind with NULL
    glBindSamplers(0, 3, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    for (int i = 0; i < 3; i++)
    {
        GLint bound = -2;
        glGetIntegeri_v(GL_SAMPLER_BINDING, i, &bound);
        CHECK_EQ_INT(bound, 0);
    }

    // first + count exceeds limit
    glBindSamplers(999999, 1, s);
    // spec: GL_INVALID_OPERATION when first+count exceeds TEXTURE_UNITS
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // negative count
    glBindSamplers(0, -1, s);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    // negative n for CreateSamplers
    glCreateSamplers(-1, s);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteSamplers(3, s);
}

/* ---------- glSamplerParameterfv, glSamplerParameteriv ---------- */

GPU_TEST(tex_sampler_params, sampler_parameter_fv_and_iv)
{
    GLuint s = 0;

    glCreateSamplers(1, &s);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // set border color via fv
    glSamplerParameterfv(s, GL_TEXTURE_BORDER_COLOR,
                         (const GLfloat[]){ 0.25f, 0.5f, 0.75f, 1.0f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLfloat got[4] = { -1, -1, -1, -1 };
        glGetSamplerParameterfv(s, GL_TEXTURE_BORDER_COLOR, got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_NEAR(got[0], 0.25f, 1e-5f);
        CHECK_NEAR(got[1], 0.50f, 1e-5f);
        CHECK_NEAR(got[2], 0.75f, 1e-5f);
        CHECK_NEAR(got[3], 1.00f, 1e-5f);
    }

    // set scalar via fv (one-element array)
    glSamplerParameterfv(s, GL_TEXTURE_MIN_LOD,
                         (const GLfloat[]){ -500.0f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLfloat got = 9999.0f;
        glGetSamplerParameterfv(s, GL_TEXTURE_MIN_LOD, &got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_NEAR(got, -500.0f, 1e-5f);
    }

    // set scalar via iv
    glSamplerParameteriv(s, GL_TEXTURE_MAX_LOD, (const GLint[]){ 500 });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLint got = -1;
        glGetSamplerParameteriv(s, GL_TEXTURE_MAX_LOD, &got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_EQ_INT(got, 500);
    }

    // set wrap mode via iv
    glSamplerParameteriv(s, GL_TEXTURE_WRAP_S, (const GLint[]){ GL_MIRRORED_REPEAT });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLint got = -1;
        glGetSamplerParameteriv(s, GL_TEXTURE_WRAP_S, &got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_EQ_INT(got, GL_MIRRORED_REPEAT);
    }

    // invalid pname
    glSamplerParameterfv(s, 0x9999, (const GLfloat[]){ 0.0f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glSamplerParameteriv(s, 0x9999, (const GLint[]){ 0 });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    // invalid sampler name
    glSamplerParameterfv(999999, GL_TEXTURE_MIN_LOD, (const GLfloat[]){ 0.0f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDeleteSamplers(1, &s);
}

/* ---------- glSamplerParameterIiv, glSamplerParameterIuiv ---------- */

GPU_TEST(tex_sampler_params, sampler_parameter_iiv_and_iuiv)
{
    GLuint s = 0;
    GLint  iiv[4]  = { -1, -2, -3, -4 };
    GLuint iuiv[4] = { 10, 20, 30, 40 };

    glCreateSamplers(1, &s);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // set border color via Iiv (signed integer)
    glSamplerParameterIiv(s, GL_TEXTURE_BORDER_COLOR, iiv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLint got[4] = { 0 };
        glGetSamplerParameterIiv(s, GL_TEXTURE_BORDER_COLOR, got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_EQ_INT(got[0], -1);
        CHECK_EQ_INT(got[1], -2);
        CHECK_EQ_INT(got[2], -3);
        CHECK_EQ_INT(got[3], -4);
    }

    // set border color via Iuiv (unsigned integer)
    glSamplerParameterIuiv(s, GL_TEXTURE_BORDER_COLOR, iuiv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLuint got[4] = { 0 };
        glGetSamplerParameterIuiv(s, GL_TEXTURE_BORDER_COLOR, got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_EQ_UINT(got[0], 10u);
        CHECK_EQ_UINT(got[1], 20u);
        CHECK_EQ_UINT(got[2], 30u);
        CHECK_EQ_UINT(got[3], 40u);
    }

    // invalid pname for Iiv
    glSamplerParameterIiv(s, 0x9999, iiv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    // invalid pname for Iuiv
    glSamplerParameterIuiv(s, 0x9999, iuiv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    // invalid sampler name
    glSamplerParameterIiv(999999, GL_TEXTURE_BORDER_COLOR, iiv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glSamplerParameterIuiv(999999, GL_TEXTURE_BORDER_COLOR, iuiv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDeleteSamplers(1, &s);
}

/* ---------- glTexParameterfv, glTexParameterIiv, glTexParameterIuiv ---------- */

GPU_TEST(tex_sampler_params, tex_parameter_bound_set_and_get)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // set border color via glTexParameterfv
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR,
                     (const GLfloat[]){ 0.1f, 0.2f, 0.3f, 0.4f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLfloat got[4] = { -1, -1, -1, -1 };
        glGetTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_NEAR(got[0], 0.1f, 1e-5f);
        CHECK_NEAR(got[1], 0.2f, 1e-5f);
        CHECK_NEAR(got[2], 0.3f, 1e-5f);
        CHECK_NEAR(got[3], 0.4f, 1e-5f);
    }

    // set a scalar via glTexParameterfv (lod bias)
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS,
                     (const GLfloat[]){ 1.5f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLfloat got = 9999.0f;
        glGetTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, &got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_NEAR(got, 1.5f, 1e-5f);
    }

    // set a scalar via glTexParameterfv (min filter, an integer enum)
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER,
                     (const GLfloat[]){ (GLfloat)GL_LINEAR });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLint got = -1;
        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, &got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_EQ_INT(got, GL_LINEAR);
    }

    // set border color via glTexParameterIiv
    glTexParameterIiv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR,
                      (const GLint[]){ -5, -6, -7, -8 });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLint got[4] = { 0 };
        glGetTexParameterIiv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        // SPEC: should read back -5, -6, -7, -8
        // MGL's getTexParameterIiv is a stub that returns 0 -> will FAIL
        CHECK_EQ_INT(got[0], -5);
    }

    // set border color via glTexParameterIuiv
    glTexParameterIuiv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR,
                       (const GLuint[]){ 50, 60, 70, 80 });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLuint got[4] = { 0 };
        glGetTexParameterIuiv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        // SPEC: should read back 50, 60, 70, 80
        // MGL's getTexParameterIuiv is a stub that returns 0 -> will FAIL
        CHECK_EQ_UINT(got[0], 50u);
    }

    // errors: invalid target
    glTexParameterfv(0x9999, GL_TEXTURE_BORDER_COLOR,
                     (const GLfloat[]){ 0.0f, 0.0f, 0.0f, 0.0f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    // errors: invalid pname
    glTexParameterfv(GL_TEXTURE_2D, 0x9999,
                     (const GLfloat[]){ 0.0f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    // texture 0 is the default texture, which takes parameters like any other
    glBindTexture(GL_TEXTURE_2D, 0);
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR,
                     (const GLfloat[]){ 0.0f, 0.0f, 0.0f, 0.0f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &t);
}

/* ---------- glTextureParameterf, glTextureParameterfv, glTextureParameteri,
             glTextureParameteriv  (direct state access) ---------- */

GPU_TEST(tex_sampler_params, texture_parameter_dsa_f_and_i)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // generated but never bound, so not a texture yet
    glTextureParameterf(t, GL_TEXTURE_LOD_BIAS, 2.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    CHECK(!glIsTexture(t));

    glBindTexture(GL_TEXTURE_2D, t);

    // set via glTextureParameterf (scalar float)
    glTextureParameterf(t, GL_TEXTURE_LOD_BIAS, 2.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // set via glTextureParameteri (scalar int)
    glTextureParameteri(t, GL_TEXTURE_BASE_LEVEL, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLfloat got = 9999.0f;
        glGetTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, &got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_NEAR(got, 2.0f, 1e-5f);
    }

    {
        GLint got = -1;
        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, &got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_EQ_INT(got, 1);
    }

    // invalid texture name
    glTextureParameterf(999999, GL_TEXTURE_LOD_BIAS, 1.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glTextureParameteri(999999, GL_TEXTURE_BASE_LEVEL, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDeleteTextures(1, &t);
}

GPU_TEST(tex_sampler_params, texture_parameter_dsa_fv_and_iv)
{
    GLuint t = 0;

    glCreateTextures(GL_TEXTURE_2D, 1, &t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // set border color via glTextureParameterfv
    glTextureParameterfv(t, GL_TEXTURE_BORDER_COLOR,
                         (const GLfloat[]){ 0.5f, 0.6f, 0.7f, 0.8f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // set swizzle via glTextureParameteriv
    glTextureParameteriv(t, GL_TEXTURE_SWIZZLE_RGBA,
                         (const GLint[]){ GL_ZERO, GL_ONE, GL_RED, GL_GREEN });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindTexture(GL_TEXTURE_2D, t);

    {
        GLfloat got[4] = { -1, -1, -1, -1 };
        glGetTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_NEAR(got[0], 0.5f, 1e-5f);
        CHECK_NEAR(got[1], 0.6f, 1e-5f);
        CHECK_NEAR(got[2], 0.7f, 1e-5f);
        CHECK_NEAR(got[3], 0.8f, 1e-5f);
    }

    {
        GLint got = -1;
        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, &got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_EQ_INT(got, GL_ZERO);
    }

    {
        GLint got = -1;
        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_G, &got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_EQ_INT(got, GL_ONE);
    }

    // invalid texture name
    glTextureParameterfv(999999, GL_TEXTURE_BORDER_COLOR,
                         (const GLfloat[]){ 0.0f, 0.0f, 0.0f, 0.0f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glTextureParameteriv(999999, GL_TEXTURE_SWIZZLE_RGBA,
                         (const GLint[]){ GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDeleteTextures(1, &t);
}

/* ---------- glTextureParameterIiv, glTextureParameterIuiv ---------- */

GPU_TEST(tex_sampler_params, texture_parameter_dsa_iiv_and_iuiv)
{
    GLuint t = 0;
    GLint  iiv[4]  = { -10, -20, -30, -40 };
    GLuint iuiv[4] = { 100, 200, 300, 400 };

    glGenTextures(1, &t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindTexture(GL_TEXTURE_2D, t);

    // one border colour, whichever call set it last
    {
        GLint got[4] = { 0 };
        glTextureParameterIiv(t, GL_TEXTURE_BORDER_COLOR, iiv);
        glGetTexParameterIiv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_EQ_INT(got[0], -10);
    }

    {
        GLuint got[4] = { 0 };
        glTextureParameterIuiv(t, GL_TEXTURE_BORDER_COLOR, iuiv);
        glGetTexParameterIuiv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_EQ_UINT(got[0], 100u);
    }

    // invalid pname
    glTextureParameterIiv(t, 0x9999, iiv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glTextureParameterIuiv(t, 0x9999, iuiv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    // invalid texture name
    glTextureParameterIiv(999999, GL_TEXTURE_BORDER_COLOR, iiv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glTextureParameterIuiv(999999, GL_TEXTURE_BORDER_COLOR, iuiv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDeleteTextures(1, &t);
}

/* GL 3.3 allows GL_ZERO and GL_ONE as swizzle sources. Neither reached Metal,
   so a swizzle of GL_ONE handed back the original component instead of 1.0. */
static void set_swizzle(void)
{
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, GL_BLUE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_G, GL_ZERO);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_B, GL_RED);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_A, GL_ONE);
}

static void swizzle_case(int after_first_use);

/* Metal fixes a texture's swizzle when the texture is made, so a swizzle set
   after it has already been sampled needs a new view of the same storage. */
GPU_TEST(tex_sampler_params, swizzle_set_after_first_use_takes_effect)
{
    swizzle_case(1);
}

GPU_TEST(tex_sampler_params, swizzle_accepts_zero_and_one)
{
    swizzle_case(0);
}

static void swizzle_case(int after_first_use)
{
    static const char *VS =
        "#version 460 core\n"
        "void main(){vec2 p[3]=vec2[3](vec2(-1,-1),vec2(3,-1),vec2(-1,3));"
        "gl_Position=vec4(p[gl_VertexID],0,1);}\n";
    static const char *FS =
        "#version 460 core\n"
        "uniform sampler2D s;out vec4 o;void main(){o=texelFetch(s,ivec2(0),0);}\n";

    GLubyte px[4] = {0x10, 0x20, 0x30, 0x40};
    GLubyte out[4 * 4 * 4];
    GLuint tex = 0, rt = 0, fb = 0, vao = 0;
    GLint ok = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    if (!after_first_use)
        set_swizzle();

    glGenTextures(1, &rt);
    glBindTexture(GL_TEXTURE_2D, rt);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);

    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, rt, 0);

    GLuint v = glCreateShader(GL_VERTEX_SHADER), f = glCreateShader(GL_FRAGMENT_SHADER);
    GLuint p = glCreateProgram();

    glShaderSource(v, 1, &VS, NULL); glCompileShader(v);
    glShaderSource(f, 1, &FS, NULL); glCompileShader(f);
    glAttachShader(p, v); glAttachShader(p, f); glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(GL_TRUE, ok);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "s"), 0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glViewport(0, 0, 4, 4);
    mgl_drain_errors();

    if (after_first_use)
    {
        glDrawArrays(GL_TRIANGLES, 0, 3);   /* sample once with the default */

        set_swizzle();
    }

    glDrawArrays(GL_TRIANGLES, 0, 3);

    memset(out, 0xAB, sizeof out);
    glReadPixels(0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    CHECK_EQ_INT(0x30, out[0]);   /* R <- blue  */
    CHECK_EQ_INT(0x00, out[1]);   /* G <- zero  */
    CHECK_EQ_INT(0x10, out[2]);   /* B <- red   */
    CHECK_EQ_INT(0xFF, out[3]);   /* A <- one   */

    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteProgram(p);
    glDeleteShader(v);
    glDeleteShader(f);
    glDeleteVertexArrays(1, &vao);
    glDeleteFramebuffers(1, &fb);
    glDeleteTextures(1, &rt);
    glDeleteTextures(1, &tex);
}

/* Only those six enums name a swizzle source. Anything else is INVALID_ENUM,
   and MGL used to take whatever it was handed. */
GPU_TEST(tex_sampler_params, swizzle_rejects_values_that_are_not_channels)
{
    static const GLenum pnames[4] = {
        GL_TEXTURE_SWIZZLE_R, GL_TEXTURE_SWIZZLE_G,
        GL_TEXTURE_SWIZZLE_B, GL_TEXTURE_SWIZZLE_A
    };
    static const GLint bad[4] = { GL_DEPTH_COMPONENT, GL_RGB, -1, 2 };
    static const GLint good[6] = { GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA, GL_ZERO, GL_ONE };
    GLuint tex = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    mgl_drain_errors();

    for (int i = 0; i < 4; i++)
    {
        for (int j = 0; j < 6; j++)
        {
            glTexParameteri(GL_TEXTURE_2D, pnames[i], good[j]);
            CHECK_EQ_UINT(GL_NO_ERROR, mgl_drain_errors());
        }

        for (int j = 0; j < 4; j++)
        {
            glTexParameteri(GL_TEXTURE_2D, pnames[i], bad[j]);
            CHECK_EQ_UINT(GL_INVALID_ENUM, mgl_drain_errors());
        }
    }

    for (int i = 0; i < 4; i++)
    {
        for (int j = 0; j < 4; j++)
        {
            GLint param[4] = { GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA };

            param[i] = bad[j];
            glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, param);
            CHECK_EQ_UINT(GL_INVALID_ENUM, mgl_drain_errors());
        }
    }

    /* a rejected value must not have landed */
    {
        GLint sw[4] = { 0, 0, 0, 0 };
        GLint defaults[4] = { GL_RED, GL_GREEN, GL_BLUE, GL_ALPHA };

        glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, defaults);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, GL_ZERO);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, -1);
        CHECK_EQ_UINT(GL_INVALID_ENUM, mgl_drain_errors());
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, GL_RED);
        mgl_drain_errors();

        glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_RGBA, sw);
        CHECK_EQ_UINT((unsigned)GL_RED,   (unsigned)sw[0]);
        CHECK_EQ_UINT((unsigned)GL_GREEN, (unsigned)sw[1]);
        CHECK_EQ_UINT((unsigned)GL_BLUE,  (unsigned)sw[2]);
        CHECK_EQ_UINT((unsigned)GL_ALPHA, (unsigned)sw[3]);
    }

    glDeleteTextures(1, &tex);
}

// Metal samplers have three fixed border colours; anything else, and any
// integer border, comes from MGL's own per-texture values in the shader
GPU_TEST(tex_sampler_params, integer_border_colour_reaches_the_shader)
{
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "out vec2 uv;\n"
        "void main() { uv = p * 1.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 410\n"
        "uniform isampler2D t;\n"
        "in vec2 uv;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(texture(t, uv)) / 255.0; }\n";
    static const GLint texels[4] = { 7, 7, 7, 7 };
    static const GLint border[4] = { 255, 0, 0, 0 };
    MGLTestTarget target;
    GLuint prog, tex, vbo, vao;
    unsigned char *px, in[4], out[4];
    char log[1024];

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&target, 8, 8, GL_RGBA8, 0)) return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32I, 2, 2, 0, GL_RED_INTEGER, GL_INT, texels);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexParameterIiv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "t"), 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&target);
    mgl_pixel_at(px, &target, 4, 4, in);   // uv near 0.5
    mgl_pixel_at(px, &target, 0, 0, out);  // uv below 0
    free(px);

    CHECK_MSG(in[0] == 7, "inside read %d, want 7", in[0]);
    CHECK_MSG(out[0] == 255, "outside read %d, want the border 255", out[0]);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

// A sampler handed down through two helper functions keeps its border colour
GPU_TEST(tex_sampler_params, border_survives_nested_helper_calls)
{
    static const char *cs =
        "#version 450\nlayout(local_size_x = 1) in;\n"
        "layout(binding = 0) uniform sampler3D vox;\n"
        "layout(std430, binding = 0) buffer O { vec4 o; };\n"
        "vec4 inner(sampler3D s, vec3 p) { return textureLod(s, p, 0.0); }\n"
        "vec4 outer(sampler3D s, vec3 p) { return inner(s, p) + inner(s, p * 0.5); }\n"
        "void main() { o = outer(vox, vec3(-1.0)); }\n";
    static const GLfloat border[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
    GLubyte white[4] = { 255, 255, 255, 255 };
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(cs, log, sizeof log);
    GLuint tex, buf;
    GLfloat out[4] = { 0 };

    CHECK_MSG(prog, "did not build: %s", log);
    if (!prog)
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_3D, tex);
    glTexStorage3D(GL_TEXTURE_3D, 1, GL_RGBA8, 1, 1, 1);
    glTexSubImage3D(GL_TEXTURE_3D, 0, 0, 0, 0, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, white);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_BORDER);
    glTexParameterfv(GL_TEXTURE_3D, GL_TEXTURE_BORDER_COLOR, border);

    glGenBuffers(1, &buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, out, GL_DYNAMIC_DRAW);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);

    CHECK_MSG(fabsf(out[0] - 0.5f) < 0.02f && fabsf(out[1] - 1.0f) < 0.02f && fabsf(out[2] - 1.5f) < 0.02f,
              "read %g %g %g, want twice the border 0.5 1 1.5", out[0], out[1], out[2]);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
}

// Draws with two textures in a sampler array, each with its own border
// colour, and checks that sampling outside element 1 reads element 1's border
static void arrayBorderCase(const char *fs)
{
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const GLfloat border[2][4] = { { 0.25f, 0.5f, 0.75f, 1.0f }, { 0.75f, 0.25f, 0.5f, 1.0f } };
    static const GLint units[2] = { 0, 1 };
    GLubyte white[4] = { 255, 255, 255, 255 };
    MGLTestTarget target;
    GLuint prog, tex[2], vbo, vao;
    unsigned char *px, c[4];
    char log[2048] = "";

    prog = mgl_build_program(VS, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&target, 4, 4, GL_RGBA8, 0)) return;

    glGenTextures(2, tex);
    for (int i = 0; i < 2; i++)
    {
        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, white);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
        glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border[i]);
    }
    glActiveTexture(GL_TEXTURE0);

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glUniform1iv(glGetUniformLocation(prog, "a"), 2, units);
    glUniform1i(glGetUniformLocation(prog, "which"), 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&target);
    mgl_pixel_at(px, &target, 2, 2, c);
    free(px);

    CHECK_MSG(abs(c[0] - 191) <= 2 && abs(c[1] - 64) <= 2 && abs(c[2] - 128) <= 2,
              "read %d %d %d, want element 1's border 191 64 128", c[0], c[1], c[2]);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(2, tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

GPU_TEST(tex_sampler_params, each_element_of_a_sampler_array_has_its_own_border)
{
    arrayBorderCase(
        "#version 410\n"
        "uniform sampler2D a[2];\n"
        "uniform int which;\n"
        "out vec4 o;\n"
        "void main() { if (which == 0) o = texture(a[0], vec2(-1.0)); else o = texture(a[1], vec2(-1.0)); }\n");
}

// A helper that reads the array itself hands one element on to another helper
GPU_TEST(tex_sampler_params, a_helper_passes_on_one_element_of_a_sampler_array)
{
    arrayBorderCase(
        "#version 410\n"
        "uniform sampler2D a[2];\n"
        "uniform int which;\n"
        "out vec4 o;\n"
        "vec4 inner(sampler2D s, vec2 p) { if (which > 5) return vec4(0.0); return texture(s, p); }\n"
        "vec4 pick(int i, vec2 p) { if (i == 0) return inner(a[0], p); return inner(a[1], p); }\n"
        "void main() { o = pick(which, vec2(-1.0)); }\n");
}

GPU_TEST(tex_sampler_params, a_helper_takes_a_whole_sampler_array)
{
    arrayBorderCase(
        "#version 410\n"
        "uniform sampler2D a[2];\n"
        "uniform int which;\n"
        "out vec4 o;\n"
        "vec4 inner(sampler2D s, vec2 p) { if (which > 5) return vec4(0.0); return texture(s, p); }\n"
        "vec4 pick(sampler2D s[2], int i, vec2 p) { if (i == 0) return inner(s[0], p); return inner(s[1], p); }\n"
        "void main() { o = pick(a, which, vec2(-1.0)); }\n");
}

// Each texel a gather reads past a clamp-to-border edge is the border colour
GPU_TEST(tex_sampler_params, gather_texels_outside_take_the_border)
{
    static const char *cs =
        "#version 430\nlayout(local_size_x = 1) in;\n"
        "uniform isampler2D t;\n"
        "layout(std430, binding = 0) buffer O { ivec4 o[3]; };\n"
        "void main() { o[0] = textureGather(t, vec2(0.0), 0); o[1] = textureGatherOffset(t, vec2(0.0), ivec2(1, 1), 0);\n"
        "  o[2] = textureGatherOffsets(t, vec2(0.0), ivec2[4](ivec2(0), ivec2(1, 1), ivec2(-1, 0), ivec2(1, 0)), 1); }\n";
    static const GLfloat border[4] = { -1.0f, -1.0f, -1.0f, -1.0f };
    static const GLint want[12] = { -1, 0, -1, -1,  0, 1, 1, 0,  -1, 0, -1, -1 };
    GLint texels[4 * 4 * 4], out[12] = { 0 };
    char log[1024] = "";
    GLuint p = mgl_build_compute_program(cs, log, sizeof log), tex, smp, buf;

    CHECK_MSG(p != 0, "did not build: %s", log);
    if (!p)
        return;

    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
        {
            GLint *t = &texels[(y * 4 + x) * 4];
            t[0] = x; t[1] = y; t[2] = t[3] = 0;
        }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32I, 4, 4, 0, GL_RGBA_INTEGER, GL_INT, texels);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glGenSamplers(1, &smp);
    glBindSampler(0, smp);
    glSamplerParameteri(smp, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glSamplerParameteri(smp, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glSamplerParameteri(smp, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glSamplerParameteri(smp, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glSamplerParameterfv(smp, GL_TEXTURE_BORDER_COLOR, border);

    glGenBuffers(1, &buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, out, GL_DYNAMIC_DRAW);
    glUseProgram(p);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);

    for (int g = 0; g < 3; g++)
        CHECK_MSG(!memcmp(&out[g * 4], &want[g * 4], 4 * sizeof(GLint)), "gather %d read %d %d %d %d, want %d %d %d %d", g,
                  out[g * 4], out[g * 4 + 1], out[g * 4 + 2], out[g * 4 + 3],
                  want[g * 4], want[g * 4 + 1], want[g * 4 + 2], want[g * 4 + 3]);

    // the same border, set on the texture
    glBindSampler(0, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);
    CHECK_MSG(!memcmp(out, want, 4 * sizeof(GLint)), "texture border gather read %d %d %d %d, want -1 0 -1 -1",
              out[0], out[1], out[2], out[3]);

    glUseProgram(0);
    glBindSampler(0, 0);
    glDeleteSamplers(1, &smp);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &tex);
    glDeleteProgram(p);
}

// GL_TEXTURE_LOD_BIAS moves an implicit level of detail; a draw at one texel
// a pixel with a bias of one reads level one
GPU_TEST(tex_sampler_params, texture_lod_bias_moves_the_level)
{
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "out vec2 uv;\n"
        "void main() { uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 410\n"
        "uniform sampler2D t;\n"
        "in vec2 uv;\n"
        "out vec4 o;\n"
        "void main() { o = texture(t, uv); }\n";
    static GLubyte red[8 * 8 * 4], green[4 * 4 * 4];
    MGLTestTarget target;
    GLuint prog, tex, vbo, vao;
    unsigned char *px, c[4];
    char log[1024];

    for (int i = 0; i < 8 * 8; i++) { red[i * 4] = 255; red[i * 4 + 3] = 255; }
    for (int i = 0; i < 4 * 4; i++) { green[i * 4 + 1] = 255; green[i * 4 + 3] = 255; }

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&target, 8, 8, GL_RGBA8, 0)) return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 2, GL_RGBA8, 8, 8);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 8, 8, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glTexSubImage2D(GL_TEXTURE_2D, 1, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, green);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "t"), 0);

    for (int bias = 0; bias < 2; bias++)
    {
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, (GLfloat)bias);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        px = mgl_read_rgba8(&target);
        mgl_pixel_at(px, &target, 3, 3, c);
        free(px);
        CHECK_MSG(bias ? c[1] == 255 : c[0] == 255, "bias %d read %d %d %d", bias, c[0], c[1], c[2]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

// GL 4.6 8.14.3: an immutable-format texture's base level is clamped to its
// last level, so BASE_LEVEL 10 on a three-level texture samples level 2, with
// a mipmap filter and without. It was judged incomplete (base level past the
// levels) and read black.
GPU_TEST(tex_sampler_params, an_immutable_base_level_past_the_last_level_samples_the_last_level)
{
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "out vec2 uv;\n"
        "void main() { uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 410\n"
        "uniform sampler2D t;\n"
        "in vec2 uv;\n"
        "out vec4 o;\n"
        "void main() { o = texture(t, uv); }\n";
    static const GLenum filters[2] = { GL_NEAREST_MIPMAP_NEAREST, GL_NEAREST };
    static GLubyte red[4 * 4 * 4], green[2 * 2 * 4], blue[4] = { 0, 0, 255, 255 };
    MGLTestTarget target;
    GLuint prog, tex, vbo, vao;
    unsigned char *px, c[4];
    char log[1024];

    for (int i = 0; i < 4 * 4; i++) { red[i * 4] = 255; red[i * 4 + 3] = 255; }
    for (int i = 0; i < 2 * 2; i++) { green[i * 4 + 1] = 255; green[i * 4 + 3] = 255; }

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&target, 8, 8, GL_RGBA8, 0)) return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 3, GL_RGBA8, 4, 4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glTexSubImage2D(GL_TEXTURE_2D, 1, 0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, green);
    glTexSubImage2D(GL_TEXTURE_2D, 2, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, blue);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 10);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "t"), 0);

    for (int f = 0; f < 2; f++)
    {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filters[f]);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        px = mgl_read_rgba8(&target);
        mgl_pixel_at(px, &target, 3, 3, c);
        free(px);
        CHECK_MSG(c[0] < 30 && c[1] < 30 && c[2] > 220, "%s: read %d %d %d, want level 2 (blue)",
                  f ? "NEAREST" : "NEAREST_MIPMAP_NEAREST", c[0], c[1], c[2]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

// GL_TEXTURE_MIN_LOD keeps a draw at one texel a pixel off level zero
GPU_TEST(tex_sampler_params, min_lod_keeps_a_draw_off_level_zero)
{
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "out vec2 uv;\n"
        "void main() { uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 410\n"
        "uniform sampler2D t;\n"
        "in vec2 uv;\n"
        "out vec4 o;\n"
        "void main() { o = texture(t, uv); }\n";
    static GLubyte red[8 * 8 * 4], green[4 * 4 * 4];
    MGLTestTarget target;
    GLuint prog, tex, vbo, vao;
    unsigned char *px, c[4];
    char log[1024];

    for (int i = 0; i < 8 * 8; i++) { red[i * 4] = 255; red[i * 4 + 3] = 255; }
    for (int i = 0; i < 4 * 4; i++) { green[i * 4 + 1] = 255; green[i * 4 + 3] = 255; }

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&target, 8, 8, GL_RGBA8, 0)) return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 2, GL_RGBA8, 8, 8);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 8, 8, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glTexSubImage2D(GL_TEXTURE_2D, 1, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, green);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "t"), 0);

    for (int bias = 0; bias < 2; bias++)
    {
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MIN_LOD, (GLfloat)bias);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        px = mgl_read_rgba8(&target);
        mgl_pixel_at(px, &target, 3, 3, c);
        free(px);
        CHECK_MSG(bias ? c[1] == 255 : c[0] == 255, "min lod %d read %d %d %d", bias, c[0], c[1], c[2]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

// with GL_TEXTURE_CUBE_MAP_SEAMLESS off, a linear sample at a face edge stays on its face
GPU_TEST(tex_sampler_params, cube_edges_are_not_seamless_by_default)
{
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "out vec2 uv;\n"
        "void main() { uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 410\n"
        "uniform samplerCube t;\n"
        "in vec2 uv;\n"
        "out vec4 o;\n"
        "void main() { o = textureLod(t, normalize(vec3(1.0, uv)), 0.0); }\n";
    static GLubyte face[4 * 4 * 4];
    MGLTestTarget target;
    GLuint prog, tex, vbo, vao;
    unsigned char *px, c[4];
    char log[1024];

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&target, 4, 4, GL_RGBA8, 0)) return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_CUBE_MAP, tex);
    glTexStorage2D(GL_TEXTURE_CUBE_MAP, 1, GL_RGBA8, 4, 4);

    for (int f = 0; f < 6; f++)
    {
        for (int i = 0; i < 16; i++) { face[i * 4] = (GLubyte)(f * 40); face[i * 4 + 3] = 255; }
        glTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, face);
    }

    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    px = mgl_read_rgba8(&target);

    // the top right pixel looks close to the +Y and +Z edges of +X
    mgl_pixel_at(px, &target, 3, 3, c);
    free(px);
    CHECK_MSG(c[0] == 0, "+X edge read %d, want 0", c[0]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

// Turning GL_TEXTURE_CUBE_MAP_SEAMLESS on or off between two draws of one
// pass, with nothing else changed, reaches the second draw: off, on, off.
GPU_TEST(tex_sampler_params, toggling_seamless_cube_maps_between_draws_is_seen)
{
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "out vec2 uv;\n"
        "void main() { uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 410\n"
        "uniform samplerCube t;\n"
        "in vec2 uv;\n"
        "out vec4 o;\n"
        "void main() { o = textureLod(t, normalize(vec3(1.0, uv)), 0.0); }\n";
    static GLubyte face[4 * 4 * 4];
    MGLTestTarget target;
    GLuint prog, tex, vbo, vao;
    unsigned char *px, c[3][4];
    char log[1024];

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&target, 12, 4, GL_RGBA8, 0)) return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_CUBE_MAP, tex);
    glTexStorage2D(GL_TEXTURE_CUBE_MAP, 1, GL_RGBA8, 4, 4);

    for (int f = 0; f < 6; f++)
    {
        for (int i = 0; i < 16; i++) { face[i * 4] = (GLubyte)(f * 40); face[i * 4 + 3] = 255; }
        glTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, face);
    }

    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    for (int i = 0; i < 3; i++)
    {
        if (i == 1)
            glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
        else
            glDisable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
        glViewport(i * 4, 0, 4, 4);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    glDisable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
    px = mgl_read_rgba8(&target);

    // the top right pixel of each looks close to the +Y and +Z edges of +X
    for (int i = 0; i < 3; i++)
        mgl_pixel_at(px, &target, i * 4 + 3, 3, c[i]);
    free(px);
    CHECK_MSG(c[0][0] == 0, "first draw, seamless off, read %d, want 0", c[0][0]);
    CHECK_MSG(c[1][0] > 20, "second draw, seamless on, read %d, want the faces beside it blended in", c[1][0]);
    CHECK_MSG(c[2][0] == 0, "third draw, seamless off again, read %d, want 0", c[2][0]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

// A border colour Metal's sampler cannot hold, with linear filtering: at the
// edge the filter takes half the edge texel and half the border, exactly, at
// level 0, at a smaller mip level and in a rectangle texture.
GPU_TEST(tex_sampler_params, linear_filtering_blends_an_exact_border)
{
    static const char *cs =
        "#version 450\nlayout(local_size_x = 1) in;\n"
        "layout(binding = 0) uniform sampler2D t;\n"
        "layout(binding = 1) uniform sampler2D m;\n"
        "layout(binding = 2) uniform sampler2DRect r;\n"
        "layout(std430, binding = 0) buffer O { vec4 o[4]; };\n"
        "void main() {\n"
        "    o[0] = textureLod(t, vec2(-0.5, 0.5), 0.0);\n"
        "    o[1] = textureLod(t, vec2(0.0, 0.5), 0.0);\n"
        "    o[2] = textureLod(m, vec2(0.0, 0.5), 1.0);\n"
        "    o[3] = texture(r, vec2(0.0, 0.5));\n"
        "}\n";
    static const GLfloat border[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
    static const GLubyte red[8 * 4] = {
        255, 0, 0, 255,  255, 0, 0, 255,  255, 0, 0, 255,  255, 0, 0, 255,
        255, 0, 0, 255,  255, 0, 0, 255,  255, 0, 0, 255,  255, 0, 0, 255 };
    // half red, half border
    static const GLfloat edge[4] = { 0.625f, 0.25f, 0.375f, 1.0f };
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(cs, log, sizeof log);
    GLuint tex[3], buf;
    GLenum targets[3] = { GL_TEXTURE_2D, GL_TEXTURE_2D, GL_TEXTURE_RECTANGLE };
    GLfloat out[4][4] = { { 0 } };

    CHECK_MSG(prog, "did not build: %s", log);
    if (!prog)
        return;

    glGenTextures(3, tex);
    for (int i = 0; i < 3; i++)
    {
        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(targets[i], tex[i]);
        glTexParameteri(targets[i], GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(targets[i], GL_TEXTURE_MIN_FILTER, i == 1 ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
        glTexParameteri(targets[i], GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
        glTexParameteri(targets[i], GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
        glTexParameterfv(targets[i], GL_TEXTURE_BORDER_COLOR, border);
    }

    // 2x1, then 4x2 with a 2x1 level 1, then a 2x1 rectangle
    glActiveTexture(GL_TEXTURE0);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glActiveTexture(GL_TEXTURE1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glTexImage2D(GL_TEXTURE_2D, 2, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glActiveTexture(GL_TEXTURE2);
    glTexImage2D(GL_TEXTURE_RECTANGLE, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glActiveTexture(GL_TEXTURE0);

    glGenBuffers(1, &buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, out, GL_DYNAMIC_DRAW);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);

    static const char *what[4] = { "outside", "at the edge", "at the edge of level 1", "at a rectangle's edge" };
    for (int k = 0; k < 4; k++)
    {
        const GLfloat *want = k == 0 ? border : edge;
        int ok = 1;

        for (int c = 0; c < 4; c++)
            ok = ok && fabsf(out[k][c] - want[c]) < 0.01f;
        CHECK_MSG(ok, "%s read %g %g %g %g, want %g %g %g %g", what[k], out[k][0], out[k][1], out[k][2],
                  out[k][3], want[0], want[1], want[2], want[3]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(3, tex);
    glDeleteProgram(prog);
}

// Metal has 16 sampler slots a stage; Iris's composite passes sample more
GPU_TEST(tex_sampler_params, a_shader_samples_twenty_textures)
{
    enum { N = 20 };
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 410\n"
        "uniform sampler2D t0, t1, t2, t3, t4, t5, t6, t7, t8, t9,\n"
        "                  t10, t11, t12, t13, t14, t15, t16, t17, t18, t19;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    vec2 uv = vec2(0.5);\n"
        "    vec4 v[20] = vec4[20](texture(t0, uv), texture(t1, uv), texture(t2, uv), texture(t3, uv),\n"
        "        texture(t4, uv), texture(t5, uv), texture(t6, uv), texture(t7, uv), texture(t8, uv),\n"
        "        texture(t9, uv), texture(t10, uv), texture(t11, uv), texture(t12, uv), texture(t13, uv),\n"
        "        texture(t14, uv), texture(t15, uv), texture(t16, uv), texture(t17, uv), texture(t18, uv),\n"
        "        texture(t19, uv));\n"
        "    o = v[int(gl_FragCoord.x)];\n"
        "}\n";
    MGLTestTarget target;
    GLuint prog, tex[N], vbo, vao;
    GLint units = 0;
    unsigned char *px, c[4];
    char log[1024], name[8];

    glGetIntegerv(GL_MAX_TEXTURE_IMAGE_UNITS, &units);
    CHECK_MSG(units >= N, "GL_MAX_TEXTURE_IMAGE_UNITS is %d", units);

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&target, N, 1, GL_RGBA8, 0)) return;

    glUseProgram(prog);
    glGenTextures(N, tex);
    for (int i = 0; i < N; i++)
    {
        GLubyte texel[4] = { (GLubyte)(10 * i + 5), (GLubyte)(250 - 10 * i), 0, 255 };

        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, i & 1 ? GL_LINEAR : GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, i & 1 ? GL_LINEAR : GL_NEAREST);
        snprintf(name, sizeof name, "t%d", i);
        glUniform1i(glGetUniformLocation(prog, name), i);
    }
    glActiveTexture(GL_TEXTURE0);

    vao = mgl_fullscreen_quad(&vbo);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    px = mgl_read_rgba8(&target);

    for (int i = 0; i < N; i++)
    {
        mgl_pixel_at(px, &target, i, 0, c);
        CHECK_MSG(c[0] == 10 * i + 5 && c[1] == 250 - 10 * i, "texture %d read %d %d", i, c[0], c[1]);
    }
    free(px);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(N, tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

// Desktop drivers give 192 units, 32 for each of six stages, and programs
// written for them park textures on the high ones
GPU_TEST(tex_sampler_params, a_shader_samples_a_texture_on_unit_159)
{
    enum { UNIT = 159 };
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 410\n"
        "uniform sampler2D t;\n"
        "out vec4 o;\n"
        "void main() { o = texture(t, vec2(0.5)); }\n";
    static const GLubyte texel[4] = { 40, 80, 120, 255 };
    MGLTestTarget target;
    GLuint prog, tex, smp, vbo, vao;
    GLint units = 0, bound = -1;
    unsigned char *px, c[4];
    char log[1024];

    glGetIntegerv(GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS, &units);
    CHECK_MSG(units >= 192, "GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS is %d", units);

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&target, 2, 2, GL_RGBA8, 0)) return;

    glCreateTextures(GL_TEXTURE_2D, 1, &tex);
    glTextureStorage2D(tex, 1, GL_RGBA8, 1, 1);
    glTextureSubImage2D(tex, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, texel);
    glBindTextureUnit(UNIT, tex);
    glGenSamplers(1, &smp);
    glSamplerParameteri(smp, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glSamplerParameteri(smp, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glBindSampler(UNIT, smp);
    glActiveTexture(GL_TEXTURE0 + UNIT);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &bound);
    glActiveTexture(GL_TEXTURE0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(bound, (GLint)tex);

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "t"), UNIT);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&target);
    mgl_pixel_at(px, &target, 1, 1, c);
    free(px);
    CHECK_MSG(c[0] == 40 && c[1] == 80 && c[2] == 120, "read %d %d %d, want 40 80 120", c[0], c[1], c[2]);

    glBindSampler(UNIT, 0);
    glBindTextureUnit(UNIT, 0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteSamplers(1, &smp);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

// the same with textures of several kinds, an array, and an image beside them
GPU_TEST(tex_sampler_params, a_shader_samples_twenty_textures_of_mixed_kinds)
{
    static const char *VS =
        "#version 430\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 430\n"
        "uniform sampler3D v0;\n"
        "uniform usampler2D u0;\n"
        "uniform sampler2D a[4];\n"
        "uniform sampler2DShadow sh;\n"
        "uniform sampler2D t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11;\n"
        "uniform isampler3D i0;\n"
        "layout(rgba8) uniform readonly image2D img;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    vec2 uv = vec2(0.5);\n"
        "    int k = int(gl_FragCoord.x);\n"
        "    float r = 0.0;\n"
        "    if (k == 0) r = texture(v0, vec3(0.5)).r;\n"
        "    else if (k == 1) r = float(texture(u0, uv).r) / 255.0;\n"
        "    else if (k < 6) r = texture(a[k - 2], uv).r;\n"
        "    else if (k == 6) r = texture(sh, vec3(uv, 0.5)) * 0.5;\n"
        "    else if (k == 7) r = texture(t0, uv).r;\n"
        "    else if (k == 8) r = texture(t1, uv).r;\n"
        "    else if (k == 9) r = texture(t2, uv).r;\n"
        "    else if (k == 10) r = texture(t3, uv).r;\n"
        "    else if (k == 11) r = texture(t4, uv).r;\n"
        "    else if (k == 12) r = texture(t5, uv).r;\n"
        "    else if (k == 13) r = texture(t6, uv).r;\n"
        "    else if (k == 14) r = texture(t7, uv).r;\n"
        "    else if (k == 15) r = texture(t8, uv).r;\n"
        "    else if (k == 16) r = texture(t9, uv).r;\n"
        "    else if (k == 17) r = texture(t10, uv).r;\n"
        "    else if (k == 18) r = texture(t11, uv).r;\n"
        "    else if (k == 19) r = float(texture(i0, vec3(0.5)).r) / 255.0;\n"
        "    else r = imageLoad(img, ivec2(0)).r;\n"
        "    o = vec4(r, 0.0, 0.0, 1.0);\n"
        "}\n";
    enum { N = 21 };
    MGLTestTarget target;
    GLuint prog, tex[N], vbo, vao;
    unsigned char *px, c[4];
    char log[2048];
    GLubyte want[N];
    int unit = 0;

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&target, N, 1, GL_RGBA8, 0)) return;

    glUseProgram(prog);
    glGenTextures(N, tex);
    for (int k = 0; k < N; k++)
    {
        GLubyte v = (GLubyte)(10 * k + 7);
        GLubyte texel[4] = { v, 0, 0, 255 };

        want[k] = k == 6 ? 128 : v;
        glActiveTexture(GL_TEXTURE0 + (GLenum)k);
        if (k == 0)
        {
            glBindTexture(GL_TEXTURE_3D, tex[k]);
            glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8, 1, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel);
            glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glUniform1i(glGetUniformLocation(prog, "v0"), k);
        }
        else if (k == 1)
        {
            glBindTexture(GL_TEXTURE_2D, tex[k]);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8UI, 1, 1, 0, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, texel);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glUniform1i(glGetUniformLocation(prog, "u0"), k);
        }
        else if (k == 6)
        {
            GLfloat d = 1.0f;

            glBindTexture(GL_TEXTURE_2D, tex[k]);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, 1, 1, 0, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
            glUniform1i(glGetUniformLocation(prog, "sh"), k);
        }
        else if (k == 19)
        {
            GLbyte itexel[4] = { (GLbyte)(v > 127 ? 127 : v), 0, 0, 1 };

            want[k] = (GLubyte)itexel[0];
            glBindTexture(GL_TEXTURE_3D, tex[k]);
            glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8I, 1, 1, 1, 0, GL_RGBA_INTEGER, GL_BYTE, itexel);
            glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glUniform1i(glGetUniformLocation(prog, "i0"), k);
        }
        else if (k == 20)
        {
            glBindTexture(GL_TEXTURE_2D, tex[k]);
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, texel);
            glBindImageTexture(0, tex[k], 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
            glUniform1i(glGetUniformLocation(prog, "img"), 0);
        }
        else
        {
            char name[8];

            glBindTexture(GL_TEXTURE_2D, tex[k]);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            if (k < 6)
                snprintf(name, sizeof name, "a[%d]", k - 2);
            else
                snprintf(name, sizeof name, "t%d", k - 7);
            glUniform1i(glGetUniformLocation(prog, name), k);
        }
        unit++;
    }
    glActiveTexture(GL_TEXTURE0);
    (void)unit;

    vao = mgl_fullscreen_quad(&vbo);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    px = mgl_read_rgba8(&target);

    for (int k = 0; k < N; k++)
    {
        mgl_pixel_at(px, &target, k, 0, c);
        CHECK_MSG(c[0] >= want[k] - 1 && c[0] <= want[k] + 1, "slot %d read %d, want %d", k, c[0], want[k]);
    }
    free(px);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(N, tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

/* ---------- what a draw samples after the slots last held something else ---------- */

/* The renderer skips texture and sampler slots that already hold what a draw
   wants. Each of these changes what a slot must hold without the GL binding
   changing, and fails if the skip believed a stale record. */

#define SH_W 32
#define SH_H 32

static const char *SH_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *SH_FS =
    "#version 460 core\n"
    "uniform sampler2D tex;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = texture(tex, vec2(0.5)); }\n";

typedef struct {
    MGLTestTarget t;
    GLuint p, vao, vbo;
} ShadowRig;

static int shadow_rig(ShadowRig *r)
{
    char log[1024];

    if (!mgl_target_create(&r->t, SH_W, SH_H, GL_RGBA8, 0))
        return 0;
    r->p = mgl_build_program(SH_VS, SH_FS, log, sizeof log);
    r->vao = mgl_fullscreen_quad(&r->vbo);
    mgl_target_bind(&r->t);
    glBindVertexArray(r->vao);
    glUseProgram(r->p);
    glActiveTexture(GL_TEXTURE0);
    glUniform1i(glGetUniformLocation(r->p, "tex"), 0);
    return r->p != 0;
}

static void shadow_rig_free(ShadowRig *r)
{
    glUseProgram(0);
    glDeleteProgram(r->p);
    glDeleteVertexArrays(1, &r->vao);
    glDeleteBuffers(1, &r->vbo);
    mgl_target_destroy(&r->t);
}

static void shadow_draw_and_read(ShadowRig *r, unsigned char out[4])
{
    unsigned char *px;

    glDrawArrays(GL_TRIANGLES, 0, 6);
    px = mgl_read_rgba8(&r->t);
    memset(out, 0, 4);
    if (px)
        mgl_pixel_at(px, &r->t, SH_W / 2, SH_H / 2, out);
    free(px);
}

static GLuint shadow_solid(GLsizei size, const unsigned char rgba[4])
{
    unsigned char px[16 * 4];
    GLuint tex;

    for (int i = 0; i < size * size; i++)
        memcpy(px + i * 4, rgba, 4);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return tex;
}

GPU_TEST(tex_sampler_params, respecifying_a_bound_texture_reaches_the_next_draw)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 }, blue[4] = { 0, 0, 255, 255 };
    unsigned char px[16 * 4], c[4];
    ShadowRig r;
    GLuint tex;

    if (!shadow_rig(&r)) SKIP("no target");
    tex = shadow_solid(2, red);

    shadow_draw_and_read(&r, c);
    CHECK_MSG(c[0] > 200 && c[2] < 50, "first draw gave %d,%d,%d, want red", c[0], c[1], c[2]);

    // new storage of another size, the binding untouched
    for (int i = 0; i < 16; i++)
        memcpy(px + i * 4, blue, 4);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);

    shadow_draw_and_read(&r, c);
    CHECK_MSG(c[2] > 200 && c[0] < 50, "after glTexImage2D gave %d,%d,%d, want blue", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &tex);
    shadow_rig_free(&r);
}

GPU_TEST(tex_sampler_params, a_sampler_object_change_between_draws_is_seen)
{
    // left texel black, right texel white: the middle is their boundary
    static const unsigned char px[8] = { 0, 0, 0, 255, 255, 255, 255, 255 };
    unsigned char c[4];
    ShadowRig r;
    GLuint tex, smp;

    if (!shadow_rig(&r)) SKIP("no target");
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);

    glGenSamplers(1, &smp);
    glSamplerParameteri(smp, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glSamplerParameteri(smp, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glBindSampler(0, smp);

    shadow_draw_and_read(&r, c);
    CHECK_MSG(c[0] < 16 || c[0] > 240, "GL_NEAREST gave %d, want black or white", c[0]);

    glSamplerParameteri(smp, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glSamplerParameteri(smp, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    shadow_draw_and_read(&r, c);
    CHECK_MSG(c[0] >= 64 && c[0] <= 192, "GL_LINEAR gave %d, want grey", c[0]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindSampler(0, 0);
    glDeleteSamplers(1, &smp);
    glDeleteTextures(1, &tex);
    shadow_rig_free(&r);
}

// The same, with both draws in one render pass: the second draw has nothing
// else dirty, so only the sampler change can make it send a new sampler.
GPU_TEST(tex_sampler_params, a_sampler_object_change_in_the_same_pass_is_seen)
{
    // left texel black, right texel white: the middle is their boundary
    static const unsigned char px[8] = { 0, 0, 0, 255, 255, 255, 255, 255 };
    unsigned char *pix, l[4] = { 0 }, rt[4] = { 0 };
    ShadowRig r;
    GLuint tex, smp;

    if (!shadow_rig(&r)) SKIP("no target");
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);

    glGenSamplers(1, &smp);
    glSamplerParameteri(smp, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glSamplerParameteri(smp, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glBindSampler(0, smp);

    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, SH_W / 2, SH_H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glSamplerParameteri(smp, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glSamplerParameteri(smp, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glScissor(SH_W / 2, 0, SH_W / 2, SH_H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_SCISSOR_TEST);

    pix = mgl_read_rgba8(&r.t);
    if (pix)
    {
        mgl_pixel_at(pix, &r.t, SH_W / 4, SH_H / 2, l);
        mgl_pixel_at(pix, &r.t, 3 * SH_W / 4, SH_H / 2, rt);
        free(pix);
    }
    CHECK_MSG(l[0] < 16 || l[0] > 240, "GL_NEAREST gave %d, want black or white", l[0]);
    CHECK_MSG(rt[0] >= 64 && rt[0] <= 192, "GL_LINEAR gave %d, want grey", rt[0]);

    // deleting the bound sampler leaves the unit to the texture's own
    // parameters, nearest here
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, SH_W / 2, SH_H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glDeleteSamplers(1, &smp);
    glScissor(SH_W / 2, 0, SH_W / 2, SH_H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_SCISSOR_TEST);

    pix = mgl_read_rgba8(&r.t);
    if (pix)
    {
        mgl_pixel_at(pix, &r.t, SH_W / 4, SH_H / 2, l);
        mgl_pixel_at(pix, &r.t, 3 * SH_W / 4, SH_H / 2, rt);
        free(pix);
    }
    CHECK_MSG(l[0] >= 64 && l[0] <= 192, "with the sampler gave %d, want grey", l[0]);
    CHECK_MSG(rt[0] < 16 || rt[0] > 240, "after deleting it gave %d, want black or white", rt[0]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &tex);
    shadow_rig_free(&r);
}

// Two sampler objects swapped on one unit for 2000 draws in one render pass,
// each draw sending its sampler again: each keeps sampling with its own
// filter. The renderer keeps every sampler its slot shadow names alive for the
// pass; it kept one entry per send, 2000 here, and now one per sampler. A
// guard: how many it holds is not visible to a test.
GPU_TEST(tex_sampler_params, samplers_swapped_on_every_draw_of_a_pass_keep_their_filters)
{
    // left texel black, right texel white: the middle is their boundary
    static const unsigned char px[8] = { 0, 0, 0, 255, 255, 255, 255, 255 };
    unsigned char *pix, l[4] = { 0 }, rt[4] = { 0 };
    GLuint tex, smp[2], p0 = 0, p1 = 0;
    ShadowRig r;

    if (!shadow_rig(&r)) SKIP("no target");
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);

    glGenSamplers(2, smp);
    glSamplerParameteri(smp[0], GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glSamplerParameteri(smp[0], GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glSamplerParameteri(smp[1], GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glSamplerParameteri(smp[1], GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    // the first draw opens the pass
    glBindSampler(0, smp[0]);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    MGLget(NULL, MGL_STAT_RENDER_PASSES, &p0);

    glEnable(GL_SCISSOR_TEST);
    for (int i = 0; i < 2000; i++)
    {
        glBindSampler(0, smp[i & 1]);
        glScissor((i & 1) ? SH_W / 2 : 0, 0, SH_W / 2, SH_H);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    glDisable(GL_SCISSOR_TEST);
    MGLget(NULL, MGL_STAT_RENDER_PASSES, &p1);
    CHECK_MSG(p1 == p0, "the draws took %u render passes, want them all in one", p1 - p0);

    pix = mgl_read_rgba8(&r.t);
    if (pix)
    {
        mgl_pixel_at(pix, &r.t, SH_W / 4, SH_H / 2, l);
        mgl_pixel_at(pix, &r.t, 3 * SH_W / 4, SH_H / 2, rt);
        free(pix);
    }
    CHECK_MSG(l[0] < 16 || l[0] > 240, "GL_NEAREST gave %d, want black or white", l[0]);
    CHECK_MSG(rt[0] >= 64 && rt[0] <= 192, "GL_LINEAR gave %d, want grey", rt[0]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindSampler(0, 0);
    glDeleteSamplers(2, smp);
    glDeleteTextures(1, &tex);
    shadow_rig_free(&r);
}

GPU_TEST(tex_sampler_params, a_texture_deleted_and_name_reused_samples_the_new_one)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 }, green[4] = { 0, 255, 0, 255 };
    unsigned char c[4];
    ShadowRig r;
    GLuint a, b;

    if (!shadow_rig(&r)) SKIP("no target");
    a = shadow_solid(2, red);

    shadow_draw_and_read(&r, c);
    CHECK_MSG(c[0] > 200 && c[1] < 50, "texture A gave %d,%d,%d, want red", c[0], c[1], c[2]);

    glDeleteTextures(1, &a);
    b = shadow_solid(2, green);      // bound on unit 0 by shadow_solid

    shadow_draw_and_read(&r, c);
    CHECK_MSG(c[1] > 200 && c[0] < 50, "the new texture gave %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &b);
    shadow_rig_free(&r);
}

GPU_TEST(tex_sampler_params, a_texture_still_bound_reaches_the_next_pass)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 };
    unsigned char c[4];
    ShadowRig r;
    GLuint tex;

    if (!shadow_rig(&r)) SKIP("no target");
    tex = shadow_solid(2, red);

    shadow_draw_and_read(&r, c);
    CHECK_MSG(c[0] > 200 && c[2] < 50, "first pass gave %d,%d,%d, want red", c[0], c[1], c[2]);

    // the readback ended the pass; the next one starts with no slots bound
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindTexture(GL_TEXTURE_2D, 0);
    glBindTexture(GL_TEXTURE_2D, tex);

    shadow_draw_and_read(&r, c);
    CHECK_MSG(c[0] > 200 && c[2] < 50, "second pass gave %d,%d,%d, want red", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    glDeleteTextures(1, &tex);
    shadow_rig_free(&r);
}

// GL 4.6 §11.1.3.5: a sampler whose unit holds no texture, or an incomplete
// one, reads (0,0,0,1); the draw still happens, for every kind of sampler
GPU_TEST(tex_sampler_params, every_kind_of_sampler_with_nothing_bound_reads_black)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "uniform sampler2D vs2;\n"
        "out vec4 vc;\n"
        "void main() { vc = textureLod(vs2, vec2(0.5), 0.0); gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "uniform sampler1D s1;\n"
        "uniform sampler1DArray s1a;\n"
        "uniform sampler2D s2;\n"
        "uniform isampler2D is2;\n"
        "uniform usampler3D us3;\n"
        "uniform samplerCube sc;\n"
        "uniform samplerCubeArray sca;\n"
        "uniform sampler2DArray s2a;\n"
        "uniform sampler2DRect sr;\n"
        "uniform sampler2DMS sms;\n"
        "uniform sampler2DMSArray smsa;\n"
        "uniform sampler2DShadow sh;\n"
        "in vec4 vc;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    vec4 rgb = texture(s1, 0.5) + texture(s1a, vec2(0.5, 0.0)) + texture(s2, vec2(0.5)) +\n"
        "               vec4(texture(is2, vec2(0.5))) + vec4(texture(us3, vec3(0.5))) +\n"
        "               texture(sc, vec3(1.0, 0.0, 0.0)) + texture(sca, vec4(1.0, 0.0, 0.0, 0.0)) +\n"
        "               texture(s2a, vec3(0.5, 0.5, 0.0)) + texture(sr, vec2(0.5)) +\n"
        "               texelFetch(sms, ivec2(0), 0) + texelFetch(smsa, ivec3(0), 0) + vc;\n"
        "    float shadow = texture(sh, vec3(0.5, 0.5, 0.5));\n"
        "    o = vec4(rgb.r + rgb.g + rgb.b == 0.0 ? 0.0 : 1.0, 1.0, 0.0, 1.0) + 0.0 * shadow;\n"
        "}\n";
    static const unsigned char green[4] = { 0, 255, 0, 255 };
    static const char *names[] = { "s1", "s1a", "s2", "is2", "us3", "sc", "sca", "s2a", "sr",
                                   "sms", "smsa", "sh", "vs2" };
    char log[4096] = "", why[512];
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog) return;
    // a unit each, none of them holding anything
    glUseProgram(prog);
    for (int i = 0; i < (int)(sizeof names / sizeof names[0]); i++)
        glUniform1i(glGetUniformLocation(prog, names[i]), i + 1);
    glUseProgram(0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(mgl_draw_three_ways(prog, green, why, sizeof why) == 0, "unbound samplers: %s", why);
    glDeleteProgram(prog);
}

// Each kind of shadow sampler with nothing on its unit gets a depth stand-in:
// Metal's validation refuses a colour texture where the shader takes a depth
// one. The comparison reads 0 against an incomplete texture's depth of 0 with
// GL_LESS. Runs under Metal's validation in a child.
GPU_TEST(tex_sampler_params, every_kind_of_shadow_sampler_with_nothing_bound_draws_under_validation)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "uniform sampler1DShadow s1;\n"
        "uniform sampler1DArrayShadow s1a;\n"
        "uniform sampler2DShadow s2;\n"
        "uniform sampler2DArrayShadow s2a;\n"
        "uniform samplerCubeShadow sc;\n"
        "uniform samplerCubeArrayShadow sca;\n"
        "uniform sampler2DRectShadow sr;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    float s = texture(s1, vec3(0.5, 0.0, 0.5)) + texture(s1a, vec3(0.5, 0.0, 0.5)) +\n"
        "              texture(s2, vec3(0.5, 0.5, 0.5)) + texture(s2a, vec4(0.5, 0.5, 0.0, 0.5)) +\n"
        "              texture(sc, vec4(1.0, 0.0, 0.0, 0.5)) + texture(sca, vec4(1.0, 0.0, 0.0, 0.0), 0.5) +\n"
        "              texture(sr, vec3(0.5, 0.5, 0.5));\n"
        "    o = vec4(s, 1.0, 0.0, 1.0);\n"
        "}\n";
    static const unsigned char green[4] = { 0, 255, 0, 255 };
    static const char *names[] = { "s1", "s1a", "s2", "s2a", "sc", "sca", "sr" };
    char log[4096] = "", why[512];
    GLuint prog;

    if (!mgl_run_in_child("tex_sampler_params.every_kind_of_shadow_sampler_with_nothing_bound_draws_under_validation",
                          mgl_metal_validation_env))
        return;

    prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog) return;
    glUseProgram(prog);
    for (int i = 0; i < (int)(sizeof names / sizeof names[0]); i++)
        glUniform1i(glGetUniformLocation(prog, names[i]), i + 1);
    glUseProgram(0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(mgl_draw_three_ways(prog, green, why, sizeof why) == 0, "unbound shadow samplers: %s", why);
    glDeleteProgram(prog);
}

// A sampler with nothing on its unit reads a stand-in, which samples black
// whatever the coordinate. The shader reads its border mode, border colour and
// LOD bias from the same per-slot parameters as a real texture's, so they have
// to be sent, as the defaults, even when no real sampler sits above it. What
// lies past the bytes sent is whatever Metal left there, so MGLset fills it
// with 0xFF here, which reads as a border on every axis.
GPU_TEST(tex_sampler_params, a_stand_in_above_the_last_real_sampler_reads_black)
{
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "uniform sampler2D v0, v1, v2;\n"
        "out vec3 vc;\n"
        "void main() {\n"
        "    vec2 out_of_range = vec2(1.75, -0.75);\n"
        "    vc = (textureLod(v0, vec2(0.5), 0.0) + textureLod(v1, out_of_range, 0.0) +\n"
        "          textureLod(v2, out_of_range, 0.0)).rgb;\n"
        "    gl_Position = vec4(p, 0.0, 1.0);\n"
        "}\n";
    static const char *FS =
        "#version 410\n"
        "uniform sampler2D s0, s1, s2, s3;\n"
        "in vec3 vc;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    vec2 out_of_range = vec2(1.75, -0.75);\n"
        "    vec3 f = (texture(s0, vec2(0.5)) + texture(s1, out_of_range) + texture(s2, out_of_range) +\n"
        "              texture(s3, vec2(0.5))).rgb;\n"
        "    o = vec4(f.r + f.g + f.b == 0.0 ? 0.0 : 1.0, vc.r + vc.g + vc.b == 0.0 ? 0.0 : 1.0, 0.0, 1.0);\n"
        "}\n";
    static const char *names[] = { "s0", "s1", "s2", "s3", "v0", "v1", "v2" };
    static const unsigned char black[4] = { 0, 0, 0, 255 };
    MGLTestTarget target;
    GLuint prog, tex, vbo, vao;
    unsigned char *px, got[4];
    char log[1024];

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&target, 8, 8, GL_RGBA8, 0)) return;

    // one real black texture, on unit 0, which s0 and v0 read; every other
    // sampler names an empty unit above it
    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, black);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    for (int i = 1; i < 8; i++)
    {
        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(GL_TEXTURE_2D, 0);
    }
    glActiveTexture(GL_TEXTURE0);

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    for (int i = 0; i < 7; i++)
        glUniform1i(glGetUniformLocation(prog, names[i]), i == 0 || i == 4 ? 0 : i);

    MGLset(NULL, MGL_TEST_POISON_TEX_PARAMS, 1);
    mgl_target_bind(&target);
    glClearColor(0.5f, 0.5f, 0.5f, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    px = mgl_read_rgba8(&target);
    MGLset(NULL, MGL_TEST_POISON_TEX_PARAMS, 0);
    mgl_pixel_at(px, &target, 4, 4, got);
    free(px);

    CHECK_MSG(got[0] == 0, "the fragment stage's stand-ins read something other than black (%d)", got[0]);
    CHECK_MSG(got[1] == 0, "the vertex stage's stand-ins read something other than black (%d)", got[1]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

/* ---------- the texture-parameter wrapper, chosen per draw ---------- */

// A stage is compiled without the wrapper that applies the LOD bias, a border
// colour Metal cannot hold and the per-face clamp of a cube map without
// seamless filtering, and with it only for a draw whose slots need it
// (docs/ai/design/texture-wrapper-only-where-needed.md). These draw one
// program three times in one pass, changing only what decides between the
// draws, each into its own 8x8 slot of the target, and read back once:
// a readback between draws would dirty state that rebuilds the pipeline
// anyway and hide a missing rebuild. Each runs both ways round, plain then
// wrapped then plain, and wrapped then plain then wrapped.

enum { WRAP_BIAS, WRAP_DSA_BIAS, WRAP_BORDER, WRAP_SAMPLER, WRAP_SHARED_SAMPLER, WRAP_UNIFORM, WRAP_CUBE };
enum { SHAPE_PLAIN, SHAPE_GEOMETRY, SHAPE_TESS, SHAPE_CULL, SHAPE_TESS_VERTEX, SHAPE_TESS_CONTROL };

#define WRAP_VS_BODY \
    "layout(location = 0) in vec2 p;\n" \
    "uniform int slot;\n" \
    "out vec2 uv;\n" \
    "vec4 place(vec2 q) {\n" \
    "    // a 4x4 quad two pixels into its 8x8 slot of a 24x8 target\n" \
    "    vec2 px = vec2(float(slot) * 8.0 + 2.0, 2.0) + (q * 0.5 + 0.5) * 4.0;\n" \
    "    return vec4(px / vec2(24.0, 8.0) * 2.0 - 1.0, 0.0, 1.0);\n" \
    "}\n"

static GLuint wrapLink(const char *const *srcs, const GLenum *kinds, int n)
{
    GLuint prog = glCreateProgram();
    GLint ok = 0;
    char log[4096] = "";

    for (int i = 0; i < n; i++)
    {
        GLuint sh = glCreateShader(kinds[i]);

        glShaderSource(sh, 1, &srcs[i], NULL);
        glCompileShader(sh);
        glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        if (!ok)
        {
            glGetShaderInfoLog(sh, sizeof log, NULL, log);
            CHECK_MSG(ok, "stage %d did not compile: %s", i, log);
        }
        glAttachShader(prog, sh);
        glDeleteShader(sh);
    }

    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok)
    {
        glGetProgramInfoLog(prog, sizeof log, NULL, log);
        CHECK_MSG(ok, "did not link: %s", log);
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

static GLuint wrapProgram(int kind, int shape)
{
    static const char *VS = "#version 450\n" WRAP_VS_BODY
        "void main() { uv = p * 0.5 + 0.5; gl_Position = place(p); }\n";
    static const char *VS_CULL = "#version 450\n" WRAP_VS_BODY
        "out float gl_CullDistance[1];\n"
        "void main() { uv = p * 0.5 + 0.5; gl_Position = place(p); gl_CullDistance[0] = 1.0; }\n";
    static const char *FS = "#version 450\n"
        "uniform sampler2D t;\nuniform vec2 shift;\nin vec2 uv;\nout vec4 o;\n"
        "void main() { o = texture(t, uv + shift); }\n";
    static const char *FS_CUBE = "#version 450\n"
        "uniform samplerCube t;\nin vec2 uv;\nout vec4 o;\n"
        "void main() { o = textureLod(t, normalize(vec3(1.0, uv)), 0.0); }\n";
    // the geometry stage samples, at the middle of each triangle
    static const char *GS = "#version 450\n"
        "layout(triangles) in;\nlayout(triangle_strip, max_vertices = 3) out;\n"
        "uniform sampler2D t;\nuniform vec2 shift;\nin vec2 uv[];\nout vec4 col;\n"
        "void main() {\n"
        "    vec4 c = textureLod(t, (uv[0] + uv[1] + uv[2]) / 3.0 + shift, 0.0);\n"
        "    for (int i = 0; i < 3; i++) { col = c; gl_Position = gl_in[i].gl_Position; EmitVertex(); }\n"
        "}\n";
    static const char *FS_COL = "#version 450\nin vec4 col;\nout vec4 o;\nvoid main() { o = col; }\n";
    static const char *VS_TESS = "#version 450\nlayout(location = 0) in vec2 p;\nout vec2 vp;\n"
        "void main() { vp = p; }\n";
    static const char *TCS = "#version 450\nlayout(vertices = 3) out;\nin vec2 vp[];\nout vec2 cp[];\n"
        "void main() {\n"
        "    cp[gl_InvocationID] = vp[gl_InvocationID];\n"
        "    gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0; gl_TessLevelOuter[2] = 1.0;\n"
        "    gl_TessLevelInner[0] = 1.0;\n"
        "}\n";
    // the evaluation stage samples, and is the vertex function of the draw
    static const char *TES = "#version 450\nlayout(triangles) in;\n"
        "uniform int slot;\nuniform sampler2D t;\nuniform vec2 shift;\nin vec2 cp[];\nout vec4 col;\n"
        "vec4 place(vec2 q) {\n"
        "    vec2 px = vec2(float(slot) * 8.0 + 2.0, 2.0) + (q * 0.5 + 0.5) * 4.0;\n"
        "    return vec4(px / vec2(24.0, 8.0) * 2.0 - 1.0, 0.0, 1.0);\n"
        "}\n"
        "void main() {\n"
        "    vec2 q = gl_TessCoord.x * cp[0] + gl_TessCoord.y * cp[1] + gl_TessCoord.z * cp[2];\n"
        "    col = textureLod(t, q * 0.5 + 0.5 + shift, 0.0);\n"
        "    gl_Position = place(q);\n"
        "}\n";

    // the vertex or the control stage of a tessellation program samples:
    // both run in the tessellation kernels, keyed by their own pipeline key
    static const char *VS_TESS_SAMPLE = "#version 450\nlayout(location = 0) in vec2 p;\n"
        "uniform sampler2D t;\nuniform vec2 shift;\nout vec2 vp;\nout vec4 vc;\n"
        "void main() { vp = p; vc = textureLod(t, p * 0.5 + 0.5 + shift, 0.0); }\n";
    static const char *TCS_PASS = "#version 450\nlayout(vertices = 3) out;\n"
        "in vec2 vp[];\nin vec4 vc[];\nout vec2 cp[];\nout vec4 cc[];\n"
        "void main() {\n"
        "    cp[gl_InvocationID] = vp[gl_InvocationID];\n"
        "    cc[gl_InvocationID] = vc[gl_InvocationID];\n"
        "    gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0; gl_TessLevelOuter[2] = 1.0;\n"
        "    gl_TessLevelInner[0] = 1.0;\n"
        "}\n";
    static const char *TCS_SAMPLE = "#version 450\nlayout(vertices = 3) out;\n"
        "uniform sampler2D t;\nuniform vec2 shift;\n"
        "in vec2 vp[];\nout vec2 cp[];\nout vec4 cc[];\n"
        "void main() {\n"
        "    cp[gl_InvocationID] = vp[gl_InvocationID];\n"
        "    cc[gl_InvocationID] = textureLod(t, vp[gl_InvocationID] * 0.5 + 0.5 + shift, 0.0);\n"
        "    gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0; gl_TessLevelOuter[2] = 1.0;\n"
        "    gl_TessLevelInner[0] = 1.0;\n"
        "}\n";
    static const char *TES_COL = "#version 450\nlayout(triangles) in;\n"
        "uniform int slot;\nin vec2 cp[];\nin vec4 cc[];\nout vec4 col;\n"
        "vec4 place(vec2 q) {\n"
        "    vec2 px = vec2(float(slot) * 8.0 + 2.0, 2.0) + (q * 0.5 + 0.5) * 4.0;\n"
        "    return vec4(px / vec2(24.0, 8.0) * 2.0 - 1.0, 0.0, 1.0);\n"
        "}\n"
        "void main() {\n"
        "    col = gl_TessCoord.x * cc[0] + gl_TessCoord.y * cc[1] + gl_TessCoord.z * cc[2];\n"
        "    gl_Position = place(gl_TessCoord.x * cp[0] + gl_TessCoord.y * cp[1] + gl_TessCoord.z * cp[2]);\n"
        "}\n";

    if (shape == SHAPE_TESS_VERTEX || shape == SHAPE_TESS_CONTROL)
    {
        const char *s[4] = { shape == SHAPE_TESS_VERTEX ? VS_TESS_SAMPLE : VS_TESS,
                             shape == SHAPE_TESS_VERTEX ? TCS_PASS : TCS_SAMPLE, TES_COL, FS_COL };
        const GLenum k[4] = { GL_VERTEX_SHADER, GL_TESS_CONTROL_SHADER, GL_TESS_EVALUATION_SHADER,
                              GL_FRAGMENT_SHADER };

        return wrapLink(s, k, 4);
    }
    if (shape == SHAPE_GEOMETRY)
    {
        const char *s[3] = { VS, GS, FS_COL };
        const GLenum k[3] = { GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER };

        return wrapLink(s, k, 3);
    }
    if (shape == SHAPE_TESS)
    {
        const char *s[4] = { VS_TESS, TCS, TES, FS_COL };
        const GLenum k[4] = { GL_VERTEX_SHADER, GL_TESS_CONTROL_SHADER, GL_TESS_EVALUATION_SHADER,
                              GL_FRAGMENT_SHADER };

        return wrapLink(s, k, 4);
    }

    const char *s[2] = { shape == SHAPE_CULL ? VS_CULL : VS, kind == WRAP_CUBE ? FS_CUBE : FS };
    const GLenum k[2] = { GL_VERTEX_SHADER, GL_FRAGMENT_SHADER };

    return wrapLink(s, k, 2);
}

// 4x4 red, 2x2 green, 1x1 blue, read a texel a pixel: level 0 with no bias,
// level 1 with a bias of one
static GLuint wrapTexture(void)
{
    static GLubyte lv[3][16 * 4];
    GLuint tex;

    for (int l = 0; l < 3; l++)
        for (int i = 0; i < 16; i++)
        {
            lv[l][i * 4 + l] = 255;
            lv[l][i * 4 + 3] = 255;
        }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 3, GL_RGBA8, 4, 4);
    for (int l = 0; l < 3; l++)
        glTexSubImage2D(GL_TEXTURE_2D, l, 0, 0, 4 >> l, 4 >> l, GL_RGBA, GL_UNSIGNED_BYTE, lv[l]);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return tex;
}

// each face a shade of red, f * 40
static GLuint wrapCube(void)
{
    static GLubyte face[4 * 4 * 4];
    GLuint tex;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_CUBE_MAP, tex);
    glTexStorage2D(GL_TEXTURE_CUBE_MAP, 1, GL_RGBA8, 4, 4);
    for (int f = 0; f < 6; f++)
    {
        for (int i = 0; i < 16; i++) { face[i * 4] = (GLubyte)(f * 40); face[i * 4 + 3] = 255; }
        glTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, face);
    }
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    return tex;
}

// puts the state that decides into its plain (0) or wrapped (1) setting
static void wrapSet(int kind, int wrapped, GLuint prog, GLuint tex, GLuint smp)
{
    switch (kind)
    {
        case WRAP_BIAS:
            glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, wrapped ? 1.0f : 0.0f);
            break;
        case WRAP_DSA_BIAS:
            glTextureParameterf(tex, GL_TEXTURE_LOD_BIAS, wrapped ? 1.0f : 0.0f);
            break;
        case WRAP_BORDER:
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrapped ? GL_CLAMP_TO_BORDER : GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrapped ? GL_CLAMP_TO_BORDER : GL_CLAMP_TO_EDGE);
            break;
        case WRAP_SAMPLER:
            glBindSampler(0, wrapped ? smp : 0);
            break;
        case WRAP_SHARED_SAMPLER:
            // the sampler is on units 0 and 1, and the program reads unit 1
            glSamplerParameterf(smp, GL_TEXTURE_LOD_BIAS, wrapped ? 1.0f : 0.0f);
            break;
        case WRAP_UNIFORM:
            // unit 1 has the sampler with a bias of one, unit 0 none
            glUniform1i(glGetUniformLocation(prog, "t"), wrapped ? 1 : 0);
            break;
        case WRAP_CUBE:
            if (wrapped)
                glDisable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
            else
                glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
            break;
    }
}

static void wrapCase(const char *what, int kind, int shape, int first)
{
    MGLTestTarget target;
    GLuint prog, tex, smp = 0, vbo, vao;
    unsigned char *px, c[3][4];
    static const GLfloat border[4] = { 0.25f, 0.5f, 0.75f, 1.0f };

    prog = wrapProgram(kind, shape);
    if (!prog || !mgl_target_create(&target, 24, 8, GL_RGBA8, 0))
        return;

    glActiveTexture(GL_TEXTURE0);
    tex = kind == WRAP_CUBE ? wrapCube() : wrapTexture();
    if (kind != WRAP_CUBE)
        glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);

    if (kind == WRAP_SAMPLER || kind == WRAP_SHARED_SAMPLER || kind == WRAP_UNIFORM)
    {
        glGenSamplers(1, &smp);
        glSamplerParameteri(smp, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
        glSamplerParameteri(smp, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glSamplerParameteri(smp, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glSamplerParameteri(smp, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glSamplerParameterf(smp, GL_TEXTURE_LOD_BIAS, 1.0f);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, tex);
        glActiveTexture(GL_TEXTURE0);
        if (kind == WRAP_SHARED_SAMPLER)
            glBindSampler(0, smp);
        if (kind != WRAP_SAMPLER)
            glBindSampler(1, smp);
    }

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "t"), kind == WRAP_SHARED_SAMPLER ? 1 : 0);
    // the border case reads two texture widths outside
    glUniform2f(glGetUniformLocation(prog, "shift"), kind == WRAP_BORDER ? 2.0f : 0.0f,
                kind == WRAP_BORDER ? 2.0f : 0.0f);
    bool tess = shape == SHAPE_TESS || shape == SHAPE_TESS_VERTEX || shape == SHAPE_TESS_CONTROL;

    if (tess)
        glPatchParameteri(GL_PATCH_VERTICES, 3);

    mgl_target_bind(&target);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    for (int i = 0; i < 3; i++)
    {
        wrapSet(kind, (i & 1) ^ first, prog, tex, smp);
        glUniform1i(glGetUniformLocation(prog, "slot"), i);
        glDrawArrays(tess ? GL_PATCHES : GL_TRIANGLES, 0, 6);
    }
    px = mgl_read_rgba8(&target);

    for (int i = 0; i < 3; i++)
    {
        // the cube case looks at the top right corner, near the face's edges
        if (kind == WRAP_CUBE)
            mgl_pixel_at(px, &target, i * 8 + 5, 5, c[i]);
        else
            mgl_pixel_at(px, &target, i * 8 + 3, 3, c[i]);
    }
    free(px);

    for (int i = 0; i < 3; i++)
    {
        int wrapped = (i & 1) ^ first;
        const unsigned char *g = c[i];
        bool ok;

        if (kind == WRAP_CUBE)
            ok = wrapped ? g[0] == 0 : g[0] > 20;
        else if (kind == WRAP_BORDER)
            ok = wrapped ? abs(g[0] - 64) <= 2 && abs(g[1] - 128) <= 2 && abs(g[2] - 191) <= 2
                         : g[0] == 255 && g[1] == 0 && g[2] == 0;
        else
            ok = wrapped ? g[0] == 0 && g[1] == 255 : g[0] == 255 && g[1] == 0;
        CHECK_MSG(ok, "%s, draw %d (%s) read %d %d %d %d", what, i, wrapped ? "needs the wrapper" : "plain",
                  g[0], g[1], g[2], g[3]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
    glBindSampler(0, 0);
    glBindSampler(1, 0);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, 0);
    glActiveTexture(GL_TEXTURE0);
    if (smp)
        glDeleteSamplers(1, &smp);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

GPU_TEST(tex_sampler_params, the_wrapper_follows_a_lod_bias_set_between_draws)
{
    wrapCase("bias, plain first", WRAP_BIAS, SHAPE_PLAIN, 0);
    wrapCase("bias, wrapped first", WRAP_BIAS, SHAPE_PLAIN, 1);
    wrapCase("bias through the DSA call, plain first", WRAP_DSA_BIAS, SHAPE_PLAIN, 0);
    wrapCase("bias through the DSA call, wrapped first", WRAP_DSA_BIAS, SHAPE_PLAIN, 1);
}

GPU_TEST(tex_sampler_params, the_wrapper_follows_a_border_colour_metal_cannot_hold)
{
    wrapCase("border, plain first", WRAP_BORDER, SHAPE_PLAIN, 0);
    wrapCase("border, wrapped first", WRAP_BORDER, SHAPE_PLAIN, 1);
}

GPU_TEST(tex_sampler_params, the_wrapper_follows_seamless_cube_maps)
{
    wrapCase("cube, plain (seamless) first", WRAP_CUBE, SHAPE_PLAIN, 0);
    wrapCase("cube, wrapped (not seamless) first", WRAP_CUBE, SHAPE_PLAIN, 1);
}

GPU_TEST(tex_sampler_params, the_wrapper_follows_sampler_objects_and_sampler_uniforms)
{
    wrapCase("sampler bound and unbound, plain first", WRAP_SAMPLER, SHAPE_PLAIN, 0);
    wrapCase("sampler bound and unbound, wrapped first", WRAP_SAMPLER, SHAPE_PLAIN, 1);
    wrapCase("a sampler on two units changed, plain first", WRAP_SHARED_SAMPLER, SHAPE_PLAIN, 0);
    wrapCase("a sampler on two units changed, wrapped first", WRAP_SHARED_SAMPLER, SHAPE_PLAIN, 1);
    wrapCase("sampler uniform moved, plain first", WRAP_UNIFORM, SHAPE_PLAIN, 0);
    wrapCase("sampler uniform moved, wrapped first", WRAP_UNIFORM, SHAPE_PLAIN, 1);
}

// the stages MGL runs another way choose their functions before binding:
// the geometry kernel, the evaluation stage as the vertex function, the
// vertex and control stages in the tessellation kernels, and the twin with a
// geometry stage that cull distances draw with
GPU_TEST(tex_sampler_params, the_wrapper_follows_the_state_in_emulated_stages)
{
    wrapCase("geometry stage, plain first", WRAP_BORDER, SHAPE_GEOMETRY, 0);
    wrapCase("geometry stage, wrapped first", WRAP_BORDER, SHAPE_GEOMETRY, 1);
    wrapCase("evaluation stage, plain first", WRAP_BORDER, SHAPE_TESS, 0);
    wrapCase("evaluation stage, wrapped first", WRAP_BORDER, SHAPE_TESS, 1);
    wrapCase("vertex stage of a tessellation program, plain first", WRAP_BORDER, SHAPE_TESS_VERTEX, 0);
    wrapCase("vertex stage of a tessellation program, wrapped first", WRAP_BORDER, SHAPE_TESS_VERTEX, 1);
    wrapCase("control stage, plain first", WRAP_BORDER, SHAPE_TESS_CONTROL, 0);
    wrapCase("control stage, wrapped first", WRAP_BORDER, SHAPE_TESS_CONTROL, 1);
    wrapCase("cull-distance twin, plain first", WRAP_BIAS, SHAPE_CULL, 0);
    wrapCase("cull-distance twin, wrapped first", WRAP_BIAS, SHAPE_CULL, 1);
}

// set the default-block values the name cases read, by name; a name the
// program does not have is location -1, which glUniform ignores
static bool wrapNamesValues;

// An application shader with names like the wrapper's own: draws it plain
// (no bias) and then wrapped (a bias of one) into two slots. Level 0 is red
// and level 1 green; blue and alpha are what the shader computed from its own
// values, which must be the same in both forms.
static void wrapNamesCase(const char *what, const char *fs, int want_b, int want_a)
{
    static const char *VS = "#version 450\n" WRAP_VS_BODY
        "void main() { uv = p * 0.5 + 0.5; gl_Position = place(p); }\n";
    const char *s[2] = { VS, fs };
    const GLenum k[2] = { GL_VERTEX_SHADER, GL_FRAGMENT_SHADER };
    MGLTestTarget target;
    GLuint prog, tex, vbo, vao;
    unsigned char *px, c[2][4];

    prog = wrapLink(s, k, 2);
    CHECK_MSG(prog != 0, "%s: did not link", what);
    if (!prog || !mgl_target_create(&target, 24, 8, GL_RGBA8, 0))
        return;

    glActiveTexture(GL_TEXTURE0);
    tex = wrapTexture();
    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "t"), 0);
    if (wrapNamesValues)
    {
        glUniform1f(glGetUniformLocation(prog, "uTexParams.lodBias"), 0.5f);
        glUniform1f(glGetUniformLocation(prog, "myTexP.lodBias"), 0.25f);
        glUniform1f(glGetUniformLocation(prog, "plain.lodBias"), 0.25f);
        glUniform1f(glGetUniformLocation(prog, "MGL_TEX_WRAP"), 0.5f);
        glUniform1f(glGetUniformLocation(prog, "MGL_LOD_BIAS"), 0.5f);
    }

    mgl_target_bind(&target);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    for (int i = 0; i < 2; i++)
    {
        wrapSet(WRAP_BIAS, i, prog, tex, 0);
        glUniform1i(glGetUniformLocation(prog, "slot"), i);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    px = mgl_read_rgba8(&target);
    for (int i = 0; i < 2; i++)
        mgl_pixel_at(px, &target, i * 8 + 3, 3, c[i]);
    free(px);

    for (int i = 0; i < 2; i++)
    {
        const unsigned char *g = c[i];
        bool level = i ? g[0] == 0 && g[1] == 255 : g[0] == 255 && g[1] == 0;

        CHECK_MSG(level && abs(g[2] - want_b) <= 2 && abs(g[3] - want_a) <= 2,
                  "%s, draw %d (%s) read %d %d %d %d, wanted %s level and %d %d", what, i,
                  i ? "needs the wrapper" : "plain", g[0], g[1], g[2], g[3], i ? "the green" : "the red",
                  want_b, want_a);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

// The plain function reads no parameter record, so the fence rewrites each
// read of a record's lodBias. It must leave the application's own lodBias
// members alone, whatever their names look like.
GPU_TEST(tex_sampler_params, an_application_lod_bias_member_keeps_its_value_in_both_forms)
{
    // names that read like a record's; a shader with any other .lodBias read
    // besides is left unfenced, which would hide a wrong rewrite, so the
    // plain name is a case of its own
    static const char *FS_NAMES = "#version 450\n"
        "struct P { float lodBias; };\n"
        "uniform P uTexParams;\nuniform P myTexP;\n"
        "uniform sampler2D t;\nin vec2 uv;\nout vec4 o;\n"
        "void main() { o = vec4(texture(t, uv).rg, uTexParams.lodBias + myTexP.lodBias, 1.0); }\n";
    static const char *FS_PLAIN = "#version 450\n"
        "struct P { float lodBias; };\n"
        "uniform P plain;\n"
        "uniform sampler2D t;\nin vec2 uv;\nout vec4 o;\n"
        "void main() { o = vec4(texture(t, uv).rg, 0.0, plain.lodBias); }\n";
    static const char *FS_BLOCK = "#version 450\n"
        "layout(std140, binding = 3) uniform TexP { float lodBias; } spvTexP;\n"
        "uniform sampler2D t;\nin vec2 uv;\nout vec4 o;\n"
        "void main() { o = vec4(texture(t, uv).rg, spvTexP.lodBias, 1.0); }\n";
    GLuint ubo;
    const float half[4] = { 0.5f, 0, 0, 0 };

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, sizeof half, half, GL_STATIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, ubo);
    wrapNamesCase("a uniform block instance named like a record", FS_BLOCK, 128, 255);
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, 0);
    glDeleteBuffers(1, &ubo);

    wrapNamesValues = true;
    wrapNamesCase("structs named like records", FS_NAMES, 191, 255);
    wrapNamesCase("a struct with another name", FS_PLAIN, 0, 64);
    wrapNamesValues = false;
}

// The fence's macros start with gl_MGL, as every function-variant macro does
// (MGL_FN_MACRO_PREFIX): GLSL 4.60 3.7 makes declaring a gl_ identifier an
// error, so no application name is one. Their first spellings, as a uniform,
// a function and a local, link and read their own values plain and wrapped;
// the new spellings are refused by the compiler.
GPU_TEST(tex_sampler_params, application_names_do_not_collide_with_the_wrapper_macros)
{
    static const char *names[] = { "MGL_TEX_WRAP", "MGL_LOD_BIAS", "gl_MGLTexWrap", "gl_MGLLodBias" };
    static const char *kinds[] = { "uniform", "function", "local" };
    // each leaves b = 0.5
    static const char *const decl[3] = { "uniform float %s;\n", "float %s(float v) { return v + 0.5; }\n", "" };
    static const char *const use[3] = {
        "    float b = %s;\n", "    float b = %s(0.0);\n", "    float %s = 0.5;\n    float b = %s;\n",
    };
    static const char *VS = "#version 450\n" WRAP_VS_BODY
        "void main() { uv = p * 0.5 + 0.5; gl_Position = place(p); }\n";

    for (int n = 0; n < 4; n++)
        for (int k = 0; k < 3; k++)
        {
            char d[128], u[256], fs[1024], what[128], log[4096];
            const char *id = names[n];

            snprintf(d, sizeof d, decl[k], id);
            snprintf(u, sizeof u, use[k], id, id);
            snprintf(fs, sizeof fs,
                     "#version 450\nuniform sampler2D t;\nin vec2 uv;\nout vec4 o;\n%s"
                     "void main() {\n%s    o = vec4(texture(t, uv).rg, b, 1.0);\n}\n", d, u);
            snprintf(what, sizeof what, "%s as a %s", id, kinds[k]);

            if (n >= 2)
            {
                GLuint prog = mgl_build_program(VS, fs, log, sizeof log);

                mgl_drain_errors();
                CHECK_MSG(prog == 0, "%s: built, want a compile error (GLSL 4.60 3.7)", what);
                if (prog)
                    glDeleteProgram(prog);
                continue;
            }

            wrapNamesValues = true;
            wrapNamesCase(what, fs, 128, 255);
            wrapNamesValues = false;
        }
}

// a dispatch chooses its kernel by the units as they are at each dispatch
GPU_TEST(tex_sampler_params, the_wrapper_follows_the_state_in_a_dispatch)
{
    static const char *CS =
        "#version 450\n"
        "layout(local_size_x = 1) in;\n"
        "uniform sampler2D t;\n"
        "uniform int slot;\n"
        "layout(std430, binding = 0) buffer Out { vec4 v[]; };\n"
        "void main() { v[slot] = textureLod(t, vec2(2.5), 0.0); }\n";
    static const GLfloat border[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
    const char *s[1] = { CS };
    const GLenum k[1] = { GL_COMPUTE_SHADER };

    for (int first = 0; first < 2; first++)
    {
        GLuint prog = wrapLink(s, k, 1), tex, buf;
        GLfloat out[6][4] = { { 0 } };

        if (!prog)
            return;

        glActiveTexture(GL_TEXTURE0);
        tex = wrapTexture();
        glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);
        glGenBuffers(1, &buf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, out, GL_DYNAMIC_READ);
        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog, "t"), 0);

        for (int i = 0; i < 3; i++)
        {
            wrapSet(WRAP_BORDER, (i & 1) ^ first, prog, tex, 0);
            glUniform1i(glGetUniformLocation(prog, "slot"), i);
            glDispatchCompute(1, 1, 1);
        }
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);

        for (int i = 0; i < 3; i++)
        {
            int wrapped = (i & 1) ^ first;
            bool ok = wrapped ? fabsf(out[i][0] - 0.25f) < 0.01f && fabsf(out[i][2] - 0.75f) < 0.01f
                              : out[i][0] == 1.0f && out[i][1] == 0.0f;

            CHECK_MSG(ok, "%s first, dispatch %d (%s) read %.3f %.3f %.3f %.3f", first ? "wrapped" : "plain", i,
                      wrapped ? "needs the wrapper" : "plain", out[i][0], out[i][1], out[i][2], out[i][3]);
        }
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        glDeleteBuffers(1, &buf);
        glDeleteTextures(1, &tex);
        glDeleteProgram(prog);
    }
}

// A draw whose stage needs the texture-parameter wrapper (a LOD bias) and
// whose wrapped form cannot be compiled is left out; the draws after it with
// no state change between them, or only the viewport, or a flush, ran the
// plain form still bound: the bias ignored, a wrong picture. Every one is
// left out, and the plain form draws again once the bias is gone. Both
// failure modes (1: a compiler error, remembered; 2: an internal one, tried
// again). A source of its own for each mode: a program built from the same
// source shares the variants (and failures) made before.
GPU_TEST(tex_sampler_params, draws_after_one_left_out_for_a_failed_wrapper_are_left_out_too)
{
    static const unsigned char grey[4] = { 100, 100, 100, 255 };
    MGLTestTarget t;
    GLuint tex, vao, vbo;
    char fs[512], log[2048];

    if (!mgl_target_create(&t, 16, 4, GL_RGBA8, 0)) { CHECK(0); return; }
    mgl_target_bind(&t);
    vao = mgl_fullscreen_quad(&vbo);
    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 3, GL_RGBA8, 4, 4);
    for (int l = 0; l < 3; l++)
    {
        unsigned char px[16 * 4];

        for (int i = 0; i < 16; i++)
            memcpy(px + i * 4, grey, 4);
        glTexSubImage2D(GL_TEXTURE_2D, l, 0, 0, 4 >> l, 4 >> l, GL_RGBA, GL_UNSIGNED_BYTE, px);
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);

    for (int fail = 1; fail <= 2; fail++)
    {
        GLuint prog;
        unsigned char *all, c[4];

        snprintf(fs, sizeof fs,
                 "#version 450 core\n"
                 "uniform sampler2D s;\n"
                 "out vec4 o;\n"
                 "void main() { o = vec4(texture(s, vec2(0.5)).rgb, %d.0 / 255.0); }\n", 250 + fail);
        prog = mgl_build_program(SH_VS, fs, log, sizeof log);
        CHECK_MSG(prog != 0, "program did not build: %s", log);
        if (!prog)
            continue;
        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog, "s"), 0);
        glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        // plain, so its pipeline is bound when the failing state comes
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, 0.0f);
        glViewport(0, 0, 4, 4);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        MGLset(NULL, MGL_TEST_FAIL_FN_VARIANTS, fail);
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, 1.0f);
        glViewport(4, 0, 4, 4);
        for (int i = 0; i < 3; i++)
            glDrawArrays(GL_TRIANGLES, 0, 6);
        glViewport(8, 0, 4, 4);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glFlush();
        glDrawArrays(GL_TRIANGLES, 0, 6);
        MGLset(NULL, MGL_TEST_FAIL_FN_VARIANTS, 0);

        // the bias gone, the plain form draws
        glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, 0.0f);
        glViewport(12, 0, 4, 4);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        all = mgl_read_rgba8(&t);
        for (int col = 0; col < 4 && all; col++)
        {
            bool drawn;

            mgl_pixel_at(all, &t, col * 4 + 2, 2, c);
            drawn = c[3] != 0;
            if (col == 0 || col == 3)
                CHECK_MSG(drawn && abs(c[0] - 100) <= 2, "failure mode %d, column %d: %d,%d,%d,%d, want the plain draw",
                          fail, col, c[0], c[1], c[2], c[3]);
            else
                CHECK_MSG(!drawn, "failure mode %d, column %d drawn (%d,%d,%d,%d), want it left out", fail, col,
                          c[0], c[1], c[2], c[3]);
        }
        free(all);
        glUseProgram(0);
        glDeleteProgram(prog);
    }

    glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_LOD_BIAS, 0.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/*
 * test_multisample.c
 * Copyright (C) The MooGL Project
 *
 * Multisample rasterisation: storage, the sample count GL reports, resolving
 * through glBlitFramebuffer, and the shader-side sample variables.
 *
 * The thing worth pinning here is that a driver which quietly renders single
 * sampled reports exactly the same GL_SAMPLES. Only the resolved edge tells
 * the two apart.
 */

#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"
#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <string.h>

static const char *VS =
    "#version 420\n"
    "layout(location = 0) in vec2 p;\n"
    "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";

static GLuint buildFor(const char *fs_src)
{
    char log[1024];

    return mgl_build_program(VS, fs_src, log, sizeof log);
}

// A multisampled colour target of `samples` samples, left bound.
static GLuint msTarget(GLsizei samples, GLuint *tex_out)
{
    GLuint tex = 0, fbo = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex);
    glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, samples, GL_RGBA8, 64, 64, GL_TRUE);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D_MULTISAMPLE, tex, 0);

    if (tex_out)
        *tex_out = tex;

    return fbo;
}

/* ---------- the sample count GL reports ---------- */

GPU_TEST(multisample, samples_and_sample_buffers)
{
    MGLTestTarget single;
    GLint n = -1, bufs = -1;
    GLuint ms;

    if (!mgl_target_create(&single, 64, 64, GL_RGBA8, 0))
    {
        CHECK(0);
        return;
    }

    mgl_target_bind(&single);
    glGetIntegerv(GL_SAMPLES, &n);
    glGetIntegerv(GL_SAMPLE_BUFFERS, &bufs);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(n, 0);
    CHECK_EQ_INT(bufs, 0);

    msTarget(4, &ms);
    glGetIntegerv(GL_SAMPLES, &n);
    glGetIntegerv(GL_SAMPLE_BUFFERS, &bufs);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(n, 4);
    CHECK_EQ_INT(bufs, 1);

    mgl_target_destroy(&single);
}

/* ---------- rasterising, resolved through a blit ---------- */

GPU_TEST(multisample, edge_resolves_to_partial_coverage)
{
    static const GLfloat tri[6] = { -1,-1, 1,-1, -1,1 };
    MGLTestTarget resolved;
    GLuint msfbo, ms, prog, vao, vbo;
    unsigned char *px;
    int partial = 0, inside = 0, outside = 0;

    prog = buildFor("#version 420\nout vec4 o;\nvoid main(){ o = vec4(0,1,0,1); }\n");
    CHECK(prog != 0);

    if (!prog || !mgl_target_create(&resolved, 64, 64, GL_RGBA8, 0))
    {
        CHECK(0);
        return;
    }

    msfbo = msTarget(4, &ms);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);

    glUseProgram(prog);
    glViewport(0, 0, 64, 64);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, msfbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resolved.fbo);
    glBlitFramebuffer(0, 0, 64, 64, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, resolved.fbo);
    px = mgl_read_rgba8(&resolved);

    if (px)
    {
        unsigned char c[4];

        for (int i = 0; i < 64 * 64; i++)
            if (px[i * 4 + 1] > 20 && px[i * 4 + 1] < 235)
                partial++;

        mgl_pixel_at(px, &resolved, 2, 2, c);
        inside = c[1];
        mgl_pixel_at(px, &resolved, 61, 61, c);
        outside = c[1];
        free(px);
    }

    // the hypotenuse crosses 64 pixels; anything single sampled gives none
    CHECK_MSG(partial > 8, "resolved edge had %d partly covered pixels", partial);
    CHECK_EQ_INT(inside, 255);
    CHECK_EQ_INT(outside, 0);

    glUseProgram(0);
    mgl_target_destroy(&resolved);
}

// Drawing into a 4x target, then a 1x one, then the 4x one again: each pass
// gets the pipeline of its own sample count.
GPU_TEST(multisample, alternating_a_4x_and_a_1x_target_keeps_each_right)
{
    static const GLfloat tri[6] = { -1,-1, 1,-1, -1,1 };
    MGLTestTarget resolved, one;
    GLuint msfbo, ms, prog, vao, vbo;
    unsigned char *px;
    int partial = 0, inside = 0, outside = 0, one_partial = 0, one_inside = 0, one_outside = 0;

    prog = buildFor("#version 420\nout vec4 o;\nvoid main(){ o = vec4(0,1,0,1); }\n");
    CHECK(prog != 0);

    if (!prog || !mgl_target_create(&resolved, 64, 64, GL_RGBA8, 0) || !mgl_target_create(&one, 64, 64, GL_RGBA8, 0))
    {
        CHECK(0);
        return;
    }

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glUseProgram(prog);
    glViewport(0, 0, 64, 64);
    glClearColor(0, 0, 0, 1);

    msfbo = msTarget(4, &ms);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    mgl_target_bind(&one);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    glBindFramebuffer(GL_FRAMEBUFFER, msfbo);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, msfbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resolved.fbo);
    glBlitFramebuffer(0, 0, 64, 64, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, resolved.fbo);
    px = mgl_read_rgba8(&resolved);
    if (px)
    {
        unsigned char c[4];

        for (int i = 0; i < 64 * 64; i++)
            if (px[i * 4 + 1] > 20 && px[i * 4 + 1] < 235)
                partial++;
        mgl_pixel_at(px, &resolved, 2, 2, c);
        inside = c[1];
        mgl_pixel_at(px, &resolved, 61, 61, c);
        outside = c[1];
        free(px);
    }

    px = mgl_read_rgba8(&one);
    if (px)
    {
        unsigned char c[4];

        for (int i = 0; i < 64 * 64; i++)
            if (px[i * 4 + 1] > 20 && px[i * 4 + 1] < 235)
                one_partial++;
        mgl_pixel_at(px, &one, 2, 2, c);
        one_inside = c[1];
        mgl_pixel_at(px, &one, 61, 61, c);
        one_outside = c[1];
        free(px);
    }

    CHECK_MSG(partial > 8, "4x: resolved edge had %d partly covered pixels", partial);
    CHECK_EQ_INT(inside, 255);
    CHECK_EQ_INT(outside, 0);
    CHECK_MSG(one_partial == 0, "1x: %d partly covered pixels", one_partial);
    CHECK_EQ_INT(one_inside, 255);
    CHECK_EQ_INT(one_outside, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &msfbo);
    glDeleteTextures(1, &ms);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    glUseProgram(0);
    mgl_target_destroy(&resolved);
    mgl_target_destroy(&one);
}

// A 4x target: draw 1 over all of it, a glFlush, one change, draw 2 over the
// right half; returns the resolved left and right pixels
static int msPassPair(const char *fs, void (*change)(void), float r1, float g1, float b1, float a1,
                      float r2, float g2, float b2, float a2, unsigned char left[4], unsigned char right[4])
{
    static const GLfloat quad[12] = { -1,-1, 1,-1, 1,1, -1,-1, 1,1, -1,1 };
    MGLTestTarget resolved;
    GLuint msfbo, ms, prog, vao, vbo;
    GLint loc;
    unsigned char *px;

    memset(left, 0, 4);
    memset(right, 0, 4);
    prog = buildFor(fs);
    CHECK(prog != 0);
    if (!prog || !mgl_target_create(&resolved, 64, 64, GL_RGBA8, 0))
        return 0;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glUseProgram(prog);
    loc = glGetUniformLocation(prog, "c");

    msfbo = msTarget(4, &ms);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, 64, 64);
    glUniform4f(loc, r1, g1, b1, a1);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFlush();
    change();
    glViewport(32, 0, 32, 64);
    glUniform4f(loc, r2, g2, b2, a2);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glViewport(0, 0, 64, 64);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, msfbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resolved.fbo);
    glBlitFramebuffer(0, 0, 64, 64, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, resolved.fbo);
    px = mgl_read_rgba8(&resolved);
    if (px)
    {
        mgl_pixel_at(px, &resolved, 16, 32, left);
        mgl_pixel_at(px, &resolved, 48, 32, right);
        free(px);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &msfbo);
    glDeleteTextures(1, &ms);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glUseProgram(0);
    glDeleteProgram(prog);
    mgl_target_destroy(&resolved);
    return 1;
}

static const char *FS_UNIFORM_COLOUR =
    "#version 420\nuniform vec4 c;\nout vec4 o;\nvoid main(){ o = c; }\n";

// red where the sample sits right of the pixel's centre: run once per pixel
// at the centre that is never, run per sample half the samples are
static const char *FS_SAMPLE_SIDE =
    "#version 420\nuniform vec4 c;\nout vec4 o;\n"
    "void main(){ o = vec4(fract(gl_FragCoord.x) > 0.5 ? 1.0 : 0.0, c.g, 0.0, 1.0); }\n";

static void enableAlphaToCoverage(void) { glEnable(GL_SAMPLE_ALPHA_TO_COVERAGE); }
static void enableAlphaToOne(void) { glEnable(GL_SAMPLE_ALPHA_TO_ONE); }
static void enableSampleShading(void) { glEnable(GL_SAMPLE_SHADING); }
static void fullSampleShading(void) { glMinSampleShading(1.0f); }

GPU_TEST(multisample, alpha_to_coverage_enabled_after_a_new_pass_applies)
{
    unsigned char l[4], r[4];

    if (!msPassPair(FS_UNIFORM_COLOUR, enableAlphaToCoverage, 0, 1, 0, 0.5f, 1, 0, 0, 0.5f, l, r))
        return;
    glDisable(GL_SAMPLE_ALPHA_TO_COVERAGE);
    CHECK_MSG(l[1] == 255 && l[0] == 0, "left %d,%d,%d, want full green", l[0], l[1], l[2]);
    CHECK_MSG(r[0] > 20 && r[0] < 235, "right %d,%d,%d, want partly covered red", r[0], r[1], r[2]);
}

GPU_TEST(multisample, alpha_to_one_enabled_after_a_new_pass_applies)
{
    unsigned char l[4], r[4];

    if (!msPassPair(FS_UNIFORM_COLOUR, enableAlphaToOne, 0, 1, 0, 0.5f, 1, 0, 0, 0.5f, l, r))
        return;
    glDisable(GL_SAMPLE_ALPHA_TO_ONE);
    CHECK_MSG(l[1] == 255 && abs(l[3] - 128) <= 2, "left %d,%d,%d,%d, want green with alpha 128",
              l[0], l[1], l[2], l[3]);
    CHECK_MSG(r[0] == 255 && r[3] == 255, "right %d,%d,%d,%d, want red with alpha 255", r[0], r[1], r[2], r[3]);
}

GPU_TEST(multisample, sample_shading_enabled_after_a_new_pass_shades_each_sample)
{
    unsigned char l[4], r[4];

    glMinSampleShading(1.0f);
    if (!msPassPair(FS_SAMPLE_SIDE, enableSampleShading, 0, 0, 0, 1, 0, 0, 0, 1, l, r))
        return;
    glDisable(GL_SAMPLE_SHADING);
    glMinSampleShading(0.0f);
    CHECK_MSG(l[0] == 0, "left %d,%d,%d, want no red (shaded at the centre)", l[0], l[1], l[2]);
    CHECK_MSG(r[0] > 20 && r[0] < 235, "right %d,%d,%d, want some red (shaded per sample)", r[0], r[1], r[2]);
}

GPU_TEST(multisample, min_sample_shading_raised_after_a_new_pass_shades_each_sample)
{
    unsigned char l[4], r[4];

    glEnable(GL_SAMPLE_SHADING);
    glMinSampleShading(0.0f);
    if (!msPassPair(FS_SAMPLE_SIDE, fullSampleShading, 0, 0, 0, 1, 0, 0, 0, 1, l, r))
        return;
    glDisable(GL_SAMPLE_SHADING);
    glMinSampleShading(0.0f);
    CHECK_MSG(l[0] == 0, "left %d,%d,%d, want no red (shaded at the centre)", l[0], l[1], l[2]);
    CHECK_MSG(r[0] > 20 && r[0] < 235, "right %d,%d,%d, want some red (shaded per sample)", r[0], r[1], r[2]);
}

/* ---------- gl_NumSamples ---------- */

// glslang drops gl_NumSamples when it targets SPIR-V, so MGL rewrites it into
// a uniform and writes the framebuffer's sample count into it at draw time.
GPU_TEST(multisample, gl_num_samples_reports_the_framebuffer)
{
    static const GLfloat quad[12] = { -1,-1, 1,-1, -1,1,  1,-1, 1,1, -1,1 };
    GLuint prog, vao, vbo, msfbo, ms;
    MGLTestTarget single, resolved;
    unsigned char c[4];
    unsigned char *px;

    prog = buildFor("#version 420\nout vec4 o;\n"
                    "void main(){ o = vec4(float(gl_NumSamples) / 8.0, 0, 0, 1); }\n");

    CHECK_MSG(prog != 0, "gl_NumSamples did not build");

    if (!prog)
        return;

    if (!mgl_target_create(&single, 64, 64, GL_RGBA8, 0) ||
        !mgl_target_create(&resolved, 64, 64, GL_RGBA8, 0))
    {
        CHECK(0);
        return;
    }

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glUseProgram(prog);
    glViewport(0, 0, 64, 64);

    // one sample: GL_SAMPLES reads 0, but gl_NumSamples is 1
    mgl_target_bind(&single);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    px = mgl_read_rgba8(&single);

    if (px)
    {
        mgl_pixel_at(px, &single, 32, 32, c);
        CHECK_EQ_INT(c[0], 32);
        free(px);
    }

    // four samples
    msfbo = msTarget(4, &ms);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, msfbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, resolved.fbo);
    glBlitFramebuffer(0, 0, 64, 64, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, resolved.fbo);
    px = mgl_read_rgba8(&resolved);

    if (px)
    {
        mgl_pixel_at(px, &resolved, 32, 32, c);
        CHECK_EQ_INT(c[0], 128);
        free(px);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    mgl_target_destroy(&single);
    mgl_target_destroy(&resolved);
}

/* ---------- gl_SampleMask ---------- */

// Writing zero into gl_SampleMask discards the fragment. If it does nothing,
// the quad below covers the target and the clear colour is gone.
/* gl_SampleMask picks samples, and on a target that has only one it does not
   apply at all: GL skips the multisample fragment operations when there is no
   multisample buffer, so a shader that masks every bit off still draws. This
   test used to assert the opposite, on a single-sampled target, which is what
   Metal does by itself and what the CTS says GL must not do. */
GPU_TEST(multisample, sample_mask_applies_only_when_multisampled)
{
    static const GLfloat quad[12] = { -1,-1, 1,-1, -1,1,  1,-1, 1,1, -1,1 };
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    unsigned char c[4], *px;
    GLint loc;

    prog = buildFor("#version 420\nout vec4 o;uniform int mask;\n"
                    "void main(){ for (int i = 0; i < (gl_NumSamples + 31) / 32; ++i)\n"
                    "  gl_SampleMask[i] = mask & gl_SampleMaskIn[i];\n"
                    "  o = vec4(1,0,0,1); }\n");

    CHECK_MSG(prog != 0, "gl_SampleMask did not build");

    if (!prog || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
    {
        CHECK(0);
        return;
    }

    mgl_target_bind(&t);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glUseProgram(prog);
    glViewport(0, 0, 64, 64);
    loc = glGetUniformLocation(prog, "mask");

    /* one sample: the mask is not consulted, so this draws even at zero */
    glUniform1i(loc, 0);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    px = mgl_read_rgba8(&t);

    if (px)
    {
        mgl_pixel_at(px, &t, 32, 32, c);
        CHECK_MSG(c[0] == 255,
                  "a single-sampled target ignores gl_SampleMask, centre is %u,%u,%u", c[0], c[1], c[2]);
        free(px);
    }

    glUniform1i(loc, ~0);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    px = mgl_read_rgba8(&t);

    if (px)
    {
        mgl_pixel_at(px, &t, 32, 32, c);
        CHECK_MSG(c[0] == 255, "mask ~0 should have drawn, centre is %u,%u,%u", c[0], c[1], c[2]);
        free(px);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    mgl_target_destroy(&t);

    /* and where there are several samples it does pick them: that is
       sample_mask_picks_the_samples_it_names, below */
}

/* ---------- the other sample variables at least build ---------- */

GPU_TEST(multisample, sample_variables_build)
{
    static const struct { const char *name, *src; } cases[] = {
        { "gl_SampleID",
          "#version 420\nout vec4 o;void main(){o=vec4(float(gl_SampleID));}\n" },
        { "gl_SamplePosition",
          "#version 420\nout vec4 o;void main(){o=vec4(gl_SamplePosition,0,1);}\n" },
        { "gl_SampleMaskIn",
          "#version 420\nout vec4 o;void main(){o=vec4(float(gl_SampleMaskIn[0]));}\n" },
        { "interpolateAtSample",
          "#version 420\nin vec2 uv;out vec4 o;void main(){o=vec4(interpolateAtSample(uv,0),0,1);}\n" },
        { "interpolateAtOffset",
          "#version 420\nin vec2 uv;out vec4 o;void main(){o=vec4(interpolateAtOffset(uv,vec2(0.1)),0,1);}\n" },
        { "interpolateAtCentroid",
          "#version 420\nin vec2 uv;out vec4 o;void main(){o=vec4(interpolateAtCentroid(uv),0,1);}\n" },
        { "sample in",
          "#version 420\nsample in vec2 uv;out vec4 o;void main(){o=vec4(uv,0,1);}\n" },
        { "sampler2DMS",
          "#version 420\nuniform sampler2DMS s;out vec4 o;void main(){o=texelFetch(s,ivec2(0),0);}\n" },
    };
    static const char *vs_uv =
        "#version 420\nlayout(location=0) in vec2 p;out vec2 uv;\n"
        "void main(){uv=p;gl_Position=vec4(p,0,1);}\n";

    for (unsigned i = 0; i < sizeof cases / sizeof *cases; i++)
    {
        char log[1024] = { 0 };
        GLuint p = mgl_build_program(vs_uv, cases[i].src, log, sizeof log);

        CHECK_MSG(p != 0, "%s did not link: %s", cases[i].name, log);

        if (p)
            glDeleteProgram(p);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

/* ---------- glSampleCoverage keeps its fraction ---------- */

GPU_TEST(multisample, sample_coverage_value_is_a_fraction)
{
    GLfloat v = -1.0f;
    GLboolean invert = GL_FALSE;

    glSampleCoverage(0.25f, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetFloatv(GL_SAMPLE_COVERAGE_VALUE, &v);
    glGetBooleanv(GL_SAMPLE_COVERAGE_INVERT, &invert);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_MSG(v > 0.24f && v < 0.26f, "GL_SAMPLE_COVERAGE_VALUE reads %f, set 0.25", v);
    CHECK_EQ_INT(invert, GL_TRUE);

    glSampleCoverage(1.0f, GL_FALSE);
}

/* ---------- what each sample actually holds ---------- */

/* sample_mask_discards only looks at the resolved picture, where "some samples
   were killed" and "all of them were" can look alike. This reads the samples
   one at a time, which is what the CTS does and what tells them apart.

   Returns a bitmask of the samples that came back red, or -1 if the shaders
   would not build. */
#define USE_CLEAR_BUFFER 1

static int redSamplesUnderMask2(GLsizei samples, GLint mask, int use_cts_setup, int clear_with_buffer)
{
    static const GLfloat quad[12] = { -1,-1, 1,-1, -1,1,  1,-1, 1,1, -1,1 };
    GLuint ms_fbo, ms_tex = 0, prog, resolve, vao = 0, vbo = 0;
    MGLTestTarget wide;
    unsigned char *px;
    char log[1024];
    int found = 0;

    prog = buildFor("#version 420\n"
                    "out vec4 o; uniform int mask;\n"
                    "void main() {\n"
                    "  for (int i = 0; i < (gl_NumSamples + 31) / 32; ++i)\n"
                    "    gl_SampleMask[i] = mask & gl_SampleMaskIn[i];\n"
                    "  o = vec4(1, 0, 0, 1);\n"
                    "}\n");

    /* one column per sample, so sample s of pixel x lands at x * samples + s */
    resolve = mgl_build_program(VS,
                    "#version 420\n"
                    "uniform sampler2DMS tex; uniform int samples;\n"
                    "layout(location = 0) out vec4 o;\n"
                    "void main() {\n"
                    "  ivec2 c = ivec2(int(gl_FragCoord.x) / samples, int(gl_FragCoord.y));\n"
                    "  o = texelFetch(tex, c, int(gl_FragCoord.x) % samples);\n"
                    "}\n", log, sizeof log);

    if (!prog || !resolve)
        return -1;

    if (use_cts_setup)
    {
        glGenTextures(1, &ms_tex);
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, ms_tex);
        glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, samples, GL_RGBA8, 64, 64, GL_FALSE);
        glGenFramebuffers(1, &ms_fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, ms_fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                               GL_TEXTURE_2D_MULTISAMPLE, ms_tex, 0);
    }
    else
        ms_fbo = msTarget(samples, &ms_tex);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        return -1;

    vao = mgl_fullscreen_quad(&vbo);
    (void)quad;

    glViewport(0, 0, 64, 64);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "mask"), mask);
    if (clear_with_buffer)
    {
        GLfloat green[4] = { 0.0f, 1.0f, 0.0f, 1.0f };
        glClearBufferfv(GL_COLOR, 0, green);
    }
    else
    {
        glClearColor(0, 1, 0, 1);      /* green is "this sample was not drawn" */
        glClear(GL_COLOR_BUFFER_BIT);
    }
    glDrawArrays(GL_TRIANGLES, 0, 6);

    /* read the samples out side by side */
    if (!mgl_target_create(&wide, 64 * samples, 64, GL_RGBA8, 0))
        return -1;

    mgl_target_bind(&wide);
    glViewport(0, 0, 64 * samples, 64);
    glUseProgram(resolve);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, ms_tex);
    glUniform1i(glGetUniformLocation(resolve, "tex"), 0);
    glUniform1i(glGetUniformLocation(resolve, "samples"), samples);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    px = mgl_read_rgba8(&wide);

    if (px)
    {
        for (GLsizei s = 0; s < samples; s++)
        {
            unsigned char c[4];

            mgl_pixel_at(px, &wide, 32 * samples + s, 32, c);

            if (c[0] > 200 && c[1] < 60)
                found |= 1 << s;
        }

        free(px);
    }

    glUseProgram(0);
    glBindVertexArray(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&wide);
    glDeleteFramebuffers(1, &ms_fbo);
    glDeleteTextures(1, &ms_tex);
    glDeleteProgram(prog);
    glDeleteProgram(resolve);

    return found;
}

static int redSamplesUnderMask(GLsizei samples, GLint mask)
{
    return redSamplesUnderMask2(samples, mask, 0, 0);
}

/* glClearBuffer* records its request on the attachment, not in the state-wide
   mask glClear uses. Nothing consumed that, so a program that only ever called
   glClearBufferfv drew onto whatever the texture happened to hold. It reads as
   a sample-mask bug, because the samples the mask spares are the ones left
   showing the uncleared memory. */
GPU_TEST(multisample, clear_buffer_fv_clears_every_sample)
{
    /* with nothing drawn, every sample has to be the colour asked for */
    CHECK_EQ_INT(redSamplesUnderMask2(4, 0x0, 0, USE_CLEAR_BUFFER), 0x0);

    /* and the mask still picks out samples over a cleared target */
    CHECK_EQ_INT(redSamplesUnderMask2(4, 0x5, 0, USE_CLEAR_BUFFER), 0x5);

    /* the immutable multisample storage the CTS uses behaves the same */
    CHECK_EQ_INT(redSamplesUnderMask2(4, 0x5, 1, USE_CLEAR_BUFFER), 0x5);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

GPU_TEST(multisample, sample_mask_picks_the_samples_it_names)
{
    int got;

    /* every sample, then none of them */
    got = redSamplesUnderMask(4, 0xf);
    if (got < 0) { CHECK_MSG(0, "sample mask shaders would not build"); return; }
    CHECK_EQ_INT(got, 0xf);

    CHECK_EQ_INT(redSamplesUnderMask(4, 0x0), 0x0);

    /* and the ones in between: the mask names samples, one bit each */
    CHECK_EQ_INT(redSamplesUnderMask(4, 0x1), 0x1);
    CHECK_EQ_INT(redSamplesUnderMask(4, 0x8), 0x8);
    CHECK_EQ_INT(redSamplesUnderMask(4, 0x5), 0x5);

    /* a bit past the sample count names nothing */
    CHECK_EQ_INT(redSamplesUnderMask(2, 0x4), 0x0);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

/* gl_SamplePosition and the GL_SAMPLE_POSITION query have to agree. The query
   used to answer 0.5, 0.5 for every sample whatever the count was. */
GPU_TEST(multisample, sample_positions_match_the_query)
{
    GLuint ms_fbo, ms_tex = 0, prog, resolve, vao, vbo;
    MGLTestTarget wide;
    unsigned char *px;
    char log[1024];
    const GLsizei samples = 4;

    prog = buildFor("#version 420\n"
                    "out vec4 o;\n"
                    "void main() { o = vec4(gl_SamplePosition, 0, 1); }\n");
    resolve = mgl_build_program(VS,
                    "#version 420\n"
                    "uniform sampler2DMS tex; uniform int samples;\n"
                    "layout(location = 0) out vec4 o;\n"
                    "void main() {\n"
                    "  ivec2 c = ivec2(int(gl_FragCoord.x) / samples, int(gl_FragCoord.y));\n"
                    "  o = texelFetch(tex, c, int(gl_FragCoord.x) % samples);\n"
                    "}\n", log, sizeof log);

    if (!prog || !resolve) { CHECK(0); return; }

    ms_fbo = msTarget(samples, &ms_tex);
    vao = mgl_fullscreen_quad(&vbo);
    glViewport(0, 0, 64, 64);
    glUseProgram(prog);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    if (!mgl_target_create(&wide, 64 * samples, 64, GL_RGBA8, 0)) { CHECK(0); return; }

    mgl_target_bind(&wide);
    glViewport(0, 0, 64 * samples, 64);
    glUseProgram(resolve);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, ms_tex);
    glUniform1i(glGetUniformLocation(resolve, "tex"), 0);
    glUniform1i(glGetUniformLocation(resolve, "samples"), samples);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    px = mgl_read_rgba8(&wide);

    if (px)
    {
        for (GLsizei s = 0; s < samples; s++)
        {
            unsigned char c[4];
            GLfloat q[2] = { -1.0f, -1.0f };

            mgl_pixel_at(px, &wide, 32 * samples + s, 32, c);
            glBindFramebuffer(GL_FRAMEBUFFER, ms_fbo);
            glGetMultisamplefv(GL_SAMPLE_POSITION, (GLuint)s, q);

            /* the shader value came back through an 8-bit target */
            CHECK_MSG(fabsf(c[0] / 255.0f - q[0]) < 0.01f && fabsf(c[1] / 255.0f - q[1]) < 0.01f,
                      "sample %d: shader (%.3f, %.3f) but the query says (%.3f, %.3f)",
                      (int)s, c[0] / 255.0, c[1] / 255.0, q[0], q[1]);
        }
        free(px);
    }

    /* every sample sits somewhere different */
    {
        GLfloat a[2] = {0,0}, b[2] = {0,0};

        glBindFramebuffer(GL_FRAMEBUFFER, ms_fbo);
        glGetMultisamplefv(GL_SAMPLE_POSITION, 0, a);
        glGetMultisamplefv(GL_SAMPLE_POSITION, 1, b);
        CHECK(a[0] != b[0] || a[1] != b[1]);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&wide);
    glDeleteFramebuffers(1, &ms_fbo);
    glDeleteTextures(1, &ms_tex);
    glDeleteProgram(prog);
    glDeleteProgram(resolve);
}

/* interpolateAtOffset(v, gl_SamplePosition - 0.5) has to land on the sample,
   so it must equal what a sample-qualified varying already holds. SPIRV-Cross
   shifts the offset by half a pixel because Metal measures from the corner and
   GL from the centre, and upstream takes off another 1/16 for Intel, which on
   this hardware misses the sample by exactly that much. */
GPU_TEST(multisample, interpolate_at_offset_lands_on_the_sample)
{
    static const GLfloat quad[16] = {
        -1,-1, 0,0,   1,-1, 1,0,   -1,1, 0,1,   1,1, 1,1
    };
    GLuint ms_fbo, ms_tex = 0, prog, resolve, vao, vbo;
    MGLTestTarget wide;
    unsigned char *px;
    char log[1024];
    const GLsizei samples = 4;

    /* green says the two agree at this sample */
    prog = mgl_build_program(
        "#version 420\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in vec2 uv;\n"
        "out vec4 v_base;\n"
        "sample out vec4 v_sample;\n"
        "void main() { v_base = vec4(uv, 0, 1); v_sample = vec4(uv, 0, 1);\n"
        "              gl_Position = vec4(p, 0, 1); }\n",
        "#version 420\n"
        "in vec4 v_base;\n"
        "sample in vec4 v_sample;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() {\n"
        "  vec4 at = interpolateAtOffset(v_base, gl_SamplePosition - 0.5);\n"
        "  bool same = all(lessThan(abs(at.xy - v_sample.xy), vec2(0.002)));\n"
        "  o = same ? vec4(0,1,0,1) : vec4(1,0,0,1);\n"
        "}\n", log, sizeof log);

    resolve = mgl_build_program(VS,
        "#version 420\n"
        "uniform sampler2DMS tex; uniform int samples;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() {\n"
        "  ivec2 c = ivec2(int(gl_FragCoord.x) / samples, int(gl_FragCoord.y));\n"
        "  o = texelFetch(tex, c, int(gl_FragCoord.x) % samples);\n"
        "}\n", log, sizeof log);

    CHECK_MSG(prog != 0 && resolve != 0, "interpolateAtOffset shaders would not build: %s", log);

    if (!prog || !resolve)
        return;

    ms_fbo = msTarget(samples, &ms_tex);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), 0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat),
                          (const void *)(2 * sizeof(GLfloat)));
    glEnableVertexAttribArray(1);

    glViewport(0, 0, 64, 64);
    glUseProgram(prog);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    if (!mgl_target_create(&wide, 64 * samples, 64, GL_RGBA8, 0)) { CHECK(0); return; }

    mgl_target_bind(&wide);
    glViewport(0, 0, 64 * samples, 64);
    glUseProgram(resolve);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, ms_tex);
    glUniform1i(glGetUniformLocation(resolve, "tex"), 0);
    glUniform1i(glGetUniformLocation(resolve, "samples"), samples);
    /* the same four-vertex strip: this VAO holds four, not six */
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);

    px = mgl_read_rgba8(&wide);

    if (px)
    {
        for (GLsizei s = 0; s < samples; s++)
        {
            unsigned char c[4];

            mgl_pixel_at(px, &wide, 32 * samples + s, 32, c);
            CHECK_MSG(c[1] > 200 && c[0] < 60,
                      "sample %d: interpolateAtOffset missed it, got %u,%u,%u",
                      (int)s, c[0], c[1], c[2]);
        }
        free(px);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glBindVertexArray(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&wide);
    glDeleteFramebuffers(1, &ms_fbo);
    glDeleteTextures(1, &ms_tex);
    glDeleteProgram(prog);
    glDeleteProgram(resolve);
}

// With GL_SAMPLE_SHADING the fragment shader runs for each sample and reads
// its inputs there, so a steep gradient gives every sample its own value.
// kind 0 draws with a vertex and fragment stage, 1 with a vertex stage that
// writes a cull distance, 2 with a geometry stage between them.
static int distinctSamples(int shading, int kind)
{
    static const char *VSS[2] = {
        "#version 450 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "out float v;\n"
        "void main() { v = pos.x * 0.7 + pos.y * 0.31; gl_Position = vec4(pos, 0.0, 1.0); }\n",
        "#version 450 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "out float v;\n"
        "out float gl_CullDistance[1];\n"
        "void main() { v = pos.x * 0.7 + pos.y * 0.31; gl_CullDistance[0] = 1.0; gl_Position = vec4(pos, 0.0, 1.0); }\n",
    };
    static const char *GS =
        "#version 450 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "in float v[];\n"
        "out float gv;\n"
        "void main() { for (int i = 0; i < 3; i++) { gv = v[i]; gl_Position = gl_in[i].gl_Position; EmitVertex(); } }\n";
    static const char *GFS =
        "#version 450 core\n"
        "in float gv;\n"
        "out vec4 c;\n"
        "void main() { c = vec4(fract(gv), 0.0, 0.0, 1.0); }\n";
    const char *VS = VSS[kind == 1];
    static const char *FS =
        "#version 450 core\n"
        "in float v;\n"
        "out vec4 c;\n"
        "void main() { c = vec4(fract(v), 0.0, 0.0, 1.0); }\n";
    static const char *CS =
        "#version 450 core\n"
        "layout(local_size_x = 1) in;\n"
        "uniform sampler2DMS t;\n"
        "layout(std430, binding = 0) buffer Out { float got[4]; };\n"
        "void main() { for (int s = 0; s < 4; s++) got[s] = texelFetch(t, ivec2(2, 2), s).r; }\n";
    GLuint tex, fbo, vbo, vao, prog, cprog, ssbo;
    GLfloat got[4] = { -1, -1, -1, -1 };
    char log[1024];
    int distinct = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex);
    glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA32F, 4, 4, GL_TRUE);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, tex, 0);
    glViewport(0, 0, 4, 4);

    if (kind == 2)
    {
        const char *src[3] = { VS, GS, GFS };
        const GLenum type[3] = { GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER };
        GLint ok = 0;

        prog = glCreateProgram();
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
        if (!ok)
        {
            glDeleteProgram(prog);
            prog = 0;
        }
    }
    else
        prog = mgl_build_program(VS, FS, log, sizeof log);
    cprog = mgl_build_compute_program(CS, log, sizeof log);
    if (!prog || !cprog)
        return -1;

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glMinSampleShading(1.0f);
    if (shading)
        glEnable(GL_SAMPLE_SHADING);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_SAMPLE_SHADING);
    glMinSampleShading(0.0f);

    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof got, got, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
    glUseProgram(cprog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex);
    glUniform1i(glGetUniformLocation(cprog, "t"), 0);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);

    for (int i = 0; i < 4; i++)
    {
        int seen = 0;
        for (int j = 0; j < i; j++)
            if (got[j] == got[i])
                seen = 1;
        distinct += !seen;
    }

    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteBuffers(1, &ssbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    glDeleteProgram(cprog);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    return distinct;
}

GPU_TEST(multisample, sample_shading_gives_each_sample_its_own_value)
{
    int off = distinctSamples(0, 0);
    int on = distinctSamples(1, 0);

    CHECK_MSG(off == 1, "without sample shading %d distinct values in a pixel, want 1", off);
    CHECK_MSG(on == 4, "with sample shading %d distinct values in a pixel, want 4", on);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// The same through the paths that put a geometry stage in front of the
// fragment one: a vertex stage writing cull distances, and a geometry shader.
GPU_TEST(multisample, sample_shading_reaches_culling_and_geometry_programs)
{
    static const char *what[3] = { "", "a culling program", "a geometry program" };

    for (int kind = 1; kind < 3; kind++)
    {
        int off = distinctSamples(0, kind);
        int on = distinctSamples(1, kind);

        CHECK_MSG(off == 1, "%s without sample shading: %d distinct values in a pixel, want 1", what[kind], off);
        CHECK_MSG(on == 4, "%s with sample shading: %d distinct values in a pixel, want 4", what[kind], on);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// GL 4.6 9.4.2: textures agree on fixed sample locations, and beside a
// renderbuffer every texture has them
GPU_TEST(multisample, fixed_sample_locations_must_agree)
{
    GLuint tex[2], rbo, fbo;
    GLint fixed = -1;

    glGenTextures(2, tex);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex[0]);
    glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 8, 8, GL_FALSE);
    glGetTexLevelParameteriv(GL_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_FIXED_SAMPLE_LOCATIONS, &fixed);
    CHECK_EQ_INT(fixed, GL_FALSE);

    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex[1]);
    glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 8, 8, GL_TRUE);
    glGetTexLevelParameteriv(GL_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_FIXED_SAMPLE_LOCATIONS, &fixed);
    CHECK_EQ_INT(fixed, GL_TRUE);

    glGenRenderbuffers(1, &rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, rbo);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_RGBA8, 8, 8);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, tex[0], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D_MULTISAMPLE, tex[1], 0);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE);

    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D_MULTISAMPLE, 0, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_RENDERBUFFER, rbo);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_INCOMPLETE_MULTISAMPLE);

    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, tex[1], 0);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteRenderbuffers(1, &rbo);
    glDeleteTextures(2, tex);
    mgl_drain_errors();
}

GPU_TEST(multisample, sample_state_queries)
{
    MGLTestTarget t;
    GLboolean on = GL_TRUE;
    GLint mask = 0;
    GLfloat pos[2];
    GLuint tex;

    mgl_drain_errors();
    glGetBooleanv(GL_SAMPLE_MASK, &on);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(on, GL_FALSE);

    glSampleMaski(0, 0xFFFFFFFFu);
    glGetIntegeri_v(GL_SAMPLE_MASK_VALUE, 0, &mask);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(mask, -1);
    glGetIntegeri_v(GL_SAMPLE_MASK_VALUE, 1, &mask);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    // GL_SAMPLES is 0 here, so there is no sample 0 to ask about
    if (mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
    {
        mgl_target_bind(&t);
        glGetMultisamplefv(GL_SAMPLE_POSITION, 0, pos);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
        mgl_target_destroy(&t);
    }

    // the 2D call does not take the array target
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, tex);
    glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, 4, GL_RGBA8, 8, 8, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);
    glDeleteTextures(1, &tex);
    glSampleMaski(0, 0xFFFFFFFFu);
}

GPU_TEST(multisample, sample_coverage_limits_the_samples)
{
    GLuint ms_tex, ms_fbo, prog, vao, vbo, rbo, fbo;
    unsigned char px[4];

    prog = buildFor("#version 420\nout vec4 o;\nvoid main() { o = vec4(1, 0, 0, 1); }\n");
    CHECK(prog != 0);
    if (!prog)
        return;

    ms_fbo = msTarget(4, &ms_tex);
    vao = mgl_fullscreen_quad(&vbo);
    glViewport(0, 0, 64, 64);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);

    // no samples at all, then half of them
    glEnable(GL_SAMPLE_COVERAGE);
    glSampleCoverage(0.0f, GL_FALSE);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glGenRenderbuffers(1, &rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, rbo);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 64, 64);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbo);
    glBlitFramebuffer(0, 0, 64, 64, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    glReadPixels(32, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[0] < 10, "coverage 0 drew %d", px[0]);

    glBindFramebuffer(GL_FRAMEBUFFER, ms_fbo);
    glSampleCoverage(0.5f, GL_FALSE);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    glBlitFramebuffer(0, 0, 64, 64, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    glReadPixels(32, 32, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[0] > 100 && px[0] < 155, "coverage 0.5 drew %d", px[0]);

    glDisable(GL_SAMPLE_COVERAGE);
    glSampleCoverage(1.0f, GL_FALSE);
    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteFramebuffers(1, &ms_fbo);
    glDeleteRenderbuffers(1, &rbo);
    glDeleteTextures(1, &ms_tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
}

/* ---------- the coverage variant ----------
 *
 * GL's sample mask and sample coverage (GL 4.6 14.9.3) reach the fragment
 * function as a [[sample_mask]] output, which only the function's coverage
 * variant has: the plain one leaves it out, so Apple's hidden-surface removal
 * can treat it as opaque. Which one a draw uses is pipeline state, keyed by
 * whether either is on with more than one sample (drawNeedsCoverage in
 * MGLRenderer.m). A key that misses it draws with whichever function the
 * program used last. */

static GLuint msStat(GLenum which)
{
    GLuint v = 0;

    MGLget(NULL, which, &v);
    return v;
}

typedef void (*CoverageSetup)(int column);

/* Draws n columns over a black clear in one pass, into a 16n x 16 target of
   `samples` samples (0: single-sampled), with whatever program or pipeline is
   bound; setup(i) sets the state of column i. Resolves, and reports each
   column's red: 255 for every sample, about 64 for one of four. `reuses`
   gets how many draws of each column reused the previous draw's pipeline. */
static bool coverageColumns(GLsizei samples, int n, CoverageSetup setup, int *red, GLuint *reuses)
{
    GLuint tex = 0, fbo = 0, rbo = 0, single = 0, vao, vbo = 0;
    unsigned char *px;
    const int w = 16 * n, h = 16;

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGenTextures(1, &tex);

    if (samples > 0)
    {
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex);
        glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, samples, GL_RGBA8, w, h, GL_TRUE);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, tex, 0);
    }
    else
    {
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, w, h);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    }

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        return false;

    vao = mgl_fullscreen_quad(&vbo);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    for (int i = 0; i < n; i++)
    {
        GLuint before = msStat(MGL_STAT_PIPELINE_REUSES);

        setup(i);
        glViewport(16 * i, 0, 16, h);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        if (reuses)
            reuses[i] = msStat(MGL_STAT_PIPELINE_REUSES) - before;
    }

    glDisable(GL_SAMPLE_MASK);
    glDisable(GL_SAMPLE_COVERAGE);
    glSampleMaski(0, 0xFFFFFFFFu);
    glSampleCoverage(1.0f, GL_FALSE);

    // resolve into a single-sampled copy and read it
    glGenRenderbuffers(1, &rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, rbo);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, w, h);
    glGenFramebuffers(1, &single);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, single);
    glFramebufferRenderbuffer(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbo);
    glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, single);

    px = (unsigned char *)malloc((size_t)w * h * 4);
    if (px)
    {
        glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, px);
        for (int i = 0; i < n; i++)
            red[i] = px[((h / 2) * w + 16 * i + 8) * 4];
    }
    free(px);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 64, 64);
    glDeleteFramebuffers(1, &single);
    glDeleteRenderbuffers(1, &rbo);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);

    return px != NULL;
}

#define ALL_SAMPLES(r) ((r) > 230)
#define ONE_SAMPLE(r)  ((r) > 40 && (r) < 90)
#define TWO_SAMPLES(r) ((r) > 105 && (r) < 150)

static const char *RED_FS = "#version 420\nout vec4 o;\nvoid main() { o = vec4(1, 0, 0, 1); }\n";

// the mask on in the odd columns only, naming sample 0
static void maskOdd(int i)
{
    glSampleMaski(0, 0x1u);
    if (i & 1)
        glEnable(GL_SAMPLE_MASK);
    else
        glDisable(GL_SAMPLE_MASK);
}

// the mask on in the even columns only
static void maskEven(int i)
{
    maskOdd(i + 1);
}

// The plain function draws first; the mask switched on for the next draw of
// the same program in the same pass has to take the variant, and switched off
// the plain one again. With the key missing the mask, the second draw reused
// the plain pipeline and covered every sample.
GPU_TEST(multisample, sample_mask_switched_on_after_a_plain_draw_applies)
{
    GLuint prog = buildFor(RED_FS);
    int red[3] = { -1, -1, -1 };

    CHECK(prog != 0);
    if (!prog)
        return;

    glUseProgram(prog);
    CHECK(coverageColumns(4, 3, maskOdd, red, NULL));
    CHECK_MSG(ALL_SAMPLES(red[0]), "mask off: red %d, want every sample", red[0]);
    CHECK_MSG(ONE_SAMPLE(red[1]), "mask 0x1: red %d, want one sample of four", red[1]);
    CHECK_MSG(ALL_SAMPLES(red[2]), "mask off again: red %d, want every sample", red[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
}

// The other order: the program's first draw needs the variant. With the mask
// off, the variant would draw the same pixels (all ones is sent then), so for
// those draws this checks that the pipeline was not reused from the masked
// draw, which would keep [[sample_mask]] in every later draw. A source of its
// own: the memo finds both pipelines of MSL another test drew already.
GPU_TEST(multisample, sample_mask_on_for_a_programs_first_draw_then_off_and_on)
{
    GLuint prog = buildFor("#version 420\nout vec4 maskFirst;\nvoid main() { maskFirst = vec4(1, 0, 0, 1); }\n");
    int red[3] = { -1, -1, -1 };
    GLuint reuses[3] = { 0 };

    CHECK(prog != 0);
    if (!prog)
        return;

    glUseProgram(prog);
    CHECK(coverageColumns(4, 3, maskEven, red, reuses));
    CHECK_MSG(ONE_SAMPLE(red[0]), "mask 0x1, first draw: red %d, want one sample", red[0]);
    CHECK_MSG(ALL_SAMPLES(red[1]), "mask off: red %d, want every sample", red[1]);
    CHECK_MSG(ONE_SAMPLE(red[2]), "mask 0x1 again: red %d, want one sample", red[2]);
    // the first draw with the mask off must not reuse the masked pipeline;
    // switched on again it may find that one in the memo
    CHECK_MSG(reuses[1] == 0, "the draw after the mask went off reused the last pipeline");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
}

// a quarter of the samples in the odd columns
static void coverageOdd(int i)
{
    glSampleCoverage(0.25f, GL_FALSE);
    if (i & 1)
        glEnable(GL_SAMPLE_COVERAGE);
    else
        glDisable(GL_SAMPLE_COVERAGE);
}

// GL_SAMPLE_COVERAGE goes through the same [[sample_mask]] output, so it
// takes the same variant.
GPU_TEST(multisample, sample_coverage_switched_on_after_a_plain_draw_applies)
{
    GLuint prog = buildFor(RED_FS);
    int red[3] = { -1, -1, -1 };

    CHECK(prog != 0);
    if (!prog)
        return;

    glUseProgram(prog);
    CHECK(coverageColumns(4, 3, coverageOdd, red, NULL));
    CHECK_MSG(ALL_SAMPLES(red[0]), "coverage off: red %d, want every sample", red[0]);
    CHECK_MSG(ONE_SAMPLE(red[1]), "coverage 0.25: red %d, want one sample of four", red[1]);
    CHECK_MSG(ALL_SAMPLES(red[2]), "coverage off again: red %d, want every sample", red[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
}

static void maskNoneOn(int i)
{
    (void)i;
    glSampleMaski(0, 0x0u);
    glEnable(GL_SAMPLE_MASK);
}

// On a single-sampled target GL skips the multisample fragment operations
// (14.9.3), so the mask changes nothing there and the plain function draws:
// no variant is compiled for it, and a mask of zero still draws.
GPU_TEST(multisample, sample_mask_on_a_single_sampled_target_compiles_no_variant)
{
    // a source no other test draws: programs with the same MSL share one
    // Metal function, and with it the variant
    GLuint prog = buildFor("#version 420\nout vec4 singleSampledOnly;\n"
                           "void main() { singleSampledOnly = vec4(1, 0, 0, 1); }\n");
    GLuint before = msStat(MGL_STAT_FN_VARIANT_COMPILES);
    int red[2] = { -1, -1 };

    CHECK(prog != 0);
    if (!prog)
        return;

    glUseProgram(prog);
    CHECK(coverageColumns(0, 2, maskNoneOn, red, NULL));
    CHECK_MSG(ALL_SAMPLES(red[0]) && ALL_SAMPLES(red[1]), "reds %d %d, want 255", red[0], red[1]);
    CHECK_EQ_UINT(msStat(MGL_STAT_FN_VARIANT_COMPILES) - before, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
}

// A shader that writes gl_SampleMask keeps its [[sample_mask]] output in both
// functions (coverageGuards leaves it alone), and GL's mask is ANDed with it
// (14.9.3). Guard: the plain and the variant function do the same here, so
// a key that misses the mask cannot be seen; what fails is a fence put
// around the shader's own mask, which made both functions ignore GL's.
GPU_TEST(multisample, a_shader_writing_gl_sample_mask_and_the_gl_mask_switched_between_draws)
{
    GLuint prog = buildFor("#version 420\nout vec4 o;\n"
                           "void main() { gl_SampleMask[0] = 0x3; o = vec4(1, 0, 0, 1); }\n");
    int red[3] = { -1, -1, -1 };

    CHECK(prog != 0);
    if (!prog)
        return;

    glUseProgram(prog);
    CHECK(coverageColumns(4, 3, maskOdd, red, NULL));
    CHECK_MSG(TWO_SAMPLES(red[0]), "the shader's 0x3: red %d, want two samples of four", red[0]);
    CHECK_MSG(ONE_SAMPLE(red[1]), "0x3 and GL's 0x1: red %d, want one sample", red[1]);
    CHECK_MSG(TWO_SAMPLES(red[2]), "GL's mask off again: red %d, want two samples", red[2]);

    CHECK(coverageColumns(4, 3, maskEven, red, NULL));
    CHECK_MSG(ONE_SAMPLE(red[0]) && TWO_SAMPLES(red[1]) && ONE_SAMPLE(red[2]),
              "mask on first: reds %d %d %d, want one, two, one samples", red[0], red[1], red[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
}

// A program pipeline draws through the merged program MGL links from its
// stages (pipeline_draw.c); its fragment stage has the same two functions.
GPU_TEST(multisample, sample_mask_switched_on_between_draws_of_a_program_pipeline)
{
    static const char *SEP_VS =
        "#version 450 core\n"
        "layout(location = 0) in vec2 p;\n"
        "out gl_PerVertex { vec4 gl_Position; };\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    GLuint vp = glCreateShaderProgramv(GL_VERTEX_SHADER, 1, &SEP_VS);
    GLuint fp = glCreateShaderProgramv(GL_FRAGMENT_SHADER, 1, &RED_FS);
    GLuint pipe = 0;
    int red[3] = { -1, -1, -1 };

    glGenProgramPipelines(1, &pipe);
    glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, vp);
    glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, fp);
    glBindProgramPipeline(pipe);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK(coverageColumns(4, 3, maskOdd, red, NULL));
    CHECK_MSG(ALL_SAMPLES(red[0]) && ONE_SAMPLE(red[1]) && ALL_SAMPLES(red[2]),
              "reds %d %d %d, want every sample, one, every", red[0], red[1], red[2]);

    CHECK(coverageColumns(4, 3, maskEven, red, NULL));
    CHECK_MSG(ONE_SAMPLE(red[0]) && ALL_SAMPLES(red[1]) && ONE_SAMPLE(red[2]),
              "mask on first: reds %d %d %d, want one, every, one", red[0], red[1], red[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindProgramPipeline(0);
    glDeleteProgramPipelines(1, &pipe);
    glDeleteProgram(vp);
    glDeleteProgram(fp);
}

// A program writing gl_CullDistance draws through a twin with a generated
// geometry stage (cull_distance.c), built from what was linked; its fragment
// stage takes the variant through the geometry path's own draw pipeline.
GPU_TEST(multisample, sample_mask_switched_on_between_draws_of_a_culling_program)
{
    static const char *CULL_VS =
        "#version 450\n"
        "layout(location = 0) in vec2 p;\n"
        "out float gl_CullDistance[1];\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); gl_CullDistance[0] = 1.0; }\n";
    char log[1024];
    GLuint prog = mgl_build_program(CULL_VS, RED_FS, log, sizeof log);
    int red[3] = { -1, -1, -1 };

    CHECK_MSG(prog != 0, "%s", log);
    if (!prog)
        return;

    glUseProgram(prog);
    CHECK(coverageColumns(4, 3, maskEven, red, NULL));
    CHECK_MSG(ONE_SAMPLE(red[0]) && ALL_SAMPLES(red[1]) && ONE_SAMPLE(red[2]),
              "mask on first: reds %d %d %d, want one, every, one", red[0], red[1], red[2]);

    CHECK(coverageColumns(4, 3, maskOdd, red, NULL));
    CHECK_MSG(ALL_SAMPLES(red[0]) && ONE_SAMPLE(red[1]) && ALL_SAMPLES(red[2]),
              "reds %d %d %d, want every sample, one, every", red[0], red[1], red[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
}

// sample shading on in every column, the mask in the odd ones
static void shadedMaskOdd(int i)
{
    glEnable(GL_SAMPLE_SHADING);
    glMinSampleShading(1.0f);
    maskOdd(i);
}

static void shadedMaskEven(int i)
{
    shadedMaskOdd(i + 1);
}

// Sample shading draws with a second translation of the fragment stage
// (mglBuildSampleRateFragment), which has its own coverage variant; the mask
// must still take effect there, in both orders.
GPU_TEST(multisample, sample_mask_switched_on_between_sample_shaded_draws)
{
    GLuint prog = buildFor(RED_FS);
    int red[3] = { -1, -1, -1 };

    CHECK(prog != 0);
    if (!prog)
        return;

    glUseProgram(prog);
    CHECK(coverageColumns(4, 3, shadedMaskOdd, red, NULL));
    CHECK_MSG(ALL_SAMPLES(red[0]) && ONE_SAMPLE(red[1]) && ALL_SAMPLES(red[2]),
              "reds %d %d %d, want every sample, one, every", red[0], red[1], red[2]);

    CHECK(coverageColumns(4, 3, shadedMaskEven, red, NULL));
    CHECK_MSG(ONE_SAMPLE(red[0]) && ALL_SAMPLES(red[1]) && ONE_SAMPLE(red[2]),
              "mask on first: reds %d %d %d, want one, every, one", red[0], red[1], red[2]);
    glDisable(GL_SAMPLE_SHADING);
    glMinSampleShading(0.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
}

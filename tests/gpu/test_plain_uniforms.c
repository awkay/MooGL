/*
 * test_plain_uniforms.c
 * Copyright (C) The MooGL Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Uniforms declared outside any block. Each one lives in a Metal buffer of
 * its own, which the shapes below got wrong on the way through SPIRV-Cross.
 */

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

static const char *VS =
    "#version 430 core\n"
    "layout(location = 0) in vec2 p;\n"
    "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";

// draws a full target and hands back the centre pixel
static bool drawCentre(GLuint prog, unsigned char c[4])
{
    MGLTestTarget t;
    GLuint vao, vbo;
    unsigned char *px;

    if (!mgl_target_create(&t, 16, 16, GL_RGBA8, 0))
        return false;

    mgl_target_bind(&t);
    glViewport(0, 0, 16, 16);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);

    vao = mgl_fullscreen_quad(&vbo);

    // glUseProgram resets subroutine choices, so only when it is not current
    GLint current = 0;
    glGetIntegerv(GL_CURRENT_PROGRAM, &current);
    if ((GLuint)current != prog)
        glUseProgram(prog);

    glDrawArrays(GL_TRIANGLES, 0, 6);

    px = mgl_read_rgba8(&t);

    if (px)
        mgl_pixel_at(px, &t, 8, 8, c);

    free(px);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);

    return px != NULL;
}

// A subroutine's index can be picked with layout(index = N). The layout was
// left in front of the plain function the rewrite made, so the shader did
// not compile, and the functions were numbered by position regardless. The
// functions also read a plain uniform from inside the dispatcher, which
// Metal refused: the dispatcher took it as a thread value.
GPU_TEST(plain_uniforms, a_subroutine_is_picked_by_its_declared_index)
{
    static const char *fs =
        "#version 430 core\n"
        "uniform float zero;\n"
        "subroutine vec4 pick_t(float p);\n"
        "layout(index = 4) subroutine(pick_t) vec4 red(float p) { return vec4(zero) + vec4(1, 0, 0, 1); }\n"
        "layout(index = 1) subroutine(pick_t) vec4 green(float p) { return vec4(zero) + vec4(0, 1, 0, 1); }\n"
        "subroutine uniform pick_t pick;\n"
        "out vec4 o;\n"
        "void main() { o = pick(0.0); }\n";
    GLuint prog, index;
    unsigned char c[4] = { 0 };
    char log[2048];

    prog = mgl_build_program(VS, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "subroutine program did not build: %s", log);

    if (!prog) return;

    CHECK_EQ_UINT(glGetSubroutineIndex(prog, GL_FRAGMENT_SHADER, "red"), 4);
    CHECK_EQ_UINT(glGetSubroutineIndex(prog, GL_FRAGMENT_SHADER, "green"), 1);

    glUseProgram(prog);
    glUniform1f(glGetUniformLocation(prog, "zero"), 0.0f);

    index = 1;
    glUniformSubroutinesuiv(GL_FRAGMENT_SHADER, 1, &index);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(drawCentre(prog, c));
    CHECK_MSG(c[1] > 200 && c[0] < 50, "index 1 drew %d,%d,%d, want green", c[0], c[1], c[2]);

    index = 4;
    glUniformSubroutinesuiv(GL_FRAGMENT_SHADER, 1, &index);
    CHECK(drawCentre(prog, c));
    CHECK_MSG(c[0] > 200 && c[1] < 50, "index 4 drew %d,%d,%d, want red", c[0], c[1], c[2]);

    // 0 names no function in this shader
    index = 0;
    glUniformSubroutinesuiv(GL_FRAGMENT_SHADER, 1, &index);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glUseProgram(0);
    glDeleteProgram(prog);
}

// An array of structs outside a block was split into one Metal buffer per
// element, the way a block array is, and every member access through it
// failed to compile. Only the first element's members had locations, too.
GPU_TEST(plain_uniforms, an_array_of_structs_reads_each_element)
{
    static const char *fs =
        "#version 430 core\n"
        "struct S { float a; vec2 b; };\n"
        "uniform S sa[3];\n"
        "uniform int which;\n"
        "out vec4 o;\n"
        "vec4 look(int i) { return vec4(sa[i].a, sa[i].b, 1.0); }\n"
        "void main() { o = look(which); }\n";
    GLuint prog;
    unsigned char c[4] = { 0 };
    char log[2048];

    prog = mgl_build_program(VS, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "struct array program did not build: %s", log);

    if (!prog) return;

    glUseProgram(prog);

    for (int e = 0; e < 3; e++)
    {
        char name[32];

        snprintf(name, sizeof name, "sa[%d].a", e);
        CHECK_MSG(glGetUniformLocation(prog, name) >= 0, "%s has no location", name);
        glUniform1f(glGetUniformLocation(prog, name), 0.25f * (float)e);

        snprintf(name, sizeof name, "sa[%d].b", e);
        CHECK_MSG(glGetUniformLocation(prog, name) >= 0, "%s has no location", name);
        glUniform2f(glGetUniformLocation(prog, name), 0.5f, 0.125f * (float)(e + 1));
    }

    glUniform1i(glGetUniformLocation(prog, "which"), 2);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(drawCentre(prog, c));

    // sa[2] is 0.5, (0.5, 0.375)
    CHECK_MSG(abs(c[0] - 128) <= 2 && abs(c[1] - 128) <= 2 && abs(c[2] - 96) <= 2,
              "sa[2] drew %d,%d,%d, want 128,128,96", c[0], c[1], c[2]);

    glUseProgram(0);
    glDeleteProgram(prog);
}

// Implicit locations were handed out after the highest explicit one, so an
// explicit location at the top of the range pushed the rest past the end
// and the draw found nothing bound for them.
GPU_TEST(plain_uniforms, an_explicit_location_at_the_top_leaves_room_below)
{
    GLint max_loc = 0, la, lb, top;
    GLuint prog;
    unsigned char c[4] = { 0 };
    char fs[512], log[2048];

    glGetIntegerv(GL_MAX_UNIFORM_LOCATIONS, &max_loc);
    top = max_loc - 1;
    snprintf(fs, sizeof fs,
             "#version 430 core\n"
             "layout(location = %d) uniform float top;\n"
             "uniform float a;\n"
             "uniform vec2 b[2];\n"
             "out vec4 o;\n"
             "void main() { o = vec4(top, a, b[1].x, 1.0); }\n", top);

    prog = mgl_build_program(VS, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "program did not build: %s", log);

    if (!prog) return;

    la = glGetUniformLocation(prog, "a");
    lb = glGetUniformLocation(prog, "b");
    CHECK_MSG(la >= 0 && la < top && lb >= 0 && lb + 1 < top && (la < lb || la > lb + 1),
              "a at %d and b at %d do not fit below %d apart", la, lb, top);

    glUseProgram(prog);
    glUniform1f(top, 1.0f);
    glUniform1f(la, 0.5f);
    glUniform2f(lb + 1, 0.25f, 0.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(drawCentre(prog, c));
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(c[0] > 250 && abs(c[1] - 128) <= 2 && abs(c[2] - 64) <= 2,
              "drew %d,%d,%d, want 255,128,64", c[0], c[1], c[2]);

    glUseProgram(0);
    glDeleteProgram(prog);
}

// Viewpoint's atmospheric_light pack's light program needs up to about 1,060
// locations and failed to link at 1024, the GL 4.6 minimum, which was all
// MooGL offered.
// The locations here run to 3,001: two arrays of 1,000, one a stage so
// neither stage holds more than its 1,024 components (GL 4.6 section 7.6),
// and a uniform at location 3000, and every one reaches the draw.
GPU_TEST(plain_uniforms, a_program_using_more_than_1024_locations_links_and_draws)
{
    static const char *vs =
        "#version 430 core\n"
        "layout(location = 0) in vec2 p;\n"
        "uniform float va[1000];\n"
        "out float v;\n"
        "void main() { v = va[0] + va[999]; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 430 core\n"
        "uniform float fa[1000];\n"
        "layout(location = 3000) uniform float far;\n"
        "in float v;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(far, fa[0] + fa[999], v, 1.0); }\n";
    GLint max_loc = 0, lva, lfa;
    GLuint prog;
    unsigned char c[4] = { 0 };
    char log[2048] = "";

    glGetIntegerv(GL_MAX_UNIFORM_LOCATIONS, &max_loc);
    CHECK_MSG(max_loc > 3000, "GL_MAX_UNIFORM_LOCATIONS is %d", max_loc);

    prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "program did not build: %s", log);

    if (!prog) return;

    lva = glGetUniformLocation(prog, "va");
    lfa = glGetUniformLocation(prog, "fa");
    CHECK_EQ_INT(glGetUniformLocation(prog, "far"), 3000);
    CHECK_MSG(lva >= 0 && lfa >= 0 && (lva + 1000 <= lfa || lfa + 1000 <= lva) &&
              lva + 1000 <= 3000 && lfa + 1000 <= 3000,
              "va at %d and fa at %d overlap or reach 3000", lva, lfa);
    CHECK_EQ_INT(glGetUniformLocation(prog, "va[999]"), lva + 999);
    CHECK_EQ_INT(glGetUniformLocation(prog, "fa[999]"), lfa + 999);

    glUseProgram(prog);
    glUniform1f(lva, 0.125f);
    glUniform1f(lva + 999, 0.125f);
    glUniform1f(lfa, 0.25f);
    glUniform1f(lfa + 999, 0.25f);
    glUniform1f(3000, 1.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(drawCentre(prog, c));
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(c[0] > 250 && abs(c[1] - 128) <= 2 && abs(c[2] - 64) <= 2,
              "drew %d,%d,%d, want 255,128,64", c[0], c[1], c[2]);

    glUseProgram(0);
    glDeleteProgram(prog);
}

// Iris's vertex shaders read more than 16 plain uniforms; the draw was refused
GPU_TEST(plain_uniforms, a_vertex_shader_reads_twenty_uniforms)
{
    static const char *vs =
        "#version 430 core\n"
        "layout(location = 0) in vec2 p;\n"
        "uniform float u0, u1, u2, u3, u4, u5, u6, u7, u8, u9,\n"
        "              u10, u11, u12, u13, u14, u15, u16, u17, u18, u19;\n"
        "out float v;\n"
        "void main() {\n"
        "    v = u0 + u1 + u2 + u3 + u4 + u5 + u6 + u7 + u8 + u9 +\n"
        "        u10 + u11 + u12 + u13 + u14 + u15 + u16 + u17 + u18 + u19;\n"
        "    gl_Position = vec4(p, 0.0, 1.0);\n"
        "}\n";
    static const char *fs =
        "#version 430 core\n"
        "in float v;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(v, 0.0, 0.0, 1.0); }\n";
    unsigned char c[4] = { 0 };
    char log[1024], name[8];
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog) return;

    glUseProgram(prog);
    for (int i = 0; i < 20; i++)
    {
        snprintf(name, sizeof name, "u%d", i);
        glUniform1f(glGetUniformLocation(prog, name), 0.025f);
    }

    CHECK(drawCentre(prog, c));
    CHECK_MSG(c[0] >= 126 && c[0] <= 129, "read %d, want 128", c[0]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteProgram(prog);
}

// A uniform array of 4096 bytes lives in a Metal buffer, which a draw already
// recorded reads when its command buffer runs. A glUniform between two draws
// must not change what the first one sees. Two plain uniforms make no plain
// table, so the array's buffer is bound to the draw as it is.
GPU_TEST(plain_uniforms, a_large_uniform_array_written_between_draws_keeps_the_first_draw)
{
    static const char *FS =
        "#version 430 core\n"
        "uniform vec4 pal[256];\n"
        "uniform int idx;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = pal[idx]; }\n";
    static const float green[4] = { 0, 1, 0, 1 };
    static float reds[256 * 4], greens[256 * 4];
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    char log[1024];

    for (int i = 0; i < 256; i++)
    {
        reds[i * 4 + 0] = 1; reds[i * 4 + 1] = 0; reds[i * 4 + 2] = 0; reds[i * 4 + 3] = 1;
        greens[i * 4 + 0] = 0; greens[i * 4 + 1] = 1; greens[i * 4 + 2] = 0; greens[i * 4 + 3] = 1;
    }

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    if (!prog || !mgl_target_create(&t, 32, 32, GL_RGBA8, 0)) return;

    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glUseProgram(prog);

    GLint pal = glGetUniformLocation(prog, "pal"), pal0 = glGetUniformLocation(prog, "pal[0]");
    GLint idx = glGetUniformLocation(prog, "idx");

    // case 0 writes one element in place, case 1 the whole array again
    for (int whole = 0; whole < 2; whole++)
    {
        glUniform4fv(pal, 256, reds);
        glUniform1i(idx, 0);
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);

        GLuint w0 = 0, w1 = 0;
        MGLget(NULL, MGL_STAT_GPU_WAITS, &w0);

        glViewport(0, 0, 16, 32);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        if (whole)
            glUniform4fv(pal, 256, greens);
        else
            glUniform4fv(pal0, 1, green);

        glViewport(16, 0, 16, 32);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        MGLget(NULL, MGL_STAT_GPU_WAITS, &w1);
        CHECK_MSG(w1 - w0 == 0, "%s write waited %u times, want 0", whole ? "whole" : "one-element", w1 - w0);

        unsigned char *px = mgl_read_rgba8(&t), l[4] = { 0 }, r[4] = { 0 };

        if (px)
        {
            mgl_pixel_at(px, &t, 8, 16, l);
            mgl_pixel_at(px, &t, 24, 16, r);
        }
        free(px);

        CHECK_MSG(l[0] > 200 && l[1] < 60, "%s write: first draw %d,%d,%d, want red", whole ? "whole" : "one-element",
                  l[0], l[1], l[2]);
        CHECK_MSG(r[1] > 200 && r[0] < 60, "%s write: second draw %d,%d,%d, want green",
                  whole ? "whole" : "one-element", r[0], r[1], r[2]);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

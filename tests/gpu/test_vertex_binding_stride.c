/*
 * test_vertex_binding_stride.c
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
 * glBindVertexBuffer with a stride of zero. Metal has no such stride, so the
 * binding has to become a constant step over one element instead of being
 * passed through -- a zero reaches Metal as "this buffer has no stride" and
 * it rejects the whole draw.
 */

#include <stdlib.h>
#include <string.h>
#include "mgl_test.h"
#include "harness.h"

#define W 32
#define H 32

static const char *VS_TINTED =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "layout(location = 1) in vec4 tint;\n"
    "out vec4 v_tint;\n"
    "void main() { v_tint = tint; gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *FS_TINTED =
    "#version 460 core\n"
    "in vec4 v_tint;\n"
    "out vec4 frag;\n"
    "void main() { frag = v_tint; }\n";

GPU_TEST(vertex_binding_stride, a_zero_stride_binding_repeats_one_element)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao = 0, pos_vbo = 0, tint_vbo = 0;
    unsigned char *px, c[4];

    static const float quad[] = {
        -1.0f, -1.0f,   1.0f, -1.0f,  -1.0f, 1.0f,
        -1.0f,  1.0f,   1.0f, -1.0f,   1.0f, 1.0f,
    };
    // green first, red second: a stride of zero must never reach the red one
    static const float tints[] = {
        0.0f, 1.0f, 0.0f, 1.0f,
        1.0f, 0.0f, 0.0f, 1.0f,
    };

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_TINTED, FS_TINTED, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("shader pipeline unavailable"); }

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    glGenBuffers(1, &pos_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, pos_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);

    glGenBuffers(1, &tint_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, tint_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tints, tints, GL_STATIC_DRAW);

    glBindVertexBuffer(0, pos_vbo, 0, 2 * sizeof(float));
    glVertexAttribFormat(0, 2, GL_FLOAT, GL_FALSE, 0);
    glVertexAttribBinding(0, 0);
    glEnableVertexAttribArray(0);

    // the stride under test
    glBindVertexBuffer(1, tint_vbo, 0, 0);
    glVertexAttribFormat(1, 4, GL_FLOAT, GL_FALSE, 0);
    glVertexAttribBinding(1, 1);
    glEnableVertexAttribArray(1);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLint got = -1;
        glGetIntegeri_v(GL_VERTEX_BINDING_STRIDE, 1, &got);
        CHECK_EQ_INT(got, 0);
    }

    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px) {
        mgl_pixel_at(px, &t, W / 2, H / 2, c);
        CHECK_MSG(c[1] > 200 && c[0] < 60,
                  "centre = %d,%d,%d - want the first element, green", c[0], c[1], c[2]);

        // a stride that stepped would tint one corner red
        mgl_pixel_at(px, &t, W - 2, 1, c);
        CHECK_MSG(c[1] > 200 && c[0] < 60,
                  "corner = %d,%d,%d - want the first element, green", c[0], c[1], c[2]);
        free(px);
    } else {
        CHECK_MSG(0, "readback failed");
    }

    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &pos_vbo);
    glDeleteBuffers(1, &tint_vbo);
    mgl_target_destroy(&t);
}

// glBindVertexBuffer takes a name glGenBuffers handed out, even one never bound
GPU_TEST(vertex_binding_stride, a_generated_buffer_binds_before_its_first_bind)
{
    GLuint vao, buf;
    GLint got = 0;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &buf);
    mgl_drain_errors();

    glBindVertexBuffer(1, buf, 0, 32);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    glGetIntegeri_v(GL_VERTEX_BINDING_STRIDE, 1, &got);
    CHECK_EQ_INT(got, 32);
    glGetIntegeri_v(GL_VERTEX_BINDING_BUFFER, 1, &got);
    CHECK_EQ_INT(got, (GLint)buf);

    // once deleted, the name is no buffer at all
    glDeleteBuffers(1, &buf);
    glBindVertexBuffer(1, buf, 0, 32);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);

    glBindVertexArray(0);
    glDeleteVertexArrays(1, &vao);
}

// A new offset on the vertex buffer already bound moves the vertices: the
// slot keeps its buffer and only its offset changes.
GPU_TEST(vertex_binding_stride, a_new_offset_on_the_bound_vertex_buffer_moves_the_quad)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "uniform vec4 colour;\n"
        "out vec4 frag;\n"
        "void main() { frag = colour; }\n";
    static const float left[12] = { -1, -1, 0, -1, 0, 1,  -1, -1, 0, 1, -1, 1 };
    static const float right[12] = { 0, -1, 1, -1, 1, 1,  0, -1, 1, 1, 0, 1 };
    // a Metal buffer, then one small enough to be sent inline
    static const GLsizeiptr sizes[2] = { 64 * 1024, 2 * 1024 };
    char log[2048] = { 0 };

    for (int k = 0; k < 2; k++)
    {
        MGLTestTarget t;
        GLuint prog, vao = 0, vbo = 0;
        GLintptr second = (GLintptr)(sizes[k] / 2);
        GLint loc;
        unsigned char *px, c[4];

        if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
        prog = mgl_build_program(vs, fs, log, sizeof log);
        if (!prog) { mgl_target_destroy(&t); SKIP("shader pipeline unavailable"); }
        loc = glGetUniformLocation(prog, "colour");

        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, sizes[k], NULL, GL_STATIC_DRAW);
        glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof left, left);
        glBufferSubData(GL_ARRAY_BUFFER, second, sizeof right, right);
        glVertexAttribFormat(0, 2, GL_FLOAT, GL_FALSE, 0);
        glVertexAttribBinding(0, 0);
        glEnableVertexAttribArray(0);

        mgl_target_bind(&t);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(prog);

        glBindVertexBuffer(0, vbo, 0, 2 * sizeof(float));
        glUniform4f(loc, 1, 0, 0, 1);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glBindVertexBuffer(0, vbo, second, 2 * sizeof(float));
        glUniform4f(loc, 0, 1, 0, 1);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        px = mgl_read_rgba8(&t);
        if (px)
        {
            mgl_pixel_at(px, &t, W / 4, H / 2, c);
            CHECK_MSG(c[0] > 200 && c[1] < 60, "%s: left = %d,%d,%d - want red",
                      k ? "2 KiB" : "64 KiB", c[0], c[1], c[2]);
            mgl_pixel_at(px, &t, 3 * W / 4, H / 2, c);
            CHECK_MSG(c[1] > 200 && c[0] < 60, "%s: right = %d,%d,%d - want green",
                      k ? "2 KiB" : "64 KiB", c[0], c[1], c[2]);
            free(px);
        }

        glDeleteProgram(prog);
        glDeleteBuffers(1, &vbo);
        glDeleteVertexArrays(1, &vao);
        mgl_target_destroy(&t);
    }
}

// A vertex array with a float colour, then, after a glFlush ended the pass,
// one with an unsigned byte normalised colour, with the same program: each
// draw reads its own format.
GPU_TEST(vertex_binding_stride, an_attribute_format_change_after_a_new_pass_is_read_right)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao[2], vbo[2], cbo[2];
    unsigned char *px, l[4] = { 0 }, r[4] = { 0 };
    static const float quad[] = {
        -1.0f, -1.0f,   1.0f, -1.0f,  -1.0f, 1.0f,
        -1.0f,  1.0f,   1.0f, -1.0f,   1.0f, 1.0f,
    };
    static const float green[6 * 4] = {
        0,1,0,1, 0,1,0,1, 0,1,0,1, 0,1,0,1, 0,1,0,1, 0,1,0,1,
    };
    static const unsigned char red[6 * 4] = {
        255,0,0,255, 255,0,0,255, 255,0,0,255, 255,0,0,255, 255,0,0,255, 255,0,0,255,
    };

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    prog = mgl_build_program(VS_TINTED, FS_TINTED, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) { mgl_target_destroy(&t); return; }

    glGenVertexArrays(2, vao);
    glGenBuffers(2, vbo);
    glGenBuffers(2, cbo);
    for (int i = 0; i < 2; i++)
    {
        glBindVertexArray(vao[i]);
        glBindBuffer(GL_ARRAY_BUFFER, vbo[i]);
        glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
        glEnableVertexAttribArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, cbo[i]);
        if (i == 0)
        {
            glBufferData(GL_ARRAY_BUFFER, sizeof green, green, GL_STATIC_DRAW);
            glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 0, NULL);
        }
        else
        {
            glBufferData(GL_ARRAY_BUFFER, sizeof red, red, GL_STATIC_DRAW);
            glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, 0, NULL);
        }
        glEnableVertexAttribArray(1);
    }

    mgl_target_bind(&t);
    glUseProgram(prog);
    glBindVertexArray(vao[0]);
    glViewport(0, 0, W, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFlush();
    glBindVertexArray(vao[1]);
    glViewport(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, W / 4, H / 2, l);
        mgl_pixel_at(px, &t, 3 * W / 4, H / 2, r);
        free(px);
    }
    CHECK_MSG(l[0] < 20 && l[1] > 235, "left (float colour) %d,%d,%d, want green", l[0], l[1], l[2]);
    CHECK_MSG(r[0] > 235 && r[1] < 20, "right (byte colour) %d,%d,%d, want red", r[0], r[1], r[2]);

    glViewport(0, 0, W, H);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(2, vao);
    glDeleteBuffers(2, vbo);
    glDeleteBuffers(2, cbo);
    mgl_target_destroy(&t);
}

// An attribute at the end of a wide stride: an instanced tint, one element,
// 36 bytes into a 40-byte stride, in a 40-byte buffer. From where its slot is
// bound only four bytes are left, as GL allows, but Metal's validation wants a
// bound vertex buffer to hold at least one whole stride, so the small
// buffer's inline copy has to be padded out. Run with validation set to abort.
GPU_TEST(vertex_binding_stride, an_attribute_ending_short_of_its_stride_draws_under_validation)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao = 0, pos_vbo = 0, tint_vbo = 0;
    unsigned char *px, c[4];
    GLubyte tints[40];

    static const float quad[] = {
        -1.0f, -1.0f,   1.0f, -1.0f,  -1.0f, 1.0f,
        -1.0f,  1.0f,   1.0f, -1.0f,   1.0f, 1.0f,
    };

    if (!mgl_run_in_child("vertex_binding_stride.an_attribute_ending_short_of_its_stride_draws_under_validation",
                          mgl_metal_validation_env))
        return;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_TINTED, FS_TINTED, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    if (!prog) { mgl_target_destroy(&t); return; }

    // green in the last four bytes
    memset(tints, 0x55, sizeof tints);
    tints[36] = 0;
    tints[37] = 255;
    tints[38] = 0;
    tints[39] = 255;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &pos_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, pos_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glGenBuffers(1, &tint_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, tint_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tints, tints, GL_STATIC_DRAW);

    glBindVertexBuffer(0, pos_vbo, 0, 2 * sizeof(float));
    glVertexAttribFormat(0, 2, GL_FLOAT, GL_FALSE, 0);
    glVertexAttribBinding(0, 0);
    glEnableVertexAttribArray(0);
    glBindVertexBuffer(1, tint_vbo, 0, 40);
    glVertexBindingDivisor(1, 1);
    glVertexAttribFormat(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, 36);
    glVertexAttribBinding(1, 1);
    glEnableVertexAttribArray(1);

    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glDrawArraysInstanced(GL_TRIANGLES, 0, 6, 1);
    glFinish();
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    CHECK(px != NULL);
    if (px)
    {
        mgl_pixel_at(px, &t, W / 2, H / 2, c);
        CHECK_MSG(c[1] > 200 && c[0] < 60 && c[2] < 60, "centre = %d,%d,%d, want green", c[0], c[1], c[2]);
        free(px);
    }

    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &pos_vbo);
    glDeleteBuffers(1, &tint_vbo);
    mgl_target_destroy(&t);
}

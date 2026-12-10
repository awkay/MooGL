/*
 * test_stencil_ops.c
 * Copyright (C) The MooGL Project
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
 * glStencilOp's three operations each reach Metal as themselves. They used
 * to all follow the stencil-fail one, and four of the eight were swapped.
 */

#include <stdlib.h>
#include <string.h>
#include "mgl_test.h"
#include "harness.h"

static const char *VS =
    "#version 460 core\n"
    "void main(){vec2 p[3]=vec2[3](vec2(-1,-1),vec2(3,-1),vec2(-1,3));"
    "gl_Position=vec4(p[gl_VertexID],0,1);}\n";

static const char *RED =
    "#version 460 core\n"
    "out vec4 o;void main(){o=vec4(1,0,0,1);}\n";

// one column of the target, with its own stencil test and operations
static void draw_column(int x, GLenum stencil_func, GLenum depth_func,
                        GLenum fail, GLenum depth_fail, GLenum pass)
{
    glScissor(x, 0, 1, 4);
    glStencilFunc(stencil_func, 0, 0xFF);
    glDepthFunc(depth_func);
    glStencilOp(fail, depth_fail, pass);
    glDrawArrays(GL_TRIANGLES, 0, 3);
}

GPU_TEST(stencil_ops, each_operation_does_its_own_thing)
{
    char err[1024] = { 0 };
    MGLTestTarget t;
    GLuint prog, vao;
    GLubyte stencil[4 * 4];

    prog = mgl_build_program(VS, RED, err, sizeof err);
    CHECK_MSG(prog != 0, "link: %s", err);
    if (!prog) return;

    mgl_target_create(&t, 4, 4, GL_RGBA8, 1);
    mgl_target_bind(&t);
    glViewport(0, 0, 4, 4);

    glClearStencil(255);
    glClearDepth(1.0);
    glClear(GL_STENCIL_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);

    glEnable(GL_SCISSOR_TEST);
    glEnable(GL_STENCIL_TEST);
    glEnable(GL_DEPTH_TEST);

    // both tests pass: 255 wraps up to 0
    draw_column(0, GL_ALWAYS, GL_ALWAYS, GL_KEEP, GL_KEEP, GL_INCR_WRAP);
    // stencil passes, depth fails: 255 counts down to 254
    draw_column(1, GL_ALWAYS, GL_NEVER, GL_KEEP, GL_DECR, GL_KEEP);
    // stencil fails: 255 inverts to 0
    draw_column(2, GL_NEVER, GL_ALWAYS, GL_INVERT, GL_KEEP, GL_KEEP);
    // both pass: 255 wraps down to 254
    draw_column(3, GL_ALWAYS, GL_ALWAYS, GL_KEEP, GL_KEEP, GL_DECR_WRAP);

    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_DEPTH_TEST);

    memset(stencil, 0x77, sizeof stencil);
    glReadPixels(0, 0, 4, 4, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, stencil);
    CHECK_EQ_UINT(GL_NO_ERROR, mgl_drain_errors());

    CHECK_MSG(stencil[0] == 0, "pass INCR_WRAP: %d", stencil[0]);
    CHECK_MSG(stencil[1] == 254, "depth-fail DECR: %d", stencil[1]);
    CHECK_MSG(stencil[2] == 0, "fail INVERT: %d", stencil[2]);
    CHECK_MSG(stencil[3] == 254, "pass DECR_WRAP: %d", stencil[3]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

static const char *COLOUR =
    "#version 460 core\n"
    "uniform vec4 c;\n"
    "out vec4 o;void main(){o=c;}\n";

// Stencil operations, then only the reference, changed between draws of one
// pass: each draw is tested with its own.
GPU_TEST(stencil_ops, stencil_op_and_reference_changed_between_draws_in_one_pass)
{
    char err[1024] = { 0 };
    MGLTestTarget t;
    GLuint prog, vao;
    GLint loc;
    unsigned char *px, left[4] = { 0 }, right[4] = { 0 };

    prog = mgl_build_program(VS, COLOUR, err, sizeof err);
    CHECK_MSG(prog != 0, "link: %s", err);
    if (!prog) return;

    mgl_target_create(&t, 8, 8, GL_RGBA8, 1);
    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glClearColor(0, 0, 0, 1);
    glClearStencil(0);
    glClear(GL_COLOR_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    loc = glGetUniformLocation(prog, "c");
    glEnable(GL_STENCIL_TEST);

    // 1: the left half's stencil becomes 1, no colour
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 4, 8);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glStencilFunc(GL_ALWAYS, 1, 0xFF);
    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    // 2: green where the stencil is 1
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    glStencilFunc(GL_EQUAL, 1, 0xFF);
    glUniform4f(loc, 0, 1, 0, 1);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    // 3: only the reference changes; nothing is 2, so no red
    glStencilFunc(GL_EQUAL, 2, 0xFF);
    glUniform4f(loc, 1, 0, 0, 1);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    glDisable(GL_STENCIL_TEST);
    CHECK_EQ_UINT(GL_NO_ERROR, mgl_drain_errors());

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 1, 4, left);
        mgl_pixel_at(px, &t, 6, 4, right);
        free(px);
    }
    CHECK_MSG(left[0] == 0 && left[1] == 255 && left[2] == 0, "left (stencil 1) %d,%d,%d, want green",
              left[0], left[1], left[2]);
    CHECK_MSG(right[0] == 0 && right[1] == 0 && right[2] == 0, "right (stencil 0) %d,%d,%d, want the clear",
              right[0], right[1], right[2]);

    glStencilFunc(GL_ALWAYS, 0, 0xFFFFFFFF);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

// The stencil test switched on after a glFlush ended the pass applies to the
// next draw.
GPU_TEST(stencil_ops, stencil_test_enabled_after_a_new_pass_applies)
{
    char err[1024] = { 0 };
    MGLTestTarget t;
    GLuint prog, vao;
    GLint loc;
    unsigned char *px, left[4] = { 0 }, right[4] = { 0 };

    prog = mgl_build_program(VS, COLOUR, err, sizeof err);
    CHECK_MSG(prog != 0, "link: %s", err);
    if (!prog) return;

    mgl_target_create(&t, 8, 8, GL_RGBA8, 1);
    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClearStencil(0);
    glClear(GL_COLOR_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    loc = glGetUniformLocation(prog, "c");
    glStencilFunc(GL_EQUAL, 1, 0xFF);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);

    // test off: red everywhere
    glViewport(0, 0, 8, 8);
    glUniform4f(loc, 1, 0, 0, 1);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFlush();

    // test on: nothing is 1, so the green over the right half fails
    glEnable(GL_STENCIL_TEST);
    glViewport(4, 0, 4, 8);
    glUniform4f(loc, 0, 1, 0, 1);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDisable(GL_STENCIL_TEST);
    CHECK_EQ_UINT(GL_NO_ERROR, mgl_drain_errors());

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 1, 4, left);
        mgl_pixel_at(px, &t, 6, 4, right);
        free(px);
    }
    CHECK_MSG(left[0] == 255 && left[1] == 0, "left %d,%d,%d, want red", left[0], left[1], left[2]);
    CHECK_MSG(right[0] == 255 && right[1] == 0, "right %d,%d,%d, want red (stencil failed)",
              right[0], right[1], right[2]);

    glViewport(0, 0, 8, 8);
    glStencilFunc(GL_ALWAYS, 0, 0xFFFFFFFF);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

// A setter called with the value it already holds returns before storing,
// but a bad argument still has to raise its error first and leave the state.
GPU_TEST(stencil_ops, a_no_op_setter_still_raises_its_error)
{
    GLint v = 0;

    glStencilFunc(GL_LEQUAL, 3, 0x0F);
    glStencilFunc(GL_LEQUAL, 3, 0x0F);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glStencilFunc(0x1234, 3, 0x0F);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);
    glGetIntegerv(GL_STENCIL_FUNC, &v);
    CHECK_EQ_INT(v, GL_LEQUAL);
    glGetIntegerv(GL_STENCIL_REF, &v);
    CHECK_EQ_INT(v, 3);

    glStencilOp(GL_KEEP, GL_INCR, GL_REPLACE);
    glStencilOp(GL_KEEP, GL_INCR, GL_REPLACE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glStencilOp(GL_KEEP, 0x1234, GL_REPLACE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);
    glGetIntegerv(GL_STENCIL_PASS_DEPTH_FAIL, &v);
    CHECK_EQ_INT(v, GL_INCR);
    glGetIntegerv(GL_STENCIL_BACK_PASS_DEPTH_PASS, &v);
    CHECK_EQ_INT(v, GL_REPLACE);

    // a real change after the no-op still lands
    glStencilOp(GL_ZERO, GL_INCR, GL_REPLACE);
    glGetIntegerv(GL_STENCIL_FAIL, &v);
    CHECK_EQ_INT(v, GL_ZERO);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glStencilFunc(GL_ALWAYS, 0, 0xFF);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
}

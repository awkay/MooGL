/*
 * test_draw_variants.c
 * MGL
 *
 * Instanced, base-vertex, base-instance, multi-draw and indirect draws.
 */

#include <stdlib.h>
#include <string.h>
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

static const char *VS_TRI =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *FS_RED =
    "#version 460 core\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = vec4(1.0, 0.0, 0.0, 1.0); }\n";

/* ---------- helpers ---------- */

static GLuint make_vao_with_ibo(void)
{
    GLuint vao, vbo, ibo;
    const float verts[] = { -1, -1, 3, -1, -1, 3 };
    const unsigned short idx[] = { 0, 1, 2 };

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof verts, verts, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);

    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);

    return vao;
}

static void make_indirect_buffer(GLuint *out_buf)
{
    glGenBuffers(1, out_buf);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, *out_buf);
    {
        const GLuint cmd[] = { 3, 1, 0, 0 };
        glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof cmd, cmd, GL_STATIC_DRAW);
    }
}

/* ---------- base-instance family ----------
 *
 * glDrawArraysInstancedBaseInstance, glDrawElementsInstancedBaseInstance,
 * glDrawElementsInstancedBaseVertexBaseInstance.
 * The spec says count and instancecount must not be negative.
 * count == 0 and instancecount == 0 are valid (they draw nothing).
 * MGL rejects zero with GL_INVALID_VALUE — that is a bug.
 */

/* A bad mode and a bad index type are both GL_INVALID_ENUM in the spec, not
   GL_INVALID_VALUE. These checks used to assert what MGL happened to do. */

GPU_TEST(draw_variants, base_instance_rejects_bad_mode)
{
    GLuint vao;
    char err[1024] = { 0 };
    GLuint prog = mgl_build_program(VS_TRI, FS_RED, err, sizeof err);
    CHECK_MSG(prog != 0, "link: %s", err);
    if (!prog) return;

    vao = make_vao_with_ibo();
    glBindVertexArray(vao);
    glUseProgram(prog);

    glDrawArraysInstancedBaseInstance(0x9999, 0, 3, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDrawElementsInstancedBaseInstance(0x9999, 3, GL_UNSIGNED_SHORT, NULL, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDrawElementsInstancedBaseVertexBaseInstance(0x9999, 3, GL_UNSIGNED_SHORT, NULL, 1, 0, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
}

GPU_TEST(draw_variants, base_instance_rejects_negative_count)
{
    GLuint vao;
    char err[1024] = { 0 };
    GLuint prog = mgl_build_program(VS_TRI, FS_RED, err, sizeof err);
    CHECK_MSG(prog != 0, "link: %s", err);
    if (!prog) return;

    vao = make_vao_with_ibo();
    glBindVertexArray(vao);
    glUseProgram(prog);

    /* negative count */
    glDrawArraysInstancedBaseInstance(GL_TRIANGLES, 0, -1, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDrawElementsInstancedBaseInstance(GL_TRIANGLES, -1, GL_UNSIGNED_SHORT, NULL, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDrawElementsInstancedBaseVertexBaseInstance(GL_TRIANGLES, -1, GL_UNSIGNED_SHORT, NULL, 1, 0, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    /* negative instancecount */
    glDrawArraysInstancedBaseInstance(GL_TRIANGLES, 0, 3, -1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDrawElementsInstancedBaseInstance(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, NULL, -1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDrawElementsInstancedBaseVertexBaseInstance(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, NULL, -1, 0, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    /* count == 0 is valid per spec — MGL rejects it, so this asserts the bug */
    glDrawArraysInstancedBaseInstance(GL_TRIANGLES, 0, 0, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
}

GPU_TEST(draw_variants, base_instance_rejects_bad_type)
{
    GLuint vao;
    char err[1024] = { 0 };
    GLuint prog = mgl_build_program(VS_TRI, FS_RED, err, sizeof err);
    CHECK_MSG(prog != 0, "link: %s", err);
    if (!prog) return;

    vao = make_vao_with_ibo();
    glBindVertexArray(vao);
    glUseProgram(prog);

    glDrawElementsInstancedBaseInstance(GL_TRIANGLES, 3, GL_FLOAT, NULL, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDrawElementsInstancedBaseVertexBaseInstance(GL_TRIANGLES, 3, 0x9999, NULL, 1, 0, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
}

/* ---------- glDrawElementsInstanced and glDrawElementsInstancedBaseVertex ---------- */

GPU_TEST(draw_variants, instanced_rejects_bad_arguments)
{
    GLuint vao;
    char err[1024] = { 0 };
    GLuint prog = mgl_build_program(VS_TRI, FS_RED, err, sizeof err);
    CHECK_MSG(prog != 0, "link: %s", err);
    if (!prog) return;

    vao = make_vao_with_ibo();
    glBindVertexArray(vao);
    glUseProgram(prog);

    /* bad mode */
    glDrawElementsInstanced(0x9999, 3, GL_UNSIGNED_SHORT, NULL, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDrawElementsInstancedBaseVertex(0x9999, 3, GL_UNSIGNED_SHORT, NULL, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    /* negative count */
    glDrawElementsInstanced(GL_TRIANGLES, -1, GL_UNSIGNED_SHORT, NULL, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDrawElementsInstancedBaseVertex(GL_TRIANGLES, -1, GL_UNSIGNED_SHORT, NULL, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    /* negative instancecount */
    glDrawElementsInstanced(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, NULL, -1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDrawElementsInstancedBaseVertex(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, NULL, -1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    /* bad type */
    glDrawElementsInstanced(GL_TRIANGLES, 3, 0x9999, NULL, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDrawElementsInstancedBaseVertex(GL_TRIANGLES, 3, 0x9999, NULL, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
}

/* ---------- indirect draws ----------
 *
 * glDrawArraysIndirect, glDrawElementsIndirect,
 * glMultiDrawArraysIndirect, glMultiDrawElementsIndirect.
 * All require a buffer bound to GL_DRAW_INDIRECT_BUFFER.
 */

GPU_TEST(draw_variants, indirect_rejects_no_buffer)
{
    GLuint vao;
    char err[1024] = { 0 };
    GLuint prog = mgl_build_program(VS_TRI, FS_RED, err, sizeof err);
    CHECK_MSG(prog != 0, "link: %s", err);
    if (!prog) return;

    vao = make_vao_with_ibo();
    glBindVertexArray(vao);
    glUseProgram(prog);

    glDrawArraysIndirect(GL_TRIANGLES, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glMultiDrawArraysIndirect(GL_TRIANGLES, NULL, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, NULL, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
}

GPU_TEST(draw_variants, indirect_rejects_bad_mode)
{
    GLuint indirect_buf;

    make_indirect_buffer(&indirect_buf);

    glDrawArraysIndirect(0x9999, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDrawElementsIndirect(0x9999, GL_UNSIGNED_SHORT, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glMultiDrawArraysIndirect(0x9999, NULL, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glMultiDrawElementsIndirect(0x9999, GL_UNSIGNED_SHORT, NULL, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
    glDeleteBuffers(1, &indirect_buf);
}

GPU_TEST(draw_variants, indirect_rejects_bad_drawcount_and_stride)
{
    GLuint indirect_buf;

    make_indirect_buffer(&indirect_buf);

    /* negative drawcount */
    glMultiDrawArraysIndirect(GL_TRIANGLES, NULL, -1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, NULL, -1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    /* stride not a multiple of 4 */
    glMultiDrawArraysIndirect(GL_TRIANGLES, NULL, 1, 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, NULL, 1, 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    /* drawcount == 0 is valid per spec — MGL rejects it */
    glMultiDrawArraysIndirect(GL_TRIANGLES, NULL, 0, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
    glDeleteBuffers(1, &indirect_buf);
}

GPU_TEST(draw_variants, indirect_rejects_bad_element_type)
{
    GLuint indirect_buf;

    make_indirect_buffer(&indirect_buf);

    glDrawElementsIndirect(GL_TRIANGLES, GL_FLOAT, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glMultiDrawElementsIndirect(GL_TRIANGLES, 0x9999, NULL, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
    glDeleteBuffers(1, &indirect_buf);
}

// a command that doesn't fit in the buffer must never reach the GPU
GPU_TEST(draw_variants, indirect_rejects_commands_past_the_end)
{
    GLuint vao, indirect_buf;
    char err[1024] = { 0 };
    GLuint prog = mgl_build_program(VS_TRI, FS_RED, err, sizeof err);
    CHECK_MSG(prog != 0, "link: %s", err);
    if (!prog) return;

    vao = make_vao_with_ibo();
    glBindVertexArray(vao);
    glUseProgram(prog);

    make_indirect_buffer(&indirect_buf);

    glDrawArraysIndirect(GL_TRIANGLES, (const void *)2);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, (const void *)6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDrawArraysIndirect(GL_TRIANGLES, (const void *)4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDrawArraysIndirect(GL_TRIANGLES, (const void *)-4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    // 16 bytes holds an arrays command but not a 20-byte elements command
    glDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glMultiDrawArraysIndirect(GL_TRIANGLES, NULL, 2, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, NULL, 1, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    {
        const GLuint small[] = { 3, 1 };
        glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof small, small, GL_STATIC_DRAW);
    }
    glDrawArraysIndirect(GL_TRIANGLES, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // the whole buffer is still fine
    {
        const GLuint cmd[] = { 3, 1, 0, 0 };
        glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof cmd, cmd, GL_STATIC_DRAW);
    }
    glDrawArraysIndirect(GL_TRIANGLES, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glFinish();
    glUseProgram(0);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
    glDeleteBuffers(1, &indirect_buf);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
}

/* ---------- glDrawRangeElementsBaseVertex ---------- */

GPU_TEST(draw_variants, range_base_vertex_rejects_bad_arguments)
{
    GLuint vao;
    char err[1024] = { 0 };
    GLuint prog = mgl_build_program(VS_TRI, FS_RED, err, sizeof err);
    CHECK_MSG(prog != 0, "link: %s", err);
    if (!prog) return;

    vao = make_vao_with_ibo();
    glBindVertexArray(vao);
    glUseProgram(prog);

    /* bad mode */
    glDrawRangeElementsBaseVertex(0x9999, 0, 2, 3, GL_UNSIGNED_SHORT, NULL, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    /* negative count */
    glDrawRangeElementsBaseVertex(GL_TRIANGLES, 0, 2, -1, GL_UNSIGNED_SHORT, NULL, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    /* end < start per spec */
    glDrawRangeElementsBaseVertex(GL_TRIANGLES, 5, 3, 3, GL_UNSIGNED_SHORT, NULL, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    /* end == start is valid per spec — MGL checks end > start (wrong) */
    glDrawRangeElementsBaseVertex(GL_TRIANGLES, 2, 2, 3, GL_UNSIGNED_SHORT, NULL, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    /* bad type */
    glDrawRangeElementsBaseVertex(GL_TRIANGLES, 0, 2, 3, 0x9999, NULL, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
}

/* ---------- multi-draw family ----------
 *
 * glMultiDrawArrays, glMultiDrawElements, glMultiDrawElementsBaseVertex.
 * Spec: GL_INVALID_VALUE if drawcount negative (not zero).
 * MGL rejects drawcount == 0 — bug.
 * MGL also does not check drawcount for glMultiDrawArrays — bug.
 */

GPU_TEST(draw_variants, multi_draw_rejects_bad_mode)
{
    GLint first[] = { 0 };
    GLsizei count[] = { 3 };
    const void *indices[] = { NULL };

    glMultiDrawArrays(0x9999, first, count, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glMultiDrawElements(0x9999, count, GL_UNSIGNED_SHORT, indices, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glMultiDrawElementsBaseVertex(0x9999, count, GL_UNSIGNED_SHORT, indices, 1, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);
}

GPU_TEST(draw_variants, multi_draw_rejects_negative_drawcount)
{
    GLint first[] = { 0 };
    GLsizei count[] = { 3 };
    const void *indices[] = { NULL };

    glMultiDrawArrays(GL_TRIANGLES, first, count, -1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glMultiDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_SHORT, indices, -1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glMultiDrawElementsBaseVertex(GL_TRIANGLES, count, GL_UNSIGNED_SHORT, indices, -1, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    /* drawcount == 0 is valid per spec — MGL rejects it for elements variants */
    glMultiDrawArrays(GL_TRIANGLES, first, count, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glMultiDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_SHORT, indices, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glMultiDrawElementsBaseVertex(GL_TRIANGLES, count, GL_UNSIGNED_SHORT, indices, 0, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

GPU_TEST(draw_variants, multi_draw_rejects_bad_type)
{
    GLsizei count[] = { 3 };
    const void *indices[] = { NULL };

    glMultiDrawElements(GL_TRIANGLES, count, 0x9999, indices, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glMultiDrawElementsBaseVertex(GL_TRIANGLES, count, 0x9999, indices, 1, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);
}

/* ---------- transform feedback draw ----------
 *
 * glDrawTransformFeedbackStream, glDrawTransformFeedbackStreamInstanced.
 * These validate arguments then report GL_INVALID_OPERATION because Metal
 * has no capture/replay stage.
 */

GPU_TEST(draw_variants, xfb_draw_validates_arguments)
{
    GLuint t = 0;

    glGenTransformFeedbacks(1, &t);
    glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, t);

    /* bad mode */
    glDrawTransformFeedbackStream(0x9999, t, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDrawTransformFeedbackStreamInstanced(0x9999, t, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    /* nonexistent transform feedback */
    glDrawTransformFeedbackStream(GL_TRIANGLES, 999123, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDrawTransformFeedbackStreamInstanced(GL_TRIANGLES, 999123, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    /* negative instancecount */
    glDrawTransformFeedbackStreamInstanced(GL_TRIANGLES, t, 0, -1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    /* stream out of range */
    glDrawTransformFeedbackStream(GL_TRIANGLES, t, 999);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDrawTransformFeedbackStreamInstanced(GL_TRIANGLES, t, 999, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    /* well-formed call — cannot run, reports unsupported */
    glDrawTransformFeedbackStream(GL_TRIANGLES, t, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDrawTransformFeedbackStreamInstanced(GL_TRIANGLES, t, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, 0);
    glDeleteTransformFeedbacks(1, &t);
}

/* ---------- indices handed over as a plain pointer ---------- */

GPU_TEST(draw_variants, client_side_indices_reach_the_draw)
{
    // no element array buffer is bound; the indices are ordinary memory
    static const GLushort idx[6] = { 0, 1, 2, 2, 1, 3 };
    static const GLfloat quad[8] = { -1, -1,  1, -1,  -1, 1,  1, 1 };

    MGLTestTarget t;
    GLuint prog, vao = 0, vbo = 0;
    char log[2048];
    unsigned char *px, c[4] = { 0, 0, 0, 0 };

    prog = mgl_build_program(VS_TRI, FS_RED, log, sizeof log);
    CHECK_MSG(prog != 0, "program did not build: %s", log);

    if (!prog || !mgl_target_create(&t, 16, 16, GL_RGBA8, 0))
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
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    mgl_target_bind(&t);
    glViewport(0, 0, t.width, t.height);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);

    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, idx);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);

    if (px)
    {
        mgl_pixel_at(px, &t, t.width / 2, t.height / 2, c);
        free(px);
    }

    CHECK_MSG(c[0] > 200, "the client-side index draw left red %u at the centre", c[0]);

    // and the element buffer binding is the application's again afterwards
    {
        GLint bound = -1;

        glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &bound);
        CHECK_EQ_INT(bound, 0);
    }

    // the same through the instanced entry point
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElementsInstanced(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, idx, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);

    if (px)
    {
        mgl_pixel_at(px, &t, t.width / 2, t.height / 2, c);
        free(px);
    }

    CHECK_MSG(c[0] > 200, "the instanced client-side index draw left red %u at the centre", c[0]);

    // the copy of the indices was left bound after a range draw with a base
    // vertex, and after a draw conditional rendering threw away
    {
        GLint bound = -1;
        GLuint q;

        glDrawRangeElementsBaseVertex(GL_TRIANGLES, 0, 3, 6, GL_UNSIGNED_SHORT, idx, 0);
        glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &bound);
        CHECK_EQ_INT(bound, 0);

        glGenQueries(1, &q);
        glBeginQuery(GL_SAMPLES_PASSED, q);
        glEndQuery(GL_SAMPLES_PASSED);
        glBeginConditionalRender(q, GL_QUERY_WAIT);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, idx);
        glEndConditionalRender();
        glDeleteQueries(1, &q);
        glGetIntegerv(GL_ELEMENT_ARRAY_BUFFER_BINDING, &bound);
        CHECK_EQ_INT(bound, 0);

        // with nothing bound, a null offset has no indices to read
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, NULL);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    }

    glUseProgram(0);
    glBindVertexArray(0);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// Fans, loops and adjacency have no Metal primitive and are expanded on the
// CPU, which the indirect path could not do with its numbers in a buffer, so
// it refused them. They are read back now, fan and indexed fan alike.
GPU_TEST(draw_variants, indirect_fans_are_drawn)
{
    static const float quad[] = { -1, -1,  1, -1,  1, 1,  -1, 1 };
    static const GLushort idx[] = { 9, 9, 0, 1, 2, 3 };
    // four vertices, one instance; the indexed one starts two indices in
    static const GLuint arrays_cmd[] = { 4, 1, 0, 0 };
    static const GLuint elements_cmd[] = { 4, 1, 2, 0, 0 };
    GLuint prog, vao, vbo, ibo, cmds;
    MGLTestTarget t;
    unsigned char c[4];
    unsigned char *px;
    char log[512];

    prog = mgl_build_program(VS_TRI, FS_RED, log, sizeof log);
    CHECK_MSG(prog != 0, "program did not build: %s", log);

    if (!prog || !mgl_target_create(&t, 16, 16, GL_RGBA8, 0))
        return;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);

    glGenBuffers(1, &cmds);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, cmds);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof arrays_cmd + sizeof elements_cmd, NULL, GL_STATIC_DRAW);
    glBufferSubData(GL_DRAW_INDIRECT_BUFFER, 0, sizeof arrays_cmd, arrays_cmd);
    glBufferSubData(GL_DRAW_INDIRECT_BUFFER, sizeof arrays_cmd, sizeof elements_cmd, elements_cmd);

    mgl_target_bind(&t);
    glViewport(0, 0, 16, 16);
    glUseProgram(prog);

    for (int pass = 0; pass < 3; pass++)
    {
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);

        if (pass == 0)
            glDrawArraysIndirect(GL_TRIANGLE_FAN, (const void *)0);
        else if (pass == 2)
            glDrawElements(GL_TRIANGLE_FAN, 4, GL_UNSIGNED_SHORT, (const void *)4);
        else
            glDrawElementsIndirect(GL_TRIANGLE_FAN, GL_UNSIGNED_SHORT, (const void *)sizeof arrays_cmd);

        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        px = mgl_read_rgba8(&t);

        if (px)
        {
            // both corners, so the fan's two triangles are both there
            mgl_pixel_at(px, &t, 2, 13, c);
            CHECK_MSG(c[0] > 200, "pass %d fan missed the top left: %d", pass, c[0]);
            mgl_pixel_at(px, &t, 13, 2, c);
            CHECK_MSG(c[0] > 200, "pass %d fan missed the bottom right: %d", pass, c[0]);
            free(px);
        }
    }

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &cmds);
    mgl_target_destroy(&t);
}

/* ---------- streamed writes beside indices a pending draw reads ---------- */

#define SW 32
#define SH 32

static GLuint busyStat(GLenum which)
{
    GLuint v = 0;

    MGLget(NULL, which, &v);
    return v;
}

static void busyPixel(const MGLTestTarget *t, int x, int y, unsigned char out[4])
{
    unsigned char *px = mgl_read_rgba8(t);

    memset(out, 0, 4);
    if (px)
        mgl_pixel_at(px, t, x, y, out);
    free(px);
}

// The first write after a draw starts the buffer's busy ranges with the
// whole buffer busy until that draw is done; after glFinish they are exact.
static void primeTracking(GLenum target)
{
    static const unsigned char junk[16] = { 0 };
    GLuint staged = busyStat(MGL_STAT_STAGED_BUFFER_WRITES);

    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBufferSubData(target, (1 << 20) - 16, 16, junk);
    CHECK_EQ_UINT(busyStat(MGL_STAT_STAGED_BUFFER_WRITES), staged + 1);
    glFinish();
}

static const char *BUSY_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";

// writes [lo, lo + size) and checks it was staged or written directly
#define BUSY_WRITE(target, lo, size, data, want_staged, want_direct)                        \
    do {                                                                                    \
        GLuint s0 = busyStat(MGL_STAT_STAGED_BUFFER_WRITES);                               \
        GLuint d0 = busyStat(MGL_STAT_DIRECT_BUFFER_WRITES);                               \
        glBufferSubData(target, lo, size, data);                                            \
        CHECK_MSG(busyStat(MGL_STAT_STAGED_BUFFER_WRITES) - s0 == (want_staged) &&          \
                  busyStat(MGL_STAT_DIRECT_BUFFER_WRITES) - d0 == (want_direct),            \
                  "write [%d, %d): staged +%u direct +%u, want +%d +%d", (int)(lo),        \
                  (int)((lo) + (size)), busyStat(MGL_STAT_STAGED_BUFFER_WRITES) - s0,       \
                  busyStat(MGL_STAT_DIRECT_BUFFER_WRITES) - d0, (want_staged), (want_direct)); \
    } while (0)

// The indices a pending draw reads are written after it; the bytes after
// them go straight into memory.
GPU_TEST(draw_variants, indices_a_draw_still_reads_are_written_after_it)
{
    static const float v[16] = {
        -1, -1,  0, -1,  0, 1,  -1, 1,
         0, -1,  1, -1,  1, 1,   0, 1,
    };
    static const GLushort left[6] = { 0, 1, 2, 0, 2, 3 }, right[6] = { 4, 5, 6, 4, 6, 7 };
    static const GLushort junk[2] = { 9, 9 };
    static const char *FS_GREEN =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    const GLintptr X = 2048;
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ibo;
    unsigned char c[4];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(BUSY_VS, FS_GREEN, log, sizeof log);
    CHECK_MSG(p, "%s", log);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferStorage(GL_ELEMENT_ARRAY_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, X, sizeof left, left);

    mgl_target_bind(&t);
    glUseProgram(p);
    // an indexed draw gives the element buffer its Metal storage
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)X);
    glFinish();
    primeTracking(GL_ELEMENT_ARRAY_BUFFER);

    GLuint waits = busyStat(MGL_STAT_GPU_WAITS);

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)X);
    BUSY_WRITE(GL_ELEMENT_ARRAY_BUFFER, X, sizeof right, right, 1, 0);
    BUSY_WRITE(GL_ELEMENT_ARRAY_BUFFER, X + 12, sizeof junk, junk, 0, 1);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)X);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);

    busyPixel(&t, SW / 4, SH / 2, c);
    CHECK_MSG(c[1] > 128 && c[0] < 128, "first draw %d,%d,%d, want green", c[0], c[1], c[2]);
    busyPixel(&t, 3 * SW / 4, SH / 2, c);
    CHECK_MSG(c[1] > 128 && c[0] < 128, "second draw %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

// A draw the busy ranges cannot follow element by element (here, one with a
// geometry stage) keeps its whole element buffer busy until it has run.
GPU_TEST(draw_variants, indices_a_geometry_draw_reads_are_written_after_it)
{
    static const float v[16] = {
        -1, -1,  0, -1,  0, 1,  -1, 1,
         0, -1,  1, -1,  1, 1,   0, 1,
    };
    static const GLushort left[6] = { 0, 1, 2, 0, 2, 3 }, right[6] = { 4, 5, 6, 4, 6, 7 };
    static const char *GS =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "void main() { for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); } }\n";
    static const char *FS_GREEN =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    const char *src[3] = { BUSY_VS, GS, FS_GREEN };
    const GLenum stage[3] = { GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER };
    const GLintptr X = 2048;
    MGLTestTarget t;
    char log[1024] = "";
    GLuint p, sh[3], vao, vbo, ibo;
    GLint ok = 0;
    unsigned char c[4];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    p = glCreateProgram();
    for (int i = 0; i < 3; i++)
    {
        sh[i] = glCreateShader(stage[i]);
        glShaderSource(sh[i], 1, &src[i], NULL);
        glCompileShader(sh[i]);
        glAttachShader(p, sh[i]);
    }
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(p, sizeof log, NULL, log);
    CHECK_MSG(ok, "%s", log);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferStorage(GL_ELEMENT_ARRAY_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, X, sizeof left, left);

    mgl_target_bind(&t);
    glUseProgram(p);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)X);
    glFinish();
    primeTracking(GL_ELEMENT_ARRAY_BUFFER);

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)X);
    // the draw drew the left half; with the new indices it would draw the right
    BUSY_WRITE(GL_ELEMENT_ARRAY_BUFFER, X, sizeof right, right, 1, 0);

    busyPixel(&t, SW / 4, SH / 2, c);
    CHECK_MSG(c[1] > 128 && c[0] < 128, "left half %d,%d,%d, want green", c[0], c[1], c[2]);
    busyPixel(&t, 3 * SW / 4, SH / 2, c);
    CHECK_MSG(c[1] < 128, "right half %d,%d,%d, want black", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    for (int i = 0; i < 3; i++)
        glDeleteShader(sh[i]);
    glDeleteProgram(p);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

// A fan is cut into triangles on the CPU from its indices. A glBufferSubData
// into indices a pending draw reads is a GPU copy, so the expansion must
// wait for it or it reads the old indices.
GPU_TEST(draw_variants, staged_index_write_reaches_an_expanded_fan)
{
    static const float v[16] = {
        -1, -1,  0, -1,  0, 1,  -1, 1,
         0, -1,  1, -1,  1, 1,   0, 1,
    };
    static const GLushort left[6] = { 0, 1, 2, 0, 2, 3 }, fan[4] = { 4, 5, 6, 7 };
    static const char *FS_GREEN =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ibo;
    unsigned char c[4];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(BUSY_VS, FS_GREEN, log, sizeof log);
    CHECK_MSG(p, "%s", log);

    GLushort *init = calloc(1, 1 << 20);
    memcpy(init, left, sizeof left);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, 1 << 20, init, GL_DYNAMIC_DRAW);
    free(init);

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(p);

    // a pending list draw reads [0, 12): rewriting [0, 8) is a GPU copy
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, NULL);
    GLuint s0 = busyStat(MGL_STAT_STAGED_BUFFER_WRITES), w0 = busyStat(MGL_STAT_GPU_WAITS);
    GLuint e0 = busyStat(MGL_STAT_CPU_EXPANSIONS);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, sizeof fan, fan);
    CHECK_EQ_UINT(busyStat(MGL_STAT_STAGED_BUFFER_WRITES) - s0, 1);

    glDrawElements(GL_TRIANGLE_FAN, 4, GL_UNSIGNED_SHORT, NULL);
    CHECK_EQ_UINT(busyStat(MGL_STAT_CPU_EXPANSIONS) - e0, 1);
    // a bound: the wait counts only if the GPU is still running the copy when
    // the expansion looks; the right half below is what shows that it waited
    CHECK_MSG(busyStat(MGL_STAT_GPU_WAITS) - w0 <= 1, "the expansion waited %u times, want at most 1",
              busyStat(MGL_STAT_GPU_WAITS) - w0);

    busyPixel(&t, 3 * SW / 4, SH / 2, c);
    CHECK_MSG(c[1] > 128 && c[0] < 128, "right half %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

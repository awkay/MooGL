/*
 * test_buffer_uniform.c
 * MGL
 *
 * Buffer mapping including the DSA forms, and uniform introspection. All of
 * this used to abort on call.
 */

#include <stdlib.h>
#include <string.h>
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

/* ---------- buffer mapping ---------- */

GPU_TEST(buffer, map_range_write_and_read_back)
{
    GLuint b = 0;
    float src[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    float got[4] = { 0 };
    void *p;

    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, sizeof src, src, GL_STATIC_DRAW);

    p = glMapBufferRange(GL_ARRAY_BUFFER, 0, sizeof src, GL_MAP_READ_BIT);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    if (!p) { glDeleteBuffers(1, &b); SKIP("map returned null"); }

    memcpy(got, p, sizeof got);
    glUnmapBuffer(GL_ARRAY_BUFFER);

    for (int i = 0; i < 4; i++)
        CHECK_NEAR(got[i], src[i], 0.0);

    glDeleteBuffers(1, &b);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

GPU_TEST(buffer, map_rejects_bad_range)
{
    GLuint b = 0;

    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, 64, NULL, GL_STATIC_DRAW);

    glMapBufferRange(GL_ARRAY_BUFFER, -1, 16, GL_MAP_READ_BIT);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glMapBufferRange(GL_ARRAY_BUFFER, 0, 4096, GL_MAP_READ_BIT);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteBuffers(1, &b);
}

GPU_TEST(dsa_buffer, map_named_buffer_range)
{
    GLuint b = 0;
    float src[4] = { 5.0f, 6.0f, 7.0f, 8.0f };
    float got[4] = { 0 };
    void *p;

    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, sizeof src, src, GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    // no binding needed for the DSA form
    p = glMapNamedBufferRange(b, 0, sizeof src, GL_MAP_READ_BIT);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    if (!p) { glDeleteBuffers(1, &b); SKIP("named map returned null"); }

    memcpy(got, p, sizeof got);
    CHECK(glUnmapNamedBuffer(b) == GL_TRUE);

    for (int i = 0; i < 4; i++)
        CHECK_NEAR(got[i], src[i], 0.0);

    glDeleteBuffers(1, &b);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

GPU_TEST(dsa_buffer, get_named_buffer_sub_data)
{
    GLuint b = 0;
    int src[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int got[4] = { 0 };

    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, sizeof src, src, GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    glGetNamedBufferSubData(b, 4 * sizeof(int), 4 * sizeof(int), got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    for (int i = 0; i < 4; i++)
        CHECK_EQ_INT(got[i], 4 + i);

    glDeleteBuffers(1, &b);
}

GPU_TEST(dsa_buffer, named_calls_reject_unknown_names)
{
    void *p = NULL;
    int dummy = 0;

    glMapNamedBufferRange(9999, 0, 4, GL_MAP_READ_BIT);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glGetNamedBufferSubData(9999, 0, 4, &dummy);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glGetNamedBufferPointerv(9999, GL_BUFFER_MAP_POINTER, &p);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
}

GPU_TEST(dsa_buffer, get_named_buffer_pointer_is_null_when_unmapped)
{
    GLuint b = 0;
    void *p = (void *)0x1234;

    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, 64, NULL, GL_STATIC_DRAW);

    glGetNamedBufferPointerv(b, GL_BUFFER_MAP_POINTER, &p);
    CHECK(p == NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteBuffers(1, &b);
}

GPU_TEST(buffer, invalidate_is_accepted)
{
    GLuint b = 0;

    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, 64, NULL, GL_STATIC_DRAW);

    glInvalidateBufferData(b);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glInvalidateBufferSubData(b, 0, 32);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glInvalidateBufferSubData(b, 0, 4096);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteBuffers(1, &b);
}

/* ---------- buffer storage across draws ---------- */

#define BW 32
#define BH 32

static const char *VS_COL =
"#version 460 core\n"
"layout(location = 0) in vec2 pos;\n"
"layout(location = 1) in vec4 col;\n"
"out vec4 v_col;\n"
"void main() { v_col = col; gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *FS_COL =
"#version 460 core\n"
"in vec4 v_col;\n"
"layout(location = 0) out vec4 frag;\n"
"void main() { frag = v_col; }\n";

typedef struct { float x, y, r, g, b, a; } ColVertex;

// a quad over x0..x1 of the target, full height, as 4 vertices
static void colQuad(ColVertex v[4], float x0, float x1, const float rgba[4])
{
    const float xs[4] = { x0, x1, x1, x0 }, ys[4] = { -1, -1, 1, 1 };

    for (int i = 0; i < 4; i++)
    {
        v[i].x = xs[i];
        v[i].y = ys[i];
        memcpy(&v[i].r, rgba, 4 * sizeof(float));
    }
}

static void colPointers(void)
{
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(ColVertex), (const void *)0);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(ColVertex), (const void *)(2 * sizeof(float)));
}

static void colPixel(const MGLTestTarget *t, int x, int y, unsigned char out[4])
{
    unsigned char *px = mgl_read_rgba8(t);

    memset(out, 0, 4);
    if (px)
        mgl_pixel_at(px, t, x, y, out);
    free(px);
}

#define COL_IS(c, r, g, b) ((c)[0] / 128 == (r) && (c)[1] / 128 == (g) && (c)[2] / 128 == (b))

// A buffer under 4 KB that is both the vertex buffer and the element buffer:
// the index path makes its Metal buffer first, and must not take the bit the
// vertex stage needs to replace the copy it sent inline.
GPU_TEST(buffer, a_small_buffer_used_for_vertices_and_indices_shows_new_vertices)
{
    static const float red[4] = { 1, 0, 0, 1 };
    static const GLushort idx[6] = { 0, 1, 2, 0, 2, 3 };
    const GLintptr ioff = 512;
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, buf;
    ColVertex v[4];
    unsigned char c[4];

    if (!mgl_target_create(&t, BW, BH, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS_COL, FS_COL, log, sizeof log);
    CHECK_MSG(p != 0, "program: %s", log);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glBufferData(GL_ARRAY_BUFFER, 1024, NULL, GL_DYNAMIC_DRAW);
    colQuad(v, -1, 0, red);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof v, v);
    glBufferSubData(GL_ARRAY_BUFFER, ioff, sizeof idx, idx);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, buf);
    colPointers();

    mgl_target_bind(&t);
    glViewport(0, 0, BW, BH);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(p);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)ioff);

    colPixel(&t, BW / 4, BH / 2, c);
    CHECK_MSG(COL_IS(c, 1, 0, 0), "first draw left %d,%d,%d, want red", c[0], c[1], c[2]);

    colQuad(v, 0, 1, red);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof v, v);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)ioff);

    colPixel(&t, 3 * BW / 4, BH / 2, c);
    CHECK_MSG(COL_IS(c, 1, 0, 0), "second draw right %d,%d,%d, want red", c[0], c[1], c[2]);
    colPixel(&t, BW / 4, BH / 2, c);
    CHECK_MSG(COL_IS(c, 0, 0, 0), "second draw left %d,%d,%d, want black", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &buf);
    mgl_target_destroy(&t);
}

// Pooled storage for an orphan must not reach a draw recorded before it.
GPU_TEST(buffer, an_orphan_between_two_draws_leaves_the_first_draw_alone)
{
    static const float red[4] = { 1, 0, 0, 1 }, blue[4] = { 0, 0, 1, 1 };
    const GLsizeiptr size = 64 * 1024;
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo;
    ColVertex v[6], q[4];
    unsigned char c[4];

    if (!mgl_target_create(&t, BW, BH, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS_COL, FS_COL, log, sizeof log);
    CHECK_MSG(p != 0, "program: %s", log);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    colQuad(q, -1, 0, red);
    v[0] = q[0]; v[1] = q[1]; v[2] = q[2]; v[3] = q[0]; v[4] = q[2]; v[5] = q[3];
    glBufferData(GL_ARRAY_BUFFER, size, NULL, GL_STREAM_DRAW);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof v, v);
    colPointers();

    mgl_target_bind(&t);
    glViewport(0, 0, BW, BH);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glBufferData(GL_ARRAY_BUFFER, size, NULL, GL_STREAM_DRAW);
    ColVertex *m = glMapBufferRange(GL_ARRAY_BUFFER, 0, sizeof v, GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_RANGE_BIT);
    CHECK(m != NULL);
    colQuad(q, 0, 1, blue);
    v[0] = q[0]; v[1] = q[1]; v[2] = q[2]; v[3] = q[0]; v[4] = q[2]; v[5] = q[3];
    if (m) memcpy(m, v, sizeof v);
    glUnmapBuffer(GL_ARRAY_BUFFER);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    colPixel(&t, BW / 4, BH / 2, c);
    CHECK_MSG(COL_IS(c, 1, 0, 0), "left %d,%d,%d, want red", c[0], c[1], c[2]);
    colPixel(&t, 3 * BW / 4, BH / 2, c);
    CHECK_MSG(COL_IS(c, 0, 0, 1), "right %d,%d,%d, want blue", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Pooled storage comes in bucket sizes; GL still sees the size it asked for.
GPU_TEST(buffer, orphaned_storage_reports_the_size_asked_for)
{
    static const float red[4] = { 1, 0, 0, 1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo;
    ColVertex q[4];
    GLint size = 0;
    void *m;

    if (!mgl_target_create(&t, BW, BH, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS_COL, FS_COL, log, sizeof log);
    CHECK_MSG(p != 0, "program: %s", log);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, 5000, NULL, GL_STREAM_DRAW);
    m = glMapBufferRange(GL_ARRAY_BUFFER, 0, sizeof q, GL_MAP_WRITE_BIT);
    CHECK(m != NULL);
    colQuad(q, -1, 1, red);
    if (m) memcpy(m, q, sizeof q);
    glUnmapBuffer(GL_ARRAY_BUFFER);
    colPointers();

    mgl_target_bind(&t);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);

    glBufferData(GL_ARRAY_BUFFER, 7000, NULL, GL_STREAM_DRAW);
    glGetBufferParameteriv(GL_ARRAY_BUFFER, GL_BUFFER_SIZE, &size);
    CHECK_EQ_UINT((GLuint)size, 7000);

    m = glMapBufferRange(GL_ARRAY_BUFFER, 0, 7000, GL_MAP_WRITE_BIT);
    CHECK(m != NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUnmapBuffer(GL_ARRAY_BUFFER);

    m = glMapBufferRange(GL_ARRAY_BUFFER, 0, 7001, GL_MAP_WRITE_BIT);
    CHECK(m == NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- uniform introspection ---------- */

static const char *VS_UNI =
"#version 460 core\n"
"layout(location = 0) in vec2 pos;\n"
"layout(location = 0) uniform mat4 u_mvp;\n"
"void main() { gl_Position = u_mvp * vec4(pos, 0.0, 1.0); }\n";

static const char *FS_UNI =
"#version 460 core\n"
"layout(location = 3) uniform vec4 u_tint;\n"
"layout(location = 0) out vec4 frag;\n"
"void main() { frag = u_tint; }\n";

GPU_TEST(uniform_query, indices_and_names_roundtrip)
{
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS_UNI, FS_UNI, log, sizeof log);
    const char *names[2] = { "u_mvp", "u_tint" };
    GLuint idx[2] = { 0xFFFF, 0xFFFF };

    if (!prog) SKIP("shader failed to build");

    glGetUniformIndices(prog, 2, names, idx);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_MSG(idx[0] != GL_INVALID_INDEX, "u_mvp not found");
    CHECK_MSG(idx[1] != GL_INVALID_INDEX, "u_tint not found");
    CHECK_MSG(idx[0] != idx[1], "both uniforms got index %u", idx[0]);

    for (int i = 0; i < 2; i++)
    {
        char buf[64] = { 0 };
        GLsizei len = 0;

        glGetActiveUniformName(prog, idx[i], sizeof buf, &len, buf);
        CHECK_STR_EQ(buf, names[i]);
        CHECK_EQ_INT(len, (GLsizei)strlen(names[i]));
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteProgram(prog);
}

GPU_TEST(uniform_query, unknown_name_gives_invalid_index)
{
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS_UNI, FS_UNI, log, sizeof log);
    const char *names[1] = { "not_a_uniform" };
    GLuint idx[1] = { 0 };

    if (!prog) SKIP("shader failed to build");

    glGetUniformIndices(prog, 1, names, idx);
    CHECK_EQ_UINT(idx[0], GL_INVALID_INDEX);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(prog);
}

GPU_TEST(uniform_query, active_uniformsiv_reports_name_length)
{
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS_UNI, FS_UNI, log, sizeof log);
    const char *names[1] = { "u_tint" };
    GLuint idx[1] = { 0 };
    GLint v = 0;

    if (!prog) SKIP("shader failed to build");

    glGetUniformIndices(prog, 1, names, idx);
    if (idx[0] == GL_INVALID_INDEX) { glDeleteProgram(prog); SKIP("u_tint not found"); }

    glGetActiveUniformsiv(prog, 1, idx, GL_UNIFORM_NAME_LENGTH, &v);
    CHECK_EQ_INT(v, (GLint)strlen("u_tint") + 1);

    glGetActiveUniformsiv(prog, 1, idx, GL_UNIFORM_SIZE, &v);
    CHECK_EQ_INT(v, 1);

    // these are in the default block, so the block index is -1
    glGetActiveUniformsiv(prog, 1, idx, GL_UNIFORM_BLOCK_INDEX, &v);
    CHECK_EQ_INT(v, -1);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteProgram(prog);
}

GPU_TEST(uniform_query, out_of_range_index_errors)
{
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS_UNI, FS_UNI, log, sizeof log);
    char buf[32] = { 0 };

    if (!prog) SKIP("shader failed to build");

    glGetActiveUniformName(prog, 9999, sizeof buf, NULL, buf);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteProgram(prog);
}

GPU_TEST(uniform_query, get_uniform_reads_back_what_was_set)
{
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS_UNI, FS_UNI, log, sizeof log);
    GLint loc;
    GLfloat got[4] = { 0 };

    if (!prog) SKIP("shader failed to build");

    glUseProgram(prog);
    loc = glGetUniformLocation(prog, "u_tint");
    if (loc < 0) { glDeleteProgram(prog); SKIP("u_tint has no location"); }

    glUniform4f(loc, 0.25f, 0.5f, 0.75f, 1.0f);
    glGetUniformfv(prog, loc, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_NEAR(got[0], 0.25, 1e-6);
    CHECK_NEAR(got[1], 0.5, 1e-6);
    CHECK_NEAR(got[2], 0.75, 1e-6);
    CHECK_NEAR(got[3], 1.0, 1e-6);

    glUseProgram(0);
    glDeleteProgram(prog);
}

GPU_TEST(uniform_query, block_index_of_unknown_name)
{
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS_UNI, FS_UNI, log, sizeof log);

    if (!prog) SKIP("shader failed to build");

    CHECK_EQ_UINT(glGetUniformBlockIndex(prog, "no_such_block"), GL_INVALID_INDEX);
    mgl_drain_errors();

    glDeleteProgram(prog);
}

/* ---------- texture level queries ---------- */

GPU_TEST(tex_level, reports_size_and_format)
{
    GLuint tex = 0;
    GLint w = 0, h = 0, fmt = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 40, 24);

    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &w);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &h);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &fmt);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_EQ_INT(w, 40);
    CHECK_EQ_INT(h, 24);
    CHECK_EQ_UINT(fmt, GL_RGBA8);

    glDeleteTextures(1, &tex);
}

GPU_TEST(tex_level, float_form_agrees_with_int_form)
{
    GLuint tex = 0;
    GLint wi = 0;
    GLfloat wf = 0.0f;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 32, 32);

    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &wi);
    glGetTexLevelParameterfv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &wf);

    CHECK_NEAR(wf, (double)wi, 0.0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &tex);
}

GPU_TEST(tex_level, bad_level_and_pname_error)
{
    GLuint tex = 0;
    GLint v = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16);

    glGetTexLevelParameteriv(GL_TEXTURE_2D, -1, GL_TEXTURE_WIDTH, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glGetTexLevelParameteriv(GL_TEXTURE_2D, 99, GL_TEXTURE_WIDTH, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, 0x9999, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDeleteTextures(1, &tex);
}

GPU_TEST(tex_param, bad_enum_errors_instead_of_aborting)
{
    GLuint tex = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16);

    // a nonsense value for a known pname
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, 0x9999);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, 0x9999);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDeleteTextures(1, &tex);
}

// Draws a quad with this program and returns the red channel at the centre.
static GLubyte drawRed(GLuint prog)
{
    static const GLfloat quad[] = { -1, -1, 3, -1, -1, 3 };
    MGLTestTarget t;
    GLuint vao, vbo;
    GLubyte px[4] = {0};

    if (!prog || !mgl_target_create(&t, 4, 4, GL_RGBA8, 0))
        return 0;

    mgl_target_bind(&t);
    glViewport(0, 0, 4, 4);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glReadPixels(2, 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);

    return px[0];
}

static GLuint uniformBufferWith(GLuint binding, GLfloat value)
{
    GLfloat data[4] = { value, value, value, value };
    GLuint b;

    glGenBuffers(1, &b);
    glBindBuffer(GL_UNIFORM_BUFFER, b);
    glBufferData(GL_UNIFORM_BUFFER, sizeof data, data, GL_STATIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, binding, b);

    return b;
}

// A block the fragment stage declares but never reads has no Metal slot, and
// it took over the slot of a block that stage does read.
GPU_TEST(buffer_uniform, a_block_a_stage_ignores_leaves_the_others_alone)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(std140, binding = 0) uniform Used { float u; };\n"
        "out float vu;\n"
        "void main() { vu = u; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(std140, binding = 5) uniform Mine { float m; };\n"
        "layout(std140, binding = 0) uniform Used { float u; };\n"
        "in float vu;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(m, 0.0, 0.0, 1.0); }\n";
    char log[2048] = "";
    GLuint a = uniformBufferWith(0, 0.0f), b = uniformBufferWith(5, 1.0f);
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);
    GLubyte red;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    red = drawRed(prog);
    CHECK_MSG(red == 255, "the fragment stage read %u from its own block, want 255", red);

    glDeleteProgram(prog);
    glDeleteBuffers(1, &a);
    glDeleteBuffers(1, &b);
}

// An instance array of one block takes the binding glUniformBlockBinding
// gives it, like any other block.
GPU_TEST(buffer_uniform, an_instance_array_of_one_takes_its_binding)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "uniform Block { float v; } blk[1];\n"
        "out vec4 o;\n"
        "void main() { o = vec4(blk[0].v, 0.0, 0.0, 1.0); }\n";
    char log[2048] = "";
    GLuint a = uniformBufferWith(0, 0.0f), b = uniformBufferWith(6, 1.0f);
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);
    GLubyte red;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    glUniformBlockBinding(prog, glGetUniformBlockIndex(prog, "Block[0]"), 6);
    red = drawRed(prog);
    CHECK_MSG(red == 255, "the block read %u, want 255 from binding 6", red);

    glDeleteProgram(prog);
    glDeleteBuffers(1, &a);
    glDeleteBuffers(1, &b);
}

// Iris on Minecraft 26: four std140 blocks, one of them read by a global
// initializer, each bound through glUniformBlockBinding to its own buffer
GPU_TEST(buffer_uniform, irises_four_blocks_each_read_their_own_buffer)
{
    static const char *VS =
        "#version 330 core\n"
        "in vec3 pos;\n"
        "layout(std140) uniform DynT { mat4 ModelViewMat; mat4 TextureMat; vec4 ColorModulator; vec3 ModelOffset; } tr;\n"
        "layout(std140) uniform Proj { mat4 ProjMat; };\n"
        "layout(std140) uniform Glob { ivec3 CameraBlockPos; float GlintAlpha; vec3 CameraOffset; float GameTime;\n"
        "                              vec2 ScreenSize; int MenuBlurRadius; int UseRgss; } glb;\n"
        "layout(std140) uniform Fog { vec4 FogColor; float FogStart; float FogEnd; float A; float B; float C; float D; } fogP;\n"
        "struct FogParams { vec4 color; float start; float end; };\n"
        "FogParams fogI = FogParams(fogP.FogColor, fogP.FogStart, fogP.FogEnd);\n"
        "flat out vec4 v;\n"
        "void main() {\n"
        "    v = vec4(tr.ModelViewMat[3][3], tr.ModelViewMat[0][0], ProjMat[1][1], 2.5) * 0.25;\n"
        "    gl_Position = vec4(pos, 1.0);\n"
        "}\n";
    static const char *FS =
        "#version 330 core\n"
        "flat in vec4 v;\n"
        "out vec4 o;\n"
        "void main() { o = v; }\n";
    static const GLfloat tri[9] = { -1, -1, 0, 3, -1, 0, -1, 3, 0 };
    GLfloat dyn[64 + 64] = { 0 }, proj[16] = { 0 }, glob[16] = { 0 }, fog[16] = { 0 };
    const char *names[4] = { "DynT", "Proj", "Glob", "Fog" };
    GLfloat *data[4] = { dyn, proj, glob, fog };
    GLsizeiptr sizes[4] = { sizeof dyn, sizeof proj, sizeof glob, sizeof fog };
    GLuint prog, ubo[4], vao, vbo;
    MGLTestTarget t;
    unsigned char *px, c[4];
    char log[2048];

    // the transforms sit at 256 bytes into their buffer, as a ring buffer has them
    dyn[64 + 0] = 2.0f;  dyn[64 + 5] = 1.0f; dyn[64 + 10] = 1.0f; dyn[64 + 15] = 3.0f;
    proj[5] = 1.0f;
    glob[7] = 2.5f;
    fog[0] = 1.0f;

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&t, 1, 1, GL_RGBA8, 0)) return;

    glGenBuffers(4, ubo);
    for (int i = 0; i < 4; i++)
    {
        GLuint index = glGetUniformBlockIndex(prog, names[i]);

        glBindBuffer(GL_UNIFORM_BUFFER, ubo[i]);
        glBufferData(GL_UNIFORM_BUFFER, sizes[i], data[i], GL_DYNAMIC_DRAW);
        glUniformBlockBinding(prog, index, (GLuint)(3 - i));
        if (i == 0)
            glBindBufferRange(GL_UNIFORM_BUFFER, 3, ubo[0], 256, 64 * 4);
        else
            glBindBufferBase(GL_UNIFORM_BUFFER, (GLuint)(3 - i), ubo[i]);
    }

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glBindAttribLocation(prog, 0, "pos");

    mgl_target_bind(&t);
    glViewport(0, 0, 1, 1);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 0, 0, c);
        // [3][3] = 3, [0][0] = 2, proj[1][1] = 1, game time 2.5; each times 0.25
        CHECK_MSG(c[0] >= 190 && c[0] <= 192 && c[1] >= 127 && c[1] <= 128 && c[2] >= 63 && c[2] <= 64 && c[3] >= 159 && c[3] <= 160,
                  "read %d %d %d %d, want 191 128 64 159", c[0], c[1], c[2], c[3]);
        free(px);
    }

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(4, ubo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

/* ---------- streamed writes beside ranges a pending draw reads ---------- */

// A write into a buffer the GPU may still read goes straight into memory
// when no recorded GPU work can see the bytes it changes; otherwise it is
// done by the GPU after the earlier work (staged) or waits.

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

static const char *BUSY_FS_UBO =
    "#version 460 core\n"
    "layout(std140, binding = 0) uniform Colour { vec4 colour; };\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = colour; }\n";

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

GPU_TEST(buffer, a_uniform_range_a_draw_still_reads_is_written_after_it)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 0 }, one = 1.0f;
    static const float junk[4] = { 0.5f, 0.5f, 0.5f, 0.5f };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ubo;
    unsigned char c[4];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(BUSY_VS, BUSY_FS_UBO, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferStorage(GL_UNIFORM_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof red, red);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, 256, 16);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    primeTracking(GL_UNIFORM_BUFFER);

    GLuint waits = busyStat(MGL_STAT_GPU_WAITS);

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // the bytes the draw reads: done after it; the bytes on either side: now
    BUSY_WRITE(GL_UNIFORM_BUFFER, 256, 16, green, 1, 0);
    BUSY_WRITE(GL_UNIFORM_BUFFER, 272, 16, junk, 0, 1);
    BUSY_WRITE(GL_UNIFORM_BUFFER, 240, 16, junk, 0, 1);
    BUSY_WRITE(GL_UNIFORM_BUFFER, 268, 4, &one, 1, 0);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);

    glViewport(SW / 2, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    busyPixel(&t, SW / 4, SH / 2, c);
    CHECK_MSG(COL_IS(c, 1, 0, 0), "first draw gave %d,%d,%d, want red", c[0], c[1], c[2]);
    busyPixel(&t, 3 * SW / 4, SH / 2, c);
    CHECK_MSG(COL_IS(c, 0, 1, 0) && c[3] > 250, "second draw gave %d,%d,%d,%d, want green", c[0], c[1], c[2], c[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ubo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(buffer, a_copy_sees_a_staged_write_and_skips_the_wait_when_none_is_pending)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 }, blue[4] = { 0, 0, 1, 1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ubo, dst;
    float back[4];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(BUSY_VS, BUSY_FS_UBO, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferStorage(GL_UNIFORM_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof red, red);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, 256, 16);

    glGenBuffers(1, &dst);
    glBindBuffer(GL_COPY_WRITE_BUFFER, dst);
    glBufferData(GL_COPY_WRITE_BUFFER, 1024, NULL, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_COPY_READ_BUFFER, ubo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    primeTracking(GL_UNIFORM_BUFFER);

    // a copy out of bytes a staged write is still bringing: the new bytes
    glDrawArrays(GL_TRIANGLES, 0, 6);
    BUSY_WRITE(GL_UNIFORM_BUFFER, 256, 16, green, 1, 0);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 256, 0, 16);
    glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof back, back);
    CHECK_MSG(memcmp(back, green, sizeof back) == 0, "copy of a staged write read %g,%g,%g,%g, want green",
              back[0], back[1], back[2], back[3]);

    // a copy out of bytes written directly: no GPU write is pending on them
    glFinish();
    glDrawArrays(GL_TRIANGLES, 0, 6);
    BUSY_WRITE(GL_UNIFORM_BUFFER, 1024, 16, blue, 0, 1);

    GLuint waits = busyStat(MGL_STAT_GPU_WAITS);

    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 1024, 16, 16);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);
    glGetBufferSubData(GL_COPY_WRITE_BUFFER, 16, sizeof back, back);
    CHECK_MSG(memcmp(back, blue, sizeof back) == 0, "copy of a direct write read %g,%g,%g,%g, want blue",
              back[0], back[1], back[2], back[3]);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ubo);
    glDeleteBuffers(1, &dst);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Draws recorded before the buffer's busy ranges began were not recorded, so
// the write that starts them leaves the whole buffer busy until those draws
// are done: a later write into what such a draw reads is still ordered.
GPU_TEST(buffer, bytes_a_draw_read_before_tracking_began_are_written_after_it)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    static const float junk[4] = { 0.5f, 0.5f, 0.5f, 0.5f };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ubo;
    unsigned char c[4];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(BUSY_VS, BUSY_FS_UBO, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferStorage(GL_UNIFORM_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof red, red);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, 256, 16);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // starts the busy ranges, staged; then a write into the draw's bytes
    BUSY_WRITE(GL_UNIFORM_BUFFER, 4096, 16, junk, 1, 0);
    BUSY_WRITE(GL_UNIFORM_BUFFER, 256, 16, green, 1, 0);

    glViewport(SW / 2, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    busyPixel(&t, SW / 4, SH / 2, c);
    CHECK_MSG(COL_IS(c, 1, 0, 0), "first draw gave %d,%d,%d, want red", c[0], c[1], c[2]);
    busyPixel(&t, 3 * SW / 4, SH / 2, c);
    CHECK_MSG(COL_IS(c, 0, 1, 0), "second draw gave %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ubo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A staged write is widened to whole words, and the bytes it adds on either
// side are the ones the CPU held when it was recorded. An unsynchronized map
// that shares such a word must not have its bytes put back by the blit.
GPU_TEST(buffer, an_unsynchronized_map_next_to_a_staged_write_keeps_its_bytes)
{
    static const float red[4] = { 1, 0, 0, 1 };
    static const unsigned char x11 = 0x11, x22 = 0x22;
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ubo;
    unsigned char back[4], *m;

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(BUSY_VS, BUSY_FS_UBO, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferStorage(GL_UNIFORM_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT | GL_MAP_WRITE_BIT);
    glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof red, red);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, 256, 16);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    primeTracking(GL_UNIFORM_BUFFER);

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // staged and widened to [256, 260); the map shares that word
    BUSY_WRITE(GL_UNIFORM_BUFFER, 257, 1, &x11, 1, 0);

    GLuint waits = busyStat(MGL_STAT_GPU_WAITS), commits = busyStat(MGL_STAT_COMMITS);

    // the map sends the staged write and waits for it: one commit, and at
    // most one wait (a bound: the map commits the buffer and then looks, and
    // none is counted when it has already completed, which work this small can)
    m = (unsigned char *)glMapBufferRange(GL_UNIFORM_BUFFER, 258, 1, GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT);
    CHECK(m != NULL);
    if (m)
        *m = 0xAB;
    glUnmapBuffer(GL_UNIFORM_BUFFER);
    CHECK_EQ_UINT(busyStat(MGL_STAT_COMMITS) - commits, 1);
    CHECK_MSG(busyStat(MGL_STAT_GPU_WAITS) - waits <= 1, "the map waited %u times, want at most 1",
              busyStat(MGL_STAT_GPU_WAITS) - waits);

    glGetBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof back, back);
    CHECK_MSG(back[2] == 0xAB, "the mapped byte holds 0x%02x, want 0xab", back[2]);
    CHECK_MSG(back[1] == 0x11, "the staged byte holds 0x%02x, want 0x11", back[1]);

    // a map of whole words beside a staged one shares nothing: no wait
    glDrawArrays(GL_TRIANGLES, 0, 6);
    BUSY_WRITE(GL_UNIFORM_BUFFER, 261, 1, &x22, 1, 0);

    waits = busyStat(MGL_STAT_GPU_WAITS);
    m = (unsigned char *)glMapBufferRange(GL_UNIFORM_BUFFER, 264, 4, GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT);
    CHECK(m != NULL);
    if (m)
        memset(m, 0xCD, 4);
    glUnmapBuffer(GL_UNIFORM_BUFFER);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);

    glGetBufferSubData(GL_UNIFORM_BUFFER, 260, sizeof back, back);
    CHECK_MSG(back[1] == 0x22, "the staged byte holds 0x%02x, want 0x22", back[1]);
    glGetBufferSubData(GL_UNIFORM_BUFFER, 264, sizeof back, back);
    CHECK_MSG(back[0] == 0xCD && back[3] == 0xCD, "the mapped word holds 0x%02x..0x%02x, want 0xcd", back[0], back[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ubo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A staged write is a pending GPU write of its bytes. A later write of some
// of them, though no draw reads them, must land after it, not under it.
GPU_TEST(buffer, a_write_over_a_pending_staged_write_lands_after_it)
{
    static const float red[4] = { 1, 0, 0, 1 }, staged[2] = { 9.0f, 0.0f }, mine = 7.0f;
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ubo;
    unsigned char c[4];
    float back;

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(BUSY_VS, BUSY_FS_UBO, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferStorage(GL_UNIFORM_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof red, red);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, 256, 16);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    primeTracking(GL_UNIFORM_BUFFER);

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // [252, 260) overlaps the draw's [256, 272), so it is staged; its first
    // word is then a pending GPU write no draw reads
    BUSY_WRITE(GL_UNIFORM_BUFFER, 252, sizeof staged, staged, 1, 0);
    BUSY_WRITE(GL_UNIFORM_BUFFER, 252, sizeof mine, &mine, 1, 0);

    busyPixel(&t, SW / 2, SH / 2, c);
    CHECK_MSG(COL_IS(c, 1, 0, 0), "the draw gave %d,%d,%d, want red", c[0], c[1], c[2]);
    glFinish();
    glGetBufferSubData(GL_UNIFORM_BUFFER, 252, sizeof back, &back);
    CHECK_MSG(back == mine, "byte 252 holds %g, want %g", back, mine);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ubo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Every draw entry point records what it reads. Each one draws reading a
// uniform range, the range is overwritten before anything is flushed, and
// the same entry point draws again: the first draw must show the old bytes
// and the second the new ones.
static const char *const kEntryPoints[] = {
    "DrawArrays", "DrawElements", "DrawRangeElements", "DrawArraysInstanced",
    "DrawElementsInstanced", "DrawElementsBaseVertex", "DrawRangeElementsBaseVertex",
    "DrawElementsInstancedBaseVertex", "DrawArraysIndirect", "DrawElementsIndirect",
    "DrawArraysInstancedBaseInstance", "DrawElementsInstancedBaseInstance",
    "DrawElementsInstancedBaseVertexBaseInstance", "MultiDrawArrays", "MultiDrawElements",
    "MultiDrawElementsBaseVertex", "MultiDrawArraysIndirect", "MultiDrawElementsIndirect", "DrawTransformFeedback",
};

static GLuint gXfb;     // a feedback object that captured six vertices

// draws the six vertices of the quad through entry point e
static void drawThrough(int e)
{
    static const GLint first[1] = { 0 };
    static const GLsizei count[1] = { 6 };
    static const GLint basevertex[1] = { 0 };
    static const void *const indices[1] = { NULL };
    const void *elements_cmd = (const void *)0, *arrays_cmd = (const void *)32;

    switch (e)
    {
        case 0: glDrawArrays(GL_TRIANGLES, 0, 6); break;
        case 1: glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, NULL); break;
        case 2: glDrawRangeElements(GL_TRIANGLES, 0, 5, 6, GL_UNSIGNED_SHORT, NULL); break;
        case 3: glDrawArraysInstanced(GL_TRIANGLES, 0, 6, 1); break;
        case 4: glDrawElementsInstanced(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, NULL, 1); break;
        case 5: glDrawElementsBaseVertex(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, NULL, 0); break;
        case 6: glDrawRangeElementsBaseVertex(GL_TRIANGLES, 0, 5, 6, GL_UNSIGNED_SHORT, NULL, 0); break;
        case 7: glDrawElementsInstancedBaseVertex(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, NULL, 1, 0); break;
        case 8: glDrawArraysIndirect(GL_TRIANGLES, arrays_cmd); break;
        case 9: glDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, elements_cmd); break;
        case 10: glDrawArraysInstancedBaseInstance(GL_TRIANGLES, 0, 6, 1, 0); break;
        case 11: glDrawElementsInstancedBaseInstance(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, NULL, 1, 0); break;
        case 12: glDrawElementsInstancedBaseVertexBaseInstance(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, NULL, 1, 0, 0); break;
        case 13: glMultiDrawArrays(GL_TRIANGLES, first, count, 1); break;
        case 14: glMultiDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_SHORT, indices, 1); break;
        case 15: glMultiDrawElementsBaseVertex(GL_TRIANGLES, count, GL_UNSIGNED_SHORT, indices, 1, basevertex); break;
        case 16: glMultiDrawArraysIndirect(GL_TRIANGLES, arrays_cmd, 1, 0); break;
        case 17: glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, elements_cmd, 1, 0); break;
        case 18: glDrawTransformFeedback(GL_TRIANGLES, gXfb); break;
    }
}

GPU_TEST(buffer, every_draw_entry_point_keeps_the_bytes_it_reads_until_it_has_run)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    static const GLushort idx[6] = { 0, 1, 2, 3, 4, 5 };
    // DrawElementsIndirectCommand at 0, DrawArraysIndirectCommand at 32
    static const GLuint cmds[12] = { 6, 1, 0, 0, 0, 0, 0, 0,   6, 1, 0, 0 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ibo, ind, ubo, xbuf;
    unsigned char c[4];
    const int n = (int)(sizeof kEntryPoints / sizeof kEntryPoints[0]);

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(BUSY_VS, BUSY_FS_UBO, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
    glGenBuffers(1, &ind);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, ind);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof cmds, cmds, GL_STATIC_DRAW);

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferStorage(GL_UNIFORM_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, 256, 16);

    // a capture of the quad's six vertices, for glDrawTransformFeedback
    {
        static const char *const varyings[1] = { "gl_Position" };
        GLuint vs = glCreateShader(GL_VERTEX_SHADER), rec = glCreateProgram();
        GLint ok = 0;

        glShaderSource(vs, 1, &BUSY_VS, NULL);
        glCompileShader(vs);
        glAttachShader(rec, vs);
        glTransformFeedbackVaryings(rec, 1, varyings, GL_INTERLEAVED_ATTRIBS);
        glLinkProgram(rec);
        glGetProgramiv(rec, GL_LINK_STATUS, &ok);
        CHECK(ok);
        glGenBuffers(1, &xbuf);
        glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, xbuf);
        glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 6 * 16, NULL, GL_DYNAMIC_COPY);
        glGenTransformFeedbacks(1, &gXfb);
        glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, gXfb);
        glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, xbuf);
        glUseProgram(rec);
        glEnable(GL_RASTERIZER_DISCARD);
        glBeginTransformFeedback(GL_TRIANGLES);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glEndTransformFeedback();
        glDisable(GL_RASTERIZER_DISCARD);
        glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, 0);
        glDeleteProgram(rec);
        glDeleteShader(vs);
    }

    mgl_target_bind(&t);
    glUseProgram(p);
    primeTracking(GL_UNIFORM_BUFFER);
    glClearColor(0, 0, 0, 1);

    for (int e = 0; e < n; e++)
    {
        glFinish();
        glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof red, red);
        glClear(GL_COLOR_BUFFER_BIT);

        GLuint s0 = busyStat(MGL_STAT_STAGED_BUFFER_WRITES), d0 = busyStat(MGL_STAT_DIRECT_BUFFER_WRITES);

        glViewport(0, 0, SW / 2, SH);
        drawThrough(e);
        glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof green, green);
        glViewport(SW / 2, 0, SW / 2, SH);
        drawThrough(e);

        CHECK_MSG(busyStat(MGL_STAT_STAGED_BUFFER_WRITES) - s0 == 1 && busyStat(MGL_STAT_DIRECT_BUFFER_WRITES) - d0 == 0,
                  "%s: the write into the range it read was not staged", kEntryPoints[e]);
        busyPixel(&t, SW / 4, SH / 2, c);
        CHECK_MSG(COL_IS(c, 1, 0, 0), "%s: first draw gave %d,%d,%d, want red", kEntryPoints[e], c[0], c[1], c[2]);
        busyPixel(&t, 3 * SW / 4, SH / 2, c);
        CHECK_MSG(COL_IS(c, 0, 1, 0), "%s: second draw gave %d,%d,%d, want green", kEntryPoints[e], c[0], c[1], c[2]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ubo);
    glDeleteBuffers(1, &ind);
    glDeleteBuffers(1, &ibo);
    glDeleteTransformFeedbacks(1, &gXfb);
    glDeleteBuffers(1, &xbuf);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- a uniform buffer changed between two draws in one pass ---------- */

// Each draw below covers one half of the target: the left with the first
// state, the right with the second. A stale binding shows as the right half
// in the left half's colour.

static const float UB_RED[4] = { 1, 0, 0, 1 }, UB_GREEN[4] = { 0, 1, 0, 1 };

static GLuint ubSetup(MGLTestTarget *t, GLuint *vao, GLuint *vbo)
{
    char log[1024];
    GLuint p;

    if (!mgl_target_create(t, SW, SH, GL_RGBA8, 0))
        return 0;
    p = mgl_build_program(BUSY_VS, BUSY_FS_UBO, log, sizeof log);
    CHECK_MSG(p != 0, "did not build: %s", log);
    *vao = mgl_fullscreen_quad(vbo);

    mgl_target_bind(t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindVertexArray(*vao);
    glUseProgram(p);
    glEnable(GL_SCISSOR_TEST);
    return p;
}

static void ubDrawHalf(int right)
{
    glScissor(right ? SW / 2 : 0, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

static void ubCheckHalves(const MGLTestTarget *t, const char *what)
{
    unsigned char c[4];

    busyPixel(t, SW / 4, SH / 2, c);
    CHECK_MSG(COL_IS(c, 1, 0, 0), "%s: left %d,%d,%d, want red", what, c[0], c[1], c[2]);
    busyPixel(t, 3 * SW / 4, SH / 2, c);
    CHECK_MSG(COL_IS(c, 0, 1, 0), "%s: right %d,%d,%d, want green", what, c[0], c[1], c[2]);
}

static void ubTeardown(MGLTestTarget *t, GLuint p, GLuint vao, GLuint vbo)
{
    glDisable(GL_SCISSOR_TEST);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(t);
}

GPU_TEST(buffer_uniform, a_ubo_range_moved_between_draws_reads_the_new_range)
{
    // a Metal buffer, then a buffer small enough to be sent inline
    static const GLsizeiptr sizes[2] = { 64 * 1024, 1024 };
    GLint align = 0;

    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &align);

    for (int k = 0; k < 2; k++)
    {
        MGLTestTarget t;
        GLuint p, vao, vbo, ubo;
        GLintptr second = align > 256 ? align : 256;

        if (!(p = ubSetup(&t, &vao, &vbo))) SKIP("no target");

        glGenBuffers(1, &ubo);
        glBindBuffer(GL_UNIFORM_BUFFER, ubo);
        glBufferData(GL_UNIFORM_BUFFER, sizes[k], NULL, GL_DYNAMIC_DRAW);
        glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof UB_RED, UB_RED);
        glBufferSubData(GL_UNIFORM_BUFFER, second, sizeof UB_GREEN, UB_GREEN);

        glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, 0, 16);
        ubDrawHalf(0);
        glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, second, 16);
        ubDrawHalf(1);

        ubCheckHalves(&t, k ? "1 KiB" : "64 KiB");
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        glDeleteBuffers(1, &ubo);
        ubTeardown(&t, p, vao, vbo);
    }
}

GPU_TEST(buffer_uniform, a_ubo_orphaned_between_draws_reads_the_new_contents)
{
    static const GLsizeiptr sizes[2] = { 64 * 1024, 1024 };

    for (int k = 0; k < 2; k++)
    {
        MGLTestTarget t;
        GLuint p, vao, vbo, ubo;

        if (!(p = ubSetup(&t, &vao, &vbo))) SKIP("no target");

        glGenBuffers(1, &ubo);
        glBindBuffer(GL_UNIFORM_BUFFER, ubo);
        glBufferData(GL_UNIFORM_BUFFER, sizes[k], NULL, GL_DYNAMIC_DRAW);
        glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof UB_RED, UB_RED);
        glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
        ubDrawHalf(0);

        glBufferData(GL_UNIFORM_BUFFER, sizes[k], NULL, GL_DYNAMIC_DRAW);
        glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof UB_GREEN, UB_GREEN);
        ubDrawHalf(1);

        ubCheckHalves(&t, k ? "1 KiB" : "64 KiB");
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        glDeleteBuffers(1, &ubo);
        ubTeardown(&t, p, vao, vbo);
    }
}

// glCopyBufferSubData and glCopyNamedBufferSubData into a UBO between two
// draws: the second reads the copied bytes, whether the block is small enough
// to go inline or is sent as a buffer.
GPU_TEST(buffer_uniform, a_ubo_written_by_a_copy_between_draws_reads_the_copy)
{
    static const GLsizeiptr sizes[3] = { 16, 1024, 64 * 1024 };

    for (int named = 0; named < 2; named++)
        for (int k = 0; k < 3; k++)
        {
            MGLTestTarget t;
            GLuint p, vao, vbo, ubo, src;
            char why[64];

            if (!(p = ubSetup(&t, &vao, &vbo))) SKIP("no target");

            glGenBuffers(1, &src);
            glBindBuffer(GL_COPY_READ_BUFFER, src);
            glBufferData(GL_COPY_READ_BUFFER, sizeof UB_GREEN, UB_GREEN, GL_STATIC_DRAW);

            glGenBuffers(1, &ubo);
            glBindBuffer(GL_UNIFORM_BUFFER, ubo);
            glBufferData(GL_UNIFORM_BUFFER, sizes[k], NULL, GL_DYNAMIC_DRAW);
            glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof UB_RED, UB_RED);
            glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
            ubDrawHalf(0);

            if (named)
                glCopyNamedBufferSubData(src, ubo, 0, 0, sizeof UB_GREEN);
            else
                glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_UNIFORM_BUFFER, 0, 0, sizeof UB_GREEN);
            ubDrawHalf(1);

            snprintf(why, sizeof why, "%s, %ld bytes", named ? "named copy" : "copy", (long)sizes[k]);
            ubCheckHalves(&t, why);
            CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

            glDeleteBuffers(1, &ubo);
            glDeleteBuffers(1, &src);
            ubTeardown(&t, p, vao, vbo);
        }
}

GPU_TEST(buffer_uniform, a_ubo_deleted_and_regenerated_reads_the_new_one)
{
    MGLTestTarget t;
    GLuint p, vao, vbo, ubo, again;

    if (!(p = ubSetup(&t, &vao, &vbo))) SKIP("no target");

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, 1024, NULL, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof UB_RED, UB_RED);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
    ubDrawHalf(0);

    glDeleteBuffers(1, &ubo);
    glGenBuffers(1, &again);
    // the name may or may not come back; either way the draw reads the new buffer
    glBindBuffer(GL_UNIFORM_BUFFER, again);
    glBufferData(GL_UNIFORM_BUFFER, 1024, NULL, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof UB_GREEN, UB_GREEN);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, again);
    ubDrawHalf(1);

    ubCheckHalves(&t, again == ubo ? "same name" : "new name");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteBuffers(1, &again);
    ubTeardown(&t, p, vao, vbo);
}

// A uniform buffer bound with no render pass open, then a dispatch, then a
// draw: the dispatch takes its own buffers, and the draw still maps the new
// binding.
GPU_TEST(buffer_uniform, a_ubo_bound_before_a_dispatch_is_read_by_the_next_draw)
{
    static const char *CS =
        "#version 430\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 1) buffer Out { uint marker; };\n"
        "void main() { marker = 7u; }\n";
    MGLTestTarget t;
    char log[1024] = { 0 };
    GLuint p, cs, vao, vbo, ubo[2], ssbo, marker = 0;

    if (!(p = ubSetup(&t, &vao, &vbo))) SKIP("no target");
    cs = mgl_build_compute_program(CS, log, sizeof log);
    CHECK_MSG(cs != 0, "compute did not build: %s", log);

    glGenBuffers(2, ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo[0]);
    glBufferData(GL_UNIFORM_BUFFER, sizeof UB_RED, UB_RED, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo[1]);
    glBufferData(GL_UNIFORM_BUFFER, sizeof UB_GREEN, UB_GREEN, GL_DYNAMIC_DRAW);
    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof marker, &marker, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, ssbo);

    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo[0]);
    ubDrawHalf(0);
    glFinish();

    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo[1]);
    glUseProgram(cs);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glUseProgram(p);
    ubDrawHalf(1);

    ubCheckHalves(&t, "after a dispatch");
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof marker, &marker);
    CHECK_MSG(marker == 7u, "the dispatch wrote %u, want 7", marker);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(cs);
    glDeleteBuffers(2, ubo);
    glDeleteBuffers(1, &ssbo);
    ubTeardown(&t, p, vao, vbo);
}

// One stage sending the buffer must not hide the new contents from the other.
GPU_TEST(buffer_uniform, one_small_ubo_read_by_both_stages_updates_both)
{
    static const char *VS2 =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "layout(std140, binding = 0) uniform B { vec4 offset; vec4 colour; };\n"
        "void main() { gl_Position = vec4(pos.x * 0.5 + offset.x, pos.y, 0.0, 1.0); }\n";
    static const char *FS2 =
        "#version 460 core\n"
        "layout(std140, binding = 0) uniform B { vec4 offset; vec4 colour; };\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = colour; }\n";
    const float left[8] = { -0.5f, 0, 0, 0,  1, 0, 0, 1 };
    const float right[8] = { 0.5f, 0, 0, 0,  0, 1, 0, 1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ubo;

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS2, FS2, log, sizeof log);
    CHECK_MSG(p != 0, "did not build: %s", log);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, 1024, NULL, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof left, left);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindVertexArray(vao);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof right, right);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    ubCheckHalves(&t, "both stages");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteBuffers(1, &ubo);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// The block's binding changed between draws in one pass with nothing else
// changed: each draw reads the buffer at the binding point the block has then
// (§7.6.2 / §7.8: the binding is program state used by the next draw). Both
// buffers are drawn from, and their uploads consumed, before the switches, so
// no pending upload can make the binder run: the remap alone must. A 16-byte
// buffer goes inline (setFragmentBytes), a 64 KB one is bound as a buffer.
GPU_TEST(buffer_uniform, a_block_binding_change_between_draws_reaches_the_next_draw)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(std140, binding = 0) uniform Colour { vec4 colour; };\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() { o = colour; }\n";
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    static const GLsizeiptr sizes[2] = { 16, 65536 };
    // binding point of each column's draw: green, red, green
    static const GLuint col_binding[3] = { 1, 0, 1 };
    char log[1024];
    MGLTestTarget t;
    GLuint prog, vao, vbo, bufs[2], blk;
    unsigned char *px, c[4];

    if (!mgl_target_create(&t, 24, 16, GL_RGBA8, 0)) { CHECK(0); return; }
    prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    if (!prog) { mgl_target_destroy(&t); return; }
    blk = glGetUniformBlockIndex(prog, "Colour");
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(prog);

    // per size: all three draws in one pass, then with a glFlush before the last
    for (int run = 0; run < 4; run++)
    {
        GLsizeiptr size = sizes[run >> 1];
        int flush = run & 1;

        glGenBuffers(2, bufs);
        for (int i = 0; i < 2; i++)
        {
            glBindBuffer(GL_UNIFORM_BUFFER, bufs[i]);
            glBufferData(GL_UNIFORM_BUFFER, size, NULL, GL_STATIC_DRAW);
            glBufferSubData(GL_UNIFORM_BUFFER, 0, 16, i ? green : red);
            glBindBufferBase(GL_UNIFORM_BUFFER, (GLuint)i, bufs[i]);
        }
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);

        // read both buffers once, so neither has an upload left to send
        glViewport(0, 0, 24, 16);
        glUniformBlockBinding(prog, blk, 0);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glUniformBlockBinding(prog, blk, 1);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glFinish();

        for (int col = 0; col < 3; col++)
        {
            glUniformBlockBinding(prog, blk, col_binding[col]);
            if (flush && col == 2)
                glFlush();
            glViewport(col * 8, 0, 8, 16);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        px = mgl_read_rgba8(&t);
        CHECK(px != NULL);
        for (int col = 0; px && col < 3; col++)
        {
            int want_green = col_binding[col] == 1;

            mgl_pixel_at(px, &t, col * 8 + 4, 8, c);
            CHECK_MSG(want_green ? (c[1] > 250 && c[0] < 5) : (c[0] > 250 && c[1] < 5),
                      "%ld bytes, flush %d: draw %d read %d,%d,%d, want %s (binding %u)",
                      (long)size, flush, col, c[0], c[1], c[2], want_green ? "green" : "red",
                      col_binding[col]);
        }
        free(px);

        for (int i = 0; i < 2; i++)
            glBindBufferBase(GL_UNIFORM_BUFFER, (GLuint)i, 0);
        glDeleteBuffers(2, bufs);
    }

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// A fragment stage with more samplers than Metal's 16 reads its textures
// through a table in a fragment buffer slot; the next program's uniform block
// in that slot has to be sent again, not taken as still there (§7.6, §5.3.3
// rule 1). One pass: B, T, B; the last B draw reads its own block. 16 bytes go
// inline, 64 KB as a buffer.
GPU_TEST(buffer_uniform, a_texture_table_program_between_two_block_draws_leaves_the_block_alone)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs_table =
        "#version 460 core\n"
        "uniform sampler2D s[17];\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() { vec4 c = vec4(0); for (int i = 0; i < 17; i++) c += texture(s[i], vec2(0.5)); o = c / 17.0; }\n";
    static const char *fs_block =
        "#version 460 core\n"
        "layout(std140, binding = 0) uniform C { vec4 colour; };\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() { o = colour; }\n";
    static const unsigned char blue[4] = { 0, 0, 255, 255 };
    static const float green[4] = { 0, 1, 0, 1 };
    static const GLsizeiptr sizes[2] = { 16, 65536 };
    GLint units[17];
    char log[2048] = "";
    GLuint tp = mgl_build_program(vs, fs_table, log, sizeof log);
    GLuint bp = mgl_build_program(vs, fs_block, log, sizeof log);
    MGLTestTarget t;
    GLuint tex, ubo, vao, vbo;

    CHECK_MSG(tp && bp, "did not build: %s", log);
    if (!tp || !bp || !mgl_target_create(&t, 24, 8, GL_RGBA8, 0))
        return;

    glGenTextures(1, &tex);
    for (int i = 0; i < 17; i++)
    {
        glActiveTexture(GL_TEXTURE0 + (GLenum)i);
        glBindTexture(GL_TEXTURE_2D, tex);
        units[i] = i;
    }
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, blue);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glActiveTexture(GL_TEXTURE0);
    glUseProgram(tp);
    glUniform1iv(glGetUniformLocation(tp, "s"), 17, units);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);

    for (int k = 0; k < 2; k++)
    {
        unsigned char *px, c[4];

        glGenBuffers(1, &ubo);
        glBindBuffer(GL_UNIFORM_BUFFER, ubo);
        glBufferData(GL_UNIFORM_BUFFER, sizes[k], NULL, GL_STATIC_DRAW);
        glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof green, green);
        glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);

        for (int col = 0; col < 3; col++)
        {
            glUseProgram(col == 1 ? tp : bp);
            glViewport(col * 8, 0, 8, 8);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        px = mgl_read_rgba8(&t);
        CHECK(px != NULL);
        for (int col = 0; px && col < 3; col++)
        {
            int want_blue = col == 1;

            mgl_pixel_at(px, &t, col * 8 + 4, 4, c);
            CHECK_MSG(want_blue ? (c[2] > 250 && c[1] < 5) : (c[1] > 250 && c[2] < 5),
                      "%ld bytes: draw %d is %d,%d,%d, want %s", (long)sizes[k], col, c[0], c[1], c[2],
                      want_blue ? "blue" : "green");
        }
        free(px);

        glBindBufferBase(GL_UNIFORM_BUFFER, 0, 0);
        glDeleteBuffers(1, &ubo);
    }

    glUseProgram(0);
    for (int i = 16; i >= 0; i--)
    {
        glActiveTexture(GL_TEXTURE0 + (GLenum)i);
        glBindTexture(GL_TEXTURE_2D, 0);
    }
    glDeleteTextures(1, &tex);
    glDeleteProgram(tp);
    glDeleteProgram(bp);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- glCopyBufferSubData out of a pending staged write ---------- */

// A draw whose fragment stage reads the uniform block in a long loop: the
// copy that rewrites the block's bytes waits for that stage.
static const char *SLOW_FS_UBO =
    "#version 460 core\n"
    "layout(std140, binding = 0) uniform Colour { vec4 colour; };\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() {\n"
    "    float a = colour.x + gl_FragCoord.x * 0.001;\n"
    "    for (int i = 0; i < 64; i++)\n"
    "        a = fract(sin(a * 1.37 + gl_FragCoord.y * 0.01 + float(i)) * 43758.5);\n"
    "    frag = vec4(a, 0.0, 0.0, 1.0);\n"
    "}\n";

// A 1 MiB uniform buffer bound at [256, 272), red, with exact busy ranges; a
// draw reads it and green is then written there, staged. With slow set, a
// slow draw reading the block on a large target of its own goes first. Leaves
// the program, vertex array and target bound.
static GLuint copyStagedSourceAfter(MGLTestTarget *t, GLuint *p, GLuint *vao, GLuint *vbo, int slow)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    char log[1024];
    GLuint src;

    *p = mgl_build_program(BUSY_VS, BUSY_FS_UBO, log, sizeof log);
    CHECK_MSG(*p, "%s", log);
    *vao = mgl_fullscreen_quad(vbo);

    glGenBuffers(1, &src);
    glBindBuffer(GL_UNIFORM_BUFFER, src);
    glBufferStorage(GL_UNIFORM_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof red, red);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, src, 256, 16);

    mgl_target_bind(t);
    glBindVertexArray(*vao);
    glUseProgram(*p);
    primeTracking(GL_UNIFORM_BUFFER);

    if (slow)
    {
        MGLTestTarget big;
        GLuint sp = mgl_build_program(BUSY_VS, SLOW_FS_UBO, log, sizeof log);

        CHECK_MSG(sp, "%s", log);
        if (sp && mgl_target_create(&big, 2048, 2048, GL_RGBA8, 0))
        {
            glUseProgram(sp);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            mgl_target_bind(t);
            glUseProgram(*p);
            mgl_target_destroy(&big);
        }
        glDeleteProgram(sp);
    }

    glDrawArrays(GL_TRIANGLES, 0, 6);
    BUSY_WRITE(GL_UNIFORM_BUFFER, 256, sizeof green, green, 1, 0);
    return src;
}

static GLuint copyStagedSource(MGLTestTarget *t, GLuint *p, GLuint *vao, GLuint *vbo)
{
    return copyStagedSourceAfter(t, p, vao, vbo, 0);
}

static void copyStagedFree(MGLTestTarget *t, GLuint p, GLuint vao, GLuint vbo, GLuint src)
{
    glDeleteProgram(p);
    glDeleteBuffers(1, &src);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(t);
}

GPU_TEST(buffer, a_copy_within_one_buffer_runs_on_the_gpu)
{
    static const float green[4] = { 0, 1, 0, 1 };
    MGLTestTarget t;
    GLuint p, vao, vbo, src, waits, commits;
    float back[4];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    src = copyStagedSource(&t, &p, &vao, &vbo);

    glBindBuffer(GL_COPY_READ_BUFFER, src);
    glBindBuffer(GL_COPY_WRITE_BUFFER, src);

    // recorded as a blit behind the staged write: nothing is sent and
    // nothing waited for, which the CPU path would have to do
    waits = busyStat(MGL_STAT_GPU_WAITS);
    commits = busyStat(MGL_STAT_COMMITS);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 256, 8192, 16);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);
    CHECK_EQ_UINT(busyStat(MGL_STAT_COMMITS) - commits, 0);

    // the read sends the copy and has its bytes. It waits at most once: none
    // is counted when the command buffer has already completed by the time
    // the read looks, which a blit this small can
    glGetBufferSubData(GL_COPY_READ_BUFFER, 8192, sizeof back, back);
    CHECK_MSG(memcmp(back, green, sizeof back) == 0, "the copy read %g,%g,%g,%g, want green",
              back[0], back[1], back[2], back[3]);
    CHECK_EQ_UINT(busyStat(MGL_STAT_COMMITS) - commits, 1);
    CHECK_MSG(busyStat(MGL_STAT_GPU_WAITS) - waits <= 1, "the read waited %u times, want at most 1",
              busyStat(MGL_STAT_GPU_WAITS) - waits);
    glGetBufferSubData(GL_COPY_READ_BUFFER, 256, sizeof back, back);
    CHECK_MSG(memcmp(back, green, sizeof back) == 0, "the source read %g,%g,%g,%g, want green",
              back[0], back[1], back[2], back[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // the same range, and overlapping ones, are still refused
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 256, 256, 16);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 256, 260, 16);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    copyStagedFree(&t, p, vao, vbo, src);
}

GPU_TEST(buffer, an_unaligned_copy_out_of_a_staged_write_takes_the_cpu_path)
{
    static const float green[4] = { 0, 1, 0, 1 };
    MGLTestTarget t;
    GLuint p, vao, vbo, src, dst, waits, commits;
    unsigned char back[6];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    src = copyStagedSourceAfter(&t, &p, &vao, &vbo, 1);

    glGenBuffers(1, &dst);
    glBindBuffer(GL_COPY_WRITE_BUFFER, dst);
    glBufferData(GL_COPY_WRITE_BUFFER, 64 * 1024, NULL, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_COPY_READ_BUFFER, src);

    // the CPU path sends the staged write and waits for it: one commit, and
    // at most one wait (none is counted when the command buffer has already
    // completed by the time it looks). The bytes read back below show that it
    // waited: the slow draw ahead holds the staged write back, so a copy that
    // does not wait copies the old red
    waits = busyStat(MGL_STAT_GPU_WAITS);
    commits = busyStat(MGL_STAT_COMMITS);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 258, 2, 6);
    CHECK_EQ_UINT(busyStat(MGL_STAT_COMMITS) - commits, 1);
    CHECK_MSG(busyStat(MGL_STAT_GPU_WAITS) - waits <= 1, "the copy waited %u times, want at most 1",
              busyStat(MGL_STAT_GPU_WAITS) - waits);

    glGetBufferSubData(GL_COPY_WRITE_BUFFER, 2, sizeof back, back);
    CHECK(memcmp(back, (const unsigned char *)green + 2, sizeof back) == 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteBuffers(1, &dst);
    copyStagedFree(&t, p, vao, vbo, src);
}

GPU_TEST(buffer, a_copy_into_a_small_buffer_out_of_a_staged_write_takes_the_cpu_path)
{
    static const float blue[4] = { 0, 0, 1, 1 };
    MGLTestTarget t;
    GLuint p, vao, vbo, src, dst, waits, commits;
    unsigned char c[4];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    src = copyStagedSource(&t, &p, &vao, &vbo);

    // a 1 KiB uniform buffer is read from its CPU copy as draws are encoded
    glGenBuffers(1, &dst);
    glBindBuffer(GL_COPY_WRITE_BUFFER, dst);
    glBufferData(GL_COPY_WRITE_BUFFER, 1024, NULL, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof blue, blue);
    glBindBuffer(GL_COPY_READ_BUFFER, src);

    // as above: one commit, at most one wait
    waits = busyStat(MGL_STAT_GPU_WAITS);
    commits = busyStat(MGL_STAT_COMMITS);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 256, 0, 16);
    CHECK_EQ_UINT(busyStat(MGL_STAT_COMMITS) - commits, 1);
    CHECK_MSG(busyStat(MGL_STAT_GPU_WAITS) - waits <= 1, "the copy waited %u times, want at most 1",
              busyStat(MGL_STAT_GPU_WAITS) - waits);

    glBindBufferRange(GL_UNIFORM_BUFFER, 0, dst, 0, 16);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    busyPixel(&t, SW / 2, SH / 2, c);
    CHECK_MSG(COL_IS(c, 0, 1, 0), "the draw gave %d,%d,%d, want the copied green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteBuffers(1, &dst);
    copyStagedFree(&t, p, vao, vbo, src);
}

// A persistent mapping is rewritten through its pointer without fences in
// rings; a copy out of it takes the bytes it holds when the copy is made.
GPU_TEST(buffer, a_copy_out_of_a_persistent_buffer_stays_immediate)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 }, blue[4] = { 0, 0, 1, 1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, src, dst;
    float back[4], *m;

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(BUSY_VS, BUSY_FS_UBO, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &src);
    glBindBuffer(GL_COPY_READ_BUFFER, src);
    glBufferStorage(GL_COPY_READ_BUFFER, 4096, NULL, GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
    m = (float *)glMapBufferRange(GL_COPY_READ_BUFFER, 0, 4096,
                                  GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
    CHECK(m != NULL);
    if (m == NULL)
        return;
    memcpy(m, green, sizeof green);

    // too large to rename, so the CPU path waits for the draw reading it
    glGenBuffers(1, &dst);
    glBindBuffer(GL_UNIFORM_BUFFER, dst);
    glBufferStorage(GL_UNIFORM_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof red, red);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, dst, 0, 16);
    glBindBuffer(GL_COPY_WRITE_BUFFER, dst);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 0, 16);
    memcpy(m, blue, sizeof blue);

    glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof back, back);
    CHECK_MSG(memcmp(back, green, sizeof back) == 0, "the copy read %g,%g,%g,%g, want the green it held",
              back[0], back[1], back[2], back[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUnmapBuffer(GL_COPY_READ_BUFFER);
    glDeleteBuffers(1, &dst);
    glDeleteBuffers(1, &src);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- a block with nothing (or too little) bound still draws ---------- */

// GL 4.6 §7.6.3: a block whose binding point holds no buffer, or one smaller
// than UNIFORM_BLOCK_DATA_SIZE, gives undefined values (§6.4), not an error,
// and the draw still happens. These shaders read the block in both stages but
// write a colour that does not depend on what they read.
static const char *UNBOUND_UBO_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 p;\n"
    "layout(std140, binding = 7) uniform Far { vec4 w[4096]; } far;\n"
    "void main() { gl_Position = vec4(p, 0.0, 1.0) + 0.0 * far.w[gl_VertexID & 4095]; }\n";
static const char *UNBOUND_UBO_FS =
    "#version 460 core\n"
    "layout(std140, binding = 3) uniform Near { vec4 v[64]; } near;\n"
    "out vec4 o;\n"
    "void main() { o = vec4(0.0, 1.0, 0.0, 1.0) + 0.0 * near.v[int(gl_FragCoord.x) & 63]; }\n";

GPU_TEST(buffer_uniform, a_draw_whose_blocks_have_nothing_bound_still_draws)
{
    static const unsigned char green[4] = { 0, 255, 0, 255 };
    char log[2048] = "", why[512];
    GLuint prog = mgl_build_program(UNBOUND_UBO_VS, UNBOUND_UBO_FS, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, 0);
    glBindBufferBase(GL_UNIFORM_BUFFER, 7, 0);
    CHECK_MSG(mgl_draw_three_ways(prog, green, why, sizeof why) == 0, "unbound blocks: %s", why);
    glDeleteProgram(prog);
}

GPU_TEST(buffer_uniform, a_draw_whose_blocks_have_too_small_buffers_still_draws)
{
    static const unsigned char green[4] = { 0, 255, 0, 255 };
    static const GLfloat bytes[4] = { 0, 0, 0, 0 };
    char log[2048] = "", why[512];
    GLuint prog = mgl_build_program(UNBOUND_UBO_VS, UNBOUND_UBO_FS, log, sizeof log);
    GLuint small[2];

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    // 16 bytes for blocks of 1 KiB and 64 KiB: one sent inline, one large
    // enough to need a Metal buffer behind a 16-byte range
    glGenBuffers(2, small);
    glBindBuffer(GL_UNIFORM_BUFFER, small[0]);
    glBufferData(GL_UNIFORM_BUFFER, sizeof bytes, bytes, GL_STATIC_DRAW);
    glBindBuffer(GL_UNIFORM_BUFFER, small[1]);
    glBufferData(GL_UNIFORM_BUFFER, 128 * 1024, NULL, GL_STATIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, small[0]);
    glBindBufferRange(GL_UNIFORM_BUFFER, 7, small[1], 128 * 1024 - 256, 16);
    CHECK_MSG(mgl_draw_three_ways(prog, green, why, sizeof why) == 0, "small buffers: %s", why);
    glDeleteBuffers(2, small);
    glDeleteProgram(prog);
}

// Binding a buffer after draws that had none goes back to reading it
GPU_TEST(buffer_uniform, a_block_bound_after_unbound_draws_is_read)
{
    static const char *fs =
        "#version 460 core\n"
        "layout(std140, binding = 3) uniform Near { vec4 c; } near;\n"
        "out vec4 o;\n"
        "void main() { o = near.c; }\n";
    static const unsigned char black[4] = { 0, 0, 0, 0 }, blue[4] = { 0, 0, 255, 255 };
    static const GLfloat c[4] = { 0, 0, 1, 1 };
    char log[2048] = "", why[512];
    GLuint prog = mgl_build_program(UNBOUND_UBO_VS, fs, log, sizeof log);
    GLuint b = 0;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, 0);
    glBindBufferBase(GL_UNIFORM_BUFFER, 7, 0);
    // nothing bound reads the stand-in's zeros
    CHECK_MSG(mgl_draw_three_ways(prog, black, why, sizeof why) == 0, "unbound: %s", why);
    glGenBuffers(1, &b);
    glBindBuffer(GL_UNIFORM_BUFFER, b);
    glBufferData(GL_UNIFORM_BUFFER, sizeof c, c, GL_STATIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, b);
    CHECK_MSG(mgl_draw_three_ways(prog, blue, why, sizeof why) == 0, "bound: %s", why);
    glDeleteBuffers(1, &b);
    glDeleteProgram(prog);
}

// glDeleteBuffers unbinds the buffer from every binding point of this context
// (§5.1.2): the block then has nothing bound, which is still no reason to drop
// the next draw
GPU_TEST(buffer_uniform, a_draw_after_its_block_buffer_is_deleted_still_draws)
{
    static const char *fs =
        "#version 460 core\n"
        "layout(std140, binding = 3) uniform Near { vec4 c; } near;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0.0, 1.0, 0.0, 1.0) + 0.0 * near.c; }\n";
    static const unsigned char green[4] = { 0, 255, 0, 255 };
    static const GLfloat c[4] = { 0, 0, 1, 1 };
    char log[2048] = "", why[512];
    GLuint prog = mgl_build_program(UNBOUND_UBO_VS, fs, log, sizeof log);
    GLuint b[2] = { 0, 0 };

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    glGenBuffers(2, b);
    for (int i = 0; i < 2; i++)
    {
        glBindBuffer(GL_UNIFORM_BUFFER, b[i]);
        glBufferData(GL_UNIFORM_BUFFER, i ? 64 * 1024 : (GLsizeiptr)sizeof c, NULL, GL_STATIC_DRAW);
        glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof c, c);
    }
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, b[0]);
    glBindBufferBase(GL_UNIFORM_BUFFER, 7, b[1]);
    CHECK_MSG(mgl_draw_three_ways(prog, green, why, sizeof why) == 0, "bound: %s", why);

    // the same again with nothing changed between the draw and the delete
    {
        MGLTestTarget t;
        GLuint vao, vbo;
        unsigned char *px;

        if (!mgl_target_create(&t, 8, 4, GL_RGBA8, 0)) SKIP("no target");
        mgl_target_bind(&t);
        glClearColor(0, 0, 0, 0);
        glClear(GL_COLOR_BUFFER_BIT);
        vao = mgl_fullscreen_quad(&vbo);
        glUseProgram(prog);
        glViewport(0, 0, 4, 4);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glDeleteBuffers(2, b);
        // a new pass binds every slot again from the maps
        glFlush();
        glViewport(4, 0, 4, 4);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        px = mgl_read_rgba8(&t);
        for (int x = 2; px && x < 8; x += 4)
        {
            unsigned char got[4];

            mgl_pixel_at(px, &t, x, 2, got);
            CHECK_MSG(got[1] == 255, "draw %d after the delete wrote %u,%u,%u", x / 4, got[0], got[1], got[2]);
        }
        free(px);
        glUseProgram(0);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
        mgl_target_destroy(&t);
    }

    glDeleteProgram(prog);
}

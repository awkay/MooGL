/*
 * test_query_xfb.c
 * MGL
 *
 * Query buffer object writes and the transform feedback object state machine:
 * begin / end / pause / resume, object creation, and state queries.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

/* GL 4.6 section 13.2.2: BeginTransformFeedback needs an active program that
   records varyings and a buffer bound for them to go into. These tests are
   about the state machine, so they set that much up and leave it bound. */
static GLuint xfbReadyProgram(GLuint *buf_out)
{
    static const char *vs =
        "#version 410\n"
        "layout(location=0) in vec2 p;\n"
        "out vec4 captured;\n"
        "void main(){ captured = vec4(p,0,1); gl_Position = vec4(p,0,1); }\n";
    static const char *fs =
        "#version 410\n"
        "out vec4 o;\n"
        "void main(){ o = vec4(1); }\n";
    static const char *varyings[] = { "captured" };
    GLuint v = glCreateShader(GL_VERTEX_SHADER);
    GLuint f = glCreateShader(GL_FRAGMENT_SHADER);
    GLuint p = glCreateProgram();
    GLuint b = 0;

    glShaderSource(v, 1, &vs, NULL); glCompileShader(v);
    glShaderSource(f, 1, &fs, NULL); glCompileShader(f);
    glAttachShader(p, v); glAttachShader(p, f);
    glTransformFeedbackVaryings(p, 1, varyings, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(p);
    glUseProgram(p);

    glGenBuffers(1, &b);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, b);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 4096, NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b);

    mgl_drain_errors();

    if (buf_out)
        *buf_out = b;

    return p;
}

/* ---------- transform feedback begin / end / pause / resume ---------- */

GPU_TEST(query_xfb, begin_end_pause_resume)
{
    GLuint t = 0, buf = 0;

    glGenTransformFeedbacks(1, &t);
    CHECK(t != 0);

    // nothing to record yet: no program, no varyings, no buffer
    glBeginTransformFeedback(GL_POINTS);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, t);
    xfbReadyProgram(&buf);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buf);

    // begin with a valid primitive mode
    glBeginTransformFeedback(GL_POINTS);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // double begin
    glBeginTransformFeedback(GL_POINTS);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // pause
    glPauseTransformFeedback();
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // double pause
    glPauseTransformFeedback();
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // resume
    glResumeTransformFeedback();
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // resume when not paused
    glResumeTransformFeedback();
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // end while active
    glEndTransformFeedback();
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // double end
    glEndTransformFeedback();
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // pause with nothing active
    glPauseTransformFeedback();
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // resume with nothing active
    glResumeTransformFeedback();
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // begin with an invalid primitive mode
    // Spec: only GL_POINTS, GL_LINES, GL_TRIANGLES are valid.
    // MGL does not validate primitiveMode, so this will NOT produce
    // GL_INVALID_ENUM and the assertion below will FAIL.
    glBeginTransformFeedback(GL_TRIANGLE_STRIP);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    // end it so the state machine is clean for deletion
    mgl_drain_errors();
    glEndTransformFeedback();
    mgl_drain_errors();

    glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, 0);
    glDeleteTransformFeedbacks(1, &t);
}

GPU_TEST(query_xfb, begin_with_lines_and_triangles)
{
    GLuint t = 0, buf = 0;

    glGenTransformFeedbacks(1, &t);
    glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, t);
    xfbReadyProgram(&buf);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buf);

    // GL_LINES and GL_TRIANGLES are also valid per spec
    glBeginTransformFeedback(GL_LINES);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glEndTransformFeedback();

    glBeginTransformFeedback(GL_TRIANGLES);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glEndTransformFeedback();

    glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, 0);
    glDeleteTransformFeedbacks(1, &t);
}

/* ---------- glCreateTransformFeedbacks ---------- */

GPU_TEST(query_xfb, create_transform_feedbacks)
{
    GLuint ids[3] = { 0 };

    glCreateTransformFeedbacks(3, ids);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    for (int i = 0; i < 3; i++)
    {
        CHECK_MSG(ids[i] != 0, "create xfb %d got name 0", i);
        CHECK_EQ_INT(glIsTransformFeedback(ids[i]), GL_TRUE);
    }

    // names must be distinct
    CHECK(ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2]);

    // negative count
    glCreateTransformFeedbacks(-1, ids);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteTransformFeedbacks(3, ids);
}

/* ---------- glGetTransformFeedbackiv ---------- */

GPU_TEST(query_xfb, get_transform_feedbackiv)
{
    GLuint t = 0;
    GLint v = -1;

    // invalid xfb name
    glGetTransformFeedbackiv(9999, GL_TRANSFORM_FEEDBACK_PAUSED, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glGenTransformFeedbacks(1, &t);
    glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, t);

    {
        GLuint buf = 0;

        xfbReadyProgram(&buf);
        glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buf);
    }

    // default state: not active, not paused
    glGetTransformFeedbackiv(t, GL_TRANSFORM_FEEDBACK_ACTIVE, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(v, GL_FALSE);

    glGetTransformFeedbackiv(t, GL_TRANSFORM_FEEDBACK_PAUSED, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(v, GL_FALSE);

    // after begin: active
    glBeginTransformFeedback(GL_POINTS);
    glGetTransformFeedbackiv(t, GL_TRANSFORM_FEEDBACK_ACTIVE, &v);
    CHECK_EQ_INT(v, GL_TRUE);

    // after pause: paused
    glPauseTransformFeedback();
    glGetTransformFeedbackiv(t, GL_TRANSFORM_FEEDBACK_PAUSED, &v);
    CHECK_EQ_INT(v, GL_TRUE);

    glResumeTransformFeedback();
    glEndTransformFeedback();

    // bad pname
    glGetTransformFeedbackiv(t, 0x9999, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, 0);
    glDeleteTransformFeedbacks(1, &t);
}

/* ---------- glGetQueryObjecti64v ---------- */

GPU_TEST(query_xfb, get_query_object_i64v)
{
    GLuint q = 0;
    GLint64 result = -1;

    // invalid query id
    glGetQueryObjecti64v(9999, GL_QUERY_RESULT, &result);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glGenQueries(1, &q);
    glBeginQuery(GL_SAMPLES_PASSED, q);
    glEndQuery(GL_SAMPLES_PASSED);

    // read result as 64-bit int
    glGetQueryObjecti64v(q, GL_QUERY_RESULT, &result);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // result is zero because nothing was drawn
    CHECK_EQ_INT((int)result, 0);

    // QUERY_RESULT_AVAILABLE
    GLint64 avail = 0;
    glGetQueryObjecti64v(q, GL_QUERY_RESULT_AVAILABLE, &avail);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT((int)avail, 1);

    // bad pname
    glGetQueryObjecti64v(q, 0x9999, &result);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    // NULL params
    glGetQueryObjecti64v(q, GL_QUERY_RESULT, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteQueries(1, &q);
}

/* ---------- glGetQueryBufferObjectiv / i64v / ui64v ---------- */

GPU_TEST(query_xfb, get_query_buffer_object)
{
    GLuint q = 0, b = 0;
    GLint ival = -1;
    GLint64 i64val = -1;
    GLuint64 ui64val = 0;

    glGenQueries(1, &q);
    glBeginQuery(GL_SAMPLES_PASSED, q);
    glEndQuery(GL_SAMPLES_PASSED);

    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, 64, NULL, GL_STATIC_DRAW);

    // glGetQueryBufferObjectiv writes a GLint
    glGetQueryBufferObjectiv(q, b, GL_QUERY_RESULT_AVAILABLE, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, sizeof ival, &ival);
    CHECK_EQ_INT(ival, 1);

    // glGetQueryBufferObjecti64v writes a GLint64
    glGetQueryBufferObjecti64v(q, b, GL_QUERY_RESULT_AVAILABLE, 8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetBufferSubData(GL_ARRAY_BUFFER, 8, sizeof i64val, &i64val);
    CHECK_EQ_INT((int)i64val, 1);

    // glGetQueryBufferObjectui64v writes a GLuint64
    glGetQueryBufferObjectui64v(q, b, GL_QUERY_RESULT_AVAILABLE, 16);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetBufferSubData(GL_ARRAY_BUFFER, 16, sizeof ui64val, &ui64val);
    CHECK_EQ_UINT(ui64val, 1u);

    // offset past the end
    glGetQueryBufferObjectiv(q, b, GL_QUERY_RESULT, 61);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glGetQueryBufferObjecti64v(q, b, GL_QUERY_RESULT, 60);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // invalid query
    glGetQueryBufferObjectiv(9999, b, GL_QUERY_RESULT_AVAILABLE, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // invalid buffer
    glGetQueryBufferObjectiv(q, 9999, GL_QUERY_RESULT_AVAILABLE, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // negative offset
    glGetQueryBufferObjectiv(q, b, GL_QUERY_RESULT_AVAILABLE, -4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    // bad pname
    glGetQueryBufferObjectiv(q, b, 0x9999, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glDeleteBuffers(1, &b);
    glDeleteQueries(1, &q);
}

// With a buffer bound to GL_QUERY_BUFFER, glGetQueryObject* takes its last
// argument as an offset into that buffer. MGL used to write through it as a
// pointer, which crashed at address 8.
GPU_TEST(query_xfb, query_result_lands_in_the_bound_query_buffer)
{
    static const GLuint fill[4] = { 0xEEEEEEEEu, 0xEEEEEEEEu, 0xEEEEEEEEu, 0xEEEEEEEEu };
    GLuint q = 0, buf = 0;
    GLuint got[4] = { 0, 0, 0, 0 };

    glGenQueries(1, &q);
    glBeginQuery(GL_TIME_ELAPSED, q);
    glEndQuery(GL_TIME_ELAPSED);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_QUERY_BUFFER, buf);
    glBufferData(GL_QUERY_BUFFER, sizeof fill, fill, GL_DYNAMIC_COPY);

    glGetQueryObjectuiv(q, GL_QUERY_RESULT_AVAILABLE, (GLuint *)(uintptr_t)8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetBufferSubData(GL_QUERY_BUFFER, 0, sizeof got, got);
    CHECK_EQ_UINT(got[2], GL_TRUE);
    CHECK_EQ_UINT(got[0], 0xEEEEEEEEu);
    CHECK_EQ_UINT(got[3], 0xEEEEEEEEu);

    glBindBuffer(GL_QUERY_BUFFER, 0);
    glDeleteBuffers(1, &buf);
    glDeleteQueries(1, &q);
}

/* ---------- query results written into a buffer the GPU still uses ---------- */

// A query result written into a buffer is a CPU write like glBufferSubData: a
// draw recorded before it reads the old bytes, a staged write recorded before
// it does not land on top of it, and the next draw sees it.

#define QB_W 32
#define QB_H 32

typedef struct {
    MGLTestTarget t;
    GLuint prog, vao, vbo, buf, q;
} QueryBufferScene;

static GLuint qbStat(GLenum which)
{
    GLuint v = 0;

    MGLget(NULL, which, &v);
    return v;
}

// a draw that is green where the uniform block's first word is want, else red
static int qbSceneMake(QueryBufferScene *s, GLuint want, GLsizeiptr size)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    char fs[512], log[1024];
    void *zeros = calloc(1, (size_t)size);

    snprintf(fs, sizeof fs,
             "#version 460 core\n"
             "layout(std140, binding = 0) uniform B { uvec4 w; };\n"
             "layout(location = 0) out vec4 frag;\n"
             "void main() { frag = w.x == %uu ? vec4(0, 1, 0, 1) : vec4(1, 0, 0, 1); }\n", want);

    memset(s, 0, sizeof *s);
    if (!mgl_target_create(&s->t, QB_W, QB_H, GL_RGBA8, 0))
    {
        free(zeros);
        return 0;
    }

    s->prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(s->prog, "%s", log);
    s->vao = mgl_fullscreen_quad(&s->vbo);

    glGenBuffers(1, &s->buf);
    glBindBuffer(GL_UNIFORM_BUFFER, s->buf);
    glBufferData(GL_UNIFORM_BUFFER, size, zeros, GL_DYNAMIC_DRAW);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, s->buf, 0, 16);
    free(zeros);

    glGenQueries(1, &s->q);
    glBeginQuery(GL_TIME_ELAPSED, s->q);
    glEndQuery(GL_TIME_ELAPSED);

    mgl_target_bind(&s->t);
    glBindVertexArray(s->vao);
    glUseProgram(s->prog);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    return 1;
}

static void qbDraw(int right)
{
    glViewport(right ? QB_W / 2 : 0, 0, QB_W / 2, QB_H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

// 1 green, 0 red, -1 anything else
static int qbHalf(const QueryBufferScene *s, int right)
{
    unsigned char *px = mgl_read_rgba8(&s->t), c[4] = { 0, 0, 0, 0 };

    if (px)
        mgl_pixel_at(px, &s->t, right ? 3 * QB_W / 4 : QB_W / 4, QB_H / 2, c);
    free(px);

    if (c[0] < 64 && c[1] > 192)
        return 1;
    if (c[0] > 192 && c[1] < 64)
        return 0;
    return -1;
}

static void qbSceneFree(QueryBufferScene *s)
{
    glBindBuffer(GL_QUERY_BUFFER, 0);
    glDeleteQueries(1, &s->q);
    glDeleteBuffers(1, &s->buf);
    glDeleteProgram(s->prog);
    glDeleteVertexArrays(1, &s->vao);
    glDeleteBuffers(1, &s->vbo);
    mgl_target_destroy(&s->t);
}

GPU_TEST(query_xfb, a_query_result_written_into_a_buffer_lands_after_draws_that_read_it)
{
    QueryBufferScene s;

    if (!qbSceneMake(&s, 1, 1 << 20)) SKIP("no target");

    qbDraw(0);

    GLuint staged = qbStat(MGL_STAT_STAGED_BUFFER_WRITES), waits = qbStat(MGL_STAT_GPU_WAITS);

    glBindBuffer(GL_QUERY_BUFFER, s.buf);
    glGetQueryObjectuiv(s.q, GL_QUERY_RESULT_AVAILABLE, (GLuint *)0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    qbDraw(1);

    CHECK_EQ_UINT(qbStat(MGL_STAT_STAGED_BUFFER_WRITES) - staged, 1);
    CHECK_EQ_UINT(qbStat(MGL_STAT_GPU_WAITS) - waits, 0);
    CHECK_MSG(qbHalf(&s, 0) == 0, "the draw before the query read the result, want the old zero (red)");
    CHECK_MSG(qbHalf(&s, 1) == 1, "the draw after the query did not read the result (want green)");

    qbSceneFree(&s);
}

GPU_TEST(query_xfb, a_query_result_survives_a_pending_staged_write)
{
    static const GLuint fill[4] = { 0xEEEEEEEEu, 0xEEEEEEEEu, 0xEEEEEEEEu, 0xEEEEEEEEu };
    QueryBufferScene s;
    GLuint got[4] = { 0, 0, 0, 0 };

    if (!qbSceneMake(&s, 1, 1 << 20)) SKIP("no target");

    qbDraw(0);

    GLuint staged = qbStat(MGL_STAT_STAGED_BUFFER_WRITES);

    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof fill, fill);
    CHECK_EQ_UINT(qbStat(MGL_STAT_STAGED_BUFFER_WRITES) - staged, 1);

    glBindBuffer(GL_QUERY_BUFFER, s.buf);
    glGetQueryObjectuiv(s.q, GL_QUERY_RESULT_AVAILABLE, (GLuint *)(uintptr_t)4);
    glGetBufferSubData(GL_QUERY_BUFFER, 0, sizeof got, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_EQ_UINT(got[1], GL_TRUE);
    CHECK_EQ_UINT(got[0], 0xEEEEEEEEu);
    CHECK_EQ_UINT(got[2], 0xEEEEEEEEu);

    qbSceneFree(&s);
}

GPU_TEST(query_xfb, a_query_result_in_a_small_uniform_buffer_reaches_the_next_draw)
{
    QueryBufferScene s;

    if (!qbSceneMake(&s, 1, 16)) SKIP("no target");

    // a read of the pixels here would end the render pass and forget what
    // the encoder was sent, so the second draw is checked alone
    qbDraw(1);

    glBindBuffer(GL_QUERY_BUFFER, s.buf);
    glGetQueryObjectuiv(s.q, GL_QUERY_RESULT_AVAILABLE, (GLuint *)0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    qbDraw(1);

    CHECK_MSG(qbHalf(&s, 1) == 1, "the draw after the query did not read the result (want green)");

    qbSceneFree(&s);
}

/*
 * test_index_restart.c
 * MGL
 *
 * Index types and primitive restart, verified by reading pixels back.
 * Metal has no 8-bit index type and only knows the fixed restart index,
 * so GL_UNSIGNED_BYTE and glPrimitiveRestartIndex both go through a
 * conversion pass; these tests are what that pass has to satisfy.
 */

#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"
#include <stdlib.h>
#include <string.h>

#define W 64
#define H 32

static const char *VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *FS =
    "#version 460 core\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = vec4(0.0, 1.0, 0.0, 1.0); }\n";

/* two quads, left and right, with a gap in the middle of the target */
static const float QUADS[] = {
    -0.9f, -0.8f,   -0.1f, -0.8f,   -0.1f, 0.8f,   -0.9f, 0.8f,   /* 0..3 left  */
     0.1f, -0.8f,    0.9f, -0.8f,    0.9f, 0.8f,    0.1f, 0.8f,   /* 4..7 right */
};

typedef struct {
    MGLTestTarget t;
    GLuint prog, vao, vbo, ebo;
} Scene;

static int scene_begin(Scene *s, const void *indices, size_t bytes)
{
    char log[2048] = { 0 };

    memset(s, 0, sizeof *s);

    if (!mgl_target_create(&s->t, W, H, GL_RGBA8, 0))
        return 0;

    s->prog = mgl_build_program(VS, FS, log, sizeof log);
    if (!s->prog) { mgl_target_destroy(&s->t); return 0; }

    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);

    glGenBuffers(1, &s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof QUADS, QUADS, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);

    glGenBuffers(1, &s->ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s->ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, bytes, indices, GL_STATIC_DRAW);

    mgl_target_bind(&s->t);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(s->prog);

    return 1;
}

/* left quad drawn, gap empty, right quad drawn */
static void scene_check(Scene *s, int want_left, int want_gap, int want_right)
{
    unsigned char *px = mgl_read_rgba8(&s->t);
    unsigned char l[4], g[4], r[4];

    if (!px) { mgl_test_fail(__FILE__, __LINE__, "readback failed"); return; }

    mgl_pixel_at(px, &s->t, W / 4, H / 2, l);
    mgl_pixel_at(px, &s->t, W / 2, H / 2, g);
    mgl_pixel_at(px, &s->t, 3 * W / 4, H / 2, r);

    CHECK_MSG((l[1] > 200) == want_left,  "left quad pixel = %d, want %s", l[1], want_left ? "green" : "black");
    CHECK_MSG((g[1] > 200) == want_gap,   "gap pixel = %d, want %s", g[1], want_gap ? "green" : "black");
    CHECK_MSG((r[1] > 200) == want_right, "right quad pixel = %d, want %s", r[1], want_right ? "green" : "black");

    free(px);
}

static void scene_end(Scene *s)
{
    glDisable(GL_PRIMITIVE_RESTART);
    glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    glDeleteProgram(s->prog);
    glDeleteVertexArrays(1, &s->vao);
    glDeleteBuffers(1, &s->vbo);
    glDeleteBuffers(1, &s->ebo);
    mgl_target_destroy(&s->t);
}

/* ---------- GL_UNSIGNED_BYTE indices ---------- */

GPU_TEST(index_restart, ubyte_indices_draw_triangles)
{
    static const GLubyte idx[] = { 0, 1, 2,  0, 2, 3,   4, 5, 6,  4, 6, 7 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glDrawElements(GL_TRIANGLES, 12, GL_UNSIGNED_BYTE, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    scene_check(&s, 1, 0, 1);
    scene_end(&s);
}

GPU_TEST(index_restart, ubyte_indices_honour_byte_offset)
{
    /* the first three bytes are junk the draw must skip */
    static const GLubyte idx[] = { 7, 7, 7,   4, 5, 6,  4, 6, 7 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_BYTE, (const void *)3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    scene_check(&s, 0, 0, 1);
    scene_end(&s);
}

GPU_TEST(index_restart, ubyte_indices_with_fixed_restart_strip)
{
    /* two strips split by 0xFF; without the split the middle would fill */
    static const GLubyte idx[] = { 0, 1, 3, 2,  0xFF,  4, 5, 7, 6 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    glDrawElements(GL_TRIANGLE_STRIP, 9, GL_UNSIGNED_BYTE, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    scene_check(&s, 1, 0, 1);
    scene_end(&s);
}

GPU_TEST(index_restart, ubyte_indices_instanced_base_vertex)
{
    /* indices name the left quad; base vertex 4 moves the draw to the right */
    static const GLubyte idx[] = { 0, 1, 2,  0, 2, 3 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glDrawElementsInstancedBaseVertex(GL_TRIANGLES, 6, GL_UNSIGNED_BYTE, 0, 1, 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    scene_check(&s, 0, 0, 1);
    scene_end(&s);
}

/* ---------- restart on strips (Metal only knows the fixed index) ---------- */

GPU_TEST(index_restart, strip_restart_fixed_index_ushort)
{
    static const GLushort idx[] = { 0, 1, 3, 2,  0xFFFF,  4, 5, 7, 6 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    glDrawElements(GL_TRIANGLE_STRIP, 9, GL_UNSIGNED_SHORT, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    scene_check(&s, 1, 0, 1);
    scene_end(&s);
}

GPU_TEST(index_restart, strip_restart_custom_index_ushort)
{
    /* an application-chosen restart value, not Metal's */
    static const GLushort idx[] = { 0, 1, 3, 2,  1234,  4, 5, 7, 6 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glEnable(GL_PRIMITIVE_RESTART);
    glPrimitiveRestartIndex(1234);
    glDrawElements(GL_TRIANGLE_STRIP, 9, GL_UNSIGNED_SHORT, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    scene_check(&s, 1, 0, 1);
    scene_end(&s);
}

GPU_TEST(index_restart, strip_restart_custom_index_uint)
{
    static const GLuint idx[] = { 0, 1, 3, 2,  70000,  4, 5, 7, 6 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glEnable(GL_PRIMITIVE_RESTART);
    glPrimitiveRestartIndex(70000);
    glDrawElements(GL_TRIANGLE_STRIP, 9, GL_UNSIGNED_INT, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    scene_check(&s, 1, 0, 1);
    scene_end(&s);
}

GPU_TEST(index_restart, strip_without_restart_bridges_the_gap)
{
    /* the same strip with restart off is one strip and fills the middle */
    static const GLushort idx[] = { 0, 1, 3, 2,  4, 5, 7, 6 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glDrawElements(GL_TRIANGLE_STRIP, 8, GL_UNSIGNED_SHORT, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    scene_check(&s, 1, 1, 1);
    scene_end(&s);
}

/* ---------- restart on fans and loops (expanded on the CPU) ---------- */

GPU_TEST(index_restart, fan_restart_custom_index)
{
    static const GLushort idx[] = { 0, 1, 2, 3,  99,  4, 5, 6, 7 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glEnable(GL_PRIMITIVE_RESTART);
    glPrimitiveRestartIndex(99);
    glDrawElements(GL_TRIANGLE_FAN, 9, GL_UNSIGNED_SHORT, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    scene_check(&s, 1, 0, 1);
    scene_end(&s);
}

GPU_TEST(index_restart, fan_restart_fixed_index_ubyte)
{
    static const GLubyte idx[] = { 0, 1, 2, 3,  0xFF,  4, 5, 6, 7 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    glDrawElements(GL_TRIANGLE_FAN, 9, GL_UNSIGNED_BYTE, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    scene_check(&s, 1, 0, 1);
    scene_end(&s);
}

GPU_TEST(index_restart, fan_consecutive_restarts_and_short_runs)
{
    /* two sentinels in a row and a two-index run must not derail the fan */
    static const GLushort idx[] = { 0, 1, 2, 3,  99, 99,  4, 5,  99,  4, 5, 6, 7 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glEnable(GL_PRIMITIVE_RESTART);
    glPrimitiveRestartIndex(99);
    glDrawElements(GL_TRIANGLE_FAN, 13, GL_UNSIGNED_SHORT, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    scene_check(&s, 1, 0, 1);
    scene_end(&s);
}

GPU_TEST(index_restart, fan_without_restart_bridges_the_gap)
{
    static const GLushort idx[] = { 0, 1, 2, 3,  4, 5, 6, 7 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glDrawElements(GL_TRIANGLE_FAN, 8, GL_UNSIGNED_SHORT, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    /* fan from vertex 0 sweeps across the gap to reach the right quad */
    scene_check(&s, 1, 1, 1);
    scene_end(&s);
}

GPU_TEST(index_restart, fan_too_short_draws_nothing_without_error)
{
    static const GLushort idx[] = { 0, 1 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glDrawElements(GL_TRIANGLE_FAN, 2, GL_UNSIGNED_SHORT, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    scene_check(&s, 0, 0, 0);
    scene_end(&s);
}

GPU_TEST(index_restart, restart_does_not_apply_to_draw_arrays)
{
    /* vertex 5 exists; restart index 5 must not cut a DrawArrays fan */
    static const GLushort idx[] = { 0 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glEnable(GL_PRIMITIVE_RESTART);
    glPrimitiveRestartIndex(5);
    glDrawArrays(GL_TRIANGLE_FAN, 4, 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    scene_check(&s, 0, 0, 1);
    scene_end(&s);
}

/* ---------- restart on lists, which Metal does not restart ---------- */

GPU_TEST(index_restart, triangle_list_restarts_mid_triangle)
{
    /* the lone 0 before the restart is dropped, so the next run starts a
       fresh triangle instead of taking 0 as its first corner */
    static const GLushort idx[] = { 0,  99,  4, 5, 6,  4, 6, 7 };
    Scene s;

    if (!scene_begin(&s, idx, sizeof idx)) SKIP("no target or pipeline");

    glEnable(GL_PRIMITIVE_RESTART);
    glPrimitiveRestartIndex(99);
    glDrawElements(GL_TRIANGLES, 8, GL_UNSIGNED_SHORT, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    /* inside 4 6 7 only: the upper left of the right quad */
    unsigned char *px = mgl_read_rgba8(&s.t), c[4] = { 0 };

    if (px)
    {
        mgl_pixel_at(px, &s.t, (int)(W * 0.65f), (int)(H * 0.75f), c);
        CHECK_MSG(c[1] > 200, "second triangle of the run missing: green %d", c[1]);
        free(px);
    }

    scene_end(&s);
}

/* ---------- restart indices the GPU has not written yet ---------- */

static GLuint restartStat(GLenum which)
{
    GLuint v = 0;

    MGLget(NULL, which, &v);
    return v;
}

/* A list holding the restart index is cut up on the CPU from its indices. A
   glBufferSubData into indices a pending draw reads is a GPU copy, so the
   cut must wait for it or it reads the old indices. */
GPU_TEST(index_restart, staged_restart_index_reaches_a_restarted_list)
{
    static const GLushort quads[12] = { 0, 1, 2, 0, 2, 3,  4, 5, 6, 4, 6, 7 };
    static const GLushort cut[6] = { 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF };
    static const char *FS_RED =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(1.0, 0.0, 0.0, 1.0); }\n";
    GLushort *init = calloc(1, 1 << 20);
    char log[1024];
    GLuint red;
    Scene s;

    memcpy(init, quads, sizeof quads);
    if (!scene_begin(&s, init, 1 << 20)) { free(init); SKIP("no target or pipeline"); }
    free(init);
    red = mgl_build_program(VS, FS_RED, log, sizeof log);
    CHECK_MSG(red, "%s", log);

    /* a pending red draw of both quads reads [0, 24) */
    glUseProgram(red);
    glDrawElements(GL_TRIANGLES, 12, GL_UNSIGNED_SHORT, 0);

    GLuint s0 = restartStat(MGL_STAT_STAGED_BUFFER_WRITES), w0 = restartStat(MGL_STAT_GPU_WAITS);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 12, sizeof cut, cut);
    CHECK_EQ_UINT(restartStat(MGL_STAT_STAGED_BUFFER_WRITES) - s0, 1);

    /* green, with the right quad's indices now all restarts */
    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    glUseProgram(s.prog);
    glDrawElements(GL_TRIANGLES, 12, GL_UNSIGNED_SHORT, 0);
    // a bound: the wait counts only if the buffer it commits is still running
    // when checked; the pixels below show the cut read the new indices
    CHECK_MSG(restartStat(MGL_STAT_GPU_WAITS) - w0 <= 1, "the restarted draw waited %u times, want at most 1",
              restartStat(MGL_STAT_GPU_WAITS) - w0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    unsigned char *px = mgl_read_rgba8(&s.t), l[4] = { 0 }, r[4] = { 0 };

    if (px)
    {
        mgl_pixel_at(px, &s.t, W / 4, H / 2, l);
        mgl_pixel_at(px, &s.t, 3 * W / 4, H / 2, r);
        free(px);
    }
    CHECK_MSG(l[1] > 200 && l[0] < 60, "left quad %d,%d,%d, want green", l[0], l[1], l[2]);
    CHECK_MSG(r[0] > 200 && r[1] < 60, "right quad %d,%d,%d, want red", r[0], r[1], r[2]);

    glDeleteProgram(red);
    scene_end(&s);
}

/* ---------- restart in point, line and triangle lists ---------- */

static int greenCount(const MGLTestTarget *t)
{
    unsigned char *px = mgl_read_rgba8(t);
    int n = 0;

    if (!px)
        return -1;

    for (int y = 0; y < t->height; y++)
        for (int x = 0; x < t->width; x++)
        {
            unsigned char c[4];

            mgl_pixel_at(px, t, x, y, c);
            n += c[1] > 200;
        }

    free(px);
    return n;
}

static void putIndices(GLenum type, const GLuint *in, int n, GLuint restart_as)
{
    unsigned char bytes[64];
    size_t elem = type == GL_UNSIGNED_BYTE ? 1 : type == GL_UNSIGNED_SHORT ? 2 : 4;

    for (int i = 0; i < n; i++)
    {
        GLuint v = in[i] == 0xFFFFFFFFu ? restart_as : in[i];

        if (elem == 1) bytes[i] = (GLubyte)v;
        else if (elem == 2) { GLushort s = (GLushort)v; memcpy(bytes + 2 * i, &s, 2); }
        else memcpy(bytes + 4 * i, &v, 4);
    }

    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(n * elem), bytes, GL_STATIC_DRAW);
}

/* GL 4.6 section 10.3.6: a restart ends the primitive in every mode, lists
   included, and is never drawn as a vertex; an unfinished primitive before
   it is dropped. Each list is drawn with a restart, directly and through
   the indirect draws, and compared with the same list written out without
   one. */
GPU_TEST(index_restart, a_restart_in_a_list_draws_no_vertex)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); gl_PointSize = 3.0; }\n";
    static const struct {
        GLenum mode;
        const char *name;
        GLuint with[8];
        int with_n;
        GLuint without[8];
        int without_n;
    } cases[] = {
        { GL_POINTS, "points", { 0, 1, 0xFFFFFFFFu, 4, 6 }, 5, { 0, 1, 4, 6 }, 4 },
        { GL_LINES, "lines", { 0, 2, 1, 0xFFFFFFFFu, 4, 6 }, 6, { 0, 2, 4, 6 }, 4 },
        { GL_TRIANGLES, "triangles", { 0, 1, 2, 3, 0xFFFFFFFFu, 4, 5, 6 }, 8, { 0, 1, 2, 4, 5, 6 }, 6 },
    };
    static const GLenum types[3] = { GL_UNSIGNED_BYTE, GL_UNSIGNED_SHORT, GL_UNSIGNED_INT };
    Scene s;
    char log[2048] = "";
    GLuint prog;

    if (!scene_begin(&s, NULL, 0)) SKIP("no target or pipeline");

    prog = mgl_build_program(vs, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) { scene_end(&s); return; }

    glUseProgram(prog);
    glEnable(GL_PROGRAM_POINT_SIZE);

    GLuint ind;

    glGenBuffers(1, &ind);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, ind);

    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++)
        for (int t = 0; t < 3; t++)
            for (int fixed = 0; fixed < 2; fixed++)
            for (int call = 0; call < 3; call++)
            {
                static const char *const call_name[3] = { "glDrawElements", "glDrawElementsIndirect",
                                                          "glMultiDrawElementsIndirect" };
                GLuint mask = types[t] == GL_UNSIGNED_BYTE ? 0xFFu : types[t] == GL_UNSIGNED_SHORT ? 0xFFFFu : 0xFFFFFFFFu;
                GLuint restart = fixed ? mask : 99;
                int want, got;

                glDisable(GL_PRIMITIVE_RESTART);
                glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
                putIndices(types[t], cases[c].without, cases[c].without_n, 0);
                glClear(GL_COLOR_BUFFER_BIT);
                glDrawElements(cases[c].mode, cases[c].without_n, types[t], 0);
                want = greenCount(&s.t);

                if (fixed)
                    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
                else
                {
                    glEnable(GL_PRIMITIVE_RESTART);
                    glPrimitiveRestartIndex(restart);
                }
                putIndices(types[t], cases[c].with, cases[c].with_n, restart);
                glClear(GL_COLOR_BUFFER_BIT);
                if (call == 0)
                    glDrawElements(cases[c].mode, cases[c].with_n, types[t], 0);
                else
                {
                    // count, instances, first index, base vertex, base instance
                    const GLuint cmd[5] = { (GLuint)cases[c].with_n, 1, 0, 0, 0 };

                    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof cmd, cmd, GL_STATIC_DRAW);
                    if (call == 1)
                        glDrawElementsIndirect(cases[c].mode, types[t], 0);
                    else
                        glMultiDrawElementsIndirect(cases[c].mode, types[t], 0, 1, 0);
                }
                got = greenCount(&s.t);

                CHECK_MSG(want > 0 && got == want, "%s, %s, %d-bit, %s restart %u: %d pixels, without the restart %d",
                          call_name[call], cases[c].name,
                          types[t] == GL_UNSIGNED_BYTE ? 8 : types[t] == GL_UNSIGNED_SHORT ? 16 : 32,
                          fixed ? "fixed" : "custom", restart, got, want);
            }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteBuffers(1, &ind);
    glDisable(GL_PROGRAM_POINT_SIZE);
    glDeleteProgram(prog);
    scene_end(&s);
}

/* ---------- what an indirect list draw with restart on costs ---------- */

/* With restart on, an indirect list draw has to know whether its indices hold
   the restart index before it can go to Metal as it is. That answer is kept
   for the buffer as the CPU last wrote it, and direct draws of ranges of the
   same buffer do not throw it away; a draw that does have to be cut up reads
   its command without waiting for a GPU that is not writing it; and a
   persistently mapped element buffer, whose bytes the CPU sees as they are,
   is looked at rather than assumed to hold restarts, so a command the GPU
   wrote is not waited for either. */
GPU_TEST(index_restart, an_indirect_list_draw_with_restart_on_waits_and_scans_only_as_it_must)
{
    enum { N = 1 << 20 };
    static const GLushort quads[12] = { 0, 1, 2, 0, 2, 3,  4, 5, 6, 4, 6, 7 };
    static const GLushort cut[12] = { 0, 1, 2, 0, 2, 3,  0xFFFF, 4, 5, 6, 4, 6 };
    const GLuint cmd[5] = { 12, 1, 0, 0, 0 };
    GLushort *init = calloc(N, sizeof(GLushort));
    GLuint ind, src, pers;
    Scene s;

    if (init == NULL)
        SKIP("no memory");
    memcpy(init, quads, sizeof quads);
    if (!scene_begin(&s, init, N * sizeof(GLushort))) { free(init); SKIP("no target or pipeline"); }

    glGenBuffers(1, &ind);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, ind);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof cmd, cmd, GL_STATIC_DRAW);
    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);

    /* 1: indirect draws between direct draws of a few indices of the same
       buffer read the whole buffer once, not once a draw */
    GLuint scanned = restartStat(MGL_STAT_RESTART_INDICES_SCANNED);

    for (int i = 0; i < 8; i++)
    {
        glDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, 0);
        glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, 0);
    }
    scanned = restartStat(MGL_STAT_RESTART_INDICES_SCANNED) - scanned;
    CHECK_MSG(scanned <= N + 8 * 3, "%u indices read looking for a restart, for a buffer of %d", scanned, N);
    scene_check(&s, 1, 0, 1);

    /* 2: a list with a restart in it, its command written by the CPU: cut up
       on the CPU, without waiting for the GPU */
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, sizeof cut, cut);
    glFinish();
    GLuint waits = restartStat(MGL_STAT_GPU_WAITS);

    glClear(GL_COLOR_BUFFER_BIT);
    for (int i = 0; i < 8; i++)
        glDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, 0);
    CHECK_MSG(restartStat(MGL_STAT_GPU_WAITS) == waits, "%u waits for the GPU in 8 draws",
              restartStat(MGL_STAT_GPU_WAITS) - waits);
    /* the restart drops the right quad's first triangle and leaves 4, 5, 6 */
    scene_check(&s, 1, 0, 1);

    /* 3: a persistently mapped element buffer with no restart in it, drawn
       with a command the GPU copied: neither cut up nor waited for */
    glGenBuffers(1, &pers);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, pers);
    glBufferStorage(GL_ELEMENT_ARRAY_BUFFER, N * sizeof(GLushort), init,
                    GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
    GLushort *mapped = glMapBufferRange(GL_ELEMENT_ARRAY_BUFFER, 0, N * sizeof(GLushort),
                                        GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
    CHECK(mapped != NULL);
    glGenBuffers(1, &src);
    glBindBuffer(GL_COPY_READ_BUFFER, src);
    glBufferData(GL_COPY_READ_BUFFER, sizeof cmd, cmd, GL_STATIC_DRAW);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_DRAW_INDIRECT_BUFFER, 0, 0, sizeof cmd);
    glFinish();

    GLuint expanded = restartStat(MGL_STAT_CPU_EXPANSIONS);

    waits = restartStat(MGL_STAT_GPU_WAITS);
    glClear(GL_COLOR_BUFFER_BIT);
    for (int i = 0; i < 8; i++)
    {
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_DRAW_INDIRECT_BUFFER, 0, 0, sizeof cmd);
        glDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, 0);
    }
    CHECK_MSG(restartStat(MGL_STAT_GPU_WAITS) == waits, "%u waits for the GPU in 8 draws",
              restartStat(MGL_STAT_GPU_WAITS) - waits);
    CHECK_MSG(restartStat(MGL_STAT_CPU_EXPANSIONS) == expanded, "%u draws cut up on the CPU",
              restartStat(MGL_STAT_CPU_EXPANSIONS) - expanded);
    scene_check(&s, 1, 0, 1);

    /* and a restart written through the mapping is seen at the next draw */
    if (mapped)
    {
        memcpy(mapped, cut, sizeof cut);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, 0);
        /* the right quad keeps 4, 5, 6 only: its other half stays black */
        unsigned char *px = mgl_read_rgba8(&s.t), lo[4] = { 0 };

        if (px)
            mgl_pixel_at(px, &s.t, 3 * W / 4 - 4, H / 2 + 8, lo);
        free(px);
        CHECK_MSG(lo[1] < 60, "the restart written through the mapping was drawn as vertex 0: %d", lo[1]);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUnmapBuffer(GL_ELEMENT_ARRAY_BUFFER);
    glDeleteBuffers(1, &pers);
    glDeleteBuffers(1, &src);
    glDeleteBuffers(1, &ind);
    free(init);
    scene_end(&s);
}

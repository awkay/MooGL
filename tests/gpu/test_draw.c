/*
 * test_draw.c
 * MGL
 *
 * Shader compilation and the draw paths, verified by reading pixels back.
 */

#include <mach-o/dyld.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

#define W 32
#define H 32

static const char *VS_PASSTHRU =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *FS_SOLID =
    "#version 460 core\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = vec4(0.0, 1.0, 0.0, 1.0); }\n";

/* ---------- shader objects ---------- */

GPU_TEST(shader, compiles_vertex_and_fragment)
{
    char log[2048] = { 0 };
    GLuint p = mgl_build_program(VS_PASSTHRU, FS_SOLID, log, sizeof log);

    CHECK_MSG(p != 0, "link failed: %s", log);

    if (p) glDeleteProgram(p);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

GPU_TEST(shader, reports_compile_error_for_bad_source)
{
    GLuint s = glCreateShader(GL_FRAGMENT_SHADER);
    const char *bad = "#version 460 core\nthis is not glsl at all\n";
    GLint ok = 1;

    CHECK(s != 0);

    glShaderSource(s, 1, &bad, NULL);
    glCompileShader(s);
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);

    CHECK_MSG(ok == GL_FALSE, "bad shader reported success");

    glDeleteShader(s);
}

GPU_TEST(shader, info_log_is_populated_on_failure)
{
    GLuint s = glCreateShader(GL_VERTEX_SHADER);
    const char *bad = "#version 460 core\nvoid main() { undefined_thing(); }\n";
    GLint ok = 1, len = 0;

    glShaderSource(s, 1, &bad, NULL);
    glCompileShader(s);
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    glGetShaderiv(s, GL_INFO_LOG_LENGTH, &len);

    CHECK(ok == GL_FALSE);
    CHECK_MSG(len > 0, "INFO_LOG_LENGTH = %d", len);

    glDeleteShader(s);
}

GPU_TEST(shader, is_shader_and_delete)
{
    GLuint s = glCreateShader(GL_VERTEX_SHADER);

    CHECK(glIsShader(s) == GL_TRUE);
    glDeleteShader(s);
    CHECK(glIsShader(s) == GL_FALSE);
}

GPU_TEST(shader, create_shader_rejects_bad_stage)
{
    GLuint s = glCreateShader(0x9999);

    CHECK_EQ_UINT(s, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);
}

GPU_TEST(program, is_program_and_delete)
{
    GLuint p = glCreateProgram();

    CHECK(p != 0);
    CHECK(glIsProgram(p) == GL_TRUE);
    glDeleteProgram(p);
    CHECK(glIsProgram(p) == GL_FALSE);
}

/* ---------- drawing ---------- */

GPU_TEST(draw, fullscreen_quad_fills_target)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo = 0;
    unsigned char *px, c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, FS_SOLID, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("shader pipeline unavailable"); }

    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (!px) { SKIP("readback failed"); }

    mgl_pixel_at(px, &t, W / 2, H / 2, c);
    CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);

    free(px);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Commits n command buffers that fail as after a GPU hang, and checks they went
static void failCommandBuffers(int n)
{
    int sent = mgl_fail_command_buffers(n, 0);

    CHECK_MSG(sent >= n, "%d command buffers committed, want %d", sent, n);
}

// Failed command buffers do not stop the draws after them. Three in a row
// used to put the driver in a "recovery mode" whose first act, at the next
// render pass, committed the command buffer it was about to encode into and
// then dropped the draw for want of one.
GPU_TEST(draw, draws_after_failed_command_buffers)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo = 0;
    unsigned char *px, c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, FS_SOLID, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("shader pipeline unavailable"); }

    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);

    failCommandBuffers(4);

    glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (!px) { SKIP("readback failed"); }

    mgl_pixel_at(px, &t, W / 2, H / 2, c);
    CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);

    free(px);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// After a few GPU errors close together Metal ignores every later command
// buffer on that queue, for as long as the queue lives; a new queue takes work
// at once. A buffer reported ignored has the queue replaced before the next
// command buffer is made, on the GL thread: once, and the draw after it lands.
// The switch only reports the buffer ignored; the queue itself still works.
GPU_TEST(draw, an_ignored_queue_is_replaced_before_the_next_command_buffer)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo = 0, before = 0, after = 0, later = 0;
    unsigned char *px, c[4];
    int sent;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, FS_SOLID, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("shader pipeline unavailable"); }

    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);

    MGLget(NULL, MGL_STAT_QUEUE_RESETS, &before);
    sent = mgl_fail_command_buffers(1, 4);
    CHECK_MSG(sent >= 1, "%d command buffers committed, want 1", sent);

    glClearColor(1.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    MGLget(NULL, MGL_STAT_QUEUE_RESETS, &after);
    CHECK_MSG(after - before == 1, "%u queues replaced, want 1", after - before);
    if (px)
    {
        mgl_pixel_at(px, &t, W / 2, H / 2, c);
        CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);
        free(px);
    }

    // the new queue is kept
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();
    MGLget(NULL, MGL_STAT_QUEUE_RESETS, &later);
    CHECK_MSG(later == after, "%u more queues replaced with no error, want none", later - after);

    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Every command buffer the renderer makes, not only the live one, comes after
// the queue is replaced. Here the first one after the report is a depth
// texture's upload, a side buffer: on a really ignored queue it would be lost,
// and the texture would keep the wrong contents for good. The switch leaves
// the queue working, so MGL_STAT_IGNORED_QUEUE_COMMITS, which counts buffers
// committed to a queue reported ignored, is what shows it. The fence on the
// reported buffer goes off once the report is in, and waiting for it makes no
// command buffer.
GPU_TEST(draw, an_upload_after_an_ignored_queue_goes_to_the_new_queue)
{
    float src[16 * 16], got[16 * 16];
    GLuint tex, lost0 = 0, lost1 = 0, reset0 = 0, reset1 = 0;
    GLsync s;
    GLenum r;

    for (int i = 0; i < 16 * 16; i++)
        src[i] = (float)i / 256.0f;
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glFinish();

    MGLset(NULL, MGL_TEST_FAIL_COMPLETION_CODE, 4);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETIONS, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();
    r = glClientWaitSync(s, 0, 2000000000ull);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETIONS, 0);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETION_CODE, 0);
    glDeleteSync(s);
    CHECK_MSG(r == GL_ALREADY_SIGNALED || r == GL_CONDITION_SATISFIED, "the reported buffer's fence: 0x%x", r);

    MGLget(NULL, MGL_STAT_IGNORED_QUEUE_COMMITS, &lost0);
    MGLget(NULL, MGL_STAT_QUEUE_RESETS, &reset0);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, 16, 16, 0, GL_DEPTH_COMPONENT, GL_FLOAT, src);
    memset(got, 0, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, GL_FLOAT, got);
    MGLget(NULL, MGL_STAT_IGNORED_QUEUE_COMMITS, &lost1);
    MGLget(NULL, MGL_STAT_QUEUE_RESETS, &reset1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_MSG(reset1 - reset0 == 1, "%u queues replaced, want 1", reset1 - reset0);
    CHECK_MSG(lost1 == lost0, "%u command buffers went to the ignored queue, want none", lost1 - lost0);
    CHECK_MSG(memcmp(got, src, sizeof src) == 0, "depth texel 17: %g, want %g", got[17], src[17]);

    glDeleteTextures(1, &tex);
}

// Command buffers of the replaced queue that complete during or after its
// drain may report it ignored too; the new queue is kept. Three buffers of
// slow fragment work are reported ignored while the GL thread keeps sending
// small ones: one replacement, not one per report.
GPU_TEST(draw, late_reports_of_a_replaced_queue_leave_the_new_one)
{
    static const char *fs =
        "#version 460 core\n"
        "uniform int n;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() {\n"
        "    float a = gl_FragCoord.x;\n"
        "    for (int i = 0; i < n; i++) a = sin(a) * 1.0001 + 0.5;\n"
        "    o = vec4(0.0, a > 100.0 ? 0.0 : 1.0, 0.0, 1.0);\n"
        "}\n";
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo = 0, r0 = 0, r1 = 0, r2 = 0;
    GLint n;

    if (!mgl_target_create(&t, 1024, 1024, GL_RGBA8, 0)) SKIP("no target");
    prog = mgl_build_program(VS_PASSTHRU, fs, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("shader pipeline unavailable"); }

    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glUseProgram(prog);
    glBindVertexArray(vao);
    n = glGetUniformLocation(prog, "n");
    glUniform1i(n, 200);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();

    MGLget(NULL, MGL_STAT_QUEUE_RESETS, &r0);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETION_CODE, 4);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETIONS, 3);
    for (int i = 0; i < 3; i++)
    {
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glFlush();
    }
    glUniform1i(n, 1);
    glViewport(0, 0, 8, 8);
    for (int i = 0; i < 200; i++)
    {
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glFlush();
        usleep(500);
    }
    glFinish();
    MGLget(NULL, MGL_STAT_QUEUE_RESETS, &r1);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETIONS, 0);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETION_CODE, 0);
    for (int i = 0; i < 10; i++)
    {
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glFlush();
    }
    glFinish();
    MGLget(NULL, MGL_STAT_QUEUE_RESETS, &r2);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_MSG(r1 - r0 == 1, "%u queues replaced for three reports from one queue, want 1", r1 - r0);
    CHECK_MSG(r2 == r1, "%u more replaced with no report, want none", r2 - r1);

    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

extern int mgl_log_level;

// Work lost on the GPU is told on stderr at the default log level, once when
// it starts and once, with the count, when the GPU takes work again.
GPU_TEST(draw, failed_command_buffers_are_reported)
{
    MGLTestTarget t;
    FILE *out;
    int saved_fd, saved_level = mgl_log_level;
    char text[8192] = { 0 };
    size_t len;
    const char *first, *p;
    int firsts = 0;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    out = tmpfile();
    if (!out) { mgl_target_destroy(&t); SKIP("no temporary file"); }

    fflush(stderr);
    saved_fd = dup(2);
    dup2(fileno(out), 2);
    mgl_log_level = 1;

    failCommandBuffers(3);
    // a buffer that completes, after the failed ones
    mgl_target_bind(&t);
    glClear(GL_COLOR_BUFFER_BIT);
    // glFinish returns once this buffer's completion handler, which prints
    // the count, has run: no sleep is needed
    glFinish();

    fflush(stderr);
    mgl_log_level = saved_level;
    dup2(saved_fd, 2);
    close(saved_fd);

    rewind(out);
    len = fread(text, 1, sizeof text - 1, out);
    text[len] = 0;
    fclose(out);
    mgl_target_destroy(&t);

    first = "a command buffer failed on the GPU and its work is lost";
    for (p = strstr(text, first); p; p = strstr(p + 1, first))
        firsts++;
    CHECK_MSG(firsts == 1, "the loss was told %d times, want once:\n%s", firsts, text);
    CHECK_MSG(strstr(text, "the work of 3 command buffers was lost") != NULL,
              "no count of the lost buffers:\n%s", text);
}

GPU_TEST(draw, triangles_ignore_a_written_point_size)
{
    static const char *VS =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); gl_PointSize = 1.0; }\n";
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo = 0;
    unsigned char *px, c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS, FS_SOLID, log, sizeof log);
    CHECK_MSG(prog != 0, "link failed: %s", log);
    if (!prog) { mgl_target_destroy(&t); return; }

    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    mgl_pixel_at(px, &t, W / 2, H / 2, c);
    CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);

    free(px);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(draw, vertex_id_mixes_with_int_math)
{
    static const char *VS =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "out vec4 c;\n"
        "void main() {\n"
        "    int i = min(4, gl_VertexID) + max(0, gl_InstanceID);\n"
        "    c = i >= 0 ? vec4(0, 1, 0, 1) : vec4(1, 0, 0, 1);\n"
        "    gl_Position = vec4(pos, 0.0, 1.0);\n"
        "}\n";
    static const char *FS =
        "#version 460 core\n"
        "in vec4 c;\n"
        "out vec4 o;\n"
        "void main() { o = c; }\n";
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo = 0;
    unsigned char *px, c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "link failed: %s", log);
    if (!prog) { mgl_target_destroy(&t); return; }

    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    mgl_pixel_at(px, &t, W / 2, H / 2, c);
    CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);

    free(px);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(draw, half_covering_triangle_leaves_background)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao = 0, vbo = 0;
    unsigned char *px, lo[4], hi[4];

    // covers the bottom-left half only
    static const float tri[] = { -1.0f, -1.0f,  1.0f, -1.0f,  -1.0f, 1.0f };

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, FS_SOLID, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("shader pipeline unavailable"); }

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);

    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);   // blue background
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (!px) SKIP("readback failed");

    mgl_pixel_at(px, &t, 4, 4, lo);            // inside the triangle
    mgl_pixel_at(px, &t, W - 4, H - 4, hi);    // outside it

    CHECK_MSG(lo[1] > 200, "inside triangle G = %d, want green", lo[1]);
    CHECK_MSG(hi[2] > 200, "outside triangle B = %d, want blue", hi[2]);

    free(px);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(draw, elements_indexed_draw)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao = 0, vbo = 0, ibo = 0;
    unsigned char *px, c[4];

    static const float quad[] = { -1,-1,  1,-1,  1,1,  -1,1 };
    static const unsigned short idx[] = { 0,1,2, 0,2,3 };

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, FS_SOLID, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("shader pipeline unavailable"); }

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);

    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);

    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (!px) SKIP("readback failed");

    mgl_pixel_at(px, &t, W / 2, H / 2, c);
    CHECK_MSG(c[1] > 200, "indexed draw centre G = %d, want green", c[1]);

    free(px);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    mgl_target_destroy(&t);
}

GPU_TEST(draw, uniform_controls_output_colour)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo = 0;
    GLint loc;
    unsigned char *px, c[4];

    static const char *fs =
        "#version 460 core\n"
        "layout(location = 0) uniform vec4 tint;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = tint; }\n";

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, fs, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("uniform shader failed to build"); }

    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    loc = glGetUniformLocation(prog, "tint");

    glUniform4f(loc >= 0 ? loc : 0, 1.0f, 0.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    px = mgl_read_rgba8(&t);
    if (!px) SKIP("readback failed");

    mgl_pixel_at(px, &t, W / 2, H / 2, c);
    CHECK_MSG(c[0] > 200 && c[1] < 60, "tinted centre = %d,%d,%d - want red", c[0], c[1], c[2]);

    free(px);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(draw, vertex_colour_interpolates)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao = 0, vpos = 0, vcol = 0;
    unsigned char *px, left[4], right[4];

    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "layout(location = 1) in vec3 col;\n"
        "layout(location = 0) out vec3 vcol;\n"
        "void main() { vcol = col; gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(location = 0) in vec3 vcol;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(vcol, 1.0); }\n";

    static const float pos[] = { -1,-1,  1,-1,  1,1,  -1,-1,  1,1,  -1,1 };
    static const float col[] = { 1,0,0,  0,0,1,  0,0,1,  1,0,0,  0,0,1,  1,0,0 };

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(vs, fs, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("varying shader failed to build"); }

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    glGenBuffers(1, &vpos);
    glBindBuffer(GL_ARRAY_BUFFER, vpos);
    glBufferData(GL_ARRAY_BUFFER, sizeof pos, pos, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);

    glGenBuffers(1, &vcol);
    glBindBuffer(GL_ARRAY_BUFFER, vcol);
    glBufferData(GL_ARRAY_BUFFER, sizeof col, col, GL_STATIC_DRAW);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, NULL);

    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (!px) SKIP("readback failed");

    mgl_pixel_at(px, &t, 2, H / 2, left);
    mgl_pixel_at(px, &t, W - 3, H / 2, right);

    CHECK_MSG(left[0] > right[0], "expected red to fall left..right (%d vs %d)", left[0], right[0]);
    CHECK_MSG(right[2] > left[2], "expected blue to rise left..right (%d vs %d)", left[2], right[2]);

    free(px);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vpos);
    glDeleteBuffers(1, &vcol);
    mgl_target_destroy(&t);
}

GPU_TEST(draw, depth_test_hides_far_geometry)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao = 0, vbo = 0;
    unsigned char *px, c[4];

    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec3 pos;\n"
        "void main() { gl_Position = vec4(pos, 1.0); }\n";
    static const char *fs_near =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(0.0, 1.0, 0.0, 1.0); }\n";

    // near quad at z=-0.5, then a far quad at z=0.5 that must be rejected
    static const float verts[] = {
        -1,-1,-0.5f,  1,-1,-0.5f,  1,1,-0.5f,  -1,-1,-0.5f,  1,1,-0.5f,  -1,1,-0.5f,
        -1,-1, 0.5f,  1,-1, 0.5f,  1,1, 0.5f,  -1,-1, 0.5f,  1,1, 0.5f,  -1,1, 0.5f,
    };

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 1)) SKIP("no depth target");

    prog = mgl_build_program(vs, fs_near, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("depth shader failed to build"); }

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof verts, verts, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, NULL);

    mgl_target_bind(&t);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClearDepth(1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 12);      // both quads, near one first
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (!px) SKIP("readback failed");

    mgl_pixel_at(px, &t, W / 2, H / 2, c);
    CHECK_MSG(c[1] > 200, "depth-tested centre G = %d, want the near quad", c[1]);

    free(px);
    glDisable(GL_DEPTH_TEST);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- render state and pipeline inputs changed between draws ---------- */

static const char *VS_POS3 =
    "#version 460 core\n"
    "layout(location = 0) in vec3 pos;\n"
    "void main() { gl_Position = vec4(pos, 1.0); gl_PointSize = 8.0; }\n";

static const char *FS_UCOL =
    "#version 460 core\n"
    "uniform vec4 c;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = c; }\n";

// a VAO over vec3 positions at location 0
static GLuint pos3VAO(GLuint *vbo, const float *v, GLsizeiptr bytes)
{
    GLuint vao;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, vbo);
    glBindBuffer(GL_ARRAY_BUFFER, *vbo);
    glBufferData(GL_ARRAY_BUFFER, bytes, v, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, NULL);
    return vao;
}

static void pixelAt(const MGLTestTarget *t, int x, int y, unsigned char out[4])
{
    unsigned char *px = mgl_read_rgba8(t);

    memset(out, 0, 4);
    if (px)
        mgl_pixel_at(px, t, x, y, out);
    free(px);
}

#define RGB_IS(c, r, g, b) ((c)[0] / 128 == (r) && (c)[1] / 128 == (g) && (c)[2] / 128 == (b))

// The depth compare changed between two draws of one pass is used by the second.
GPU_TEST(draw, depth_func_changed_between_draws_in_one_pass)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo;
    unsigned char c[4];
    static const float verts[] = {
        -1,-1,-0.5f,  1,-1,-0.5f,  1,1,-0.5f,  -1,-1,-0.5f,  1,1,-0.5f,  -1,1,-0.5f,
        -1,-1, 0.5f,  1,-1, 0.5f,  1,1, 0.5f,  -1,-1, 0.5f,  1,1, 0.5f,  -1,1, 0.5f,
    };

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 1)) SKIP("no depth target");
    prog = mgl_build_program(VS_POS3, FS_UCOL, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) { mgl_target_destroy(&t); return; }
    vao = pos3VAO(&vbo, verts, sizeof verts);

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClearDepth(1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glUseProgram(prog);

    // near quad, red, GL_LESS
    glDepthFunc(GL_LESS);
    glUniform4f(glGetUniformLocation(prog, "c"), 1, 0, 0, 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    // far quad, green, GL_GREATER: farther than the near one, so it passes
    glDepthFunc(GL_GREATER);
    glUniform4f(glGetUniformLocation(prog, "c"), 0, 1, 0, 1);
    glDrawArrays(GL_TRIANGLES, 6, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    pixelAt(&t, W / 2, H / 2, c);
    CHECK_MSG(RGB_IS(c, 0, 1, 0), "centre %d,%d,%d, want green", c[0], c[1], c[2]);

    glDisable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A scissored clear drawn into the open pass replaces the cull mode,
// viewports and depth state on the encoder; the draws after it still get
// the application's.
GPU_TEST(draw, a_scissored_clear_between_draws_keeps_the_draw_state)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo;
    GLint loc;
    unsigned char left[4], rb[4], rt[4];
    // in the right-half viewport: the top quad counter-clockwise (front),
    // the bottom one clockwise (back)
    static const float verts[] = {
        -1, 0, 0,   1, 0, 0,   1, 1, 0,    -1, 0, 0,   1, 1, 0,  -1, 1, 0,
        -1,-1, 0,  -1, 0, 0,   1, 0, 0,    -1,-1, 0,   1, 0, 0,   1,-1, 0,
    };

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 1)) SKIP("no target");
    prog = mgl_build_program(VS_POS3, FS_UCOL, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) { mgl_target_destroy(&t); return; }
    vao = pos3VAO(&vbo, verts, sizeof verts);
    loc = glGetUniformLocation(prog, "c");

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(prog);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_FRONT);
    glViewport(W / 2, 0, W / 2, H);

    glUniform4f(loc, 0, 1, 0, 1);
    glDrawArrays(GL_TRIANGLES, 0, 12);

    // the left half red, drawn into the open pass
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, W / 2, H);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);

    glUniform4f(loc, 0, 0, 1, 1);
    glDrawArrays(GL_TRIANGLES, 0, 12);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        unsigned char *px = mgl_read_rgba8(&t);

        memset(left, 0, 4); memset(rb, 0, 4); memset(rt, 0, 4);
        if (px)
        {
            mgl_pixel_at(px, &t, W / 4, H / 2, left);
            mgl_pixel_at(px, &t, 3 * W / 4, H / 4, rb);
            mgl_pixel_at(px, &t, 3 * W / 4, 3 * H / 4, rt);
            free(px);
        }
    }
    CHECK_MSG(RGB_IS(left, 1, 0, 0), "left %d,%d,%d, want the red clear", left[0], left[1], left[2]);
    CHECK_MSG(RGB_IS(rb, 0, 0, 1), "right bottom %d,%d,%d, want blue", rb[0], rb[1], rb[2]);
    CHECK_MSG(RGB_IS(rt, 0, 0, 0), "right top %d,%d,%d, want the first clear (culled)", rt[0], rt[1], rt[2]);

    glDisable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glViewport(0, 0, W, H);
    glClearColor(0, 0, 0, 0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Pipeline inputs changed across a new pass. Draw 1 covers the target; a
// glFlush ends its pass; one input changes; draw 2 covers the right half.
// The left half shows draw 1, the right half draw 2 with the change.

static const float FULL_QUAD3[] = {
    -1,-1,0,  1,-1,0,  1,1,0,  -1,-1,0,  1,1,0,  -1,1,0,
    0.5f,0,0,
};

typedef struct {
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    GLint c;
} PassKit;

static int passKitMake(PassKit *k, int depth)
{
    char log[2048] = { 0 };

    memset(k, 0, sizeof *k);
    if (!mgl_target_create(&k->t, W, H, GL_RGBA8, depth))
        return 0;
    k->prog = mgl_build_program(VS_POS3, FS_UCOL, log, sizeof log);
    CHECK_MSG(k->prog != 0, "link: %s", log);
    if (!k->prog)
    {
        mgl_target_destroy(&k->t);
        return 0;
    }
    k->vao = pos3VAO(&k->vbo, FULL_QUAD3, sizeof FULL_QUAD3);
    k->c = glGetUniformLocation(k->prog, "c");
    mgl_target_bind(&k->t);
    glUseProgram(k->prog);
    glClearColor(0, 0, 0, 1);
    glClearDepth(1.0);
    glClear(GL_COLOR_BUFFER_BIT | (depth ? GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT : 0));
    return 1;
}

static void passKitDraw(PassKit *k, int right_half, float r, float g, float b, float a)
{
    glViewport(right_half ? W / 2 : 0, 0, right_half ? W / 2 : W, H);
    glUniform4f(k->c, r, g, b, a);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

static void passKitCheck(PassKit *k, int lr, int lg, int lb, int rr, int rg, int rb)
{
    unsigned char *px = mgl_read_rgba8(&k->t), l[4] = { 0 }, r[4] = { 0 };

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    if (px)
    {
        mgl_pixel_at(px, &k->t, W / 4, H / 2, l);
        mgl_pixel_at(px, &k->t, 3 * W / 4 + 4, H / 2 + 4, r);
        free(px);
    }
    CHECK_MSG(RGB_IS(l, lr, lg, lb), "left (draw 1 alone) %d,%d,%d, want %d,%d,%d", l[0], l[1], l[2], lr, lg, lb);
    CHECK_MSG(RGB_IS(r, rr, rg, rb), "right (draw 2) %d,%d,%d, want %d,%d,%d", r[0], r[1], r[2], rr, rg, rb);
}

static void passKitFree(PassKit *k)
{
    glViewport(0, 0, W, H);
    glDisable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ZERO);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDisable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDisable(GL_PROGRAM_POINT_SIZE);
    glUseProgram(0);
    glDeleteProgram(k->prog);
    glDeleteVertexArrays(1, &k->vao);
    glDeleteBuffers(1, &k->vbo);
    mgl_target_destroy(&k->t);
}

GPU_TEST(draw, blend_enabled_after_a_new_pass_blends)
{
    PassKit k;

    if (!passKitMake(&k, 0)) SKIP("no target");
    glBlendFunc(GL_ONE, GL_ONE);
    passKitDraw(&k, 0, 1, 0, 0, 1);
    glFlush();
    glEnable(GL_BLEND);
    passKitDraw(&k, 1, 0, 1, 0, 1);
    passKitCheck(&k, 1, 0, 0, 1, 1, 0);
    passKitFree(&k);
}

GPU_TEST(draw, blend_func_changed_after_a_new_pass_is_used)
{
    PassKit k;

    if (!passKitMake(&k, 0)) SKIP("no target");
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    passKitDraw(&k, 0, 1, 0, 0, 1);
    glFlush();
    glBlendFunc(GL_ONE, GL_ZERO);
    passKitDraw(&k, 1, 0, 1, 0, 1);
    passKitCheck(&k, 1, 0, 0, 0, 1, 0);
    passKitFree(&k);
}

GPU_TEST(draw, colour_mask_changed_after_a_new_pass_is_used)
{
    PassKit k;

    if (!passKitMake(&k, 0)) SKIP("no target");
    passKitDraw(&k, 0, 1, 1, 1, 1);
    glFlush();
    glColorMask(GL_TRUE, GL_FALSE, GL_TRUE, GL_TRUE);
    passKitDraw(&k, 1, 0, 0, 0, 1);
    passKitCheck(&k, 1, 1, 1, 0, 1, 0);
    passKitFree(&k);
}

GPU_TEST(draw, points_after_triangles_after_a_new_pass_draw_points)
{
    PassKit k;
    unsigned char *px, centre[4] = { 0 }, corner[4] = { 0 }, left[4] = { 0 };

    if (!passKitMake(&k, 0)) SKIP("no target");
    glEnable(GL_PROGRAM_POINT_SIZE);
    passKitDraw(&k, 0, 0, 0, 1, 1);
    glFlush();
    // one 8-pixel point at (0.5, 0): pixel (24, 16)
    glUniform4f(k.c, 1, 0, 0, 1);
    glDrawArrays(GL_POINTS, 6, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&k.t);
    if (px)
    {
        mgl_pixel_at(px, &k.t, 3 * W / 4, H / 2, centre);
        mgl_pixel_at(px, &k.t, W - 1, H - 1, corner);
        mgl_pixel_at(px, &k.t, W / 4, H / 2, left);
        free(px);
    }
    CHECK_MSG(RGB_IS(centre, 1, 0, 0), "point centre %d,%d,%d, want red", centre[0], centre[1], centre[2]);
    CHECK_MSG(RGB_IS(corner, 0, 0, 1), "corner %d,%d,%d, want draw 1's blue", corner[0], corner[1], corner[2]);
    CHECK_MSG(RGB_IS(left, 0, 0, 1), "left %d,%d,%d, want draw 1's blue", left[0], left[1], left[2]);
    passKitFree(&k);
}

// glEnablei on attachment 0, with the indexed enables already in use
GPU_TEST(draw, an_indexed_blend_enable_after_a_new_pass_blends)
{
    PassKit k;

    if (!passKitMake(&k, 0)) SKIP("no target");
    glBlendFunc(GL_ONE, GL_ONE);
    glEnablei(GL_BLEND, 1);
    passKitDraw(&k, 0, 1, 0, 0, 1);
    glFlush();
    glEnablei(GL_BLEND, 0);
    passKitDraw(&k, 1, 0, 1, 0, 1);
    passKitCheck(&k, 1, 0, 0, 1, 1, 0);
    passKitFree(&k);
}

// glEnable(GL_BLEND) replacing per-attachment enables that had attachment 0 off
GPU_TEST(draw, a_whole_blend_enable_over_indexed_ones_after_a_new_pass_blends)
{
    PassKit k;

    if (!passKitMake(&k, 0)) SKIP("no target");
    glBlendFunc(GL_ONE, GL_ONE);
    glEnable(GL_BLEND);
    glDisablei(GL_BLEND, 0);
    passKitDraw(&k, 0, 1, 0, 0, 1);
    glFlush();
    glEnable(GL_BLEND);
    passKitDraw(&k, 1, 0, 1, 0, 1);
    passKitCheck(&k, 1, 0, 0, 1, 1, 0);
    passKitFree(&k);
}

// glClipControl's zero-to-one depth clips z = -0.5, which the default keeps
GPU_TEST(draw, clip_control_changed_after_a_new_pass_clips)
{
    static const float near_quad[] = {
        -1,-1,-0.5f,  1,-1,-0.5f,  1,1,-0.5f,  -1,-1,-0.5f,  1,1,-0.5f,  -1,1,-0.5f,
    };
    PassKit k;
    GLuint vao, vbo;

    if (!passKitMake(&k, 0)) SKIP("no target");
    vao = pos3VAO(&vbo, near_quad, sizeof near_quad);
    passKitDraw(&k, 0, 1, 0, 0, 1);
    glFlush();
    glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
    passKitDraw(&k, 1, 0, 1, 0, 1);
    glClipControl(GL_LOWER_LEFT, GL_NEGATIVE_ONE_TO_ONE);
    passKitCheck(&k, 1, 0, 0, 1, 0, 0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    passKitFree(&k);
}

// GL_RASTERIZER_DISCARD switched on after a new pass draws nothing
GPU_TEST(draw, rasterizer_discard_after_a_new_pass_draws_nothing)
{
    PassKit k;

    if (!passKitMake(&k, 0)) SKIP("no target");
    passKitDraw(&k, 0, 1, 0, 0, 1);
    glFlush();
    glEnable(GL_RASTERIZER_DISCARD);
    passKitDraw(&k, 1, 0, 1, 0, 1);
    glDisable(GL_RASTERIZER_DISCARD);
    passKitCheck(&k, 1, 0, 0, 1, 0, 0);
    passKitFree(&k);
}

// triangles after a point draw, across a new pass, with a program that
// writes the point size
GPU_TEST(draw, triangles_after_points_after_a_new_pass_draw_triangles)
{
    PassKit k;

    if (!passKitMake(&k, 0)) SKIP("no target");
    glEnable(GL_PROGRAM_POINT_SIZE);
    glUniform4f(k.c, 1, 0, 0, 1);
    glViewport(0, 0, W, H);
    glDrawArrays(GL_POINTS, 6, 1);
    glFlush();
    passKitDraw(&k, 1, 0, 1, 0, 1);
    {
        unsigned char *px = mgl_read_rgba8(&k.t), l[4] = { 0 }, r[4] = { 0 };

        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        if (px)
        {
            mgl_pixel_at(px, &k.t, W / 4, H / 2, l);
            mgl_pixel_at(px, &k.t, W - 2, H - 2, r);
            free(px);
        }
        CHECK_MSG(RGB_IS(l, 0, 0, 0), "left %d,%d,%d, want the clear", l[0], l[1], l[2]);
        CHECK_MSG(RGB_IS(r, 0, 1, 0), "right corner %d,%d,%d, want the green quad", r[0], r[1], r[2]);
    }
    passKitFree(&k);
}

GPU_TEST(draw, a_relinked_program_with_new_source_after_a_new_pass_draws_the_new_colour)
{
    static const char *fs_red =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(1.0, 0.0, 0.0, 1.0); }\n";
    static const char *fs_green =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    PassKit k;
    GLuint prog, vs, fs;
    GLint ok = 0;

    if (!passKitMake(&k, 0)) SKIP("no target");

    prog = glCreateProgram();
    vs = glCreateShader(GL_VERTEX_SHADER);
    fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(vs, 1, &VS_POS3, NULL);
    glCompileShader(vs);
    glShaderSource(fs, 1, &fs_red, NULL);
    glCompileShader(fs);
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);

    glUseProgram(prog);
    passKitDraw(&k, 0, 0, 0, 0, 1);
    glFlush();
    glShaderSource(fs, 1, &fs_green, NULL);
    glCompileShader(fs);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);
    passKitDraw(&k, 1, 0, 0, 0, 1);
    passKitCheck(&k, 1, 0, 0, 0, 1, 0);

    glUseProgram(0);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glDeleteProgram(prog);
    passKitFree(&k);
}

GPU_TEST(draw, depth_test_enabled_after_a_new_pass_applies)
{
    static const float near_far[] = {
        -1,-1,-0.5f,  1,-1,-0.5f,  1,1,-0.5f,  -1,-1,-0.5f,  1,1,-0.5f,  -1,1,-0.5f,
        -1,-1, 0.5f,  1,-1, 0.5f,  1,1, 0.5f,  -1,-1, 0.5f,  1,1, 0.5f,  -1,1, 0.5f,
    };
    PassKit k;
    GLuint vao, vbo;

    if (!passKitMake(&k, 1)) SKIP("no depth target");
    vao = pos3VAO(&vbo, near_far, sizeof near_far);

    // the near quad, red, writes its depth everywhere
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glViewport(0, 0, W, H);
    glUniform4f(k.c, 1, 0, 0, 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // with the test off the far quad lands on the left half
    glDisable(GL_DEPTH_TEST);
    glViewport(0, 0, W / 2, H);
    glUniform4f(k.c, 0, 0, 1, 1);
    glDrawArrays(GL_TRIANGLES, 6, 6);
    glFlush();

    // with it on again, the far quad over the right half is hidden
    glEnable(GL_DEPTH_TEST);
    glViewport(W / 2, 0, W / 2, H);
    glUniform4f(k.c, 0, 1, 0, 1);
    glDrawArrays(GL_TRIANGLES, 6, 6);
    passKitCheck(&k, 0, 0, 1, 1, 0, 0);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    passKitFree(&k);
}

GPU_TEST(draw, blending_averages_two_layers)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo = 0;
    GLint loc;
    unsigned char *px, c[4];

    static const char *fs =
        "#version 460 core\n"
        "layout(location = 0) uniform vec4 tint;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = tint; }\n";

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, fs, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("blend shader failed to build"); }

    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    loc = glGetUniformLocation(prog, "tint");
    if (loc < 0) loc = 0;

    // opaque red, then white at 50% alpha over it
    glDisable(GL_BLEND);
    glUniform4f(loc, 1.0f, 0.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glUniform4f(loc, 1.0f, 1.0f, 1.0f, 0.5f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_BLEND);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (!px) SKIP("readback failed");

    mgl_pixel_at(px, &t, W / 2, H / 2, c);

    // red stays high, green rises to roughly half
    CHECK_MSG(c[0] > 200, "blended R = %d", c[0]);
    CHECK_MSG(c[1] > 90 && c[1] < 170, "blended G = %d, want ~128", c[1]);

    free(px);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(draw, colour_mask_blocks_channels)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo = 0;
    unsigned char *px, c[4];

    static const char *fs_white =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(1.0); }\n";

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, fs_white, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("shader failed to build"); }

    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glColorMask(GL_TRUE, GL_FALSE, GL_FALSE, GL_TRUE);   // red only
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    px = mgl_read_rgba8(&t);
    if (!px) SKIP("readback failed");

    mgl_pixel_at(px, &t, W / 2, H / 2, c);
    CHECK_MSG(c[0] > 200, "masked R = %d, want written", c[0]);
    CHECK_MSG(c[1] < 60, "masked G = %d, want blocked", c[1]);
    CHECK_MSG(c[2] < 60, "masked B = %d, want blocked", c[2]);

    free(px);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(draw, instanced_draw_runs)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo = 0;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, FS_SOLID, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("shader failed to build"); }

    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glDrawArraysInstanced(GL_TRIANGLES, 0, 6, 4);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(draw, rejects_bad_primitive_mode)
{
    glDrawArrays(0x9999, 0, 3);
    CHECK(mgl_drain_errors() != GL_NO_ERROR);
}

GPU_TEST(draw, negative_count_errors)
{
    glDrawArrays(GL_TRIANGLES, 0, -1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
}

GPU_TEST(uniform, update_between_draws_takes_effect)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo = 0;
    GLint loc;
    unsigned char *px, c[4];

    static const char *fs =
        "#version 460 core\n"
        "layout(location = 0) uniform vec4 tint;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = tint; }\n";

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, fs, log, sizeof log);
    if (!prog) { mgl_target_destroy(&t); SKIP("shader failed to build"); }

    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    loc = glGetUniformLocation(prog, "tint");
    if (loc < 0) loc = 0;

    // red first, then green over the top; the green must win
    glUniform4f(loc, 1.0f, 0.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glUniform4f(loc, 0.0f, 1.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    px = mgl_read_rgba8(&t);
    if (!px) SKIP("readback failed");

    mgl_pixel_at(px, &t, W / 2, H / 2, c);
    CHECK_MSG(c[1] > 200, "second draw G = %d, want green from the updated uniform", c[1]);
    CHECK_MSG(c[0] < 60, "second draw R = %d, want the first draw overwritten", c[0]);

    free(px);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Each program keeps its uniforms in buffers of its own. A program bound in
// the middle of a pass, whose uniforms nobody had written since they were last
// on an encoder, drew with the buffers of the program before it: Project
// Zomboid's interface shader read 0 for the switch that says to use its
// texture, and painted the screen white.
GPU_TEST(uniform, a_program_bound_mid_pass_reads_its_own)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint first, second, vao, vbo = 0;
    unsigned char *px, c[4];

    static const char *fs_first =
        "#version 460 core\n"
        "uniform vec4 shade;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = shade; }\n";
    static const char *fs_second =
        "#version 460 core\n"
        "uniform int green;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = green == 1 ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0); }\n";

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    first = mgl_build_program(VS_PASSTHRU, fs_first, log, sizeof log);
    second = mgl_build_program(VS_PASSTHRU, fs_second, log, sizeof log);
    if (!first || !second) { mgl_target_destroy(&t); SKIP("shader failed to build"); }

    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);

    // the second program's uniform is set and drawn with once, so its buffer
    // has been on an encoder and has nothing new in it
    glUseProgram(second);
    glUniform1i(glGetUniformLocation(second, "green"), 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    // one pass: the first program, then the second with nothing else changed
    glUseProgram(first);
    glUniform4f(glGetUniformLocation(first, "shade"), 0.0f, 0.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glUseProgram(second);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    px = mgl_read_rgba8(&t);
    if (!px) SKIP("readback failed");

    mgl_pixel_at(px, &t, W / 2, H / 2, c);
    CHECK_MSG(c[0] < 60 && c[1] > 200 && c[2] < 60, "drew %d %d %d, want the second program's green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    free(px);
    glUseProgram(0);
    glDeleteProgram(first);
    glDeleteProgram(second);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

static const char *FS_COLOUR_UNIFORM =
    "#version 460 core\n"
    "uniform vec4 colour;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = colour; }\n";

static GLuint halfQuadVAO(GLuint *vbo, float x0, float x1)
{
    const float q[12] = { x0, -1, x1, -1, x1, 1,  x0, -1, x1, 1, x0, 1 };
    GLuint vao;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, vbo);
    glBindBuffer(GL_ARRAY_BUFFER, *vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof q, q, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    return vao;
}

static void halfPixel(MGLTestTarget *t, int right, unsigned char c[4])
{
    unsigned char *px = mgl_read_rgba8(t);

    memset(c, 0, 4);
    if (px)
        mgl_pixel_at(px, t, right ? 3 * W / 4 : W / 4, H / 2, c);
    free(px);
}

#define NEAR_RGB(c, r, g, b) (abs((int)(c)[0] - (r)) < 40 && abs((int)(c)[1] - (g)) < 40 && abs((int)(c)[2] - (b)) < 40)

// Switching vertex arrays keeps the program's uniforms bound, as they are now.
GPU_TEST(uniform, a_vao_switch_with_one_program_keeps_the_uniforms)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint p, a, b, va, vb;
    GLint loc;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS_PASSTHRU, FS_COLOUR_UNIFORM, log, sizeof log);
    if (!p) { mgl_target_destroy(&t); SKIP("shader failed to build"); }
    a = halfQuadVAO(&va, -1, 0);
    b = halfQuadVAO(&vb, 0, 1);
    loc = glGetUniformLocation(p, "colour");

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(p);

    glUniform4f(loc, 1, 0, 0, 1);
    glBindVertexArray(a);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glUniform4f(loc, 0, 1, 0, 1);
    glBindVertexArray(b);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindVertexArray(a);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    halfPixel(&t, 0, c);
    CHECK_MSG(NEAR_RGB(c, 0, 255, 0), "left %d,%d,%d, want green", c[0], c[1], c[2]);
    halfPixel(&t, 1, c);
    CHECK_MSG(NEAR_RGB(c, 0, 255, 0), "right %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // a vertex array whose attribute Metal cannot read (converted to a copy),
    // then back to a plain float one: the converted mark must not stay behind
    {
        static const GLint right[12] = { 0, -1, 1, -1, 1, 1,  0, -1, 1, 1, 0, 1 };
        GLuint cv, cvbo;

        glGenVertexArrays(1, &cv);
        glBindVertexArray(cv);
        glGenBuffers(1, &cvbo);
        glBindBuffer(GL_ARRAY_BUFFER, cvbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof right, right, GL_STATIC_DRAW);
        glVertexAttribPointer(0, 2, GL_INT, GL_FALSE, 0, 0);
        glEnableVertexAttribArray(0);

        glUniform4f(loc, 0, 0, 1, 1);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glBindVertexArray(a);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        halfPixel(&t, 0, c);
        CHECK_MSG(NEAR_RGB(c, 0, 0, 255), "left %d,%d,%d after the float array, want blue", c[0], c[1], c[2]);
        halfPixel(&t, 1, c);
        CHECK_MSG(NEAR_RGB(c, 0, 0, 255), "right %d,%d,%d from the converted array, want blue", c[0], c[1], c[2]);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        glDeleteVertexArrays(1, &cv);
        glDeleteBuffers(1, &cvbo);
    }

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &a);
    glDeleteVertexArrays(1, &b);
    glDeleteBuffers(1, &va);
    glDeleteBuffers(1, &vb);
    mgl_target_destroy(&t);
}

// The program in use linked again from new source between two draws of one
// pass, and again after a glFlush ended the pass: each draw after a link uses
// that link's uniforms.
GPU_TEST(uniform, a_relink_of_the_current_program_is_used_by_the_next_draw)
{
    static const char *fs_a =
        "#version 460 core\n"
        "uniform vec4 colour;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = colour; }\n";
    static const char *fs_b =
        "#version 460 core\n"
        "uniform vec2 shift;\n"
        "uniform vec3 colour;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(colour + vec3(shift, 0.0), 1.0); }\n";
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint p, vao, vbo, vsh, fsh[2];
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS_PASSTHRU, fs_a, log, sizeof log);
    if (!p) { mgl_target_destroy(&t); SKIP("shader failed to build"); }
    vao = mgl_fullscreen_quad(&vbo);

    vsh = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vsh, 1, &VS_PASSTHRU, NULL);
    glCompileShader(vsh);
    for (int i = 0; i < 2; i++)
    {
        fsh[i] = glCreateShader(GL_FRAGMENT_SHADER);
        glShaderSource(fsh[i], 1, i ? &fs_b : &fs_a, NULL);
        glCompileShader(fsh[i]);
    }

    mgl_target_bind(&t);
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindVertexArray(vao);
    glUseProgram(p);
    glUniform4f(glGetUniformLocation(p, "colour"), 0, 1, 0, 1);
    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    for (int pass = 0; pass < 2; pass++)
    {
        GLuint shaders[4];
        GLsizei count = 0;

        glGetAttachedShaders(p, 4, &count, shaders);
        for (GLsizei i = 0; i < count; i++)
            glDetachShader(p, shaders[i]);
        glAttachShader(p, vsh);
        glAttachShader(p, fsh[pass == 0]);
        if (pass == 1)
            glFlush();
        glLinkProgram(p);

        if (pass == 0)
        {
            glUniform2f(glGetUniformLocation(p, "shift"), 0, 0);
            glUniform3f(glGetUniformLocation(p, "colour"), 1, 0, 0);
        }
        else
            glUniform4f(glGetUniformLocation(p, "colour"), 0, 0, 1, 1);
        glViewport(W / 2, 0, W / 2, H);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        halfPixel(&t, 1, c);
        if (pass == 0)
            CHECK_MSG(NEAR_RGB(c, 255, 0, 0), "in one pass: right %d,%d,%d, want red", c[0], c[1], c[2]);
        else
            CHECK_MSG(NEAR_RGB(c, 0, 0, 255), "after a new pass: right %d,%d,%d, want blue", c[0], c[1], c[2]);
    }
    halfPixel(&t, 0, c);
    CHECK_MSG(NEAR_RGB(c, 0, 255, 0), "left %d,%d,%d, want green", c[0], c[1], c[2]);

    glViewport(0, 0, W, H);
    glUseProgram(0);
    glDeleteProgram(p);
    glDeleteShader(vsh);
    glDeleteShader(fsh[0]);
    glDeleteShader(fsh[1]);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A uniform set after linking again reaches the next draw, even when the
// relinked program's uniform buffers land in the slots the old ones had.
GPU_TEST(uniform, a_uniform_set_after_a_relink_is_read)
{
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint p, vao, vbo;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS_PASSTHRU, FS_COLOUR_UNIFORM, log, sizeof log);
    if (!p) { mgl_target_destroy(&t); SKIP("shader failed to build"); }
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindVertexArray(vao);
    glUseProgram(p);

    GLint colour = glGetUniformLocation(p, "colour");

    glUniform4f(colour, 0, 1, 0, 1);
    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // mgl_build_program detaches its shaders, so this relink has none and
    // fails: the program in use keeps its executable and values (GL 4.6 7.3),
    // and a failed link hands out no locations (7.3.1), so the one from
    // before is used
    glLinkProgram(p);
    glViewport(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    halfPixel(&t, 0, c);
    CHECK_MSG(NEAR_RGB(c, 0, 255, 0), "left %d,%d,%d, want green", c[0], c[1], c[2]);

    glUniform4f(colour, 0, 0, 1, 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    halfPixel(&t, 1, c);
    CHECK_MSG(NEAR_RGB(c, 0, 0, 255), "right %d,%d,%d, want blue", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // relinked from new source in which the uniform changes size and gains a
    // neighbour, so its buffer and slot may both move
    {
        static const char *fs2 =
            "#version 460 core\n"
            "uniform vec2 shift;\n"
            "uniform vec3 colour;\n"
            "layout(location = 0) out vec4 frag;\n"
            "void main() { frag = vec4(colour + vec3(shift, 0.0), 1.0); }\n";
        GLuint shaders[4], vsh, fsh;
        GLsizei count = 0;

        // whatever the helper left attached goes; both stages are attached anew
        glGetAttachedShaders(p, 4, &count, shaders);
        for (GLsizei i = 0; i < count; i++)
            glDetachShader(p, shaders[i]);

        vsh = glCreateShader(GL_VERTEX_SHADER);
        glShaderSource(vsh, 1, &VS_PASSTHRU, NULL);
        glCompileShader(vsh);
        fsh = glCreateShader(GL_FRAGMENT_SHADER);
        glShaderSource(fsh, 1, &fs2, NULL);
        glCompileShader(fsh);
        glAttachShader(p, vsh);
        glAttachShader(p, fsh);
        glLinkProgram(p);
        {
            GLint ok = 0;

            glGetProgramiv(p, GL_LINK_STATUS, &ok);
            CHECK(ok);
        }

        glUniform2f(glGetUniformLocation(p, "shift"), 0, 0);
        glUniform3f(glGetUniformLocation(p, "colour"), 1, 0, 0);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        halfPixel(&t, 1, c);
        CHECK_MSG(NEAR_RGB(c, 255, 0, 0), "right %d,%d,%d after the new source, want red", c[0], c[1], c[2]);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        // relinked once more, now reading a uniform block, and drawn through
        // another vertex array with no glUseProgram in between: the stages
        // must be re-mapped for the new link, not only the attributes. The
        // block is bound and the readback's dirty state drawn off first.
        {
            static const char *fs3 =
                "#version 460 core\n"
                "layout(std140, binding = 0) uniform Colour { vec4 block_colour; };\n"
                "layout(location = 0) out vec4 frag;\n"
                "void main() { frag = block_colour; }\n";
            static const float magenta[4] = { 1, 0, 1, 1 };
            GLint ok = 0;
            GLuint v2, b2, ubo;

            glGenBuffers(1, &ubo);
            glBindBuffer(GL_UNIFORM_BUFFER, ubo);
            glBufferData(GL_UNIFORM_BUFFER, sizeof magenta, magenta, GL_STATIC_DRAW);
            glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
            glDrawArrays(GL_TRIANGLES, 0, 6);

            glDetachShader(p, fsh);
            glDeleteShader(fsh);
            fsh = glCreateShader(GL_FRAGMENT_SHADER);
            glShaderSource(fsh, 1, &fs3, NULL);
            glCompileShader(fsh);
            glAttachShader(p, fsh);
            glLinkProgram(p);
            glGetProgramiv(p, GL_LINK_STATUS, &ok);
            CHECK(ok);

            v2 = halfQuadVAO(&b2, -1, 0);
            glViewport(0, 0, W, H);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            halfPixel(&t, 0, c);
            CHECK_MSG(NEAR_RGB(c, 255, 0, 255), "left %d,%d,%d after a relink and a vertex array switch, want magenta",
                      c[0], c[1], c[2]);
            CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
            glBindVertexArray(vao);
            glDeleteVertexArrays(1, &v2);
            glDeleteBuffers(1, &b2);
            glDeleteBuffers(1, &ubo);
        }
        glDeleteShader(vsh);
        glDeleteShader(fsh);
    }

    glViewport(0, 0, W, H);
    glClearColor(0, 0, 0, 0);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// glShaderStorageBlockBinding marks only the program; a vertex array switch
// after it must still re-map the storage block, not only the attributes.
GPU_TEST(uniform, a_storage_block_rebound_before_a_vao_switch_reads_the_new_buffer)
{
    static const char *fs =
        "#version 460 core\n"
        "layout(std430, binding = 0) readonly buffer Colour { vec4 colour; };\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = colour; }\n";
    static const float red[4] = { 1, 0, 0, 1 }, blue[4] = { 0, 0, 1, 1 };
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint p, a, b, va, vb, ssbo[2];
    GLuint block;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS_PASSTHRU, fs, log, sizeof log);
    if (!p) { mgl_target_destroy(&t); SKIP("shader failed to build"); }
    a = halfQuadVAO(&va, -1, 0);
    b = halfQuadVAO(&vb, 0, 1);
    glGenBuffers(2, ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo[0]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof red, red, GL_STATIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo[1]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof blue, blue, GL_STATIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo[0]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, ssbo[1]);
    block = glGetProgramResourceIndex(p, GL_SHADER_STORAGE_BLOCK, "Colour");

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(p);
    glBindVertexArray(a);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glShaderStorageBlockBinding(p, block, 1);
    glBindVertexArray(b);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    halfPixel(&t, 0, c);
    CHECK_MSG(NEAR_RGB(c, 255, 0, 0), "left %d,%d,%d, want red", c[0], c[1], c[2]);
    halfPixel(&t, 1, c);
    CHECK_MSG(NEAR_RGB(c, 0, 0, 255), "right %d,%d,%d from the rebound block, want blue", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(2, ssbo);
    glDeleteVertexArrays(1, &a);
    glDeleteVertexArrays(1, &b);
    glDeleteBuffers(1, &va);
    glDeleteBuffers(1, &vb);
    mgl_target_destroy(&t);
}

// A clear drawn into the open pass replaces buffer 0 of both stages, where
// this program's uniform block sits.
GPU_TEST(draw, a_scissored_clear_between_draws_keeps_the_draw_uniforms)
{
    static const char *fs =
        "#version 460 core\n"
        "layout(std140, binding = 0) uniform Colour { vec4 colour; };\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = colour; }\n";
    static const float green[4] = { 0, 1, 0, 1 };
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint p, vao, vbo, ubo;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS_PASSTHRU, fs, log, sizeof log);
    if (!p) { mgl_target_destroy(&t); SKIP("shader failed to build"); }
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, sizeof green, green, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, W / 2, H);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);

    glViewport(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    halfPixel(&t, 0, c);
    CHECK_MSG(NEAR_RGB(c, 255, 0, 0), "left %d,%d,%d, want the clear's red", c[0], c[1], c[2]);
    halfPixel(&t, 1, c);
    CHECK_MSG(NEAR_RGB(c, 0, 255, 0), "right %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glViewport(0, 0, W, H);
    glClearColor(0, 0, 0, 0);
    glDeleteBuffers(1, &ubo);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// GL draws with no fragment shader at all: nothing is coloured, but depth
// and stencil are still written. The vertex function such a program is
// built with returns nothing, for GL_RASTERIZER_DISCARD, so a second one
// that keeps its position draws when the raster is on.
GPU_TEST(draw, a_program_with_no_fragment_shader_still_writes_depth)
{
    static const char *vs =
        "#version 430 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.5, 1.0); }\n";
    GLuint vsh, prog, fbo = 0, color = 0, depth = 0, vao, vbo;
    GLint ok = 0;
    GLfloat z = 0.0f;

    vsh = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vsh, 1, &vs, NULL);
    glCompileShader(vsh);
    prog = glCreateProgram();
    glAttachShader(prog, vsh);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);

    glGenTextures(1, &color);
    glBindTexture(GL_TEXTURE_2D, color);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
    glGenTextures(1, &depth);
    glBindTexture(GL_TEXTURE_2D, depth);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, 8, 8);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth, 0);

    glViewport(0, 0, 8, 8);
    glClearDepth(1.0);
    glClear(GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glReadPixels(4, 4, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &z);
    CHECK_MSG(z > 0.74f && z < 0.76f, "depth is %f, want 0.75", z);

    glDisable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteShader(vsh);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &color);
    glDeleteTextures(1, &depth);
}

// glClear writes only what the write masks allow. A Metal load action ignores
// masks, so a masked clear used to wipe every channel, depth and stencil.
GPU_TEST(draw, clear_respects_write_masks)
{
    MGLTestTarget t;
    unsigned char *px, c[4] = { 0 };
    GLubyte stencil[16];
    GLfloat depth[16];

    mgl_target_create(&t, 4, 4, GL_RGBA8, 1);
    mgl_target_bind(&t);
    glViewport(0, 0, 4, 4);

    glClearColor(0, 0, 0, 0);
    glClearDepth(0.25);
    glClearStencil(0x0F);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    // green masked off, depth masked off, only the high stencil bits writable
    glColorMask(GL_TRUE, GL_FALSE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_FALSE);
    glStencilMask(0xF0);
    glClearColor(1, 1, 1, 1);
    glClearDepth(1.0);
    glClearStencil(0xFF);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glStencilMask(0xFF);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 1, 1, c);
        free(px);
    }
    CHECK_MSG(c[0] == 255 && c[1] == 0 && c[2] == 255 && c[3] == 255,
              "colour %d,%d,%d,%d, want 255,0,255,255", c[0], c[1], c[2], c[3]);

    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, 4, 4, GL_DEPTH_COMPONENT, GL_FLOAT, depth);
    glReadPixels(0, 0, 4, 4, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, stencil);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(depth[5] > 0.24f && depth[5] < 0.26f, "depth %g, want 0.25", depth[5]);
    CHECK_MSG(stencil[5] == 0xFF, "stencil 0x%x, want 0xff", stencil[5]);

    mgl_target_destroy(&t);
}

GPU_TEST(draw, blend_uses_the_blend_color)
{
    static const char *VS =
        "#version 330 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 330 core\n"
        "out vec4 color;\n"
        "void main() { color = vec4(1.0); }\n";
    MGLTestTarget t;
    char log[512] = "";
    GLuint vbo, vao, prog;
    unsigned char *px, p[4];

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        SKIP("no target");

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glEnable(GL_BLEND);
    glBlendFunc(GL_CONSTANT_COLOR, GL_ZERO);
    glBlendColor(0.5f, 0.25f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_BLEND);

    px = mgl_read_rgba8(&t);
    mgl_pixel_at(px, &t, 4, 4, p);
    CHECK_MSG(abs(p[0] - 128) <= 2 && abs(p[1] - 64) <= 2 && p[2] == 0, "drew %d %d %d", p[0], p[1], p[2]);
    free(px);

    glBlendColor(0, 0, 0, 0);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(draw, a_scissor_box_off_the_target_draws_nothing)
{
    static const char *VS =
        "#version 330 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 330 core\n"
        "out vec4 color;\n"
        "void main() { color = vec4(1.0); }\n";
    MGLTestTarget t;
    char log[512] = "";
    GLuint vbo, vao, prog;
    unsigned char *px, p[4];

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        SKIP("no target");

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glEnable(GL_SCISSOR_TEST);
    glScissor(-20, -20, 10, 10);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_SCISSOR_TEST);

    px = mgl_read_rgba8(&t);
    mgl_pixel_at(px, &t, 4, 4, p);
    CHECK_MSG(p[0] == 0, "drew %d %d %d", p[0], p[1], p[2]);
    free(px);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

static GLuint drawProgram(const char *fs_body)
{
    static const char *VS =
        "#version 330 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); gl_PointSize = 4.0; }\n";
    char fs[512], log[512] = "";

    snprintf(fs, sizeof fs, "#version 330 core\nout vec4 color;\nvoid main() { %s }\n", fs_body);
    return mgl_build_program(VS, fs, log, sizeof log);
}

static void centre(MGLTestTarget *t, unsigned char p[4])
{
    unsigned char *px = mgl_read_rgba8(t);

    mgl_pixel_at(px, t, 4, 4, p);
    free(px);
}

GPU_TEST(draw, discard_cull_and_depth_range_rules)
{
    MGLTestTarget t;
    GLuint vbo, vao, prog, ranged;
    unsigned char p[4];
    GLint v = 0;

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        SKIP("no target");

    prog = drawProgram("color = vec4(1.0);");
    ranged = drawProgram("color = vec4(gl_DepthRange.far, gl_DepthRange.near, gl_DepthRange.diff, 1.0);");
    CHECK(prog != 0 && ranged != 0);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    // a clear does nothing while the raster is off
    glEnable(GL_RASTERIZER_DISCARD);
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_RASTERIZER_DISCARD);
    centre(&t, p);
    CHECK_MSG(p[0] == 0, "discarded clear left %d", p[0]);

    // both faces culled: no triangles
    glUseProgram(prog);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_FRONT_AND_BACK);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    centre(&t, p);
    CHECK_MSG(p[0] == 0, "culled triangles drew %d", p[0]);
    glDisable(GL_CULL_FACE);
    glCullFace(GL_BACK);

    // gl_DepthRange follows glDepthRange
    glUseProgram(ranged);
    glDepthRange(0.25, 0.75);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    centre(&t, p);
    CHECK_MSG(abs(p[0] - 191) <= 2 && abs(p[1] - 64) <= 2 && abs(p[2] - 128) <= 2, "depth range read %d %d %d",
              p[0], p[1], p[2]);
    glDepthRange(0.0, 1.0);

    // GL's provoking vertex starts as the last one
    glGetIntegerv(GL_PROVOKING_VERTEX, &v);
    CHECK_EQ_INT(v, GL_LAST_VERTEX_CONVENTION);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteProgram(ranged);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(draw, fixed_point_attributes_pack_tightly)
{
    static const GLint quad[12] = { -65536, -65536,  65536, -65536,  -65536, 65536,
                                       65536, -65536,  65536, 65536,  -65536, 65536 };
    MGLTestTarget t;
    GLuint vbo, vao, prog;
    unsigned char p[4];

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        SKIP("no target");

    prog = drawProgram("color = vec4(1.0);");
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FIXED, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    centre(&t, p);
    CHECK_MSG(p[0] == 255, "fixed quad drew %d", p[0]);

    glUseProgram(0);
    glBindVertexArray(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(draw, front_facing_follows_front_face_without_culling)
{
    MGLTestTarget t;
    GLuint vbo, vao, prog;
    unsigned char a[4], b[4];

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        SKIP("no target");

    prog = drawProgram("color = gl_FrontFacing ? vec4(0, 1, 0, 1) : vec4(0, 0, 1, 1);");
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glUseProgram(prog);

    glDrawArrays(GL_TRIANGLES, 0, 6);
    centre(&t, a);
    glFrontFace(GL_CW);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    centre(&t, b);
    glFrontFace(GL_CCW);

    CHECK_MSG(a[1] != b[1] && a[2] != b[2], "the same face both times: %d %d / %d %d", a[1], a[2], b[1], b[2]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// DawnCraft's sprint particles: new vertex data, then an unrelated buffer bind
// before the next draw, which used to keep the previous draw's vertices
GPU_TEST(draw, new_vertex_data_survives_an_unrelated_buffer_bind)
{
    static const GLfloat left[12]  = { -1,-1, 0,-1, 0,1,  -1,-1, 0,1, -1,1 };
    static const GLfloat right[12] = {  0,-1, 1,-1, 1,1,   0,-1, 1,1,  0,1 };
    // inline (under 4 KB) and a Metal buffer of its own
    static const GLsizeiptr sizes[2] = { sizeof left, 8192 };
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo, other;
    GLubyte *data = calloc(1, 8192);

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, FS_SOLID, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);

    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glGenBuffers(1, &other);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glUseProgram(prog);
    mgl_target_bind(&t);

    for (int s = 0; s < 2; s++)
    {
        unsigned char *px, c[4];

        glBindBuffer(GL_COPY_READ_BUFFER, 0);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        memcpy(data, left, sizeof left);
        glBufferData(GL_ARRAY_BUFFER, sizes[s], data, GL_DYNAMIC_DRAW);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        memcpy(data, right, sizeof right);
        glBufferData(GL_ARRAY_BUFFER, sizes[s], data, GL_DYNAMIC_DRAW);
        glBindBuffer(GL_COPY_READ_BUFFER, other);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        px = mgl_read_rgba8(&t);
        CHECK_MSG(px != NULL, "readback failed");
        mgl_pixel_at(px, &t, W * 3 / 4, H / 2, c);
        CHECK_MSG(c[1] > 200, "%ld byte buffer: right half = %d,%d,%d, want green",
                  (long)sizes[s], c[0], c[1], c[2]);
        free(px);
    }

    free(data);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &other);
    mgl_target_destroy(&t);
}

static GLuint shaderOf(GLenum type, const char *src)
{
    GLuint s = glCreateShader(type);

    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    return s;
}

// A fragment stage split across two shaders, the helper shared by two
// programs as TrenchBroom's grid is. glslang merged the helper into the
// shader with main, so the next link found its functions twice.
GPU_TEST(draw, fragment_stage_split_across_shaders_links_twice)
{
    static const char *FS_HELPER =
        "#version 460 core\n"
        "float half_of(float x) { return x * 0.5; }\n"
        "vec4 tint(float g) { return vec4(0.0, half_of(g) * 2.0, 0.0, 1.0); }\n";
    static const char *FS_MAIN_A =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "vec4 tint(float g);\n"
        "void main() { frag = tint(1.0); }\n";
    static const char *FS_MAIN_B =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "vec4 tint(float g);\n"
        "void main() { frag = tint(0.5); }\n";
    const char *mains[2] = { FS_MAIN_A, FS_MAIN_B };
    const int want_green[2] = { 255, 128 };
    MGLTestTarget t;
    GLuint vs, helper, vao, vbo = 0;
    unsigned char *px, c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    vs = shaderOf(GL_VERTEX_SHADER, VS_PASSTHRU);
    helper = shaderOf(GL_FRAGMENT_SHADER, FS_HELPER);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);

    for (int i = 0; i < 2; i++)
    {
        GLuint fs = shaderOf(GL_FRAGMENT_SHADER, mains[i]), p = glCreateProgram();
        GLint ok = 0;
        char log[1024] = "";

        glAttachShader(p, vs);
        glAttachShader(p, fs);
        glAttachShader(p, helper);
        glLinkProgram(p);
        glGetProgramiv(p, GL_LINK_STATUS, &ok);
        glGetProgramInfoLog(p, sizeof log, NULL, log);
        CHECK_MSG(ok, "program %d did not link: %s", i, log);

        if (ok)
        {
            glClear(GL_COLOR_BUFFER_BIT);
            glUseProgram(p);
            glBindVertexArray(vao);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            px = mgl_read_rgba8(&t);
            mgl_pixel_at(px, &t, W / 2, H / 2, c);
            CHECK_MSG(abs(c[1] - want_green[i]) <= 2 && c[0] == 0, "program %d drew %d,%d,%d", i, c[0], c[1], c[2]);
            free(px);
        }

        glUseProgram(0);
        glDeleteProgram(p);
        glDeleteShader(fs);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteShader(vs);
    glDeleteShader(helper);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- redundant state calls ---------- */

static const char *FS_TEXTURED =
    "#version 460 core\n"
    "uniform sampler2D tex;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = texture(tex, vec2(0.5)); }\n";

static GLuint solidTexture2x2(GLubyte r, GLubyte g, GLubyte b)
{
    GLubyte px[16];
    GLuint tex;

    for (int i = 0; i < 4; i++)
    {
        px[i * 4 + 0] = r; px[i * 4 + 1] = g; px[i * 4 + 2] = b; px[i * 4 + 3] = 255;
    }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return tex;
}

static void pixelOf(MGLTestTarget *t, int x, int y, unsigned char p[4])
{
    unsigned char *px = mgl_read_rgba8(t);

    memset(p, 0, 4);
    if (px)
        mgl_pixel_at(px, t, x, y, p);
    free(px);
}

// The blend colour is set on the encoder, not baked into the pipeline, but
// glBlendColor only marked the pipeline dirty, so a glBlendColor alone between
// two draws in one pass never reached the second draw.
GPU_TEST(draw, blend_color_alone_between_draws_reaches_the_second_draw)
{
    // the left half, then the right half, so nothing but the blend colour
    // changes between the two draws
    static const GLfloat halves[24] = {
        -1,-1, 0,-1, 0,1,  -1,-1, 0,1, -1,1,
         0,-1, 1,-1, 1,1,   0,-1, 1,1,  0,1,
    };
    MGLTestTarget t;
    GLuint vbo, vao, prog;
    unsigned char l[4], r[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = drawProgram("color = vec4(1.0);");
    CHECK(prog != 0);
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof halves, halves, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);

    mgl_target_bind(&t);
    glViewport(0, 0, W, H);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glEnable(GL_BLEND);
    glBlendFunc(GL_CONSTANT_COLOR, GL_ZERO);

    glBlendColor(0.5f, 0.25f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBlendColor(0.0f, 1.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 6, 6);

    glDisable(GL_BLEND);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    pixelOf(&t, W / 4, H / 2, l);
    pixelOf(&t, 3 * W / 4, H / 2, r);
    CHECK_MSG(abs(l[0] - 128) <= 2 && abs(l[1] - 64) <= 2 && l[2] == 0, "left %d %d %d", l[0], l[1], l[2]);
    CHECK_MSG(r[0] == 0 && r[1] == 255 && r[2] == 0, "right %d %d %d, want green", r[0], r[1], r[2]);

    glBlendFunc(GL_ONE, GL_ZERO);
    glBlendColor(0, 0, 0, 0);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Setters skip the dirty bit when the value is already stored; a real change
// right after such a skipped call still has to reach the next draw.
GPU_TEST(draw, a_real_change_after_a_redundant_one_takes_effect)
{
    MGLTestTarget t;
    GLuint vbo, vao, prog;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, FS_SOLID, NULL, 0);
    CHECK(prog != 0);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glViewport(0, 0, W, H);
    glUseProgram(prog);
    glClearColor(1, 0, 0, 1);

    // blend function: ZERO,ONE keeps the red clear
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ZERO);
    glBlendFunc(GL_ONE, GL_ZERO);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glClear(GL_COLOR_BUFFER_BIT);
    glBlendFunc(GL_ZERO, GL_ONE);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    pixelOf(&t, W / 2, H / 2, c);
    CHECK_MSG(c[0] == 255 && c[1] == 0, "blend func: %d %d %d, want red", c[0], c[1], c[2]);
    glBlendFunc(GL_ONE, GL_ZERO);
    glDisable(GL_BLEND);

    // colour mask: red masked off keeps the clear's red under the green draw
    glClear(GL_COLOR_BUFFER_BIT);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glClear(GL_COLOR_BUFFER_BIT);
    glColorMask(GL_FALSE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    pixelOf(&t, W / 2, H / 2, c);
    CHECK_MSG(c[0] == 255 && c[1] == 255, "colour mask: %d %d %d, want yellow", c[0], c[1], c[2]);

    // viewport: the left half only
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, W, H);
    glViewport(0, 0, W, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    pixelOf(&t, W / 4, H / 2, c);
    CHECK_MSG(c[0] == 0 && c[1] == 255, "viewport left: %d %d %d, want green", c[0], c[1], c[2]);
    pixelOf(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(c[0] == 255 && c[1] == 0, "viewport right: %d %d %d, want red", c[0], c[1], c[2]);
    glViewport(0, 0, W, H);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// glVertexAttribPointer with the arguments already stored is skipped; one with
// a new offset straight after must still move where the draw reads from.
GPU_TEST(draw, vertex_attrib_pointer_with_a_new_offset_after_an_identical_one_moves_the_quad)
{
    static const GLfloat quads[24] = {
        -1,-1, 0,-1, 0,1,  -1,-1, 0,1, -1,1,     // left half
         0,-1, 1,-1, 1,1,   0,-1, 1,1,  0,1,     // right half
    };
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, FS_SOLID, NULL, 0);
    CHECK(prog != 0);

    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quads, quads, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glUseProgram(prog);
    mgl_target_bind(&t);
    glViewport(0, 0, W, H);
    glClearColor(0, 0, 0, 1);

    glClear(GL_COLOR_BUFFER_BIT);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glClear(GL_COLOR_BUFFER_BIT);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, (const void *)(12 * sizeof(GLfloat)));
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    pixelOf(&t, W / 4, H / 2, c);
    CHECK_MSG(c[1] == 0, "left half %d,%d,%d, want black", c[0], c[1], c[2]);
    pixelOf(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(c[1] == 255, "right half %d,%d,%d, want green", c[0], c[1], c[2]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A redundant glBindTexture / glBindTextureUnit is skipped; binding another
// texture to the same unit straight after must still be sampled.
GPU_TEST(draw, binding_a_new_texture_after_a_redundant_bind_samples_it)
{
    MGLTestTarget t;
    GLuint prog, vao, vbo, red, green;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS_PASSTHRU, FS_TEXTURED, NULL, 0);
    CHECK(prog != 0);
    vao = mgl_fullscreen_quad(&vbo);
    red = solidTexture2x2(255, 0, 0);
    green = solidTexture2x2(0, 255, 0);

    mgl_target_bind(&t);
    glViewport(0, 0, W, H);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "tex"), 0);
    glActiveTexture(GL_TEXTURE0);

    // glBindTexture
    glBindTexture(GL_TEXTURE_2D, red);
    glBindTexture(GL_TEXTURE_2D, red);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    pixelOf(&t, W / 2, H / 2, c);
    CHECK_MSG(c[0] == 255 && c[1] == 0, "first draw %d,%d,%d, want red", c[0], c[1], c[2]);
    glBindTexture(GL_TEXTURE_2D, green);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    pixelOf(&t, W / 2, H / 2, c);
    CHECK_MSG(c[0] == 0 && c[1] == 255, "glBindTexture: %d,%d,%d, want green", c[0], c[1], c[2]);

    // glBindTextureUnit
    glBindTextureUnit(0, red);
    glBindTextureUnit(0, red);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    pixelOf(&t, W / 2, H / 2, c);
    CHECK_MSG(c[0] == 255 && c[1] == 0, "unit red %d,%d,%d, want red", c[0], c[1], c[2]);
    glBindTextureUnit(0, green);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    pixelOf(&t, W / 2, H / 2, c);
    CHECK_MSG(c[0] == 0 && c[1] == 255, "glBindTextureUnit: %d,%d,%d, want green", c[0], c[1], c[2]);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindTexture(GL_TEXTURE_2D, 0);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &red);
    glDeleteTextures(1, &green);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// The last pipeline is reused only while everything it was made from stands.
// Two of those things are not visible in pixels on Apple GPUs, only to Metal's
// API validation, which aborts on a mismatch: the primitive class (a program
// writing gl_PointSize draws points, then triangles, in one pass) and the
// pass's depth and stencil formats (the same program and state across two
// framebuffers that differ only in one of those formats, A, B, A, B, so the
// last two draws reuse across passes). The test after this one runs it under
// validation in a child process.
GPU_TEST(draw, pipeline_reuse_follows_the_topology_and_the_attachment_formats)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.5, 1.0); gl_PointSize = 4.0; }\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() { o = vec4(0, 1, 0, 1); }\n";
    char log[1024];
    GLuint prog, vao, vbo, fbo[2], colour[2], ds[2], stencil;
    unsigned char *px, c[4];
    MGLTestTarget t;

    prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    if (!prog || !mgl_target_create(&t, 16, 16, GL_RGBA8, 0))
        return;
    vao = mgl_fullscreen_quad(&vbo);
    glEnable(GL_PROGRAM_POINT_SIZE);
    glBindVertexArray(vao);
    glUseProgram(prog);

    // points, then triangles, in one pass
    mgl_target_bind(&t);
    glViewport(0, 0, 16, 16);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_POINTS, 0, 6);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    px = mgl_read_rgba8(&t);
    CHECK(px != NULL);
    if (px)
    {
        mgl_pixel_at(px, &t, 8, 8, c);
        CHECK_MSG(c[1] > 250 && c[0] < 5, "triangles after points drew %d,%d,%d, want green", c[0], c[1], c[2]);
        free(px);
    }

    // the same program and state in two framebuffers that differ only in the
    // depth format, then only in having a stencil attachment
    for (int pair = 0; pair < 2; pair++)
    {
        GLenum depth[2] = { GL_DEPTH_COMPONENT32F, pair ? GL_DEPTH_COMPONENT32F : GL_DEPTH_COMPONENT16 };

        glGenFramebuffers(2, fbo);
        glGenTextures(2, colour);
        glGenRenderbuffers(2, ds);
        glGenRenderbuffers(1, &stencil);
        glBindRenderbuffer(GL_RENDERBUFFER, stencil);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_STENCIL_INDEX8, 16, 16);
        for (int i = 0; i < 2; i++)
        {
            glBindTexture(GL_TEXTURE_2D, colour[i]);
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16);
            glBindRenderbuffer(GL_RENDERBUFFER, ds[i]);
            glRenderbufferStorage(GL_RENDERBUFFER, depth[i], 16, 16);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, colour[i], 0);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, ds[i]);
            if (pair && i)
                glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, stencil);
            CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
            glClearDepth(1.0);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        }
        glEnable(GL_DEPTH_TEST);
        for (int k = 0; k < 4; k++)
        {
            glBindFramebuffer(GL_FRAMEBUFFER, fbo[k & 1]);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
        glDisable(GL_DEPTH_TEST);
        for (int i = 0; i < 2; i++)
        {
            glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[i]);
            memset(c, 0, sizeof c);
            glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, c);
            CHECK_MSG(c[1] > 250 && c[0] < 5, "%s pair, framebuffer %d drew %d,%d,%d, want green",
                      pair ? "stencil" : "depth", i, c[0], c[1], c[2]);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(2, fbo);
        glDeleteTextures(2, colour);
        glDeleteRenderbuffers(2, ds);
        glDeleteRenderbuffers(1, &stencil);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDisable(GL_PROGRAM_POINT_SIZE);
    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// Runs the test above in a child process of this same binary with Metal's API
// validation on, which aborts the child on the first error: a pipeline reused
// for another primitive class or other attachment formats fails here.
extern char **environ;

GPU_TEST(draw, pipeline_reuse_passes_metal_validation)
{
    const char *tmp = getenv("TMPDIR");
    char exe[4096], out[1024], line[512], first[512] = "";
    uint32_t len = sizeof exe;
    char *argv[] = { exe, "--filter", "draw.pipeline_reuse_follows_the_topology_and_the_attachment_formats", NULL };
    char *envp[512];
    int n = 0, fd, status = 0, passed = 0;
    posix_spawn_file_actions_t fa;
    pid_t pid;
    FILE *f;

    CHECK(_NSGetExecutablePath(exe, &len) == 0);
    snprintf(out, sizeof out, "%s/mgl_validation_XXXXXX", tmp && *tmp ? tmp : "/tmp");
    fd = mkstemp(out);
    CHECK(fd >= 0);
    if (fd < 0)
        return;

    for (char **e = environ; *e && n < 509; e++)
        if (strncmp(*e, "MTL_DEBUG_LAYER", 15))
            envp[n++] = *e;
    envp[n++] = "MTL_DEBUG_LAYER=1";
    envp[n++] = "MTL_DEBUG_LAYER_ERROR_MODE=assert";
    envp[n] = NULL;

    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fd, 1);
    posix_spawn_file_actions_adddup2(&fa, fd, 2);
    CHECK(posix_spawn(&pid, exe, &fa, NULL, argv, envp) == 0 && waitpid(pid, &status, 0) == pid);
    posix_spawn_file_actions_destroy(&fa);
    close(fd);

    f = fopen(out, "r");
    while (f && fgets(line, sizeof line, f))
    {
        passed |= strstr(line, "1 passed, 0 failed") != NULL;
        if (!first[0] && (strstr(line, "assertion") || strstr(line, "FAIL")))
            snprintf(first, sizeof first, "%s", line);
    }
    if (f)
        fclose(f);
    unlink(out);

    CHECK_MSG(WIFEXITED(status) && WEXITSTATUS(status) == 0 && passed,
              "under validation the child %s %d: %s", WIFSIGNALED(status) ? "died of signal" : "exited",
              WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status), first[0] ? first : "(no message)");
}

// GL 4.6 7.3: with no current program and no pipeline object, the results of
// a draw are undefined, but not an error. MGL drew with the last program's
// Metal pipeline and the buffers mapped for it, which include the program's
// own uniform storage: a program deleted and then unbound was freed, and the
// next draw with no program bound its freed buffers (a fault under Guard
// Malloc). Such a draw now draws nothing.
GPU_TEST(draw, a_draw_with_no_program_after_the_last_was_deleted_draws_nothing)
{
    static const char *const guard[] = { "DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib", NULL };
    static const char *FS_UNIFORM =
        "#version 460 core\n"
        "uniform vec4 colour = vec4(1, 0, 0, 1);\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = colour; }\n";
    char log[2048] = { 0 };
    MGLTestTarget t;
    GLuint vbo, vao, p;
    unsigned char *px, c[4];

    if (!mgl_run_in_child("draw.a_draw_with_no_program_after_the_last_was_deleted_draws_nothing", guard))
        return;

    p = mgl_build_program(VS_PASSTHRU, FS_UNIFORM, log, sizeof log);
    CHECK_MSG(p != 0, "link failed: %s", log);
    if (!p)
        return;

    mgl_target_create(&t, W, H, GL_RGBA8, 0);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glViewport(0, 0, W, H);
    glBindVertexArray(vao);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDeleteProgram(p);
    glUseProgram(0);
    glFlush();

    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    px = mgl_read_rgba8(&t);
    CHECK(px != NULL);
    if (px)
    {
        mgl_pixel_at(px, &t, W / 2, H / 2, c);
        CHECK_MSG(c[0] == 0 && c[1] == 0 && c[2] == 255, "a draw with no program drew %d,%d,%d over the clear",
                  c[0], c[1], c[2]);
        free(px);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

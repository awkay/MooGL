/*
 * Copyright (C) The MooGL Project
 *
 * test_perf.c
 * MGL
 *
 * Driver work that common GL patterns should not cause, counted with the
 * MGL_STAT_* counters, plus pixel checks that the faster paths draw the same.
 */

#include <stdbool.h>
#include <stdio.h>
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"
#include "mgl_compat.h"
#include "legacy_gl.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <stdio.h>

#define W 32
#define H 32

extern void *CppCreateMGLRendererHeadless(void *glm_ctx);

static GLuint stat(GLenum which)
{
    GLuint v = 0;

    MGLget(NULL, which, &v);
    return v;
}

static const char *VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *FS_GREEN =
    "#version 460 core\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = vec4(0.0, 1.0, 0.0, 1.0); }\n";

static const char *FS_TEX =
    "#version 460 core\n"
    "uniform sampler2D tex;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = texture(tex, vec2(0.5)); }\n";

static const char *FS_UBO =
    "#version 460 core\n"
    "layout(std140, binding = 0) uniform Colour { vec4 colour; };\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = colour; }\n";

static GLuint solidTexture(const unsigned char rgba[4])
{
    GLuint tex;
    unsigned char px[16];

    for (int i = 0; i < 4; i++)
        memcpy(px + i * 4, rgba, 4);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return tex;
}

static void pixel(const MGLTestTarget *t, int x, int y, unsigned char out[4])
{
    unsigned char *px = mgl_read_rgba8(t);

    memset(out, 0, 4);
    if (px)
        mgl_pixel_at(px, t, x, y, out);
    free(px);
}

#define IS(c, r, g, b) ((c)[0] / 128 == (r) && (c)[1] / 128 == (g) && (c)[2] / 128 == (b))

/* ---------- 1. sampler uniforms ---------- */

// glUniform1i on a sampler threw away the program's Metal functions, so every
// switch back to the program remade them.
GPU_TEST(perf, setting_a_sampler_uniform_keeps_the_pipeline)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 };
    MGLTestTarget t;
    char log[1024];
    GLuint a, b, vao, vbo, tex;
    GLint loc;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    a = mgl_build_program(VS, FS_TEX, log, sizeof log);
    b = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(a && b);
    vao = mgl_fullscreen_quad(&vbo);
    tex = solidTexture(red);
    loc = glGetUniformLocation(a, "tex");

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);

    GLuint built = 0, rebuilt = 0;

    for (int frame = 0; frame < 4; frame++)
    {
        if (frame == 1)
        {
            built = stat(MGL_STAT_PIPELINES_BUILT);
            rebuilt = stat(MGL_STAT_PROGRAM_REBUILDS);
        }

        glUseProgram(a);
        glUniform1i(loc, 0);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glUseProgram(b);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINES_BUILT) - built, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_PROGRAM_REBUILDS) - rebuilt, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(a);
    glDeleteProgram(b);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Changing only a sampler's unit still changes what the next draw samples.
GPU_TEST(perf, a_sampler_unit_change_reaches_the_next_draw)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 }, blue[4] = { 0, 0, 255, 255 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, tex[2];
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_TEX, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    tex[0] = solidTexture(red);
    tex[1] = solidTexture(blue);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glUseProgram(p);

    glUniform1i(glGetUniformLocation(p, "tex"), 0);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "unit 0 gave %d,%d,%d, want red", c[0], c[1], c[2]);

    glUniform1i(glGetUniformLocation(p, "tex"), 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 0, 1), "unit 1 gave %d,%d,%d, want blue", c[0], c[1], c[2]);

    glDeleteProgram(p);
    glDeleteTextures(2, tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- 2. buffer updates ---------- */

// A partial update of a large buffer the GPU is still reading waited for the
// GPU to finish. The draw before the update must still see the old value.
GPU_TEST(perf, a_partial_buffer_update_after_a_draw_does_not_wait)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ubo;
    unsigned char c[4];
    const GLsizeiptr big = 1 << 20;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_UBO, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, big, NULL, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof red, red);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, 0, 16);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);

    GLuint waits = stat(MGL_STAT_GPU_WAITS);

    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof green, green);
    glViewport(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // a buffer the GPU only read can be read back without waiting
    float back[4];
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, sizeof back, back);

    CHECK_EQ_UINT(stat(MGL_STAT_GPU_WAITS) - waits, 0);

    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "first draw gave %d,%d,%d, want red", c[0], c[1], c[2]);
    pixel(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "second draw gave %d,%d,%d, want green", c[0], c[1], c[2]);

    // the updated value reads back
    float now[4] = { 0 };
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glGetBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof now, now);
    CHECK(now[1] == 1.0f && now[0] == 0.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ubo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A buffer a buffer texture views cannot be swapped for a new one, so a write
// into it after a draw waited for the GPU. Project Zomboid's Viewpoint mod
// streams its per-frame data through one 8 MB buffer of this kind, and the
// render thread spent a third of its time in those waits.
GPU_TEST(perf, a_write_into_a_buffer_textures_buffer_after_a_draw_does_not_wait)
{
    static const char *FS_TBO =
        "#version 460 core\n"
        "uniform samplerBuffer colours;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = texelFetch(colours, 0); }\n";
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, buf, tex;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_TBO, log, sizeof log);
    CHECK_MSG(p, "buffer texture shader did not build: %s", log);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferStorage(GL_TEXTURE_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_TEXTURE_BUFFER, 0, sizeof red, red);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBufferRange(GL_TEXTURE_BUFFER, GL_RGBA32F, buf, 0, 4096);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "colours"), 0);

    GLuint waits = stat(MGL_STAT_GPU_WAITS);

    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBufferSubData(GL_TEXTURE_BUFFER, 0, sizeof green, green);
    glViewport(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    CHECK_EQ_UINT(stat(MGL_STAT_GPU_WAITS) - waits, 0);

    // each draw read what the buffer held when it was made
    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "first draw gave %d,%d,%d, want red", c[0], c[1], c[2]);
    pixel(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "second draw gave %d,%d,%d, want green", c[0], c[1], c[2]);

    // and the CPU reads the new bytes back
    float now[4] = { 0 };
    glGetBufferSubData(GL_TEXTURE_BUFFER, 0, sizeof now, now);
    CHECK(now[1] == 1.0f && now[0] == 0.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// The first write after a draw starts the buffer's busy ranges with the
// whole buffer busy until that draw is done; after glFinish they are exact.
static void primeTracking(GLenum target)
{
    static const unsigned char junk[16] = { 0 };
    GLuint staged = stat(MGL_STAT_STAGED_BUFFER_WRITES);

    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBufferSubData(target, (1 << 20) - 16, 16, junk);
    CHECK_EQ_UINT(stat(MGL_STAT_STAGED_BUFFER_WRITES), staged + 1);
    glFinish();
}

static const char *FS_TBO_RANGE =
    "#version 460 core\n"
    "uniform samplerBuffer colours;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = texelFetch(colours, 0); }\n";

// The mod streams a record per draw into one big buffer, each draw reading
// its own range through glTexBufferRange. Bytes no pending draw reads are
// written in place: no copy on the GPU, so the render pass goes on.
GPU_TEST(perf, streamed_writes_between_draws_keep_one_render_pass)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, buf, tex;
    GLint align = 16;
    const int n = 30, tile = 4;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_TBO_RANGE, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);
    glGetIntegerv(GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT, &align);
    if (align < 16) align = 16;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferStorage(GL_TEXTURE_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBufferRange(GL_TEXTURE_BUFFER, GL_RGBA32F, buf, 0, 16);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "colours"), 0);
    primeTracking(GL_TEXTURE_BUFFER);

    GLuint passes = stat(MGL_STAT_RENDER_PASSES), staged = stat(MGL_STAT_STAGED_BUFFER_WRITES);
    GLuint direct = stat(MGL_STAT_DIRECT_BUFFER_WRITES), waits = stat(MGL_STAT_GPU_WAITS);

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    // a draw of another range into the last tile, so the GPU has work
    // pending from the first write on
    glTexBufferRange(GL_TEXTURE_BUFFER, GL_RGBA32F, buf, 65536, 16);
    glViewport(W - tile, H - tile, tile, tile);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    for (int k = 0; k < n; k++)
    {
        float rec[4] = { (k & 1) ? 1.0f : 0.0f, (k & 2) ? 1.0f : 0.0f, (k & 4) ? 1.0f : 0.0f, 1.0f };
        GLintptr head = (GLintptr)k * align;

        glBufferSubData(GL_TEXTURE_BUFFER, head, sizeof rec, rec);
        glTexBufferRange(GL_TEXTURE_BUFFER, GL_RGBA32F, buf, head, 16);
        glViewport((k % (W / tile)) * tile, (k / (W / tile)) * tile, tile, tile);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 1);
    CHECK_EQ_UINT(stat(MGL_STAT_STAGED_BUFFER_WRITES) - staged, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_DIRECT_BUFFER_WRITES) - direct, n);
    CHECK_EQ_UINT(stat(MGL_STAT_GPU_WAITS) - waits, 0);

    unsigned char c[4];
    static const int tiles[2] = { 0, 29 };

    for (int i = 0; i < 2; i++)
    {
        int k = tiles[i];

        pixel(&t, (k % (W / tile)) * tile + tile / 2, (k / (W / tile)) * tile + tile / 2, c);
        CHECK_MSG(IS(c, (k & 1) ? 1 : 0, (k & 2) ? 1 : 0, (k & 4) ? 1 : 0),
                  "tile %d is %d,%d,%d", k, c[0], c[1], c[2]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// An unaligned write into bytes a pending draw reads is widened to whole
// words and done by the GPU after the draw, not with a wait.
GPU_TEST(perf, an_unaligned_write_into_a_busy_range_does_not_wait)
{
    static const char *FS_R8 =
        "#version 460 core\n"
        "uniform samplerBuffer bytes;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(texelFetch(bytes, 5).r, 0.0, 0.0, 1.0); }\n";
    static const unsigned char old[8] = { 0, 0, 0, 0, 0, 0x20, 0, 0 }, mine[3] = { 0xE0, 0xE1, 0xE2 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, buf, tex;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_R8, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferStorage(GL_TEXTURE_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_TEXTURE_BUFFER, 4096, sizeof old, old);
    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBufferRange(GL_TEXTURE_BUFFER, GL_R8, buf, 4096, 64);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "bytes"), 0);
    primeTracking(GL_TEXTURE_BUFFER);

    GLuint staged = stat(MGL_STAT_STAGED_BUFFER_WRITES), waits = stat(MGL_STAT_GPU_WAITS);

    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBufferSubData(GL_TEXTURE_BUFFER, 4101, sizeof mine, mine);
    glViewport(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    CHECK_EQ_UINT(stat(MGL_STAT_STAGED_BUFFER_WRITES) - staged, 1);
    CHECK_EQ_UINT(stat(MGL_STAT_GPU_WAITS) - waits, 0);

    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(abs(c[0] - 0x20) <= 1, "first draw read %d, want %d", c[0], 0x20);
    pixel(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(abs(c[0] - 0xE0) <= 1, "second draw read %d, want %d", c[0], 0xE0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// glCopyBufferSubData out of bytes written in place reads the CPU copy,
// which already holds them: no wait for the draw still reading elsewhere.
GPU_TEST(perf, a_copy_out_of_bytes_written_directly_does_not_wait)
{
    static const float red[4] = { 1, 0, 0, 1 }, blue[4] = { 0, 0, 1, 1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ubo, dst;
    float back[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_UBO, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferStorage(GL_UNIFORM_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof red, red);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, 256, 16);
    glGenBuffers(1, &dst);
    glBindBuffer(GL_COPY_WRITE_BUFFER, dst);
    glBufferData(GL_COPY_WRITE_BUFFER, 64, NULL, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_COPY_READ_BUFFER, ubo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    primeTracking(GL_UNIFORM_BUFFER);

    GLuint direct = stat(MGL_STAT_DIRECT_BUFFER_WRITES), waits = stat(MGL_STAT_GPU_WAITS);

    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBufferSubData(GL_UNIFORM_BUFFER, 1024, sizeof blue, blue);
    CHECK_EQ_UINT(stat(MGL_STAT_DIRECT_BUFFER_WRITES) - direct, 1);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 1024, 0, 16);
    CHECK_EQ_UINT(stat(MGL_STAT_GPU_WAITS) - waits, 0);

    glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof back, back);
    CHECK(memcmp(back, blue, sizeof back) == 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ubo);
    glDeleteBuffers(1, &dst);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// The mod's submit: records through glTexBufferRange, indirect commands,
// instance keys on binding 6 and a palette storage range, all put at the
// head of one ring, then a glMultiDrawElementsIndirect. Storage ranges count
// as GPU writes; once more of them are pending than the busy set holds they
// merge over the gaps, which hold the next submit's commands. Those must
// still be read from the CPU, or the instance binding turns busy to its end
// and every later put is staged.
GPU_TEST(perf, storage_ranges_do_not_spread_over_the_next_commands)
{
    static const char *VS_KEY =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "layout(location = 3) in uint key;\n"
        "flat out uint v_key;\n"
        "void main() { v_key = key; gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *FS_KEY =
        "#version 460 core\n"
        "uniform samplerBuffer recs;\n"
        "layout(std430, binding = 0) readonly buffer Pal { vec4 pal[]; };\n"
        "flat in uint v_key;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(texelFetch(recs, int(v_key)).rg, pal[v_key].b, 1.0); }\n";
    enum { COLS = 10, ROWS = 8, TILE = 4, SUBMITS = 20 };
    typedef struct { GLuint count, instanceCount, firstIndex; GLint baseVertex; GLuint baseInstance; } Cmd;
    float verts[COLS * ROWS * 4][2];
    GLushort idx[COLS * ROWS * 6];
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ibo, ring, tex;
    GLint tbo_align = 16, ssbo_align = 16;
    GLintptr head = 4096;

    if (!mgl_target_create(&t, COLS * TILE, ROWS * TILE, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS_KEY, FS_KEY, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    glGetIntegerv(GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT, &tbo_align);
    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &ssbo_align);
    if (tbo_align < 4) tbo_align = 4;
    if (ssbo_align < 4) ssbo_align = 4;

    for (int k = 0; k < COLS * ROWS; k++)
    {
        float x0 = -1.0f + 2.0f * (float)(k % COLS) / COLS, x1 = x0 + 2.0f / COLS;
        float y0 = -1.0f + 2.0f * (float)(k / COLS) / ROWS, y1 = y0 + 2.0f / ROWS;
        static const GLushort q[6] = { 0, 1, 2, 0, 2, 3 };

        verts[k * 4 + 0][0] = x0; verts[k * 4 + 0][1] = y0;
        verts[k * 4 + 1][0] = x1; verts[k * 4 + 1][1] = y0;
        verts[k * 4 + 2][0] = x1; verts[k * 4 + 2][1] = y1;
        verts[k * 4 + 3][0] = x0; verts[k * 4 + 3][1] = y1;
        for (int i = 0; i < 6; i++)
            idx[k * 6 + i] = (GLushort)(k * 4 + q[i]);
    }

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

    glGenBuffers(1, &ring);
    glBindBuffer(GL_COPY_WRITE_BUFFER, ring);
    glBufferStorage(GL_COPY_WRITE_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glVertexAttribIFormat(3, 1, GL_UNSIGNED_INT, 0);
    glVertexAttribBinding(3, 6);
    glVertexBindingDivisor(6, 1);
    glEnableVertexAttribArray(3);
    glBindVertexBuffer(6, ring, 0, 4);
    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBufferRange(GL_TEXTURE_BUFFER, GL_RGBA32F, ring, 0, 64);
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, ring, 0, 64);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, ring);

    mgl_target_bind(&t);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "recs"), 0);
    primeTracking(GL_COPY_WRITE_BUFFER);

    GLuint passes = stat(MGL_STAT_RENDER_PASSES), staged = stat(MGL_STAT_STAGED_BUFFER_WRITES);
    GLuint direct = stat(MGL_STAT_DIRECT_BUFFER_WRITES), waits = stat(MGL_STAT_GPU_WAITS);

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    // a draw of the bytes below the puts, so the GPU has work pending from
    // the first put on
    glDrawArrays(GL_TRIANGLES, 0, 6);

    for (int s = 0; s < SUBMITS; s++)
    {
        float rec[4][4], pal[4][4];
        Cmd cmd[4];
        GLuint inst[4];
        GLintptr off, cmd_off;

        for (int j = 0; j < 4; j++)
        {
            int k = s * 4 + j;

            rec[j][0] = (float)(k * 3) / 255.0f; rec[j][1] = (float)(250 - k * 3) / 255.0f;
            rec[j][2] = 0.0f; rec[j][3] = 1.0f;
            pal[j][0] = 0.0f; pal[j][1] = 0.0f; pal[j][2] = (float)(k * 2 + 40) / 255.0f; pal[j][3] = 0.0f;
            cmd[j] = (Cmd){ 6, 1, (GLuint)k * 6, 0, (GLuint)j };
            inst[j] = (GLuint)j;
        }

#define PUT(data, align) \
        (off = (head + (align) - 1) / (align) * (align), \
         glBufferSubData(GL_COPY_WRITE_BUFFER, off, sizeof(data), data), head = off + (GLintptr)sizeof(data), off)
        off = PUT(rec, tbo_align);
        glTexBufferRange(GL_TEXTURE_BUFFER, GL_RGBA32F, ring, off, sizeof rec);
        cmd_off = PUT(cmd, 4);
        off = PUT(inst, 4);
        glBindVertexBuffer(6, ring, off, 4);
        off = PUT(pal, ssbo_align);
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, ring, off, sizeof pal);
#undef PUT
        glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, (const void *)cmd_off, 4, sizeof(Cmd));
    }

    CHECK_EQ_UINT(stat(MGL_STAT_STAGED_BUFFER_WRITES) - staged, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_DIRECT_BUFFER_WRITES) - direct, 4 * SUBMITS);
    CHECK_EQ_UINT(stat(MGL_STAT_GPU_WAITS) - waits, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 1);

    static const int tiles[2] = { 0, 4 * SUBMITS - 1 };
    unsigned char c[4];

    for (int i = 0; i < 2; i++)
    {
        int k = tiles[i];
        int want[3] = { k * 3, 250 - k * 3, k * 2 + 40 };

        pixel(&t, (k % COLS) * TILE + TILE / 2, (k / COLS) * TILE + TILE / 2, c);
        CHECK_MSG(abs(c[0] - want[0]) <= 2 && abs(c[1] - want[1]) <= 2 && abs(c[2] - want[2]) <= 2,
                  "tile %d is %d,%d,%d, want %d,%d,%d", k, c[0], c[1], c[2], want[0], want[1], want[2]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &ring);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

// Project Zomboid sets a texture's filters every time it binds one. Each call
// threw the texture's Metal sampler away, and the next draw made another.
GPU_TEST(perf, setting_a_texture_parameter_to_what_it_is_makes_no_sampler)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, tex;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_TEX, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    tex = solidTexture(red);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    GLuint built = stat(MGL_STAT_SAMPLERS_BUILT);

    for (int i = 0; i < 8; i++)
    {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    CHECK_EQ_UINT(stat(MGL_STAT_SAMPLERS_BUILT) - built, 0);

    // a filter that does change is one new sampler at most (none if an
    // earlier texture had the same settings), and going back is none
    for (int i = 0; i < 8; i++)
    {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, i & 1 ? GL_NEAREST : GL_LINEAR);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    CHECK_MSG(stat(MGL_STAT_SAMPLERS_BUILT) - built <= 1, "going back and forth between two filters made %u samplers",
              stat(MGL_STAT_SAMPLERS_BUILT) - built);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "drew %d,%d,%d, want red", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Every texture change sent every texture and sampler slot of both stages
// again, whether or not the encoder already held them.
GPU_TEST(perf, rebinding_the_same_texture_sends_no_texture)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, tex;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_TEX, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    tex = solidTexture(red);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    GLuint sets = stat(MGL_STAT_TEXTURE_SETS);

    for (int i = 0; i < 10; i++)
    {
        glBindTexture(GL_TEXTURE_2D, tex);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    CHECK_EQ_UINT(stat(MGL_STAT_TEXTURE_SETS) - sets, 0);

    // bound away and back: the binder runs, and finds the slots as they were
    for (int i = 0; i < 10; i++)
    {
        glBindTexture(GL_TEXTURE_2D, 0);
        glBindTexture(GL_TEXTURE_2D, tex);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    CHECK_EQ_UINT(stat(MGL_STAT_TEXTURE_SETS) - sets, 0);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "drew %d,%d,%d, want red", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A parameter change after the texture's first draw left its sampler bits set
// for good, so every later bind threw the sampler away and asked again.
GPU_TEST(perf, a_texture_parameter_change_after_first_use_builds_one_sampler)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, tex;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_TEX, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    tex = solidTexture(red);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // a wrap no other test uses, so the cache cannot already hold this sampler
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_MIRROR_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);

    GLuint built = stat(MGL_STAT_SAMPLERS_BUILT);

    for (int i = 0; i < 10; i++)
    {
        glBindTexture(GL_TEXTURE_2D, 0);
        glBindTexture(GL_TEXTURE_2D, tex);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    CHECK_MSG(stat(MGL_STAT_SAMPLERS_BUILT) - built <= 1, "10 draws after one parameter change made %u samplers",
              stat(MGL_STAT_SAMPLERS_BUILT) - built);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "drew %d,%d,%d, want red", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Every draw that changed a texture made every bound texture real, read by
// the program or not. A texture left unread until later must still show all
// that was uploaded to it by the time it is read.
GPU_TEST(perf, unread_texture_units_are_not_realised)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 }, blue[4] = { 0, 0, 255, 255 };
    static const unsigned char green[16] = { 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, tex0, unread[8];
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_TEX, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    tex0 = solidTexture(red);

    for (int i = 0; i < 8; i++)
    {
        glActiveTexture(GL_TEXTURE1 + i);
        unread[i] = solidTexture(blue);
    }

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex0);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "tex"), 0);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "unit 0 gave %d,%d,%d, want red", c[0], c[1], c[2]);

    // unit 3 holds unread[2]
    glActiveTexture(GL_TEXTURE3);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, green);
    glUniform1i(glGetUniformLocation(p, "tex"), 3);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "unit 3 gave %d,%d,%d, want the green sub-image", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glActiveTexture(GL_TEXTURE0);
    glDeleteProgram(p);
    glDeleteTextures(1, &tex0);
    glDeleteTextures(8, unread);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// glReadPixels into a pixel pack buffer is how an application reads pixels
// without stopping for them; it collects the bytes a frame or two later.
// Every such read waited for the GPU, several times a frame in Project
// Zomboid's Viewpoint mod.
GPU_TEST(perf, reading_pixels_into_a_pack_buffer_does_not_wait)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, pbo;
    unsigned char got[8] = { 0 };

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_PACK_BUFFER, 64, NULL, GL_STREAM_READ);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glViewport(0, 0, W, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    GLuint waits = stat(MGL_STAT_GPU_WAITS);

    glReadPixels(W / 2, H / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, (void *)0);

    // what is drawn afterwards is not what was read
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glReadPixels(W / 2, H / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, (void *)4);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);

    CHECK_EQ_UINT(stat(MGL_STAT_GPU_WAITS) - waits, 0);

    glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo);
    glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 0, sizeof got, got);
    CHECK_MSG(got[0] == 0 && got[1] == 255 && got[2] == 0 && got[3] == 255,
              "first read gave %d,%d,%d,%d, want green", got[0], got[1], got[2], got[3]);
    CHECK_MSG(got[4] == 0 && got[5] == 0 && got[6] == 255 && got[7] == 255,
              "second read gave %d,%d,%d,%d, want blue", got[4], got[5], got[6], got[7]);

    // a write made after a read is what the buffer holds
    static const unsigned char mark[4] = { 1, 2, 3, 4 };
    glReadPixels(W / 2, H / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, (void *)0);
    glBufferSubData(GL_PIXEL_PACK_BUFFER, 0, sizeof mark, mark);
    glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 0, 4, got);
    CHECK_MSG(memcmp(got, mark, 4) == 0, "a write after a read left %d,%d,%d,%d", got[0], got[1], got[2], got[3]);

    // and mapping it shows a read too
    glReadPixels(W / 2, H / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, (void *)8);
    const unsigned char *m = glMapBufferRange(GL_PIXEL_PACK_BUFFER, 8, 4, GL_MAP_READ_BIT);
    CHECK(m != NULL);
    if (m)
        CHECK_MSG(m[0] == 0 && m[1] == 0 && m[2] == 255 && m[3] == 255,
                  "the mapped read gave %d,%d,%d,%d, want blue", m[0], m[1], m[2], m[3]);
    glUnmapBuffer(GL_PIXEL_PACK_BUFFER);

    // new storage forgets reads that were never collected
    glReadPixels(W / 2, H / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, (void *)0);
    glBufferData(GL_PIXEL_PACK_BUFFER, 64, NULL, GL_STREAM_READ);
    glReadPixels(W / 2, H / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, (void *)0);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &pbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A pack buffer that is also bound for the GPU to use has to hold the pixels
// before the next draw, so a read into one is still made at once.
GPU_TEST(perf, a_pack_buffer_bound_elsewhere_gets_its_pixels_at_once)
{
    static const char *FS_UBO_BYTES =
        "#version 460 core\n"
        "layout(std140, binding = 0) uniform Colour { uint packed; };\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = unpackUnorm4x8(packed); }\n";
    MGLTestTarget t, out;
    char log[1024];
    GLuint green, show, vao, vbo, pbo;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    if (!mgl_target_create(&out, W, H, GL_RGBA8, 0)) SKIP("no target");
    green = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(green);
    show = mgl_build_program(VS, FS_UBO_BYTES, log, sizeof log);
    CHECK_MSG(show, "uniform block shader did not build: %s", log);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_PACK_BUFFER, 16, NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, pbo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(green);
    glViewport(0, 0, W, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glReadPixels(W / 2, H / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, (void *)0);

    // the next draw reads the pixel through the uniform block
    mgl_target_bind(&out);
    glUseProgram(show);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);

    pixel(&out, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "the draw read %d,%d,%d from the buffer, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(green);
    glDeleteProgram(show);
    glDeleteBuffers(1, &pbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
    mgl_target_destroy(&out);
}

/* ---------- 3. deleting objects ---------- */

// Deleting a GL object committed the command buffer, ending the render pass.
GPU_TEST(perf, deleting_objects_keeps_the_render_pass)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, tex, spare;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_TEX, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    tex = solidTexture(red);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "tex"), 0);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);

    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    GLuint passes = stat(MGL_STAT_RENDER_PASSES);

    // the texture the draw above used, and a buffer with storage behind it
    glDeleteTextures(1, &tex);
    glGenBuffers(1, &spare);
    glBindBuffer(GL_ARRAY_BUFFER, spare);
    glBufferData(GL_ARRAY_BUFFER, 64, NULL, GL_STATIC_DRAW);
    glDeleteBuffers(1, &spare);

    tex = solidTexture(red);
    glViewport(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 0);

    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "first draw gave %d,%d,%d, want red", c[0], c[1], c[2]);
    pixel(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "second draw gave %d,%d,%d, want red", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- 4. passes per frame ---------- */

// glClear ran its own render pass before the draw's pass. A clear on a
// framebuffer whose pass is open is drawn into that pass; otherwise it becomes
// the load action of the next draw's pass.
GPU_TEST(perf, clears_join_the_next_draws_pass)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 1)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glEnable(GL_DEPTH_TEST);

    for (int frame = 0; frame < 2; frame++)
    {
        GLuint passes = stat(MGL_STAT_RENDER_PASSES);
        GLuint clears = stat(MGL_STAT_CLEAR_PASSES);

        glViewport(0, 0, W, H);
        glClearColor(0, 0, 1, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glClear(GL_DEPTH_BUFFER_BIT);
        glViewport(0, 0, W / 2, H);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        // frame 1 finds frame 0's pass still open
        CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, frame == 0 ? 1 : 0);
        CHECK_EQ_UINT(stat(MGL_STAT_CLEAR_PASSES) - clears, 0);
    }

    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "drawn half %d,%d,%d, want green", c[0], c[1], c[2]);
    pixel(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 0, 1), "cleared half %d,%d,%d, want blue", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(GL_DEPTH_TEST);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A clear waiting for the next pass still happens when nothing is drawn.
GPU_TEST(perf, a_clear_with_no_draw_after_it_still_happens)
{
    MGLTestTarget t;
    GLuint vao;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    mgl_target_bind(&t);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    GLuint passes = stat(MGL_STAT_RENDER_PASSES);

    glFlush();
    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 1);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 0, 1), "centre %d,%d,%d, want blue", c[0], c[1], c[2]);

    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

/* ---------- 5. redundant state ---------- */

// Setting state to what it already is, or changing state that is not part of
// the Metal pipeline, rebuilt the pipeline descriptor and its cache key.
GPU_TEST(perf, state_outside_the_pipeline_skips_the_pipeline_lookup)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 1)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    GLuint lookups = stat(MGL_STAT_PIPELINE_LOOKUPS);

    // the same values again
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // new values, none of them in the pipeline
    glViewport(1, 1, W - 2, H - 2);
    glScissor(0, 0, W / 2, H / 2);
    glEnable(GL_SCISSOR_TEST);
    glDepthFunc(GL_LEQUAL);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_FRONT);
    glDisable(GL_CULL_FACE);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINE_LOOKUPS) - lookups, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glCullFace(GL_BACK);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Draws with no state changed between them send no render state at all.
GPU_TEST(perf, same_state_draws_send_no_encoder_state)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, sets;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 1)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glEnable(GL_DEPTH_TEST);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    sets = stat(MGL_STAT_ENCODER_STATE_SETS);
    for (int i = 0; i < 20; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_ENCODER_STATE_SETS) - sets, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(GL_DEPTH_TEST);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A viewport change sends the one viewport in use and nothing else.
GPU_TEST(perf, a_viewport_change_sends_one_state)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, sets;
    unsigned char l[4], r[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindVertexArray(vao);
    glUseProgram(p);
    glViewport(0, 0, 1, 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    sets = stat(MGL_STAT_ENCODER_STATE_SETS);
    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_ENCODER_STATE_SETS) - sets, 1);

    pixel(&t, W / 4, H / 2, l);
    pixel(&t, 3 * W / 4, H / 2, r);
    CHECK_MSG(IS(l, 0, 1, 0), "left %d,%d,%d, want green", l[0], l[1], l[2]);
    CHECK_MSG(IS(r, 0, 0, 0), "right %d,%d,%d, want the clear", r[0], r[1], r[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glViewport(0, 0, W, H);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Switching between two programs sets the pipeline on each switch, and
// nothing else.
GPU_TEST(perf, two_programs_alternating_set_the_pipeline_each_switch)
{
    static const char *fs_red =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(1.0, 0.0, 0.0, 1.0); }\n";
    MGLTestTarget t;
    char log[1024];
    GLuint a, b, vao, vbo, sets;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    a = mgl_build_program(VS, fs_red, log, sizeof log);
    b = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(a && b);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(a);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glUseProgram(b);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    sets = stat(MGL_STAT_ENCODER_STATE_SETS);
    for (int i = 0; i < 4; i++)
    {
        glUseProgram(i & 1 ? b : a);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    CHECK_EQ_UINT(stat(MGL_STAT_ENCODER_STATE_SETS) - sets, 4);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "centre %d,%d,%d, want B's green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(a);
    glDeleteProgram(b);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// The first draw of a new pass sends each render state once. 11 at most:
// updateCurrentRenderEncoder's 10 setters (depth-stencil, stencil reference,
// viewports, scissors, cull, winding, depth clip, fill, depth bias, blend
// colour) and the pipeline.
GPU_TEST(perf, a_new_pass_sends_each_render_state_once)
{
    MGLTestTarget a, b;
    char log[1024];
    GLuint p, vao, vbo, sets;
    unsigned char c[4];

    if (!mgl_target_create(&a, W, H, GL_RGBA8, 1)) SKIP("no target");
    if (!mgl_target_create(&b, W, H, GL_RGBA8, 1)) { mgl_target_destroy(&a); SKIP("no target"); }
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    glBindVertexArray(vao);
    glUseProgram(p);
    glEnable(GL_DEPTH_TEST);
    glClearDepth(1.0);
    mgl_target_bind(&a);
    glClear(GL_DEPTH_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    mgl_target_bind(&b);
    glClear(GL_DEPTH_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    mgl_target_bind(&a);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    mgl_target_bind(&b);
    sets = stat(MGL_STAT_ENCODER_STATE_SETS);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    sets = stat(MGL_STAT_ENCODER_STATE_SETS) - sets;
    CHECK_MSG(sets >= 1 && sets <= 11, "the new pass's first draw sent %u render states, want 1..11", sets);

    pixel(&b, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "centre %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(GL_DEPTH_TEST);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&a);
    mgl_target_destroy(&b);
}

// A glFlush ends the pass; the next draw on the same target reuses the
// A glFlush ends the pass; the next draw sends the new encoder every slot
// from the maps it already has, without mapping the stages again, and draws
// the same.
GPU_TEST(perf, a_new_pass_does_not_remap_uniforms)
{
    static const char *FS_UBO_COLOUR =
        "#version 460 core\n"
        "layout(std140, binding = 0) uniform B { vec4 colour; };\n"
        "uniform vec4 tint;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = colour + tint; }\n";
    static const float green[4] = { 0, 1, 0, 1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ubo, remaps;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 1)) SKIP("no target");
    p = mgl_build_program(VS, FS_UBO_COLOUR, log, sizeof log);
    CHECK_MSG(p, "link: %s", log);
    if (!p) { mgl_target_destroy(&t); return; }
    vao = mgl_fullscreen_quad(&vbo);
    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, sizeof green, green, GL_STATIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);

    mgl_target_bind(&t);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindVertexArray(vao);
    glUseProgram(p);
    glUniform4f(glGetUniformLocation(p, "tint"), 0, 0, 0, 0);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFlush();

    // a new uniform value, drawn in the next pass
    remaps = stat(MGL_STAT_UNIFORM_REMAPS);
    glUniform4f(glGetUniformLocation(p, "tint"), 0, 0, 1, 0);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_UNIFORM_REMAPS) - remaps, 0);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 1), "centre %d,%d,%d, want the block's green plus the blue tint", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ubo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// pipeline without looking it up.
GPU_TEST(perf, a_new_pass_on_the_same_target_reuses_the_pipeline)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, lookups, reuses, passes;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 1)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFlush();

    lookups = stat(MGL_STAT_PIPELINE_LOOKUPS);
    reuses = stat(MGL_STAT_PIPELINE_REUSES);
    passes = stat(MGL_STAT_RENDER_PASSES);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINE_LOOKUPS) - lookups, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINE_REUSES) - reuses, 1);
    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 1);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "centre %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Two targets of one format share a pipeline: switching between them looks
// nothing up.
GPU_TEST(perf, switching_between_two_targets_of_one_format_reuses_the_pipeline)
{
    MGLTestTarget a, b;
    char log[1024];
    GLuint p, vao, vbo, lookups;
    unsigned char c[4];

    if (!mgl_target_create(&a, W, H, GL_RGBA8, 1)) SKIP("no target");
    if (!mgl_target_create(&b, W, H, GL_RGBA8, 1)) { mgl_target_destroy(&a); SKIP("no target"); }
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    glBindVertexArray(vao);
    glUseProgram(p);
    mgl_target_bind(&a);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    mgl_target_bind(&b);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    lookups = stat(MGL_STAT_PIPELINE_LOOKUPS);
    for (int i = 0; i < 4; i++)
    {
        mgl_target_bind(i & 1 ? &b : &a);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINE_LOOKUPS) - lookups, 0);

    pixel(&a, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "a: centre %d,%d,%d, want green", c[0], c[1], c[2]);
    pixel(&b, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "b: centre %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&a);
    mgl_target_destroy(&b);
}

// glVertexAttrib on an attribute with no array marked all state dirty, so the
// next draw rebuilt the pipeline descriptor to look its pipeline up.
GPU_TEST(perf, a_constant_attribute_value_skips_the_pipeline_lookup)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "layout(location = 1) in vec4 colour;\n"
        "out vec4 c;\n"
        "void main() { c = colour; gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "in vec4 c;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = c; }\n";
    MGLTestTarget t;
    char log[1024];
    unsigned char left[4], right[4];
    GLuint p, vao, vbo;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 1)) SKIP("no target");
    p = mgl_build_program(vs, fs, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glDisableVertexAttribArray(1);
    glVertexAttrib4f(1, 1, 0, 0, 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    GLuint lookups = stat(MGL_STAT_PIPELINE_LOOKUPS);

    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, W / 2, H);
    glVertexAttrib4f(1, 0, 1, 0, 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINE_LOOKUPS) - lookups, 0);

    pixel(&t, W / 4, H / 2, left);
    pixel(&t, 3 * W / 4, H / 2, right);
    CHECK_MSG(IS(left, 0, 1, 0), "left %d %d %d", left[0], left[1], left[2]);
    CHECK_MSG(IS(right, 1, 0, 0), "right %d %d %d", right[0], right[1], right[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(GL_SCISSOR_TEST);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Blend, colour mask, polygon offset and hint calls that store what is
// already there still marked the pipeline dirty, so the next draw looked it up.
GPU_TEST(perf, redundant_blend_and_mask_calls_skip_the_pipeline_lookup)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glBlendEquation(GL_FUNC_ADD);
    glBlendColor(0.25f, 0.5f, 0.75f, 1.0f);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glPolygonOffset(1.0f, 2.0f);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, W, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    GLuint lookups = stat(MGL_STAT_PIPELINE_LOOKUPS);

    for (int i = 0; i < 2; i++)
    {
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glBlendEquation(GL_FUNC_ADD);
        glBlendColor(0.25f, 0.5f, 0.75f, 1.0f);
        glPolygonOffset(1.0f, 2.0f);
        glHint(GL_LINE_SMOOTH_HINT, GL_DONT_CARE);
        glEnable(GL_SCISSOR_TEST);
    }
    glDrawArrays(GL_TRIANGLES, 0, 6);

    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINE_LOOKUPS) - lookups, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ZERO);
    glBlendColor(0, 0, 0, 0);
    glPolygonOffset(0, 0);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// glBindFramebuffer of the framebuffer already bound for drawing, or a bind
// for reading only, marked the framebuffer dirty, so the next draw looked its
// pipeline up again. The render pass has to stay the one already open.
GPU_TEST(perf, rebinding_the_bound_framebuffer_keeps_the_render_pass)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    GLuint passes = stat(MGL_STAT_RENDER_PASSES);
    GLuint lookups = stat(MGL_STAT_PIPELINE_LOOKUPS);

    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glViewport(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFlush();

    // the pass the first draw opened carries the second; the counter counts
    // passes as they begin
    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINE_LOOKUPS) - lookups, 0);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, t.fbo);
    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "first draw gave %d,%d,%d, want green", c[0], c[1], c[2]);
    pixel(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "second draw gave %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// glVertexAttribPointer with the arguments the attribute already has, and
// glEnableVertexAttribArray of an enabled array, rebound the vertex buffers and
// looked the pipeline up again.
GPU_TEST(perf, an_identical_attrib_pointer_skips_the_buffer_rebind)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    GLuint rebinds = stat(MGL_STAT_BUFFER_REBINDS);
    GLuint lookups = stat(MGL_STAT_PIPELINE_LOOKUPS);

    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    CHECK_EQ_UINT(stat(MGL_STAT_BUFFER_REBINDS) - rebinds, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINE_LOOKUPS) - lookups, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

#ifdef MGL_COMPAT_PROFILE
// The alpha test picks the fragment function's coverage variant, so toggling
// it changes the pipeline (it used to be a uniform alone). Once both states
// have been drawn, toggling between draws builds no pipeline, compiles no
// variant and does no lookup: the pipeline memo keeps the previous lookup
// as well as the last (reuseLastPipeline).
GPU_TEST(perf, an_alpha_test_toggle_reuses_what_it_built)
{
    const GLenum alpha_test = 0x0BC0;
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glEnable(alpha_test);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(alpha_test);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    GLuint lookups = stat(MGL_STAT_PIPELINE_LOOKUPS);
    GLuint built = stat(MGL_STAT_PIPELINES_BUILT);
    GLuint variants = stat(MGL_STAT_FN_VARIANT_COMPILES);
    GLuint swaps = stat(MGL_STAT_COVERAGE_SWAPS);

    for (int i = 0; i < 4; i++)
    {
        glEnable(alpha_test);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glDisable(alpha_test);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    // each toggle took the entry's other pipeline (swapCoverage)
    CHECK_EQ_UINT(stat(MGL_STAT_COVERAGE_SWAPS) - swaps, 8);

    // and with other state changed and changed back alongside, which sends
    // the draw the full way to the memo's last entry
    swaps = stat(MGL_STAT_COVERAGE_SWAPS);
    for (int i = 0; i < 4; i++)
    {
        glEnable(alpha_test);
        glEnable(GL_BLEND);
        glDisable(GL_BLEND);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glDisable(alpha_test);
        glEnable(GL_BLEND);
        glDisable(GL_BLEND);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    CHECK_EQ_UINT(stat(MGL_STAT_COVERAGE_SWAPS) - swaps, 8);
    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINES_BUILT) - built, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_FN_VARIANT_COMPILES) - variants, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINE_LOOKUPS) - lookups, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Many programs, each drawn with the alpha test off and then on: more
// programs than the pipeline memo has entries. The draw after the switch on
// takes the entry's pipeline with the coverage variant (swapCoverage), which
// the memo found again through _coverageTwins, so only the program switches
// look a pipeline up, as on a library where the alpha test was a uniform.
// The counted round has no clear or read between draws: either ends or
// replaces what the encoder has, and the draw after it goes the full way.
GPU_TEST(perf, the_alpha_test_switched_on_after_each_program_switch_looks_nothing_up)
{
    enum { N = 6 };
    const GLenum alpha_test = 0x0BC0;
    MGLTestTarget t;
    char log[1024], fs[512];
    GLuint p[N], vao, vbo;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    for (int i = 0; i < N; i++)
    {
        // a quarter alpha: the alpha test (GREATER 0.5) discards every fragment
        snprintf(fs, sizeof fs,
                 "#version 460 core\nlayout(location = 0) out vec4 frag;\n"
                 "void main() { frag = vec4(0.0, %d.0 / 8.0, 0.0, 0.25); }\n", i + 1);
        p[i] = mgl_build_program(VS, fs, log, sizeof log);
        CHECK_MSG(p[i], "%s", log);
    }
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glClearColor(0, 0, 0, 1);
    glAlphaFunc(GL_GREATER, 0.5f);

    bool kept = true, discarded = true;

    for (int round = 0; round < 2; round++)
        for (int i = 0; i < N; i++)
        {
            glUseProgram(p[i]);
            glDisable(alpha_test);
            glClear(GL_COLOR_BUFFER_BIT);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            pixel(&t, W / 2, H / 2, c);
            kept &= (c[1] + 16) / 32 == (unsigned)(i + 1) && c[0] == 0;
            glEnable(alpha_test);
            glClear(GL_COLOR_BUFFER_BIT);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            pixel(&t, W / 2, H / 2, c);
            discarded &= c[1] == 0;
        }

    GLuint lookups = stat(MGL_STAT_PIPELINE_LOOKUPS);
    GLuint built = stat(MGL_STAT_PIPELINES_BUILT);
    GLuint reuses = stat(MGL_STAT_PIPELINE_REUSES);

    for (int i = 0; i < N; i++)
    {
        glUseProgram(p[i]);
        glDisable(alpha_test);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glEnable(alpha_test);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    pixel(&t, W / 2, H / 2, c);
    // the last program's draw with the test off is what shows
    CHECK((c[1] + 16) / 32 == N);

    CHECK_MSG(kept, "a draw with the alpha test off lost its colour");
    CHECK_MSG(discarded, "a draw with the alpha test on was not discarded");
    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINES_BUILT) - built, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINE_LOOKUPS) - lookups, N);
    // the switch on goes straight to the entry's other pipeline, not through
    // the state path and the memo (reuseLastPipeline)
    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINE_REUSES) - reuses, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(alpha_test);
    glAlphaFunc(GL_ALWAYS, 0.0f);
    glUseProgram(0);
    for (int i = 0; i < N; i++)
        glDeleteProgram(p[i]);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A compatibility game switches the alpha test between draws that also move
// between vertex layouts and blending: eight pipelines in rotation, in four
// memo entries (the alpha test takes no entry of its own). Once each has
// been drawn, the rotation finds them in the pipeline memo with no lookup.
GPU_TEST(perf, four_memo_entries_in_rotation_need_no_lookup)
{
    static const float wide[] = {
        -1, -1, 0, 0,   1, -1, 0, 0,   1, 1, 0, 0,
        -1, -1, 0, 0,   1,  1, 0, 0,  -1, 1, 0, 0,
    };
    const GLenum alpha_test = 0x0BC0;
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao[2], vbo[2];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);

    // the same attribute from a tight and from a padded buffer: two layouts
    vao[0] = mgl_fullscreen_quad(&vbo[0]);
    glGenVertexArrays(1, &vao[1]);
    glBindVertexArray(vao[1]);
    glGenBuffers(1, &vbo[1]);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof wide, wide, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), NULL);

    mgl_target_bind(&t);
    glUseProgram(p);

    GLuint lookups = 0, built = 0;

    for (int round = 0; round < 4; round++)
    {
        if (round == 1)
        {
            lookups = stat(MGL_STAT_PIPELINE_LOOKUPS);
            built = stat(MGL_STAT_PIPELINES_BUILT);
        }
        for (int d = 0; d < 8; d++)
        {
            if (d & 1)
                glDisable(alpha_test);
            else
                glEnable(alpha_test);
            // ONE over ZERO: the same pixels, another pipeline
            if (d & 2)
                glEnable(GL_BLEND);
            else
                glDisable(GL_BLEND);
            glBindVertexArray(vao[d >> 2]);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
    }

    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINES_BUILT) - built, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_PIPELINE_LOOKUPS) - lookups, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(alpha_test);
    glDisable(GL_BLEND);
    glDeleteProgram(p);
    glDeleteVertexArrays(2, vao);
    glDeleteBuffers(2, vbo);
    mgl_target_destroy(&t);
}

static GLuint quadVAO(GLuint *vbo, float x0, float x1);

// Two vertex arrays with different layouts, one program, nothing else
// changed: each memo entry is its layout too (reuseLastPipeline compares it),
// or the second draws with the first's vertex descriptor. The padded array's
// fillers read as positions at the tight stride make every triangle flat.
GPU_TEST(perf, two_vertex_layouts_in_rotation_draw_their_own_geometry)
{
    // the right half; each position followed by two fillers at (-1, -1)
    static const float padded[] = {
        0, -1, -1, -1,   1, -1, -1, -1,   1, 1, -1, -1,
        0, -1, -1, -1,   1,  1, -1, -1,   0, 1, -1, -1,
    };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao[2], vbo[2];
    bool left = true, right = true;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);

    vao[0] = quadVAO(&vbo[0], -1, 0);
    glGenVertexArrays(1, &vao[1]);
    glBindVertexArray(vao[1]);
    glGenBuffers(1, &vbo[1]);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof padded, padded, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), NULL);

    mgl_target_bind(&t);
    glUseProgram(p);
    glClearColor(0, 0, 0, 1);

    for (int round = 0; round < 3; round++)
        for (int first = 0; first < 2; first++)
        {
            glClear(GL_COLOR_BUFFER_BIT);
            glBindVertexArray(vao[first]);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            glBindVertexArray(vao[!first]);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            pixel(&t, W / 4, H / 2, c);
            left &= IS(c, 0, 1, 0);
            pixel(&t, 3 * W / 4, H / 2, c);
            right &= IS(c, 0, 1, 0);
        }

    CHECK_MSG(left, "the tight array's quad is missing");
    CHECK_MSG(right, "the padded array's quad is missing");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(p);
    glDeleteVertexArrays(2, vao);
    glDeleteBuffers(2, vbo);
    mgl_target_destroy(&t);
}

static const char *FS_RED_OPAQUE =
    "#version 460 core\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = vec4(1.0, 0.0, 0.0, 1.0); }\n";

// Draws with the alpha test on or off (always passing) and returns the
// target's centre colour, red 1 / green 2 / other 0
static int memoDraw(const MGLTestTarget *t, bool alpha)
{
    unsigned char c[4];

    if (alpha)
        glEnable(0x0BC0);
    else
        glDisable(0x0BC0);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    pixel(t, W / 2, H / 2, c);
    return IS(c, 1, 0, 0) ? 1 : IS(c, 0, 1, 0) ? 2 : 0;
}

// The pipeline memo keeps earlier lookups too. A relink gives the program a
// new link serial, so none of its earlier entries can match: both states
// draw with the new executable.
GPU_TEST(perf, a_relink_leaves_no_earlier_memo_entry_in_use)
{
    MGLTestTarget t;
    GLuint p, vao, vbo, vs, fs;
    GLint ok = 0;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    // shaders kept attached, so the program can be relinked from new source
    p = glCreateProgram();
    vs = glCreateShader(GL_VERTEX_SHADER);
    fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(vs, 1, &VS, NULL);
    glCompileShader(vs);
    glShaderSource(fs, 1, &FS_RED_OPAQUE, NULL);
    glCompileShader(fs);
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_TRUE);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glAlphaFunc(GL_GREATER, 0.5f);

    CHECK_EQ_INT(memoDraw(&t, false), 1);
    CHECK_EQ_INT(memoDraw(&t, true), 1);

    // the same program, its fragment shader given green and relinked
    glShaderSource(fs, 1, &FS_GREEN, NULL);
    glCompileShader(fs);
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_TRUE);

    CHECK_EQ_INT(memoDraw(&t, false), 2);
    CHECK_EQ_INT(memoDraw(&t, true), 2);
    CHECK_EQ_INT(memoDraw(&t, false), 2);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(0x0BC0);
    glAlphaFunc(GL_ALWAYS, 0.0f);
    glUseProgram(0);
    glDeleteProgram(p);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A program deleted and another made in its place, likely with its name and
// its memory: the new one's link serial is new, so the old entries never
// match it.
GPU_TEST(perf, a_deleted_programs_memo_entries_do_not_serve_its_successor)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, q, vao, vbo;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_RED_OPAQUE, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glAlphaFunc(GL_GREATER, 0.5f);

    CHECK_EQ_INT(memoDraw(&t, false), 1);
    CHECK_EQ_INT(memoDraw(&t, true), 1);

    glUseProgram(0);
    glDeleteProgram(p);
    q = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(q);
    glUseProgram(q);

    CHECK_EQ_INT(memoDraw(&t, false), 2);
    CHECK_EQ_INT(memoDraw(&t, true), 2);
    CHECK_EQ_INT(memoDraw(&t, false), 2);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(0x0BC0);
    glAlphaFunc(GL_ALWAYS, 0.0f);
    glUseProgram(0);
    glDeleteProgram(q);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// An alpha compare set while the alpha test is off is not used, and draws
// with nothing else changed send no buffer slot and rebind no buffer list.
GPU_TEST(perf, an_alpha_func_with_the_test_off_sends_no_buffers)
{
    const GLenum alpha_test = 0x0BC0;
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, sets, rebinds;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glDisable(alpha_test);
    glAlphaFunc(GL_GREATER, 0.5f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    sets = stat(MGL_STAT_BUFFER_SETS);
    rebinds = stat(MGL_STAT_BUFFER_REBINDS);
    for (int i = 0; i < 20; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_BUFFER_SETS) - sets, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_BUFFER_REBINDS) - rebinds, 0);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "centre %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glAlphaFunc(GL_ALWAYS, 0.0f);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}
#endif

// A coherent persistent mapping, once written with glBufferSubData, stayed
// dirty forever, so every draw rebound the stage's whole buffer list.
GPU_TEST(perf, a_coherent_mapped_buffer_is_not_rebound_every_draw)
{
    static const float green[4] = { 0, 1, 0, 1 };
    const GLbitfield flags = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ubo;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_UBO, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferStorage(GL_UNIFORM_BUFFER, 4096, NULL, flags | GL_DYNAMIC_STORAGE_BIT);
    float *map = glMapBufferRange(GL_UNIFORM_BUFFER, 0, 4096, flags);
    CHECK(map != NULL);
    if (map) memcpy(map, green, sizeof green);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof green, green);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    GLuint rebinds = stat(MGL_STAT_BUFFER_REBINDS);

    for (int i = 0; i < 4; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);

    CHECK_EQ_UINT(stat(MGL_STAT_BUFFER_REBINDS) - rebinds, 0);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "centre %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ubo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A buffer whose Metal buffer was made by glMapBufferRange kept the address
// bit glBufferData set, and every draw re-sent the whole vertex stage.
GPU_TEST(perf, a_mapped_vertex_buffer_is_not_rebound_on_every_draw)
{
    static const float quad[12] = { -1,-1, 1,-1, 1,1,  -1,-1, 1,1, -1,1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, 64 * 1024, NULL, GL_STATIC_DRAW);
    float *map = glMapBufferRange(GL_ARRAY_BUFFER, 0, sizeof quad, GL_MAP_WRITE_BIT);
    CHECK(map != NULL);
    if (map) memcpy(map, quad, sizeof quad);
    glUnmapBuffer(GL_ARRAY_BUFFER);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), NULL);

    mgl_target_bind(&t);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    GLuint rebinds = stat(MGL_STAT_BUFFER_REBINDS);

    for (int i = 0; i < 20; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);

    CHECK_EQ_UINT(stat(MGL_STAT_BUFFER_REBINDS) - rebinds, 0);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "centre %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// The first indexed draw made the Metal buffer outside the vertex stage, and
// the element-array binder wrote a context bit into the buffer's own bits;
// either kept every later draw re-sending the vertex stage.
GPU_TEST(perf, a_buffer_first_used_for_indices_is_not_rebound_on_every_draw)
{
    static const float quad[8] = { -1,-1, 1,-1, 1,1, -1,1 };
    static const GLuint idx[6] = { 0, 1, 2, 0, 2, 3 };
    const GLsizeiptr ioff = 32 * 1024;
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, buf;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glBufferData(GL_ARRAY_BUFFER, 64 * 1024, NULL, GL_STATIC_DRAW);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof quad, quad);
    glBufferSubData(GL_ARRAY_BUFFER, ioff, sizeof idx, idx);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, buf);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), NULL);

    mgl_target_bind(&t);
    glUseProgram(p);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, (const void *)ioff);

    GLuint rebinds = stat(MGL_STAT_BUFFER_REBINDS);

    for (int i = 0; i < 20; i++)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, (const void *)ioff);

    CHECK_EQ_UINT(stat(MGL_STAT_BUFFER_REBINDS) - rebinds, 0);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "centre %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &buf);
    mgl_target_destroy(&t);
}

// The base game orphans a VBO and an IBO for every sprite batch. Each orphan
// used to free the Metal buffer and make a new one; pooled storage makes none
// once the ring has turned over.
GPU_TEST(perf, orphaning_a_streamed_buffer_reuses_metal_storage)
{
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
    static const float corner[4][2] = { { -1, -1 }, { 1, -1 }, { 1, 1 }, { -1, 1 } };
    static const GLushort quad[6] = { 0, 1, 2, 0, 2, 3 };
    // the last batch's colour in each frame: red, green, blue, ...
    static const float colours[3][4] = { { 1, 0, 0, 1 }, { 0, 1, 0, 1 }, { 0, 0, 1, 1 } };
    const GLbitfield access = GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_RANGE_BIT | GL_MAP_UNSYNCHRONIZED_BIT;
    const GLsizeiptr bytes = 20 * 1024;
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo[4], ibo[4];
    GLuint made = 0;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS_COL, FS_COL, log, sizeof log);
    CHECK_MSG(p != 0, "program: %s", log);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(4, vbo);
    glGenBuffers(4, ibo);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);

    mgl_target_bind(&t);
    glUseProgram(p);

    for (int frame = 0; frame < 8; frame++)
    {
        const float *rgba = colours[frame % 3];

        if (frame == 4)
            made = stat(MGL_STAT_BUFFERS_MADE);

        for (int b = 0; b < 4; b++)
        {
            glBindBuffer(GL_ARRAY_BUFFER, vbo[b]);
            glBufferData(GL_ARRAY_BUFFER, bytes, NULL, GL_STREAM_DRAW);
            float *v = glMapBufferRange(GL_ARRAY_BUFFER, 0, 4 * 6 * sizeof(float), access);
            CHECK(v != NULL);
            if (v)
                for (int i = 0; i < 4; i++)
                {
                    v[i * 6 + 0] = corner[i][0];
                    v[i * 6 + 1] = corner[i][1];
                    memcpy(&v[i * 6 + 2], b == 3 ? rgba : colours[(frame + 1) % 3], 4 * sizeof(float));
                }
            glUnmapBuffer(GL_ARRAY_BUFFER);

            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo[b]);
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, bytes, NULL, GL_STREAM_DRAW);
            GLushort *ix = glMapBufferRange(GL_ELEMENT_ARRAY_BUFFER, 0, sizeof quad, access);
            CHECK(ix != NULL);
            if (ix)
                memcpy(ix, quad, sizeof quad);
            glUnmapBuffer(GL_ELEMENT_ARRAY_BUFFER);

            glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (const void *)0);
            glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (const void *)(2 * sizeof(float)));
            glDrawRangeElements(GL_TRIANGLES, 0, 3, 6, GL_UNSIGNED_SHORT, NULL);
        }

        glFinish();

        pixel(&t, W / 2, H / 2, c);
        CHECK_MSG(c[0] / 128 == (int)rgba[0] && c[1] / 128 == (int)rgba[1] && c[2] / 128 == (int)rgba[2],
                  "frame %d: %d,%d,%d, want %g,%g,%g", frame, c[0], c[1], c[2], rgba[0], rgba[1], rgba[2]);
    }

    CHECK_EQ_UINT(stat(MGL_STAT_BUFFERS_MADE) - made, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(4, vbo);
    glDeleteBuffers(4, ibo);
    mgl_target_destroy(&t);
}

/* ---------- 6. primitive restart ---------- */

// With primitive restart on, every GL_TRIANGLES element draw was expanded on
// the CPU, though only a list that holds the restart index needs it.
GPU_TEST(perf, a_triangle_list_without_restart_indices_is_not_expanded)
{
    static const GLushort plain[6] = { 0, 1, 2, 0, 2, 3 };
    static const GLushort restart[7] = { 0, 1, 2, 0xFFFF, 0, 2, 3 };
    static const float corners[8] = { -1, -1, 1, -1, 1, 1, -1, 1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ebo[2];
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof corners, corners, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glGenBuffers(2, ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo[1]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof restart, restart, GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo[0]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof plain, plain, GL_STATIC_DRAW);

    mgl_target_bind(&t);
    glUseProgram(p);
    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    GLuint expanded = stat(MGL_STAT_CPU_EXPANSIONS);

    for (int i = 0; i < 3; i++)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);

    CHECK_EQ_UINT(stat(MGL_STAT_CPU_EXPANSIONS) - expanded, 0);
    pixel(&t, W / 4, 3 * H / 4, c);
    CHECK_MSG(IS(c, 0, 1, 0), "plain list %d,%d,%d, want green", c[0], c[1], c[2]);

    // a list with the restart index in it still draws both triangles
    glClear(GL_COLOR_BUFFER_BIT);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo[1]);
    glDrawElements(GL_TRIANGLES, 7, GL_UNSIGNED_SHORT, 0);
    pixel(&t, W / 4, 3 * H / 4, c);
    CHECK_MSG(IS(c, 0, 1, 0), "upper-left %d,%d,%d, want green", c[0], c[1], c[2]);
    pixel(&t, 3 * W / 4, H / 4, c);
    CHECK_MSG(IS(c, 0, 1, 0), "lower-right %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(2, ebo);
    mgl_target_destroy(&t);
}

/* ---------- vertex attribute conversion ---------- */

// An attribute Metal cannot read, like GL_INT read as float, was converted
// from the whole buffer on every draw. It is now converted once per change.
GPU_TEST(perf, a_converted_attribute_is_converted_once_per_change)
{
    static const char *VS_INT =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos * 0.25, 0.0, 1.0); }\n";
    static const GLint full[12] = { -4, -4, 4, -4, 4, 4, -4, -4, 4, 4, -4, 4 };
    static const GLint half[12] = { -2, -2, 2, -2, 2, 2, -2, -2, 2, 2, -2, 2 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS_INT, FS_GREEN, log, sizeof log);
    CHECK(p);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof full, full, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_INT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);

    mgl_target_bind(&t);
    glUseProgram(p);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    GLuint conversions = stat(MGL_STAT_ATTRIB_CONVERSIONS);

    for (int i = 0; i < 4; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);

    CHECK_EQ_UINT(stat(MGL_STAT_ATTRIB_CONVERSIONS) - conversions, 1);
    pixel(&t, 1, 1, c);
    CHECK_MSG(IS(c, 0, 1, 0), "corner %d,%d,%d, want green", c[0], c[1], c[2]);

    // new contents are converted again
    glClear(GL_COLOR_BUFFER_BIT);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof half, half);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    pixel(&t, 1, 1, c);
    CHECK_MSG(IS(c, 0, 0, 0), "corner %d,%d,%d, want black after shrinking", c[0], c[1], c[2]);
    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "centre %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Normalised GL_INT_2_10_10_10_REV, how SuperTuxKart sends its normals, was
// converted on the CPU though Metal reads it as it is.
GPU_TEST(perf, normalised_signed_10_10_10_2_needs_no_conversion)
{
    static const char *VS_PACKED =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "layout(location = 1) in vec4 n;\n"
        "out vec4 colour;\n"
        "void main() { colour = n * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *FS_COLOUR =
        "#version 460 core\n"
        "in vec4 colour;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(colour.xyz, 1.0); }\n";
    static const float corners[12] = { -1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1 };
    // x = 1, y = -1, z = 0, w = 1
    const GLuint packed = (511u) | ((GLuint)(-511 & 0x3FF) << 10) | (0u << 20) | (1u << 30);
    GLuint normals[6];
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo[2];
    unsigned char c[4];

    for (int i = 0; i < 6; i++)
        normals[i] = packed;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS_PACKED, FS_COLOUR, log, sizeof log);
    CHECK(p);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(2, vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof corners, corners, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof normals, normals, GL_STATIC_DRAW);
    glVertexAttribPointer(1, 4, GL_INT_2_10_10_10_REV, GL_TRUE, 0, 0);
    glEnableVertexAttribArray(1);

    mgl_target_bind(&t);
    glUseProgram(p);

    GLuint conversions = stat(MGL_STAT_ATTRIB_CONVERSIONS);

    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_ATTRIB_CONVERSIONS) - conversions, 0);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(c[0] > 250 && c[1] < 5 && c[2] > 120 && c[2] < 135, "colour %d,%d,%d, want 255,0,128",
              c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(2, vbo);
    mgl_target_destroy(&t);
}

// An upload does not wait for the GPU. With a slow draw sent ahead of each
// upload, a wait at the upload or at the draw that makes the Metal texture
// would find that draw still running, and counts in MGL_STAT_GPU_WAITS. It
// was a timing (queueing under half the GPU's time), which a busy machine
// failed with nothing wrong.
GPU_TEST(perf, texture_uploads_do_not_wait_for_the_gpu)
{
    static const char *FS_SLOW =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() {\n"
        "    float v = gl_FragCoord.x;\n"
        "    for (int i = 0; i < 3000; i++) v = sin(v) + 0.5;\n"
        "    frag = vec4(0.0, 1.0, 0.0, v * 1e-9);\n"
        "}\n";
    enum { N = 20 };
    GLuint tex[N], px[16];
    MGLTestTarget t;
    char log[1024];
    GLuint slow, p, vao, vbo, waits;
    unsigned char c[4];

    for (int i = 0; i < 16; i++)
        px[i] = 0xff00ff00u;

    if (!mgl_target_create(&t, 256, 256, GL_RGBA8, 0)) SKIP("no target");
    slow = mgl_build_program(VS, FS_SLOW, log, sizeof log);
    p = mgl_build_program(VS, FS_TEX, log, sizeof log);
    CHECK(slow && p);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glGenTextures(N, tex);
    // build both pipelines before the timing starts
    glUseProgram(slow);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();

    waits = stat(MGL_STAT_GPU_WAITS);
    for (int i = 0; i < N; i++)
    {
        glUseProgram(slow);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glFlush();

        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glUseProgram(p);
        // the draw makes the Metal texture and sends it
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    waits = stat(MGL_STAT_GPU_WAITS) - waits;
    glFinish();

    CHECK_MSG(waits == 0, "queueing %d uploads behind slow draws waited for the GPU %u times, want 0", N, waits);

    pixel(&t, 128, 128, c);
    CHECK_MSG(IS(c, 0, 1, 0), "the last texture drew %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(slow);
    glDeleteProgram(p);
    glDeleteTextures(N, tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Leaving a framebuffer after at least 64 draws (MGL_COMMIT_WORK_BUDGET)
// sends the work to the GPU, so it gets on with it while the application
// builds the next one: the bind commits once, and does not wait. It was a
// timing (glFinish after a sleep of 1.5 times the work's GPU time), which a
// GPU shared with other work failed with nothing wrong.
GPU_TEST(perf, leaving_a_framebuffer_sends_its_work)
{
    static const char *FS_SLOW =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() {\n"
        "    float v = gl_FragCoord.x;\n"
        "    for (int i = 0; i < 1000; i++) v = sin(v) + 0.5;\n"
        "    frag = vec4(0.0, 1.0, 0.0, v * 1e-9);\n"
        "}\n";
    MGLTestTarget a, b;
    char log[1024];
    GLuint p, vao, vbo, commits, waits;

    if (!mgl_target_create(&a, 256, 256, GL_RGBA8, 0) || !mgl_target_create(&b, 16, 16, GL_RGBA8, 0))
        SKIP("no target");
    p = mgl_build_program(VS, FS_SLOW, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    glBindVertexArray(vao);
    glUseProgram(p);
    mgl_target_bind(&a);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();

    // more draws than the 64 a framebuffer switch waits for before it sends
    // them, then another framebuffer
    for (int i = 0; i < 100; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    commits = stat(MGL_STAT_COMMITS);
    waits = stat(MGL_STAT_GPU_WAITS);
    mgl_target_bind(&b);
    commits = stat(MGL_STAT_COMMITS) - commits;
    waits = stat(MGL_STAT_GPU_WAITS) - waits;
    glFinish();

    CHECK_MSG(commits == 1, "leaving a framebuffer after 100 draws sent %u command buffers, want 1", commits);
    CHECK_MSG(waits == 0, "leaving a framebuffer after 100 draws waited for the GPU %u times, want 0", waits);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&a);
    mgl_target_destroy(&b);
}

// A frame of many passes queues several command buffers; queueing them does
// not wait for the GPU. Counted: a wait on a command buffer still running
// counts in MGL_STAT_GPU_WAITS, and the slow draws keep the ones sent running.
// It was a timing (queueing under 15% of the GPU's time), which a busy machine
// failed with nothing wrong.
GPU_TEST(perf, many_passes_queue_without_waiting)
{
    static const char *FS_SLOW =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() {\n"
        "    float v = gl_FragCoord.x;\n"
        "    for (int i = 0; i < 1500; i++) v = sin(v) + 0.5;\n"
        "    frag = vec4(0.0, 1.0, 0.0, v * 1e-9);\n"
        "}\n";
    // more than the 64 command buffers Metal used to allow in flight
    enum { PASSES = 90 };
    MGLTestTarget a, b;
    char log[1024];
    GLuint p, vao, vbo, commits, waits;

    if (!mgl_target_create(&a, 128, 128, GL_RGBA8, 0) || !mgl_target_create(&b, 128, 128, GL_RGBA8, 0))
        SKIP("no target");
    p = mgl_build_program(VS, FS_SLOW, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    glBindVertexArray(vao);
    glUseProgram(p);
    mgl_target_bind(&a);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();

    commits = stat(MGL_STAT_COMMITS);
    waits = stat(MGL_STAT_GPU_WAITS);
    for (int i = 0; i < PASSES; i++)
    {
        mgl_target_bind(i & 1 ? &b : &a);
        for (int d = 0; d < 16; d++)
            glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    commits = stat(MGL_STAT_COMMITS) - commits;
    waits = stat(MGL_STAT_GPU_WAITS) - waits;
    glFinish();

    // 1,440 draws, a commit at the first switch after each 64: about 22
    CHECK_MSG(commits >= 2, "%d passes queued %u command buffers, want several", PASSES, commits);
    CHECK_MSG(waits == 0, "queueing %d passes waited for the GPU %u times, want 0", PASSES, waits);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&a);
    mgl_target_destroy(&b);
}

// Minecraft 26 copies from a mapped staging buffer into a uniform buffer the
// last draw still reads, every frame. The copy writes fresh storage (a
// rename) rather than waiting for the draw: no GPU wait in the loop. It was a
// timing (200 copies and draws in under 100 ms), which a busy machine could
// fail with nothing wrong.
GPU_TEST(perf, copies_into_a_busy_buffer_stay_fast)
{
    enum { N = 200, SIZE = 256 * 1024 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, buf[2], waits;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_UBO, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);

    glGenBuffers(2, buf);
    glBindBuffer(GL_COPY_READ_BUFFER, buf[0]);
    glBufferStorage(GL_COPY_READ_BUFFER, SIZE, NULL,
                    GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT | GL_CLIENT_STORAGE_BIT);
    float *staging = glMapBufferRange(GL_COPY_READ_BUFFER, 0, SIZE,
                                      GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
    CHECK(staging);
    glBindBuffer(GL_UNIFORM_BUFFER, buf[1]);
    glBufferStorage(GL_UNIFORM_BUFFER, SIZE, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, buf[1]);

    waits = stat(MGL_STAT_GPU_WAITS);
    for (int i = 0; i < N; i++)
    {
        float g = i == N - 1 ? 1.0f : 0.0f;
        float colour[4] = { 1.0f - g, g, 0.0f, 1.0f };

        memcpy(staging + (i % 64) * 4, colour, sizeof colour);
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_UNIFORM_BUFFER, (i % 64) * 16, 0, 16);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    waits = stat(MGL_STAT_GPU_WAITS) - waits;
    glFinish();

    CHECK_MSG(waits == 0, "%d copies into a buffer the last draw reads waited for the GPU %u times, want 0", N, waits);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "the last copy drew %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUnmapBuffer(GL_COPY_READ_BUFFER);
    glDeleteBuffers(2, buf);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- command buffers: commits, fences, clears ---------- */

// glFlush sends what was recorded once; a second flush with nothing new
// recorded sends nothing
GPU_TEST(perf, a_flush_after_drawing_commits_once)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, c0;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glFinish();

    c0 = stat(MGL_STAT_COMMITS);
    for (int i = 0; i < 5; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    glFlush();
    CHECK_EQ_UINT(stat(MGL_STAT_COMMITS) - c0, 1);

    glFlush();
    CHECK_EQ_UINT(stat(MGL_STAT_COMMITS) - c0, 1);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "drew %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Leaving a framebuffer after a few draws keeps the work in the command buffer
// being recorded; the next glFlush sends it all at once
GPU_TEST(perf, leaving_a_framebuffer_after_a_few_draws_does_not_commit)
{
    MGLTestTarget a, b;
    char log[1024];
    GLuint p, vao, vbo, c0;
    unsigned char c[4];

    if (!mgl_target_create(&a, W, H, GL_RGBA8, 0) || !mgl_target_create(&b, W, H, GL_RGBA8, 0))
        SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    glBindVertexArray(vao);
    glUseProgram(p);
    mgl_target_bind(&a);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    mgl_target_bind(&b);
    glClear(GL_COLOR_BUFFER_BIT);
    glFinish();

    // 60 draws, fewer than the 64 a switch waits for
    c0 = stat(MGL_STAT_COMMITS);
    for (int i = 0; i < 12; i++)
    {
        mgl_target_bind(i & 1 ? &b : &a);
        for (int d = 0; d < 5; d++)
            glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    CHECK_EQ_UINT(stat(MGL_STAT_COMMITS) - c0, 0);

    glFlush();
    CHECK_EQ_UINT(stat(MGL_STAT_COMMITS) - c0, 1);

    pixel(&a, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "a drew %d,%d,%d, want green", c[0], c[1], c[2]);
    pixel(&b, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "b drew %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&a);
    mgl_target_destroy(&b);
}

// A frame of 600 draws over 30 passes goes to the GPU in a few command
// buffers, sent at framebuffer switches once 64 draws have built up
GPU_TEST(perf, a_frame_of_many_draws_commits_a_few_times)
{
    MGLTestTarget a, b;
    char log[1024];
    GLuint p, vao, vbo, c0, commits;
    unsigned char c[4];

    if (!mgl_target_create(&a, W, H, GL_RGBA8, 0) || !mgl_target_create(&b, W, H, GL_RGBA8, 0))
        SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    glBindVertexArray(vao);
    glUseProgram(p);
    mgl_target_bind(&a);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    mgl_target_bind(&b);
    glClear(GL_COLOR_BUFFER_BIT);
    glFinish();

    c0 = stat(MGL_STAT_COMMITS);
    for (int i = 0; i < 30; i++)
    {
        mgl_target_bind(i & 1 ? &b : &a);
        for (int d = 0; d < 20; d++)
            glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    // with a budget of 64 it is 7: the binds before passes 4, 8, ..., 28
    commits = stat(MGL_STAT_COMMITS) - c0;
    CHECK_MSG(commits >= 5 && commits <= 9, "%u commits for 30 passes of 20 draws, want 5 to 9", commits);

    glFinish();
    pixel(&a, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "a drew %d,%d,%d, want green", c[0], c[1], c[2]);
    pixel(&b, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "b drew %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&a);
    mgl_target_destroy(&b);
}

// Binding another framebuffer and straight back, with nothing drawn on the
// other, keeps the open pass and sends nothing
GPU_TEST(perf, binding_away_and_back_without_drawing_keeps_the_pass)
{
    MGLTestTarget a, b;
    char log[1024];
    GLuint p, vao, vbo, passes, c0;
    unsigned char c[4];

    if (!mgl_target_create(&a, W, H, GL_RGBA8, 0) || !mgl_target_create(&b, W, H, GL_RGBA8, 0))
        SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    glBindVertexArray(vao);
    glUseProgram(p);
    mgl_target_bind(&a);
    glFinish();

    passes = stat(MGL_STAT_RENDER_PASSES);
    c0 = stat(MGL_STAT_COMMITS);
    for (int i = 0; i < 5; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    mgl_target_bind(&b);
    mgl_target_bind(&a);
    for (int i = 0; i < 5; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 1);
    CHECK_EQ_UINT(stat(MGL_STAT_COMMITS) - c0, 0);

    pixel(&a, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "a drew %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&a);
    mgl_target_destroy(&b);
}

// A fence rides on the command buffer: it neither ends the pass nor sends it
GPU_TEST(perf, a_fence_keeps_the_render_pass)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, passes, c0;
    GLsync s;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glFinish();

    passes = stat(MGL_STAT_RENDER_PASSES);
    c0 = stat(MGL_STAT_COMMITS);
    for (int i = 0; i < 5; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    CHECK(s != NULL);
    for (int i = 0; i < 5; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 1);
    CHECK_EQ_UINT(stat(MGL_STAT_COMMITS) - c0, 0);

    glFlush();
    CHECK_EQ_UINT(stat(MGL_STAT_COMMITS) - c0, 1);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "drew %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteSync(s);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A fence made with no pass open (a readback into a PBO has just ended it)
// sends the command buffer at once, so the readback starts on the GPU now
GPU_TEST(perf, a_fence_after_a_readback_sends_the_command_buffer)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, pbo, c0;
    GLsync s;
    GLenum w;
    unsigned char *px;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_PACK_BUFFER, 4, NULL, GL_STREAM_READ);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glFinish();

    c0 = stat(MGL_STAT_COMMITS);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glReadPixels(W / 2, H / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_COMMITS) - c0, 0);
    s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    CHECK(s != NULL);
    CHECK_EQ_UINT(stat(MGL_STAT_COMMITS) - c0, 1);

    // already sent: waiting sends nothing more
    w = glClientWaitSync(s, 0, 1000000000ull);
    CHECK_MSG(w == GL_ALREADY_SIGNALED || w == GL_CONDITION_SATISFIED, "the fence did not go off: 0x%x", w);
    CHECK_EQ_UINT(stat(MGL_STAT_COMMITS) - c0, 1);

    px = glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, 4, GL_MAP_READ_BIT);
    CHECK(px != NULL);
    if (px)
        CHECK_MSG(IS(px, 0, 1, 0), "read %d,%d,%d, want green", px[0], px[1], px[2]);
    glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteSync(s);
    glDeleteBuffers(1, &pbo);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Polling an unsent fence sends it once; later polls send nothing
GPU_TEST(perf, polling_a_fence_flushes_at_most_once)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, c0;
    GLsync s;
    GLenum w = GL_TIMEOUT_EXPIRED;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glFinish();

    c0 = stat(MGL_STAT_COMMITS);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    CHECK(s != NULL);
    for (int i = 0; i < 20000 && w == GL_TIMEOUT_EXPIRED; i++)
    {
        w = glClientWaitSync(s, 0, 0);
        if (w == GL_TIMEOUT_EXPIRED)
            usleep(200);
    }
    CHECK_MSG(w == GL_ALREADY_SIGNALED || w == GL_CONDITION_SATISFIED, "the fence did not go off: 0x%x", w);
    CHECK_EQ_UINT(stat(MGL_STAT_COMMITS) - c0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteSync(s);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Polling a fence already sent neither ends the open pass nor sends anything
GPU_TEST(perf, polling_a_sent_fence_leaves_the_pass_alone)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, passes, c0;
    GLsync s;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);

    glDrawArrays(GL_TRIANGLES, 0, 6);
    s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    CHECK(s != NULL);
    glFlush();
    for (int i = 0; i < 3; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);

    passes = stat(MGL_STAT_RENDER_PASSES);
    c0 = stat(MGL_STAT_COMMITS);
    for (int i = 0; i < 10; i++)
    {
        glClientWaitSync(s, 0, 0);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_COMMITS) - c0, 0);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "drew %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteSync(s);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Clears of every kind between draws are drawn into the open pass
GPU_TEST(perf, a_scissored_clear_between_draws_keeps_the_pass)
{
    static const GLfloat blue[4] = { 0, 0, 1, 1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, passes, clears;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 1)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    glBindVertexArray(vao);
    glUseProgram(p);
    glFinish();

    passes = stat(MGL_STAT_RENDER_PASSES);
    clears = stat(MGL_STAT_CLEAR_PASSES);
    mgl_target_bind(&t);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    for (int i = 0; i < 5; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, W / 2, H);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_FALSE);
    glClear(GL_COLOR_BUFFER_BIT);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glClearBufferfv(GL_COLOR, 0, blue);
    glClear(GL_DEPTH_BUFFER_BIT);
    glViewport(0, 0, W / 2, H);
    for (int i = 0; i < 5; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    glViewport(0, 0, W, H);
    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 1);
    CHECK_EQ_UINT(stat(MGL_STAT_CLEAR_PASSES) - clears, 0);

    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "drawn half %d,%d,%d, want green", c[0], c[1], c[2]);
    pixel(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 0, 1), "cleared half %d,%d,%d, want blue", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A clear that has to open a pass leaves it open for the draws after it
GPU_TEST(perf, a_clear_on_a_framebuffer_with_no_pass_starts_the_draws_pass)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, passes, clears;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    glBindVertexArray(vao);
    glUseProgram(p);
    // drawn on once before, then no pass open on it
    mgl_target_bind(&t);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();

    passes = stat(MGL_STAT_RENDER_PASSES);
    clears = stat(MGL_STAT_CLEAR_PASSES);
    mgl_target_bind(&t);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, W / 2, H);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    glViewport(W / 2, 0, W / 2, H);
    for (int i = 0; i < 5; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    glViewport(0, 0, W, H);
    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 1);
    CHECK_EQ_UINT(stat(MGL_STAT_CLEAR_PASSES) - clears, 1);

    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 0, 1), "cleared half %d,%d,%d, want blue", c[0], c[1], c[2]);
    pixel(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "drawn half %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A staged buffer write (a GPU copy) between a glClear and the draw after it
// leaves the clear to the draw's pass
GPU_TEST(perf, a_clear_before_a_buffer_upload_joins_the_next_pass)
{
    static const char *FS_TB =
        "#version 460 core\n"
        "uniform samplerBuffer tb;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = texelFetch(tb, 1024); }\n";
    enum { SIZE = 64 * 1024 };
    MGLTestTarget a, b;
    char log[1024];
    GLuint p, vao, vbo, buf, tbo, passes, clears, staged;
    unsigned char *init = calloc(1, SIZE), green[4096], c[4];

    if (!mgl_target_create(&a, W, H, GL_RGBA8, 0) || !mgl_target_create(&b, W, H, GL_RGBA8, 0))
        SKIP("no target");
    p = mgl_build_program(VS, FS_TB, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);
    for (int i = 0; i < 4096; i += 4)
    {
        green[i] = 0; green[i + 1] = 255; green[i + 2] = 0; green[i + 3] = 255;
    }

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, SIZE, init, GL_DYNAMIC_DRAW);
    glGenTextures(1, &tbo);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, tbo);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA8, buf);
    glBindVertexArray(vao);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "tb"), 0);

    // the buffer on the GPU, and a draw reading it still pending
    mgl_target_bind(&a);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();
    glDrawArrays(GL_TRIANGLES, 0, 6);
    mgl_target_bind(&b);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    mgl_target_bind(&a);

    passes = stat(MGL_STAT_RENDER_PASSES);
    clears = stat(MGL_STAT_CLEAR_PASSES);
    staged = stat(MGL_STAT_STAGED_BUFFER_WRITES);
    glClear(GL_COLOR_BUFFER_BIT);
    glBufferSubData(GL_TEXTURE_BUFFER, 4096, 4096, green);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_STAGED_BUFFER_WRITES) - staged, 1);
    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 1);
    CHECK_EQ_UINT(stat(MGL_STAT_CLEAR_PASSES) - clears, 0);

    pixel(&a, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "drew %d,%d,%d, want the written green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    free(init);
    glClearColor(0, 0, 0, 0);
    glDeleteTextures(1, &tbo);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&a);
    mgl_target_destroy(&b);
}

// An upload into a texture no waiting clear is for leaves the clear to the
// next draw's pass
GPU_TEST(perf, a_clear_before_an_unrelated_texture_upload_joins_the_next_pass)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 };
    MGLTestTarget a, b;
    char log[1024];
    GLuint p, tp, vao, vbo, tex, passes, clears;
    unsigned char px[16], c[4];

    if (!mgl_target_create(&a, W, H, GL_RGBA8, 0) || !mgl_target_create(&b, W, H, GL_RGBA8, 0))
        SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    tp = mgl_build_program(VS, FS_TEX, log, sizeof log);
    CHECK(p && tp);
    vao = mgl_fullscreen_quad(&vbo);
    tex = solidTexture(red);
    glBindVertexArray(vao);

    // a draw sampling the texture, still pending
    mgl_target_bind(&b);
    glUseProgram(tp);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    mgl_target_bind(&a);
    glUseProgram(p);
    passes = stat(MGL_STAT_RENDER_PASSES);
    clears = stat(MGL_STAT_CLEAR_PASSES);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    for (int i = 0; i < 4; i++)
    {
        px[i * 4] = 0; px[i * 4 + 1] = 0; px[i * 4 + 2] = 255; px[i * 4 + 3] = 255;
    }
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glViewport(0, 0, W, H);
    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 1);
    CHECK_EQ_UINT(stat(MGL_STAT_CLEAR_PASSES) - clears, 0);

    pixel(&a, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "drawn half %d,%d,%d, want green", c[0], c[1], c[2]);
    pixel(&a, 3 * W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 0, 1), "cleared half %d,%d,%d, want blue", c[0], c[1], c[2]);
    pixel(&b, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "b drew %d,%d,%d before the upload, want red", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    glDeleteTextures(1, &tex);
    glDeleteProgram(p);
    glDeleteProgram(tp);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&a);
    mgl_target_destroy(&b);
}

/* ---------- incremental buffer binding ---------- */

static const char *FS_COLOUR =
    "#version 460 core\n"
    "uniform vec4 colour;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = colour; }\n";

// Draws with nothing changed between them send no buffer slot at all.
GPU_TEST(perf, same_state_draws_send_no_buffers)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, sets;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_COLOUR, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glUniform4f(glGetUniformLocation(p, "colour"), 0, 1, 0, 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    sets = stat(MGL_STAT_BUFFER_SETS);
    for (int i = 0; i < 20; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_BUFFER_SETS) - sets, 0);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "centre %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A uniform written between draws re-sends its own slot and nothing else.
GPU_TEST(perf, a_uniform_change_sends_only_its_slot)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, sets;
    GLint loc;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_COLOUR, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    loc = glGetUniformLocation(p, "colour");

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glUniform4f(loc, 1, 1, 1, 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    sets = stat(MGL_STAT_BUFFER_SETS);
    for (int i = 0; i < 10; i++)
    {
        glUniform4f(loc, (float)(i & 1), 0, (i == 9) ? 1.0f : 0.0f, 1);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    CHECK_EQ_UINT(stat(MGL_STAT_BUFFER_SETS) - sets, 10);

    // the last colour, (1, 0, 1)
    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 1), "centre %d,%d,%d, want magenta", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A new range on the bound uniform buffer moves only the slot's offset.
GPU_TEST(perf, a_ubo_range_moved_on_one_buffer_sends_only_the_offset)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ubo, sets, offsets;
    GLint align = 0;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_UBO, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &align);
    if (align < 16) align = 16;

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, 64 * 1024, NULL, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof red, red);
    glBufferSubData(GL_UNIFORM_BUFFER, align, sizeof green, green);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, 0, align);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    sets = stat(MGL_STAT_BUFFER_SETS);
    offsets = stat(MGL_STAT_BUFFER_OFFSET_SETS);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, align, align);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_BUFFER_OFFSET_SETS) - offsets, 1);
    CHECK_EQ_UINT(stat(MGL_STAT_BUFFER_SETS) - sets, 1);

    pixel(&t, W / 2, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "centre %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ubo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

static GLuint quadVAO(GLuint *vbo, float x0, float x1)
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

// Another vertex array with the same program re-sends its vertex buffer only.
GPU_TEST(perf, a_vao_switch_with_one_program_sends_only_its_vertex_buffers)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, a, b, va, vb, sets;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    a = quadVAO(&va, -1, 0);
    b = quadVAO(&vb, 0, 1);

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(p);
    glBindVertexArray(a);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindVertexArray(b);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindVertexArray(a);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    sets = stat(MGL_STAT_BUFFER_SETS);
    glBindVertexArray(b);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_BUFFER_SETS) - sets, 1);

    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "left %d,%d,%d, want green", c[0], c[1], c[2]);
    pixel(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "right %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &a);
    glDeleteVertexArrays(1, &b);
    glDeleteBuffers(1, &va);
    glDeleteBuffers(1, &vb);
    mgl_target_destroy(&t);
}

// A stage with more plain uniforms than it gives slots to reads them through
// a table. Changing one copies that one into the command buffer's uniform
// arena and re-sends the table; no new scratch buffer per draw.
GPU_TEST(perf, a_plain_uniform_table_change_takes_one_arena_chunk)
{
    enum { N = 17 };
    char fs[4096], log[2048] = "";
    size_t at = 0;
    MGLTestTarget t;
    GLuint p, vao, vbo, chunks, sets;
    GLint loc[N];
    float val[N];
    unsigned char c[4];

    at += (size_t)snprintf(fs + at, sizeof fs - at, "#version 460 core\nlayout(location = 0) out vec4 frag;\n");
    for (int i = 0; i < N; i++)
        at += (size_t)snprintf(fs + at, sizeof fs - at, "uniform float u%d;\n", i);
    at += (size_t)snprintf(fs + at, sizeof fs - at, "void main() {\n    float s = 0.0;\n");
    for (int i = 0; i < N; i++)
        at += (size_t)snprintf(fs + at, sizeof fs - at, "    s += u%d;\n", i);
    at += (size_t)snprintf(fs + at, sizeof fs - at, "    frag = vec4(s / %d.0, 0.0, 0.0, 1.0);\n}\n", N);

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, fs, log, sizeof log);
    CHECK_MSG(p != 0, "did not build: %s", log);
    if (!p) { mgl_target_destroy(&t); return; }
    vao = mgl_fullscreen_quad(&vbo);

    glUseProgram(p);
    for (int i = 0; i < N; i++)
    {
        char name[8];

        snprintf(name, sizeof name, "u%d", i);
        loc[i] = glGetUniformLocation(p, name);
        // a value the loop below never writes, so every write there is a change
        val[i] = 0.9f;
        glUniform1f(loc[i], val[i]);
    }

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();
    // a new command buffer and encoder: every slot is sent once here
    glDrawArrays(GL_TRIANGLES, 0, 6);

    chunks = stat(MGL_STAT_UNIFORM_CHUNKS);
    sets = stat(MGL_STAT_BUFFER_SETS);
    for (int k = 0; k < 50; k++)
    {
        val[k % N] = (float)(k % 5) * 0.25f;
        glUniform1f(loc[k % N], val[k % N]);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    CHECK_EQ_UINT(stat(MGL_STAT_UNIFORM_CHUNKS) - chunks, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_BUFFER_SETS) - sets, 50);

    {
        float sum = 0;
        int want;

        for (int i = 0; i < N; i++)
            sum += val[i];
        want = (int)(sum / N * 255.0f + 0.5f);
        pixel(&t, W / 2, H / 2, c);
        CHECK_MSG(abs((int)c[0] - want) <= 2, "red %d, want %d", c[0], want);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Switching vertex arrays under one program re-maps only the attributes;
// another program re-maps everything.
GPU_TEST(perf, a_vao_switch_does_not_remap_uniforms)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, q, a, b, va, vb, remaps;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_COLOUR, log, sizeof log);
    q = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p && q);
    a = quadVAO(&va, -1, 0);
    b = quadVAO(&vb, 0, 1);

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(p);
    glUniform4f(glGetUniformLocation(p, "colour"), 1, 0, 0, 1);
    glBindVertexArray(a);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindVertexArray(b);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    remaps = stat(MGL_STAT_UNIFORM_REMAPS);
    glBindVertexArray(a);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindVertexArray(b);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindVertexArray(a);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_UNIFORM_REMAPS) - remaps, 0);

    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "left %d,%d,%d, want red", c[0], c[1], c[2]);
    pixel(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "right %d,%d,%d, want red", c[0], c[1], c[2]);

    remaps = stat(MGL_STAT_UNIFORM_REMAPS);
    glUseProgram(q);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(stat(MGL_STAT_UNIFORM_REMAPS) - remaps, 1);
    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "left %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteProgram(q);
    glDeleteVertexArrays(1, &a);
    glDeleteVertexArrays(1, &b);
    glDeleteBuffers(1, &va);
    glDeleteBuffers(1, &vb);
    mgl_target_destroy(&t);
}

// Rewriting all of a buffer the GPU still reads swaps its Metal storage; the
// stage maps hold the GL buffer, so nothing is re-mapped and only the one slot
// is sent again.
GPU_TEST(perf, a_busy_buffer_rewrite_rebinds_one_slot_and_remaps_nothing)
{
    enum { SIZE = 64 * 1024 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ubo, remaps, sets;
    float *data = calloc(SIZE / sizeof(float), sizeof(float));
    unsigned char c[4];

    if (!data) SKIP("no memory");
    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) { free(data); SKIP("no target"); }
    p = mgl_build_program(VS, FS_UBO, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);

    data[0] = 1; data[3] = 1;
    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, SIZE, data, GL_DYNAMIC_DRAW);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, 0, 16);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);
    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    remaps = stat(MGL_STAT_UNIFORM_REMAPS);
    sets = stat(MGL_STAT_BUFFER_SETS);
    data[0] = 0; data[1] = 1;
    glBufferSubData(GL_UNIFORM_BUFFER, 0, SIZE, data);
    glViewport(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glViewport(0, 0, W, H);
    CHECK_EQ_UINT(stat(MGL_STAT_UNIFORM_REMAPS) - remaps, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_BUFFER_SETS) - sets, 1);

    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "first draw %d,%d,%d, want red", c[0], c[1], c[2]);
    pixel(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "second draw %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    free(data);
    glDeleteProgram(p);
    glDeleteBuffers(1, &ubo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- glCopyBufferSubData out of a pending staged write ---------- */

// A copy whose CPU path would wait (its source has a staged write pending)
// is done by a GPU blit in command order instead.

// src: a 1 MiB uniform buffer, red at 256, bound at [256, 272) for FS_UBO,
// with exact busy ranges. Needs the program, vertex array and target bound.
static GLuint copySource(void)
{
    static const float red[4] = { 1, 0, 0, 1 };
    GLuint src;

    glGenBuffers(1, &src);
    glBindBuffer(GL_UNIFORM_BUFFER, src);
    glBufferStorage(GL_UNIFORM_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof red, red);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, src, 256, 16);
    primeTracking(GL_UNIFORM_BUFFER);
    return src;
}

// a draw reads [at, at + 16) of src, then size bytes of data are written there
static void stageInto(GLuint src, GLintptr at, const void *data, GLsizeiptr size)
{
    GLuint staged = stat(MGL_STAT_STAGED_BUFFER_WRITES);

    glBindBufferRange(GL_UNIFORM_BUFFER, 0, src, at, 16);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindBuffer(GL_UNIFORM_BUFFER, src);
    glBufferSubData(GL_UNIFORM_BUFFER, at, size, data);
    CHECK_MSG(stat(MGL_STAT_STAGED_BUFFER_WRITES) - staged == 1, "the write at %d was not staged", (int)at);
}

GPU_TEST(perf, copies_out_of_staged_writes_do_not_wait)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, src, dst, waits;
    unsigned char pattern[256], got[2048];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_UBO, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);

    src = copySource();
    glGenBuffers(1, &dst);
    glBindBuffer(GL_COPY_WRITE_BUFFER, dst);
    glBufferData(GL_COPY_WRITE_BUFFER, 64 * 1024, NULL, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_COPY_READ_BUFFER, src);

    waits = stat(MGL_STAT_GPU_WAITS);
    for (int i = 0; i < 8; i++)
    {
        memset(pattern, 0x11 * (i + 1), sizeof pattern);
        stageInto(src, 256 + i * 4096, pattern, sizeof pattern);

        if (i & 1)
            glCopyNamedBufferSubData(src, dst, 256 + i * 4096, i * 256, 256);
        else
            glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 256 + i * 4096, i * 256, 256);
    }
    CHECK_EQ_UINT(stat(MGL_STAT_GPU_WAITS) - waits, 0);

    // the read sends the copies and waits for them, but counts the wait only if
    // they are still running when it looks (a descheduled thread can miss them):
    // a bound, and the bytes below show it waited
    waits = stat(MGL_STAT_GPU_WAITS);
    glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof got, got);
    CHECK_MSG(stat(MGL_STAT_GPU_WAITS) - waits <= 1, "the read waited %u times, want at most 1",
              stat(MGL_STAT_GPU_WAITS) - waits);
    for (int i = 0; i < 8; i++)
    {
        int bad = 0;

        for (int k = 0; k < 256; k++)
            bad += got[i * 256 + k] != (unsigned char)(0x11 * (i + 1));
        CHECK_MSG(bad == 0, "block %d has %d wrong bytes (first 0x%02x)", i, bad, got[i * 256]);
    }

    waits = stat(MGL_STAT_GPU_WAITS);
    glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof got, got);
    CHECK_EQ_UINT(stat(MGL_STAT_GPU_WAITS) - waits, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteBuffers(1, &dst);
    glDeleteBuffers(1, &src);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(perf, a_draw_before_a_gpu_copy_still_reads_the_old_destination)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, src, dst, waits, passes, commits;
    unsigned char *zeros = calloc(1, 64 * 1024), c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_UBO, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);

    // the source's green is still a pending staged write
    src = copySource();
    stageInto(src, 256, green, sizeof green);

    glGenBuffers(1, &dst);
    glBindBuffer(GL_UNIFORM_BUFFER, dst);
    glBufferData(GL_UNIFORM_BUFFER, 64 * 1024, zeros, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof red, red);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, dst, 0, 16);
    glBindBuffer(GL_COPY_READ_BUFFER, src);
    glBindBuffer(GL_COPY_WRITE_BUFFER, dst);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    waits = stat(MGL_STAT_GPU_WAITS);
    passes = stat(MGL_STAT_RENDER_PASSES);
    commits = stat(MGL_STAT_COMMITS);

    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 256, 0, 16);
    glViewport(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    CHECK_EQ_UINT(stat(MGL_STAT_GPU_WAITS) - waits, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_RENDER_PASSES) - passes, 2);
    CHECK_EQ_UINT(stat(MGL_STAT_COMMITS) - commits, 0);

    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 1, 0, 0), "the draw before the copy gave %d,%d,%d, want red", c[0], c[1], c[2]);
    pixel(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "the draw after the copy gave %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    free(zeros);
    glViewport(0, 0, W, H);
    glDeleteBuffers(1, &dst);
    glDeleteBuffers(1, &src);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(perf, a_clear_before_a_gpu_copy_joins_the_next_pass)
{
    static const float green[4] = { 0, 1, 0, 1 };
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, src, dst, waits, clears;
    unsigned char c[4];

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_UBO, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(p);

    src = copySource();
    stageInto(src, 256, green, sizeof green);

    glGenBuffers(1, &dst);
    glBindBuffer(GL_COPY_WRITE_BUFFER, dst);
    glBufferData(GL_COPY_WRITE_BUFFER, 64 * 1024, NULL, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_COPY_READ_BUFFER, src);

    waits = stat(MGL_STAT_GPU_WAITS);
    clears = stat(MGL_STAT_CLEAR_PASSES);

    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 256, 0, 16);
    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    CHECK_EQ_UINT(stat(MGL_STAT_GPU_WAITS) - waits, 0);
    CHECK_EQ_UINT(stat(MGL_STAT_CLEAR_PASSES) - clears, 0);

    pixel(&t, W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 1, 0), "the draw gave %d,%d,%d, want green", c[0], c[1], c[2]);
    pixel(&t, 3 * W / 4, H / 2, c);
    CHECK_MSG(IS(c, 0, 0, 1), "outside the draw %d,%d,%d, want the cleared blue", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    glViewport(0, 0, W, H);
    glDeleteBuffers(1, &dst);
    glDeleteBuffers(1, &src);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- GPU time ---------- */

static const char *FS_SLOW =
    "#version 460 core\n"
    "uniform int iters;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main()\n"
    "{\n"
    "    float a = gl_FragCoord.x * 0.001;\n"
    "    for (int i = 0; i < iters; i++)\n"
    "        a = fract(sin(a * 1.37 + gl_FragCoord.y * 0.01 + float(i)) * 43758.5);\n"
    "    frag = vec4(a, 0.0, 0.0, 1.0);\n"
    "}\n";

// MGL_STAT_GPU_UNION_NS adds up the GPU time of every command buffer
// committed, overlaps counted once; after glFinish the read sees all of them.
// It did not exist: MGLget left the value untouched, so the large fill read 0.
GPU_TEST(perf, gpu_time_grows_with_the_work_drawn)
{
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, uni0, uni;
    uint64_t w0, w1;

    if (!mgl_target_create(&t, 2048, 2048, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_SLOW, log, sizeof log);
    CHECK_MSG(p, "did not build: %s", log);
    if (!p)
    {
        mgl_target_destroy(&t);
        return;
    }
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glViewport(0, 0, 2048, 2048);
    glBindVertexArray(vao);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "iters"), 64);
    glFinish();

    // nothing sent: nothing counted, and after glFinish the read has nothing
    // to wait for (a buffer counted as owed that never runs made every read
    // wait two seconds)
    w0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uni0 = stat(MGL_STAT_GPU_UNION_NS);
    w1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    CHECK_MSG(w1 - w0 < 200000000ull, "reading GPU time after glFinish took %llu ms",
              (unsigned long long)((w1 - w0) / 1000000));
    glFinish();
    CHECK_EQ_UINT(stat(MGL_STAT_GPU_UNION_NS) - uni0, 0);

    // 8 full-target passes of 64 iterations at 2048x2048: 2.1 billion
    // iterations, several milliseconds on an M1; 1 ms is far below it
    uni0 = stat(MGL_STAT_GPU_UNION_NS);
    w0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    for (int i = 0; i < 8; i++)
    {
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glFlush();      // one command buffer each, so the union has several to join
    }
    glFinish();
    w1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    uni = stat(MGL_STAT_GPU_UNION_NS) - uni0;

    CHECK_MSG(uni >= 1000000, "8 large fills took %u ns of GPU time, want at least 1 ms", uni);
    // a read with work still running waits for it, and counts as a GPU wait
    // (it was not counted: a 55 ms wait showed as none). The fills can all be
    // done before the read if this thread is descheduled after sending them, so
    // a round that counts nothing is tried again, up to 4 rounds
    {
        GLuint counted = 0;

        for (int round = 0; round < 4 && counted == 0; round++)
        {
            GLuint waits0 = stat(MGL_STAT_GPU_WAITS);

            for (int i = 0; i < 4; i++)
            {
                glDrawArrays(GL_TRIANGLES, 0, 6);
                glFlush();
            }
            (void) stat(MGL_STAT_GPU_UNION_NS);
            counted = stat(MGL_STAT_GPU_WAITS) - waits0;
            glFinish();
        }
        CHECK_MSG(counted >= 1, "reading GPU time with 4 large fills running was no GPU wait in 4 rounds");
    }

    // the removed sum's slot stays, reading 0, so the values after it keep
    // their published numbers (the header checks those at compile time)
    {
        GLuint reserved = 12345;

        MGLget(NULL, MGL_STAT_RESERVED_0, &reserved);
        CHECK_EQ_UINT(reserved, 0);
    }
    // the GPU ran inside the span from the first draw to glFinish's return
    CHECK_MSG(uni <= w1 - w0, "union %u ns is more than the %llu ns wall span",
              uni, (unsigned long long)(w1 - w0));
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- pass labels, the pass log and frame capture ---------- */

// The flags are read once per process, so these run in a child with the
// environment set. The path is made from the parent's pid, which the child
// reads back from its environment.
static const char *const *childEnv(const char *fmt0, const char *fmt1, const char *fmt2)
{
    static char a[512], b[512], c[512];
    static const char *env[4];
    const char *tmp = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp/";
    int n = 0;

    snprintf(a, sizeof a, fmt0, tmp, (int)getpid());
    env[n++] = a;
    if (fmt1)
    {
        snprintf(b, sizeof b, fmt1, tmp, (int)getpid());
        env[n++] = b;
    }
    if (fmt2)
    {
        snprintf(c, sizeof c, fmt2, tmp, (int)getpid());
        env[n++] = c;
    }
    env[n] = NULL;
    return env;
}

// MGL_DEBUG_PASSES=<file> writes one line per render pass as it ends: the
// pass's label (framebuffer, size, load/store per attachment, draws, and the
// draws that swapped between the plain and coverage pipelines of their memo
// entry) and the attachments' formats. There was no such log; render
// encoders were all labelled "GL Render Encoder".
GPU_TEST(perf, the_pass_log_describes_each_pass)
{
    MGLTestTarget t, t2, t3;
    char log[1024], want[128], want3[128], line[1024];
    GLuint p, vao, vbo;
    const char *path;
    FILE *f;
    int found = 0, framed = 0, found3 = 0;

    if (!mgl_run_in_child("perf.the_pass_log_describes_each_pass",
                          childEnv("MGL_DEBUG_PASSES=%smgl-passes-%d.txt", NULL, NULL)))
        return;

    path = getenv("MGL_DEBUG_PASSES");
    if (!mgl_target_create(&t, 16, 8, GL_RGBA8, 1)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glViewport(0, 0, 16, 8);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glBindVertexArray(vao);
    glUseProgram(p);
    for (int i = 0; i < 3; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    want3[0] = 0;
#ifdef MGL_COMPAT_PROFILE
    // the alpha test switched on and off: once both pipelines are built (on
    // t2), each switch in t3's pass takes the entry's other one
    if (mgl_target_create(&t2, 16, 8, GL_RGBA8, 1) && mgl_target_create(&t3, 16, 8, GL_RGBA8, 1))
    {
        mgl_target_bind(&t2);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        for (int i = 0; i < 2; i++)
        {
            glEnable(0x0BC0);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            glDisable(0x0BC0);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
        mgl_target_bind(&t3);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        for (int i = 0; i < 2; i++)
        {
            glEnable(0x0BC0);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            glDisable(0x0BC0);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
        snprintf(want3, sizeof want3, "MGL pass fbo%u 16x8 c[C/S] z[C/S] s[C/S] n4 v4 |", t3.fbo);
        glFinish();
        mgl_target_destroy(&t2);
        mgl_target_destroy(&t3);
    }
#else
    (void)t2; (void)t3;
#endif
    glFinish();
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    MGLswapBuffers(NULL);

    // cleared colour, depth and stencil, all stored, three draws, none of
    // which swapped
    snprintf(want, sizeof want, "MGL pass fbo%u 16x8 c[C/S] z[C/S] s[C/S] n3 v0 |", t.fbo);
    f = fopen(path, "r");
    CHECK_MSG(f != NULL, "no pass log at %s", path);
    while (f && fgets(line, sizeof line, f))
    {
        // after the pass, the swap marks the end of the frame
        if (found && !strncmp(line, "MGL frame 1 presented ctx ", 26))
            framed = 1;
        if (strstr(line, want))
        {
            found = 1;
            CHECK_MSG(strstr(line, " c0=RGBA8") != NULL, "no colour format in: %s", line);
            CHECK_MSG(strstr(line, " z=D32FS8 s=same") != NULL, "no depth-stencil format in: %s", line);
        }
        if (want3[0] && strstr(line, want3))
            found3 = 1;
    }
    if (f)
        fclose(f);
    CHECK_MSG(found, "no line \"%s\" in %s", want, path);
    CHECK_MSG(framed, "no \"MGL frame 1 presented ctx ...\" after the pass in %s", path);
    CHECK_MSG(!want3[0] || found3, "no line \"%s\" in %s", want3, path);
    unlink(path);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A child's variables override the same ones inherited from the parent: the
// parent's came first, getenv returned them, and a suite run with
// MGL_GPU_TIME_REPORT set sent the child's report to the suite's file.
GPU_TEST(perf, a_child_tests_variables_override_inherited_ones)
{
    static const char *const env[] = { "MGL_CHILD_ENV_PROBE=child", NULL };
    const char *v;

    if (!getenv("MGL_IN_CHILD"))
        setenv("MGL_CHILD_ENV_PROBE", "parent", 1);
    if (!mgl_run_in_child("perf.a_child_tests_variables_override_inherited_ones", env))
    {
        unsetenv("MGL_CHILD_ENV_PROBE");
        return;
    }
    v = getenv("MGL_CHILD_ENV_PROBE");
    CHECK_MSG(v && !strcmp(v, "child"), "the child sees MGL_CHILD_ENV_PROBE=%s", v ? v : "(unset)");
}

// glDeleteFramebuffers frees a framebuffer without ending the pass drawing
// into it, so the pass ends later; its log line read the freed framebuffer's
// name (a fault under Guard Malloc, a wrong name without it). Run under
// Guard Malloc with the log on.
GPU_TEST(perf, the_pass_log_names_a_framebuffer_deleted_with_its_pass_open)
{
    char log[1024], want[64], line[1024];
    GLuint p, vao, vbo, tex, fbo, others[64];
    const char *path;
    FILE *f;
    int found = 0;

    if (!mgl_run_in_child("perf.the_pass_log_names_a_framebuffer_deleted_with_its_pass_open",
                          childEnv("MGL_DEBUG_PASSES=%smgl-passes-del-%d.txt",
                                   "DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib", NULL)))
        return;

    path = getenv("MGL_DEBUG_PASSES");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glViewport(0, 0, 16, 16);
    glBindVertexArray(vao);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    // the pass is still open; its framebuffer goes, and new ones take the memory
    glDeleteFramebuffers(1, &fbo);
    glGenFramebuffers(64, others);
    for (int i = 0; i < 64; i++)
        glBindFramebuffer(GL_FRAMEBUFFER, others[i]);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glFinish();

    snprintf(want, sizeof want, "MGL pass fbo%u 16x16 ", fbo);
    f = fopen(path, "r");
    CHECK_MSG(f != NULL, "no pass log at %s", path);
    while (f && fgets(line, sizeof line, f))
        found |= strstr(line, want) != NULL;
    if (f)
        fclose(f);
    CHECK_MSG(found, "no line \"%s\" in %s", want, path);
    unlink(path);

    glDeleteFramebuffers(64, others);
    glDeleteTextures(1, &tex);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
}

// MGL_CAPTURE_FRAME says on stderr what became of the capture when it was
// not written normally: it was silent for a bad N, a run that ended before
// swap N, and an exit during the capture (a truncated file). The child's
// stderr goes to a file the parent reads after the child has exited.
static void captureChild(const char *test, const char *frame, int swaps, const char *want)
{
    char out[600], line[1024];
    const char *tmp = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp/";
    FILE *f;
    int found = 0;

    // named from the parent's pid, which the child knows only from its
    // MGL_CAPTURE_FILE
    if (getenv("MGL_IN_CHILD"))
        snprintf(out, sizeof out, "%s.stderr", getenv("MGL_CAPTURE_FILE") ? getenv("MGL_CAPTURE_FILE") : "");
    else
        snprintf(out, sizeof out, "%smgl-capture-msg-%d.gputrace.stderr", tmp, (int)getpid());
    if (getenv("MGL_IN_CHILD"))
    {
        MGLTestTarget t;

        if (!freopen(out, "w", stderr) || !mgl_target_create(&t, 16, 16, GL_RGBA8, 0))
            return;
        for (int i = 0; i < swaps; i++)
        {
            mgl_target_bind(&t);
            glClear(GL_COLOR_BUFFER_BIT);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            MGLswapBuffers(NULL);
        }
        glFinish();
        return;     // the exit says the rest
    }
    unlink(out);
    {
        const char *const *env = childEnv("MGL_CAPTURE_FILE=%smgl-capture-msg-%d.gputrace", "MTL_CAPTURE_ENABLED=1", frame);

        mgl_run_in_child(test, env);
    }
    f = fopen(out, "r");
    while (f && fgets(line, sizeof line, f))
        found |= strstr(line, want) != NULL;
    if (f)
        fclose(f);
    CHECK_MSG(found, "the child's stderr in %s does not say \"%s\"", out, want);
    unlink(out);
    snprintf(line, sizeof line, "rm -rf '%smgl-capture-msg-%d.gputrace'", tmp, (int)getpid());
    if (system(line) != 0)
        fprintf(stderr, "could not remove the capture\n");
}

GPU_TEST(perf, capture_frame_0_says_it_wants_1_or_more)
{
    captureChild("perf.capture_frame_0_says_it_wants_1_or_more", "MGL_CAPTURE_FRAME=0", 2,
                 "want a swap number of 1 or more");
}

GPU_TEST(perf, capture_frame_never_reached_says_so_at_exit)
{
    captureChild("perf.capture_frame_never_reached_says_so_at_exit", "MGL_CAPTURE_FRAME=5", 2,
                 "the process ended after 2 swaps; no capture");
}

GPU_TEST(perf, an_exit_during_a_capture_says_so)
{
    captureChild("perf.an_exit_during_a_capture_says_so", "MGL_CAPTURE_FRAME=2", 2,
                 "the process ended during the capture of frame 3");
}

// MGL_CAPTURE_FRAME=1 writes a .gputrace of the frame between swap 1 and
// swap 2, given MTL_CAPTURE_ENABLED=1. The capture code was commented out.
GPU_TEST(perf, capture_frame_writes_a_gpu_trace)
{
    MGLTestTarget t;
    const char *path;
    char rm[1100];

    if (!mgl_run_in_child("perf.capture_frame_writes_a_gpu_trace",
                          childEnv("MGL_CAPTURE_FILE=%smgl-capture-%d.gputrace", "MTL_CAPTURE_ENABLED=1",
                                   "MGL_CAPTURE_FRAME=1")))
        return;

    path = getenv("MGL_CAPTURE_FILE");
    if (!mgl_target_create(&t, 16, 16, GL_RGBA8, 0)) SKIP("no target");
    for (int frame = 0; frame < 3; frame++)
    {
        mgl_target_bind(&t);
        glClearColor(0, frame & 1, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        MGLswapBuffers(NULL);
    }
    glFinish();

    CHECK_MSG(access(path, F_OK) == 0, "no capture at %s", path);
    snprintf(rm, sizeof rm, "rm -rf '%s'", path);
    if (system(rm) != 0)
        fprintf(stderr, "could not remove %s\n", path);
    mgl_target_destroy(&t);
}

// MGL_GPU_TIME_REPORT=<file> appends one line of 64-bit totals at exit;
// MGL_GPU_TIME_REPORT_AFTER opens the window again at the first present that
// long after the first. Everything is over the window from that present to
// the last one. The first version let the union run past the last present,
// so a program that drew after its last present reported more GPU time than
// wall time (IDKEngine: gpu_union_ns 112% of wall_ns).
static unsigned long long reportField(const char *line, const char *key)
{
    const char *p = strstr(line, key);

    return p ? strtoull(p + strlen(key), NULL, 10) : ~0ull;
}

// the report line in <path> written by the child, or "" if not exactly one
static void readReport(const char *path, char *line, size_t size)
{
    char buf[1024];
    FILE *f = fopen(path, "r");
    int found = 0;

    line[0] = 0;
    while (f && fgets(buf, sizeof buf, f))
        if (!strncmp(buf, "moogl-gpu-time ", 15))
        {
            found++;
            snprintf(line, size, "%s", buf);
        }
    if (f)
        fclose(f);
    if (found != 1)
        line[0] = 0;
    unlink(path);
}

GPU_TEST(perf, the_gpu_time_report_is_written_at_exit)
{
    char path[600], line[1024], log[1024];
    const char *tmp = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp/";
    unsigned long long window, uni, after;

    snprintf(path, sizeof path, "%smgl-gputime-%d.txt", tmp, (int)getpid());
    if (!getenv("MGL_IN_CHILD"))
        unlink(path);
    if (mgl_run_in_child("perf.the_gpu_time_report_is_written_at_exit",
                         childEnv("MGL_GPU_TIME_REPORT=%smgl-gputime-%d.txt",
                                  "MGL_GPU_TIME_REPORT_AFTER=0.2", NULL)))
    {
        MGLTestTarget t;
        GLuint p, vao, vbo;

        if (!mgl_target_create(&t, 2048, 2048, GL_RGBA8, 0)) SKIP("no target");
        p = mgl_build_program(VS, FS_SLOW, log, sizeof log);
        CHECK_MSG(p, "did not build: %s", log);
        vao = mgl_fullscreen_quad(&vbo);
        glBindVertexArray(vao);
        glUseProgram(p);
        glUniform1i(glGetUniformLocation(p, "iters"), 64);
        // two frames of start-up, then a pause past the 0.2 s: the third
        // present opens the window again, and four frames follow it, each
        // finished on the GPU before its present
        for (int frame = 0; frame < 7; frame++)
        {
            if (frame == 2)
            {
                glFinish();
                usleep(300000);
            }
            mgl_target_bind(&t);
            glViewport(0, 0, 2048, 2048);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            if (frame > 2)
                glFinish();
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            MGLswapBuffers(NULL);
        }
        // as IDKEngine did: more GPU work after the last present, not
        // finished before exit; the report waits for it but leaves it out
        mgl_target_bind(&t);
        for (int i = 0; i < 4; i++)
        {
            glDrawArrays(GL_TRIANGLES, 0, 6);
            glFlush();
        }
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        return;
    }

    readReport(path, line, sizeof line);
    CHECK_MSG(line[0], "no single report line in %s", path);
    if (!line[0])
        return;
    window = reportField(line, " window_ns=");
    uni = reportField(line, " gpu_union_ns=");
    after = reportField(line, " gpu_after_window_ns=");
    CHECK_MSG(reportField(line, " presents=") == 4, "want the 4 presents after the reset: %s", line);
    CHECK_MSG(reportField(line, " frames=") == 4, "one context: frames are its presents: %s", line);
    CHECK_MSG(reportField(line, " contexts=") == 1, "%s", line);
    CHECK_MSG(reportField(line, " wall_ns=") == window, "wall_ns is the window: %s", line);
    CHECK_MSG(window > 0 && window < 250000000ull, "the pause before the reset is not left out: %s", line);
    CHECK_MSG(uni <= window, "GPU union more than the window it covers: %s", line);
    CHECK_MSG(uni <= reportField(line, " wall_ns="), "GPU union more than wall_ns: %s", line);
    // each frame's draw is a full 2048x2048 slow fill, finished before its present
    CHECK_MSG(uni >= 400000, "4 large fills inside the window: %s", line);
    CHECK_MSG(after >= 200000, "4 large fills after the last present: %s", line);
    CHECK_MSG(reportField(line, " command_buffers=") >= 8, "%s", line);
}

// The report keeps recent GPU intervals as at most 1,024 disjoint spans.
// When the set filled, the oldest span was cut at the latest present so far
// and the rest of it dropped, so 1,500 separate buffers between two presents
// lost about a third of their time (the review: 62% of 2,700). The child
// writes the renderer's own union for those buffers (MGL_STAT_GPU_UNION_NS,
// exact for one context) to <report>.stat; the report must hold all of it,
// inside the window with a present after them, after the window without.
// The union is written unclamped, so "union <= window" can fail.
static void reportSpanChild(const char *test, int final_present)
{
    MGLTestTarget t;
    GLuint p, vao, vbo, g0, g1;
    char log[1024], statpath[700];
    FILE *f;

    if (!mgl_target_create(&t, 256, 256, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_SLOW, log, sizeof log);
    CHECK_MSG(p, "did not build: %s", log);
    vao = mgl_fullscreen_quad(&vbo);
    glBindVertexArray(vao);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "iters"), 16);
    for (int i = 0; i < 2; i++)
    {
        mgl_target_bind(&t);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        MGLswapBuffers(NULL);
    }
    glFinish();
    g0 = stat(MGL_STAT_GPU_UNION_NS);
    mgl_target_bind(&t);
    for (int i = 0; i < 1500; i++)
    {
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glFinish();         // an idle gap: each buffer is its own span
    }
    g1 = stat(MGL_STAT_GPU_UNION_NS);
    if (final_present)
    {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        MGLswapBuffers(NULL);
        glFinish();
    }
    snprintf(statpath, sizeof statpath, "%s.stat", getenv("MGL_GPU_TIME_REPORT"));
    f = fopen(statpath, "w");
    if (f)
    {
        fprintf(f, "%u\n", (unsigned)(g1 - g0));
        fclose(f);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    (void)test;
}

static void reportSpanCheck(const char *path, int final_present)
{
    char line[1024], statpath[700];
    unsigned long long uni, window, after, want = 0;
    FILE *f;

    snprintf(statpath, sizeof statpath, "%s.stat", path);
    f = fopen(statpath, "r");
    if (f)
    {
        if (fscanf(f, "%llu", &want) != 1)
            want = 0;
        fclose(f);
    }
    unlink(statpath);
    readReport(path, line, sizeof line);
    CHECK_MSG(line[0], "no single report line in %s", path);
    CHECK_MSG(want > 1000000, "the child's 1,500 buffers took %llu ns of GPU time, want over 1 ms", want);
    if (!line[0] || !want)
        return;
    uni = reportField(line, " gpu_union_ns=");
    window = reportField(line, " window_ns=");
    after = reportField(line, " gpu_after_window_ns=");
    CHECK_MSG(uni <= window, "GPU union more than the window it covers: %s", line);
    if (final_present)
        CHECK_MSG(uni >= want - want / 50, "the union holds %llu ns of the %llu ns drawn inside the window: %s",
                  uni, want, line);
    else
        CHECK_MSG(after >= want - want / 50, "after the window: %llu ns of the %llu ns drawn after the last present: %s",
                  after, want, line);
}

GPU_TEST(perf, the_gpu_time_report_keeps_time_past_its_span_limit)
{
    char path[600];
    const char *tmp = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp/";

    for (int final_present = 1; final_present >= 0; final_present--)
    {
        snprintf(path, sizeof path, "%smgl-gputime3-%d.txt", tmp, (int)getpid());
        if (!getenv("MGL_IN_CHILD"))
            unlink(path);
        if (mgl_run_in_child("perf.the_gpu_time_report_keeps_time_past_its_span_limit",
                             childEnv("MGL_GPU_TIME_REPORT=%smgl-gputime3-%d.txt",
                                      final_present ? "MGL_SPAN_TEST_PRESENT=1" : "MGL_SPAN_TEST_PRESENT=0", NULL)))
        {
            const char *v = getenv("MGL_SPAN_TEST_PRESENT");

            reportSpanChild("perf.the_gpu_time_report_keeps_time_past_its_span_limit", v && *v == '1');
            return;
        }
        reportSpanCheck(path, final_present);
    }
}

// Several contexts: the presents of all of them are counted together, so no
// per-frame figure is given (two contexts swapping three times each read as
// frames=5 at double the frame rate before).
GPU_TEST(perf, the_gpu_time_report_counts_presents_not_frames_with_two_contexts)
{
    char path[600], line[1024];
    const char *tmp = getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp/";

    snprintf(path, sizeof path, "%smgl-gputime2-%d.txt", tmp, (int)getpid());
    if (!getenv("MGL_IN_CHILD"))
        unlink(path);
    if (mgl_run_in_child("perf.the_gpu_time_report_counts_presents_not_frames_with_two_contexts",
                         childEnv("MGL_GPU_TIME_REPORT=%smgl-gputime2-%d.txt", NULL, NULL)))
    {
        GLMContext a = MGLgetCurrentContext();
        GLMContext b = createGLMContextShared(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, GL_DEPTH_COMPONENT,
                                              GL_FLOAT, GL_STENCIL_INDEX8, GL_UNSIGNED_BYTE, NULL);

        if (!b) SKIP("no second context");
        MGLsetCurrentContext(b);
        CppCreateMGLRendererHeadless(b);
        for (int i = 0; i < 3; i++)
        {
            MGLsetCurrentContext(a);
            glClear(GL_COLOR_BUFFER_BIT);
            MGLswapBuffers(a);
            MGLsetCurrentContext(b);
            glClear(GL_COLOR_BUFFER_BIT);
            MGLswapBuffers(b);
        }
        glFinish();
        MGLsetCurrentContext(a);
        glFinish();
        return;
    }

    readReport(path, line, sizeof line);
    CHECK_MSG(line[0], "no single report line in %s", path);
    if (!line[0])
        return;
    CHECK_MSG(reportField(line, " presents=") == 5, "6 presents, the first opening the window: %s", line);
    CHECK_MSG(reportField(line, " contexts=") == 2, "%s", line);
    CHECK_MSG(strstr(line, " frames=") == NULL && strstr(line, " fps=") == NULL &&
              strstr(line, " gpu_ms_per_frame=") == NULL, "per-frame figures with two contexts: %s", line);
    CHECK_MSG(reportField(line, " gpu_union_ns=") <= reportField(line, " window_ns="), "%s", line);
}

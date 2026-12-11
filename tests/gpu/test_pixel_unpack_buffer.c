/*
 * test_pixel_unpack_buffer.c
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
 * Texture uploads sourced from GL_PIXEL_UNPACK_BUFFER, where the "pixels"
 * argument is a byte offset into the buffer rather than a pointer. The
 * offset used to be applied twice on the way through glTexImage2D, and it
 * was never checked against the size of the buffer.
 */

#include <stdlib.h>
#include <string.h>
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

#define TW 4
#define TH 4
#define TEXELS (TW * TH)

// a recognisable ramp, one byte apart per channel
static void fill_ramp(unsigned char *p, int texels, int seed)
{
    for (int i = 0; i < texels; i++) {
        p[i * 4 + 0] = (unsigned char)(seed + i * 4 + 0);
        p[i * 4 + 1] = (unsigned char)(seed + i * 4 + 1);
        p[i * 4 + 2] = (unsigned char)(seed + i * 4 + 2);
        p[i * 4 + 3] = 255;
    }
}

GPU_TEST(pixel_unpack_buffer, an_upload_reads_from_the_bound_buffer)
{
    GLuint pbo = 0, tex = 0;
    unsigned char src[TEXELS * 4], got[TEXELS * 4];

    fill_ramp(src, TEXELS, 10);

    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, sizeof src, src, GL_STATIC_DRAW);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, TW, TH, 0, GL_RGBA, GL_UNSIGNED_BYTE, (const void *)0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    memset(got, 0, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_MSG(memcmp(src, got, sizeof src) == 0,
              "texel 0 = %d,%d,%d want %d,%d,%d",
              got[0], got[1], got[2], src[0], src[1], src[2]);

    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &pbo);
}

GPU_TEST(pixel_unpack_buffer, an_upload_starts_at_the_offset_it_was_given)
{
    GLuint pbo = 0, tex = 0;
    unsigned char src[TEXELS * 4 * 2], got[TEXELS * 4];
    const GLsizei off = TEXELS * 4;   // the image sits in the second half

    memset(src, 0x7f, sizeof src);
    fill_ramp(src + off, TEXELS, 90);

    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, sizeof src, src, GL_STATIC_DRAW);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, TW, TH, 0, GL_RGBA, GL_UNSIGNED_BYTE,
                 (const void *)(size_t)off);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    memset(got, 0, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);

    CHECK_MSG(memcmp(src + off, got, sizeof got) == 0,
              "texel 0 = %d,%d,%d want %d,%d,%d",
              got[0], got[1], got[2], src[off], src[off + 1], src[off + 2]);

    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &pbo);
}

GPU_TEST(pixel_unpack_buffer, an_offset_past_the_end_is_an_error_not_a_crash)
{
    GLuint pbo = 0, tex = 0;
    unsigned char src[TEXELS * 4];

    fill_ramp(src, TEXELS, 0);

    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, sizeof src, src, GL_STATIC_DRAW);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);

    // the whole image would start one texel before the end of the buffer
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, TW, TH, 0, GL_RGBA, GL_UNSIGNED_BYTE,
                 (const void *)(size_t)(sizeof src - 4));
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &pbo);
}

GPU_TEST(pixel_unpack_buffer, a_persistently_mapped_buffer_can_still_be_uploaded_from)
{
    GLuint pbo = 0, tex = 0;
    unsigned char src[TEXELS * 4], got[TEXELS * 4];
    void *p;

    fill_ramp(src, TEXELS, 40);

    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferStorage(GL_PIXEL_UNPACK_BUFFER, sizeof src, src,
                    GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
    if (mgl_drain_errors() != GL_NO_ERROR) {
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
        glDeleteBuffers(1, &pbo);
        SKIP("persistent storage unavailable");
    }

    p = glMapBufferRange(GL_PIXEL_UNPACK_BUFFER, 0, sizeof src,
                         GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
    CHECK(p != NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);

    // the mapping stays live: this is what GL_MAP_PERSISTENT_BIT is for
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, TW, TH, 0, GL_RGBA, GL_UNSIGNED_BYTE, (const void *)0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUnmapBuffer(GL_PIXEL_UNPACK_BUFFER);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    memset(got, 0, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);
    CHECK_MSG(memcmp(src, got, sizeof src) == 0,
              "texel 0 = %d,%d,%d want %d,%d,%d",
              got[0], got[1], got[2], src[0], src[1], src[2]);

    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &pbo);
}

/* ---------- uploads from bytes the GPU has not written yet ---------- */

// A glBufferSubData into a buffer that recorded GPU work still reads is done
// as a GPU copy, so the CPU copy keeps the old bytes until that copy runs.
// An upload from the buffer must wait for it.

static GLuint unpackStat(GLenum which)
{
    GLuint v = 0;

    MGLget(NULL, which, &v);
    return v;
}

static const char *UNPACK_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *UNPACK_FS =
    "#version 460 core\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = vec4(1.0, 0.0, 0.0, 1.0); }\n";

// a 1 MiB buffer whose first 48 bytes are a triangle a pending draw reads
static int unpackBusyBuffer(MGLTestTarget *t, GLuint *prog, GLuint *vao, GLuint *buf)
{
    static const float tri[] = { -1.0f, -1.0f, 3.0f, -1.0f, -1.0f, 3.0f };
    char log[1024] = { 0 };
    unsigned char *zeros = calloc(1, 1 << 20);

    if (!zeros || !mgl_target_create(t, 8, 8, GL_RGBA8, 0)) { free(zeros); return 0; }

    *prog = mgl_build_program(UNPACK_VS, UNPACK_FS, log, sizeof log);
    if (!*prog) { free(zeros); mgl_target_destroy(t); return 0; }

    memcpy(zeros, tri, sizeof tri);
    glGenVertexArrays(1, vao);
    glBindVertexArray(*vao);
    glGenBuffers(1, buf);
    glBindBuffer(GL_ARRAY_BUFFER, *buf);
    glBufferData(GL_ARRAY_BUFFER, 1 << 20, zeros, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    free(zeros);

    mgl_target_bind(t);
    glUseProgram(*prog);
    return 1;
}

static void unpackBusyEnd(MGLTestTarget *t, GLuint prog, GLuint vao, GLuint buf, GLuint tex)
{
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
    mgl_target_destroy(t);
}

GPU_TEST(pixel_unpack_buffer, staged_write_reaches_a_texture_upload)
{
    static const unsigned char green[16] = { 0,255,0,255, 0,255,0,255, 0,255,0,255, 0,255,0,255 };
    static const unsigned char blue3[9] = { 0,0,255, 0,0,255, 0,0,255 };
    MGLTestTarget t;
    GLuint prog = 0, vao = 0, buf = 0, tex = 0;
    unsigned char got[TEXELS * 4];

    if (!unpackBusyBuffer(&t, &prog, &vao, &buf))
        SKIP("setup failed");

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, TW, TH);

    // the pending draw reads [0, 48): the write is a GPU copy
    glDrawArrays(GL_TRIANGLES, 0, 3);
    GLuint s0 = unpackStat(MGL_STAT_STAGED_BUFFER_WRITES), w0 = unpackStat(MGL_STAT_GPU_WAITS);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, buf);
    glBufferSubData(GL_PIXEL_UNPACK_BUFFER, 0, sizeof green, green);
    CHECK_EQ_UINT(unpackStat(MGL_STAT_STAGED_BUFFER_WRITES) - s0, 1);

    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, (const void *)0);
    // a bound: the wait counts only if the buffer it commits is still running
    // when checked; texel 0 below shows the upload read the new bytes
    CHECK_MSG(unpackStat(MGL_STAT_GPU_WAITS) - w0 <= 1, "the upload waited %u times, want at most 1",
              unpackStat(MGL_STAT_GPU_WAITS) - w0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    memset(got, 0, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);
    CHECK_MSG(got[0] == 0 && got[1] == 255 && got[2] == 0,
              "aligned write: texel 0 = %d,%d,%d want 0,255,0", got[0], got[1], got[2]);

    // an unaligned write is a widened GPU copy too
    glFinish();
    glDrawArrays(GL_TRIANGLES, 0, 3);
    s0 = unpackStat(MGL_STAT_STAGED_BUFFER_WRITES);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, buf);
    glBufferSubData(GL_PIXEL_UNPACK_BUFFER, 0, sizeof blue3, blue3);
    CHECK_EQ_UINT(unpackStat(MGL_STAT_STAGED_BUFFER_WRITES) - s0, 1);

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 3, 1, GL_RGB, GL_UNSIGNED_BYTE, (const void *)0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    memset(got, 0, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);
    CHECK_MSG(got[8] == 0 && got[9] == 0 && got[10] == 255,
              "unaligned write: texel 2 = %d,%d,%d want 0,0,255", got[8], got[9], got[10]);

    unpackBusyEnd(&t, prog, vao, buf, tex);
}

GPU_TEST(pixel_unpack_buffer, read_pixels_into_a_buffer_then_upload_from_it)
{
    MGLTestTarget t;
    GLuint pbo = 0, tex = 0;
    unsigned char got[TEXELS * 4];

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        SKIP("no target");

    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_PACK_BUFFER, 4096, NULL, GL_STREAM_READ);
    glReadPixels(0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, (void *)0);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, TW, TH);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, (const void *)0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    memset(got, 0, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);
    CHECK_MSG(got[0] == 0 && got[1] == 0 && got[2] == 255 && got[3] == 255,
              "texel 0 = %d,%d,%d,%d want 0,0,255,255", got[0], got[1], got[2], got[3]);

    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &pbo);
    mgl_target_destroy(&t);
}

/* Uploads into the image a dispatch, a draw, a clear or a fence was working
   on, with its encoder still open: a 2x2 white square from a pixel unpack
   buffer at 6,6 and one from memory at 6,0 land on top of that work. */
GPU_TEST(pixel_unpack_buffer, uploads_after_work_left_open)
{
    int how = mgl_open_work_child("pixel_unpack_buffer.uploads_after_work_left_open");
    static const GLubyte white[16] = { 255, 255, 255, 255, 255, 255, 255, 255,
                                       255, 255, 255, 255, 255, 255, 255, 255 };
    MGLTestTarget t;
    GLubyte got[8 * 8 * 4];
    GLuint pbo;
    const char *why;

    if (how < 0)
        return;

    CHECK(mgl_target_create(&t, 8, 8, GL_RGBA8, 0));
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, sizeof white, white, GL_STATIC_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    mgl_drain_errors();

    mgl_leave_open((MGLOpenWork)how);
    glBindTexture(GL_TEXTURE_2D, t.color);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 6, 6, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 6, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, white);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    memset(got, 0xAB, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);
    for (int y = 0; y < 8; y++)
        for (int x = 6; x < 8; x++)
            if (y < 2 || y >= 6)
            {
                GLubyte *p = got + (y * 8 + x) * 4;

                CHECK_MSG(p[0] == 255 && p[1] == 255 && p[2] == 255,
                          "after %s, uploaded pixel %d,%d is %d,%d,%d, want white",
                          mgl_open_work_names[how], x, y, p[0], p[1], p[2]);
                mgl_open_work_pixel((MGLOpenWork)how, x, y, p);
            }
    why = mgl_open_work_check((MGLOpenWork)how, got, 8, 8);
    CHECK_MSG(why == NULL, "%s", why);

    glDeleteBuffers(1, &pbo);
    mgl_target_destroy(&t);
}

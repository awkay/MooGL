/*
 * test_buffer_texture.c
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
 * Buffer textures read in a shader. glTexBuffer stored the binding and the
 * renderer never made a Metal texture for it, so every samplerBuffer read
 * nothing -- and no test here had ever sampled one.
 */

#include <stdlib.h>
#include <string.h>
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

static const char *CS =
    "#version 460 core\n"
    "layout(local_size_x = 1) in;\n"
    "uniform samplerBuffer tb;\n"
    "layout(std430, binding = 0) buffer Out { vec4 got[2]; };\n"
    "void main() { got[0] = texelFetch(tb, 1); got[1] = texelFetch(tb, 2); }\n";

// runs the shader against whatever is bound to GL_TEXTURE_BUFFER on unit 0
static int fetchTwo(GLuint prog, GLfloat out[8])
{
    GLuint ssbo = 0;

    memset(out, 0, 8 * sizeof(GLfloat));
    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 8 * sizeof(GLfloat), out, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);

    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "tb"), 0);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 8 * sizeof(GLfloat), out);

    glUseProgram(0);
    glDeleteBuffers(1, &ssbo);

    return mgl_drain_errors() == GL_NO_ERROR;
}

GPU_TEST(buffer_texture, a_shader_reads_the_buffer_through_it)
{
    static const GLfloat texels[16] = {
        0, 0, 0, 0,   1, 2, 3, 4,   5, 6, 7, 8,   0, 0, 0, 0,
    };
    GLuint prog, buf = 0, tex = 0;
    GLfloat got[8];
    char log[1024];

    prog = mgl_build_compute_program(CS, log, sizeof log);
    CHECK_MSG(prog != 0, "buffer texture shader did not build: %s", log);

    if (!prog) return;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, sizeof texels, texels, GL_STATIC_DRAW);

    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, buf);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK(fetchTwo(prog, got));
    CHECK_MSG(got[0] == 1 && got[3] == 4 && got[4] == 5 && got[7] == 8,
              "read %g %g %g %g / %g %g %g %g, want 1 2 3 4 / 5 6 7 8",
              got[0], got[1], got[2], got[3], got[4], got[5], got[6], got[7]);

    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
}

GPU_TEST(buffer_texture, a_range_starts_at_its_offset)
{
    GLfloat texels[64];
    GLuint prog, buf = 0, tex = 0;
    GLint align = 0;
    GLfloat got[8];
    char log[1024];

    glGetIntegerv(GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT, &align);
    if (align <= 0 || align > 128) SKIP("alignment does not fit the test's buffer");

    prog = mgl_build_compute_program(CS, log, sizeof log);
    if (!prog) SKIP("shader pipeline unavailable");

    // texel n holds n in every channel, so the texel read names its offset
    for (int i = 0; i < 64; i++)
        texels[i] = (GLfloat)(i / 4);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, sizeof texels, texels, GL_STATIC_DRAW);

    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBufferRange(GL_TEXTURE_BUFFER, GL_RGBA32F, buf, align, (GLsizeiptr)sizeof texels - align);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK(fetchTwo(prog, got));

    GLfloat first = (GLfloat)(align / 16 + 1);
    CHECK_MSG(got[0] == first && got[4] == first + 1,
              "read %g and %g, want %g and %g", got[0], got[4], first, first + 1);

    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
}

// glBufferData gives the buffer new storage; a view kept from before would
// read memory the buffer no longer owns
GPU_TEST(buffer_texture, new_storage_under_it_is_what_is_read)
{
    static const GLfloat before[16] = { 0,0,0,0,  1,1,1,1,  2,2,2,2,  0,0,0,0 };
    static const GLfloat after[16]  = { 0,0,0,0,  7,7,7,7,  9,9,9,9,  0,0,0,0 };
    GLuint prog, buf = 0, tex = 0;
    GLfloat got[8];
    char log[1024];

    prog = mgl_build_compute_program(CS, log, sizeof log);
    if (!prog) SKIP("shader pipeline unavailable");

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, sizeof before, before, GL_STATIC_DRAW);

    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, buf);

    CHECK(fetchTwo(prog, got));
    CHECK_MSG(got[0] == 1 && got[4] == 2, "first read %g %g, want 1 2", got[0], got[4]);

    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, sizeof after, after, GL_STATIC_DRAW);

    CHECK(fetchTwo(prog, got));
    CHECK_MSG(got[0] == 7 && got[4] == 9, "after new storage read %g %g, want 7 9", got[0], got[4]);

    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
}

// An imageBuffer bind was refused outright (a buffer texture has no mip levels
// in MGL's bookkeeping), and even bound there was no Metal texture behind it.
// Written through the image, the bytes land in the buffer itself.
GPU_TEST(buffer_texture, an_image_buffer_writes_into_the_buffer)
{
    static const char *cs =
        "#version 460 core\n"
        "layout(local_size_x = 4) in;\n"
        "layout(r32f, binding = 0) uniform writeonly imageBuffer img;\n"
        "void main() { imageStore(img, int(gl_GlobalInvocationID.x), vec4(float(gl_GlobalInvocationID.x) + 0.5)); }\n";
    GLfloat zero[4] = { 0, 0, 0, 0 }, got[4];
    GLuint prog, buf = 0, tex = 0;
    char log[1024];

    prog = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "imageBuffer shader did not build: %s", log);

    if (!prog) return;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, sizeof zero, zero, GL_DYNAMIC_DRAW);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_R32F, buf);

    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glUseProgram(0);

    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glGetBufferSubData(GL_TEXTURE_BUFFER, 0, sizeof got, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(got[0] == 0.5f && got[3] == 3.5f,
              "buffer holds %g %g %g %g, want 0.5 1.5 2.5 3.5", got[0], got[1], got[2], got[3]);

    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
}

// A buffer texture's level 0 describes the range it views. Asking about it
// raised INVALID_VALUE, as if the texture had no levels.
GPU_TEST(buffer_texture, level_queries_describe_the_range)
{
    GLuint tex, buf;
    GLint v = -1;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, 1024, NULL, GL_STATIC_DRAW);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBufferRange(GL_TEXTURE_BUFFER, GL_R32F, buf, 256, 512);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTexLevelParameteriv(GL_TEXTURE_BUFFER, 0, GL_TEXTURE_BUFFER_DATA_STORE_BINDING, &v);
    CHECK_EQ_INT(v, (GLint)buf);
    glGetTexLevelParameteriv(GL_TEXTURE_BUFFER, 0, GL_TEXTURE_BUFFER_OFFSET, &v);
    CHECK_EQ_INT(v, 256);
    glGetTexLevelParameteriv(GL_TEXTURE_BUFFER, 0, GL_TEXTURE_BUFFER_SIZE, &v);
    CHECK_EQ_INT(v, 512);
    glGetTexLevelParameteriv(GL_TEXTURE_BUFFER, 0, GL_TEXTURE_WIDTH, &v);
    CHECK_EQ_INT(v, 128);
    glGetTextureLevelParameteriv(tex, 0, GL_TEXTURE_INTERNAL_FORMAT, &v);
    CHECK_EQ_INT(v, GL_R32F);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTexLevelParameteriv(GL_TEXTURE_BUFFER, 1, GL_TEXTURE_WIDTH, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
}

// The limits and state a few extensions add answer instead of raising
// INVALID_ENUM.
GPU_TEST(buffer_texture, extension_state_answers)
{
    GLfloat f = -1.0f;
    GLint n = -1;
    GLuint tex;

    glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY, &f);
    CHECK_MSG(f >= 2.0f, "max anisotropy %f", f);
    glGetFloatv(GL_POLYGON_OFFSET_CLAMP, &f);
    CHECK_MSG(f == 0.0f, "offset clamp %f", f);
    glGetIntegerv(GL_NUM_SPIR_V_EXTENSIONS, &n);
    CHECK_MSG(n >= 0, "spir-v extensions %d", n);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY, 0.5f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glDeleteTextures(1, &tex);
}

// There are no SPIR-V extensions, so any index is out of range rather than
// the name being unknown.
GPU_TEST(buffer_texture, spirv_extension_strings_are_out_of_range)
{
    CHECK(glGetStringi(GL_SPIR_V_EXTENSIONS, 0) == NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
}

// glTexBuffer views the whole buffer, so new storage under it changes the
// size it reports. It kept the size from the moment it was attached.
GPU_TEST(buffer_texture, whole_buffer_size_follows_new_storage)
{
    GLuint tex, buf;
    GLint v = -1;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, 512, NULL, GL_STATIC_DRAW);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_R8, buf);
    glBufferData(GL_TEXTURE_BUFFER, 1040, NULL, GL_STATIC_DRAW);

    glGetTexLevelParameteriv(GL_TEXTURE_BUFFER, 0, GL_TEXTURE_BUFFER_SIZE, &v);
    CHECK_EQ_INT(v, 1040);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
}

// a buffer longer than the limit still attaches; the texture is cut to the limit
GPU_TEST(buffer_texture, a_buffer_past_the_limit_is_clamped)
{
    GLuint tex, buf;
    GLint max = 0, w = -1, sz = -1;

    glGetIntegerv(GL_MAX_TEXTURE_BUFFER_SIZE, &max);
    CHECK(max > 0);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, (GLsizeiptr)max + 10, NULL, GL_STATIC_DRAW);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_R8I, buf);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTexLevelParameteriv(GL_TEXTURE_BUFFER, 0, GL_TEXTURE_WIDTH, &w);
    glGetTexLevelParameteriv(GL_TEXTURE_BUFFER, 0, GL_TEXTURE_BUFFER_SIZE, &sz);
    CHECK_EQ_INT(w, max);
    CHECK_EQ_INT(sz, max + 10);

    glTexBufferRange(GL_TEXTURE_BUFFER, GL_R8I, buf, 0, (GLsizeiptr)max + 10);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetTexLevelParameteriv(GL_TEXTURE_BUFFER, 0, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ_INT(w, max);

    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
}

// Metal has no three-channel texel buffer, so these read through a wider copy
GPU_TEST(buffer_texture, an_rgb32_buffer_reads_three_channels_and_one)
{
    static const char *SZ =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "uniform samplerBuffer tb;\n"
        "layout(std430, binding = 0) buffer Out { vec4 got[2]; };\n"
        "void main() { got[0] = texelFetch(tb, 1); got[1] = vec4(textureSize(tb), texelFetch(tb, 2).xyz); }\n";
    static const GLfloat texels[12] = { 0, 0, 0,  1, 2, 3,  5, 6, 7,  9, 9, 9 };
    GLuint prog, buf = 0, tex = 0;
    GLfloat got[8];
    char log[1024];

    prog = mgl_build_compute_program(SZ, log, sizeof log);
    CHECK_MSG(prog != 0, "buffer texture shader did not build: %s", log);

    if (!prog) return;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, sizeof texels, texels, GL_STATIC_DRAW);

    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, buf);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK(fetchTwo(prog, got));
    CHECK_MSG(got[0] == 1 && got[1] == 2 && got[2] == 3 && got[3] == 1,
              "read %g %g %g %g, want 1 2 3 1", got[0], got[1], got[2], got[3]);
    CHECK_MSG(got[4] == 4 && got[5] == 5 && got[7] == 7,
              "size %g, texel 2 %g %g %g; want 4, 5 6 7", got[4], got[5], got[6], got[7]);

    // new data in the buffer is what the next read sees
    GLfloat nine[3] = { 8, 8, 8 };
    glBufferSubData(GL_TEXTURE_BUFFER, 12, sizeof nine, nine);
    CHECK(fetchTwo(prog, got));
    CHECK_MSG(got[0] == 8 && got[2] == 8, "after update read %g %g, want 8 8", got[0], got[2]);

    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
}

/* ---------- streamed writes beside ranges a pending draw reads ---------- */

// A buffer texture views exactly its range, so a write beside the range of
// a pending draw goes straight into memory and a write into it is done by
// the GPU after the draw.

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

static const char *BUSY_FS_TBO =
    "#version 460 core\n"
    "uniform samplerBuffer colours;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = texelFetch(colours, 0); }\n";

static const char *BUSY_FS_R8 =
    "#version 460 core\n"
    "uniform samplerBuffer bytes;\n"
    "uniform int idx;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = vec4(texelFetch(bytes, idx).r, 0.0, 0.0, 1.0); }\n";

// A draw whose fragment stage reads the buffer texture in a long loop:
// copies that rewrite its bytes wait for that stage.
static const char *SLOW_FS_R8 =
    "#version 460 core\n"
    "uniform samplerBuffer bytes;\n"
    "uniform int idx;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() {\n"
    "    float a = texelFetch(bytes, idx).r + gl_FragCoord.x * 0.001;\n"
    "    for (int i = 0; i < 64; i++)\n"
    "        a = fract(sin(a * 1.37 + gl_FragCoord.y * 0.01 + float(i)) * 43758.5);\n"
    "    frag = vec4(a, 0.0, 0.0, 1.0);\n"
    "}\n";

#define TBO_IS(c, r, g, b) ((c)[0] / 128 == (r) && (c)[1] / 128 == (g) && (c)[2] / 128 == (b))

typedef struct {
    MGLTestTarget t;
    GLuint vao, vbo, buf, tex, prog;
} TboSetup;

// a 1 MiB storage buffer viewed by a buffer texture on unit 0
static int tboSetup(TboSetup *b, int w, int h, const char *fs, GLenum format, GLintptr off, GLsizeiptr size)
{
    char log[1024];

    memset(b, 0, sizeof *b);
    if (!mgl_target_create(&b->t, w, h, GL_RGBA8, 0))
        return 0;
    b->prog = mgl_build_program(BUSY_VS, fs, log, sizeof log);
    CHECK_MSG(b->prog, "%s", log);
    b->vao = mgl_fullscreen_quad(&b->vbo);
    glGenBuffers(1, &b->buf);
    glBindBuffer(GL_TEXTURE_BUFFER, b->buf);
    glBufferStorage(GL_TEXTURE_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glGenTextures(1, &b->tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, b->tex);
    glTexBufferRange(GL_TEXTURE_BUFFER, format, b->buf, off, size);
    mgl_target_bind(&b->t);
    glBindVertexArray(b->vao);
    glUseProgram(b->prog);
    return b->prog != 0;
}

static void tboTeardown(TboSetup *b)
{
    glDeleteProgram(b->prog);
    glDeleteTextures(1, &b->tex);
    glDeleteBuffers(1, &b->buf);
    glDeleteVertexArrays(1, &b->vao);
    glDeleteBuffers(1, &b->vbo);
    mgl_target_destroy(&b->t);
}

GPU_TEST(buffer_texture, a_range_a_draw_still_reads_is_written_after_it)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    static const float junk[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
    TboSetup b;
    unsigned char c[4];

    if (!tboSetup(&b, SW, SH, BUSY_FS_TBO, GL_RGBA32F, 4096, 16)) SKIP("no target");
    glBufferSubData(GL_TEXTURE_BUFFER, 4096, sizeof red, red);
    primeTracking(GL_TEXTURE_BUFFER);

    GLuint waits = busyStat(MGL_STAT_GPU_WAITS);

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    BUSY_WRITE(GL_TEXTURE_BUFFER, 4096, 16, green, 1, 0);
    BUSY_WRITE(GL_TEXTURE_BUFFER, 4112, 16, junk, 0, 1);
    BUSY_WRITE(GL_TEXTURE_BUFFER, 4080, 16, junk, 0, 1);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);

    glViewport(SW / 2, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    busyPixel(&b.t, SW / 4, SH / 2, c);
    CHECK_MSG(TBO_IS(c, 1, 0, 0), "first draw gave %d,%d,%d, want red", c[0], c[1], c[2]);
    busyPixel(&b.t, 3 * SW / 4, SH / 2, c);
    CHECK_MSG(TBO_IS(c, 0, 1, 0), "second draw gave %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    tboTeardown(&b);
}

#define RING_BYTES 8192
#define RING_PUT 256
#define RING_SUBMITS 40
#define RING_COLS 8
#define RING_ROWS 5
#define RING_TILE 8

static void ringColour(int k, unsigned char out[4])
{
    out[0] = (unsigned char)(10 + k * 6);
    out[1] = (unsigned char)(250 - k * 6);
    out[2] = (unsigned char)((k % 2) ? 200 : 40);
    out[3] = 255;
}

// The mod's stream: each submit writes its record at the head of a ring and
// draws from it. Once the ring wraps, the head lands on records draws that
// have not run yet still read, and those writes must wait their turn on the
// GPU while the rest go straight into memory.
GPU_TEST(buffer_texture, a_ring_that_wraps_onto_ranges_still_read_keeps_each_draw_s_bytes)
{
    TboSetup b;
    float rec[RING_PUT / 4];
    const int w = RING_COLS * RING_TILE, h = RING_ROWS * RING_TILE;

    if (!tboSetup(&b, w, h, BUSY_FS_TBO, GL_RGBA32F, 0, RING_PUT)) SKIP("no target");
    primeTracking(GL_TEXTURE_BUFFER);

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    GLuint s0 = busyStat(MGL_STAT_STAGED_BUFFER_WRITES), d0 = busyStat(MGL_STAT_DIRECT_BUFFER_WRITES);
    GLuint w0 = busyStat(MGL_STAT_GPU_WAITS);

    for (int k = 0; k < RING_SUBMITS; k++)
    {
        GLintptr head = (GLintptr)k * RING_PUT % RING_BYTES;
        unsigned char col[4];

        ringColour(k, col);
        for (int i = 0; i < RING_PUT / 4; i++)
            rec[i] = 0.125f;
        for (int i = 0; i < 4; i++)
            rec[i] = col[i] / 255.0f;
        glBufferSubData(GL_TEXTURE_BUFFER, head, RING_PUT, rec);
        glTexBufferRange(GL_TEXTURE_BUFFER, GL_RGBA32F, b.buf, head, RING_PUT);
        glViewport((k % RING_COLS) * RING_TILE, (k / RING_COLS) * RING_TILE, RING_TILE, RING_TILE);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    GLuint staged = busyStat(MGL_STAT_STAGED_BUFFER_WRITES) - s0, direct = busyStat(MGL_STAT_DIRECT_BUFFER_WRITES) - d0;

    CHECK_MSG(staged >= 8, "staged %u, want >= 8", staged);
    CHECK_MSG(direct >= 31, "direct %u, want >= 31", direct);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - w0, 0);

    unsigned char *px = mgl_read_rgba8(&b.t);

    CHECK(px != NULL);
    for (int k = 0; px && k < RING_SUBMITS; k++)
    {
        unsigned char want[4], got[4];

        ringColour(k, want);
        mgl_pixel_at(px, &b.t, (k % RING_COLS) * RING_TILE + RING_TILE / 2, (k / RING_COLS) * RING_TILE + RING_TILE / 2, got);
        CHECK_MSG(abs(got[0] - want[0]) <= 2 && abs(got[1] - want[1]) <= 2 && abs(got[2] - want[2]) <= 2,
                  "tile %d is %d,%d,%d, want %d,%d,%d", k, got[0], got[1], got[2], want[0], want[1], want[2]);
    }
    free(px);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    tboTeardown(&b);
}

// Unaligned writes widen to whole words. The bytes added at the edges are
// taken from the CPU copy when no GPU write is pending on them, or from the
// newest staged copy's first or last word; otherwise the write waits.
GPU_TEST(buffer_texture, unaligned_writes_beside_and_into_a_busy_range)
{
    static const unsigned char outside[3] = { 1, 2, 3 };
    static const unsigned char c1[3] = { 0xA1, 0xA2, 0xA3 }, c2[3] = { 0xB1, 0xB2, 0xB3 };
    static const unsigned char c3[3] = { 0xC1, 0xC2, 0xC3 }, c4[3] = { 0xD1, 0xD2, 0xD3 }, c5 = 0xE5;
    TboSetup b;
    unsigned char model[64], back[64], c[4];
    const GLintptr base = 8192;

    if (!tboSetup(&b, SW, SH, BUSY_FS_R8, GL_R8, base, 64)) SKIP("no target");
    for (int i = 0; i < 64; i++)
        model[i] = (unsigned char)(0x10 + i);
    glBufferSubData(GL_TEXTURE_BUFFER, base, sizeof model, model);
    glUniform1i(glGetUniformLocation(b.prog, "idx"), 5);
    primeTracking(GL_TEXTURE_BUFFER);

    // a slow draw on a large target of its own reads byte 8197 too, so the
    // copies below wait for its fragment stage
    MGLTestTarget big;
    char slog[1024];
    GLuint sp = mgl_build_program(BUSY_VS, SLOW_FS_R8, slog, sizeof slog);

    CHECK_MSG(sp, "%s", slog);
    if (!sp || !mgl_target_create(&big, 2048, 2048, GL_RGBA8, 0))
        SKIP("no slow target");
    glUseProgram(sp);
    glUniform1i(glGetUniformLocation(sp, "idx"), 5);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    mgl_target_bind(&b.t);
    glUseProgram(b.prog);

    GLuint waits = busyStat(MGL_STAT_GPU_WAITS);

    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);           // reads byte 8197: 0x15

    // outside the range the draw reads
    BUSY_WRITE(GL_TEXTURE_BUFFER, 8300, 3, outside, 0, 1);
    // [8192, 8196): edge byte 8192 from the CPU copy
    BUSY_WRITE(GL_TEXTURE_BUFFER, 8193, 3, c1, 1, 0);
    memcpy(model + 1, c1, 3);
    // [8196, 8200): edge byte 8199 from the CPU copy
    BUSY_WRITE(GL_TEXTURE_BUFFER, 8196, 3, c2, 1, 0);
    memcpy(model + 4, c2, 3);
    // [8196, 8204): bytes 8196..8198 from the newest copy's last word
    BUSY_WRITE(GL_TEXTURE_BUFFER, 8199, 3, c3, 1, 0);
    memcpy(model + 7, c3, 3);
    // [8196, 8200): byte 8196 from the newest copy's first word
    BUSY_WRITE(GL_TEXTURE_BUFFER, 8197, 3, c4, 1, 0);
    memcpy(model + 5, c4, 3);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);

    glViewport(SW / 2, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);           // reads byte 8197: c4[0]

    // bytes 8192, 8193 and 8195 are pending in an older copy, and word 8192
    // is not an end word of the newest one: today's wait, which sends the
    // pending work: one commit, and at most one wait (a bound: none is counted
    // when the buffer it commits has completed by the time it looks). The
    // model check below shows that it waited: the slow draw holds the copies
    // back, so a write that does not wait takes stale edge bytes
    GLuint commits = busyStat(MGL_STAT_COMMITS);

    waits = busyStat(MGL_STAT_GPU_WAITS);
    glBufferSubData(GL_TEXTURE_BUFFER, 8194, 1, &c5);
    model[2] = c5;
    CHECK_EQ_UINT(busyStat(MGL_STAT_COMMITS) - commits, 1);
    CHECK_MSG(busyStat(MGL_STAT_GPU_WAITS) - waits <= 1, "the write waited %u times, want at most 1",
              busyStat(MGL_STAT_GPU_WAITS) - waits);

    busyPixel(&b.t, SW / 4, SH / 2, c);
    CHECK_MSG(abs(c[0] - 0x15) <= 1, "first draw read %d, want %d", c[0], 0x15);
    busyPixel(&b.t, 3 * SW / 4, SH / 2, c);
    CHECK_MSG(abs(c[0] - c4[0]) <= 1, "second draw read %d, want %d", c[0], c4[0]);

    // a CPU model of every write in order: edge bytes taken from a stale CPU
    // copy would put old bytes back
    glFinish();
    glGetBufferSubData(GL_TEXTURE_BUFFER, base, sizeof back, back);
    for (int i = 0; i < 64; i++)
        CHECK_MSG(back[i] == model[i], "byte %d is %02x, want %02x", 8192 + i, back[i], model[i]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteProgram(sp);
    mgl_target_destroy(&big);
    tboTeardown(&b);
}

// New storage for the buffer under a buffer texture, or new bytes in one an
// RGB32 texture reads through a copy, reach the next draw in the same pass,
// with or without binding the same texture again (§8.9, §5.3.3 rule 1).
static const char *FS_TBO_RGB =
    "#version 460 core\n"
    "uniform samplerBuffer colours;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = vec4(texelFetch(colours, 0).rgb, 1.0); }\n";

enum {
    TBO_NEW_STORAGE,        // glBufferData
    TBO_BUFFER_STORAGE,     // glBufferStorage on a buffer glBufferData made mutable
    // RGB32 rows: the texture reads a four-channel copy of the buffer
    TBO_RGB32_SUBDATA,      // a guard only: glBufferSubData on the busy buffer
                            // ends the pass, so both old and new code re-copy
    TBO_RGB32_UNSYNC_UNMAP, // an unsynchronized map, written, unmapped
    TBO_RGB32_PERSIST_UNMAP,// an unsynchronized persistent map, written, unmapped
    TBO_RGB32_PERSIST_FLUSH,// one persistent explicit-flush map for the whole test
    TBO_RGB32_COHERENT,     // one persistent coherent map for the whole test,
                            // written with no GL call after it (§6.2)
    TBO_RGB32_PERSIST_BARRIER, // a guard: one persistent map, neither
                            // coherent nor flushed, and glMemoryBarrier
                            // (CLIENT_MAPPED) makes the write visible (§6.2);
                            // the barrier ends the pass, so the old code also
                            // copied again
    TBO_MODES
};

static const char *const TBO_MODE_NAME[TBO_MODES] = {
    "new storage", "glBufferStorage", "RGB32 sub-data", "RGB32 unsynchronized map",
    "RGB32 persistent map, unmapped", "RGB32 persistent map, flushed", "RGB32 coherent map",
    "RGB32 persistent map, client-mapped barrier",
};

static void tboChangeBetweenDraws(int mode, int rebind)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    const GLbitfield persist = GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT;
    int rgb32 = mode >= TBO_RGB32_SUBDATA;
    char log[1024];
    MGLTestTarget t;
    GLuint prog, vao, vbo, buf, tex;
    unsigned char c[4];
    float *map = NULL;
    GLuint passes;

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) { CHECK(0); return; }
    prog = mgl_build_program(BUSY_VS, FS_TBO_RGB, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    if (mode == TBO_RGB32_PERSIST_UNMAP || mode == TBO_RGB32_PERSIST_FLUSH || mode == TBO_RGB32_COHERENT ||
        mode == TBO_RGB32_PERSIST_BARRIER)
    {
        float init[1024] = { 0 };
        GLbitfield coherent = mode == TBO_RGB32_COHERENT ? GL_MAP_COHERENT_BIT : 0;

        memcpy(init, red, 12);
        glBufferStorage(GL_TEXTURE_BUFFER, sizeof init, init, persist | coherent);
        if (mode == TBO_RGB32_PERSIST_FLUSH)
            map = glMapBufferRange(GL_TEXTURE_BUFFER, 0, sizeof init, persist | GL_MAP_FLUSH_EXPLICIT_BIT);
        else if (mode == TBO_RGB32_COHERENT || mode == TBO_RGB32_PERSIST_BARRIER)
            map = glMapBufferRange(GL_TEXTURE_BUFFER, 0, sizeof init, persist | coherent);
    }
    else
    {
        glBufferData(GL_TEXTURE_BUFFER, 4096, NULL, GL_DYNAMIC_DRAW);
        glBufferSubData(GL_TEXTURE_BUFFER, 0, rgb32 ? 12 : 16, red);
    }
    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, rgb32 ? GL_RGB32F : GL_RGBA32F, buf);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "colours"), 0);

    glViewport(0, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    passes = busyStat(MGL_STAT_RENDER_PASSES);

    switch (mode)
    {
        case TBO_NEW_STORAGE:
        case TBO_BUFFER_STORAGE:
        {
            float big[2048] = { 0 };

            memcpy(big, green, sizeof green);
            if (mode == TBO_NEW_STORAGE)
                glBufferData(GL_TEXTURE_BUFFER, sizeof big, big, GL_DYNAMIC_DRAW);
            else
                glBufferStorage(GL_TEXTURE_BUFFER, sizeof big, big, GL_DYNAMIC_STORAGE_BIT);
            break;
        }
        case TBO_RGB32_SUBDATA:
            glBufferSubData(GL_TEXTURE_BUFFER, 0, 12, green);
            break;
        case TBO_RGB32_UNSYNC_UNMAP:
        case TBO_RGB32_PERSIST_UNMAP:
            map = glMapBufferRange(GL_TEXTURE_BUFFER, 0, 12, GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT |
                                   (mode == TBO_RGB32_PERSIST_UNMAP ? GL_MAP_PERSISTENT_BIT : 0));
            CHECK(map != NULL);
            if (map)
                memcpy(map, green, 12);
            glUnmapBuffer(GL_TEXTURE_BUFFER);
            map = NULL;
            break;
        case TBO_RGB32_PERSIST_FLUSH:
            CHECK(map != NULL);
            if (map)
                memcpy(map, green, 12);
            glFlushMappedBufferRange(GL_TEXTURE_BUFFER, 0, 12);
            break;
        case TBO_RGB32_COHERENT:
            CHECK(map != NULL);
            if (map)
                memcpy(map, green, 12);
            break;
        case TBO_RGB32_PERSIST_BARRIER:
            CHECK(map != NULL);
            if (map)
                memcpy(map, green, 12);
            glMemoryBarrier(GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT);
            break;
    }
    if (rebind)
        glBindTexture(GL_TEXTURE_BUFFER, tex);

    glViewport(SW / 2, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // every row but the guards must stay in one pass to test anything; a
    // glMemoryBarrier always ends the pass, so that row is a guard as well
    if (mode != TBO_RGB32_SUBDATA && mode != TBO_RGB32_PERSIST_BARRIER)
        CHECK_MSG(busyStat(MGL_STAT_RENDER_PASSES) == passes, "%s: the change ended the pass",
                  TBO_MODE_NAME[mode]);
    if (map)
        glUnmapBuffer(GL_TEXTURE_BUFFER);

    busyPixel(&t, SW / 4, SH / 2, c);
    CHECK_MSG(TBO_IS(c, 1, 0, 0), "%s%s: first draw gave %d,%d,%d, want red", TBO_MODE_NAME[mode],
              rebind ? ", rebound" : "", c[0], c[1], c[2]);
    busyPixel(&t, 3 * SW / 4, SH / 2, c);
    CHECK_MSG(TBO_IS(c, 0, 1, 0), "%s%s: second draw gave %d,%d,%d, want green", TBO_MODE_NAME[mode],
              rebind ? ", rebound" : "", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(buffer_texture, a_buffer_change_between_draws_reaches_the_texture)
{
    for (int mode = 0; mode < TBO_MODES; mode++)
        for (int rebind = 0; rebind < 2; rebind++)
            tboChangeBetweenDraws(mode, rebind);
}

// An RGB32 buffer texture reads a copy made from the buffer's CPU bytes, so a
// glCopyBufferSubData into its buffer is done on the CPU, waiting for a
// staged write in the source, and the texture's copy is made again.
GPU_TEST(buffer_texture, a_copy_into_an_rgb32_texel_buffer_out_of_a_staged_write_reaches_the_texture)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    TboSetup b;
    GLuint dst, dtex, waits, commits;
    unsigned char c[4], *zeros = calloc(1, 64 * 1024);

    if (!tboSetup(&b, SW, SH, BUSY_FS_TBO, GL_RGBA32F, 4096, 16)) SKIP("no target");
    glBufferSubData(GL_TEXTURE_BUFFER, 4096, sizeof red, red);
    primeTracking(GL_TEXTURE_BUFFER);

    // the RGB32F texture's copy is made when a draw first reads it
    glGenBuffers(1, &dst);
    glBindBuffer(GL_COPY_WRITE_BUFFER, dst);
    glBufferData(GL_COPY_WRITE_BUFFER, 64 * 1024, zeros, GL_DYNAMIC_DRAW);
    glGenTextures(1, &dtex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, dtex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, dst);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // green into the source while a draw still reads it: staged
    glBindTexture(GL_TEXTURE_BUFFER, b.tex);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindBuffer(GL_TEXTURE_BUFFER, b.buf);
    BUSY_WRITE(GL_TEXTURE_BUFFER, 4096, 16, green, 1, 0);

    // the CPU path sends the staged write and waits for it: one commit, and
    // at most one wait (a bound: none is counted when the command buffer has
    // already completed by the time it looks, which work this small can)
    glBindBuffer(GL_COPY_READ_BUFFER, b.buf);
    waits = busyStat(MGL_STAT_GPU_WAITS);
    commits = busyStat(MGL_STAT_COMMITS);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 4096, 0, 12);
    CHECK_EQ_UINT(busyStat(MGL_STAT_COMMITS) - commits, 1);
    CHECK_MSG(busyStat(MGL_STAT_GPU_WAITS) - waits <= 1, "the copy waited %u times, want at most 1",
              busyStat(MGL_STAT_GPU_WAITS) - waits);

    glBindTexture(GL_TEXTURE_BUFFER, dtex);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    busyPixel(&b.t, SW / 2, SH / 2, c);
    CHECK_MSG(TBO_IS(c, 0, 1, 0), "texel 0 gave %d,%d,%d, want the copied green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    free(zeros);
    glDeleteTextures(1, &dtex);
    glDeleteBuffers(1, &dst);
    tboTeardown(&b);
}

// A buffer texture unit with no texture, or a texture with no buffer
// attached, reads undefined values (GL 4.6 §8.9); the draw still happens.
GPU_TEST(buffer_texture, a_draw_reading_an_empty_buffer_texture_still_draws)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "uniform samplerBuffer vtb;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0) + 0.0 * texelFetch(vtb, gl_VertexID); }\n";
    static const char *fs =
        "#version 460 core\n"
        "uniform isamplerBuffer itb;\n"
        "uniform usamplerBuffer utb;\n"
        "layout(rgba32f, binding = 2) uniform imageBuffer ib;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    vec4 junk = vec4(texelFetch(itb, 3)) + vec4(texelFetch(utb, 5)) + imageLoad(ib, 1);\n"
        "    if (gl_FragCoord.x < 0.0) imageStore(ib, 0, junk);\n"
        "    o = vec4(0.0, 1.0, 0.0, 1.0) + 0.0 * junk;\n"
        "}\n";
    static const unsigned char green[4] = { 0, 255, 0, 255 };
    char log[2048] = "", why[512];
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);
    GLuint tex = 0;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "vtb"), 1);
    glUniform1i(glGetUniformLocation(prog, "itb"), 2);
    glUniform1i(glGetUniformLocation(prog, "utb"), 3);
    glUseProgram(0);

    // nothing on any unit
    CHECK_MSG(mgl_draw_three_ways(prog, green, why, sizeof why) == 0, "no textures: %s", why);

    // a buffer texture that was never given a buffer, on every unit and the
    // image unit
    glGenTextures(1, &tex);
    for (int u = 1; u <= 3; u++)
    {
        glActiveTexture(GL_TEXTURE0 + u);
        glBindTexture(GL_TEXTURE_BUFFER, tex);
    }
    glActiveTexture(GL_TEXTURE0);
    glBindImageTexture(2, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA32F);
    mgl_drain_errors();
    CHECK_MSG(mgl_draw_three_ways(prog, green, why, sizeof why) == 0, "no buffer: %s", why);

    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
}

// An RGB32 buffer texture reads a four-channel copy of its buffer. When a
// shader writes that buffer (a compute dispatch through a storage block), the
// draw after glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT) reads what the
// shader wrote (§7.13.2), without and with binding the texture again.
GPU_TEST(buffer_texture, an_rgb32_buffer_a_shader_wrote_is_read_after_a_barrier)
{
    static const char *cs =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer B { float v[]; };\n"
        "uniform vec3 colour;\n"
        "void main() { v[0] = colour.r; v[1] = colour.g; v[2] = colour.b; }\n";
    static const float red[3] = { 1, 0, 0 };
    char log[1024];
    MGLTestTarget t;
    GLuint prog, comp, vao, vbo, buf, tex;
    unsigned char c[4];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    prog = mgl_build_program(BUSY_VS, FS_TBO_RGB, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    comp = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(comp, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, 4096, NULL, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_TEXTURE_BUFFER, 0, sizeof red, red);
    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // green, written by the GPU
    glUseProgram(comp);
    glUniform3f(glGetUniformLocation(comp, "colour"), 0, 1, 0);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    glUseProgram(prog);
    glViewport(SW / 2, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    busyPixel(&t, SW / 4, SH / 2, c);
    CHECK_MSG(TBO_IS(c, 1, 0, 0), "first draw gave %d,%d,%d, want red", c[0], c[1], c[2]);
    busyPixel(&t, 3 * SW / 4, SH / 2, c);
    CHECK_MSG(TBO_IS(c, 0, 1, 0), "after the dispatch gave %d,%d,%d, want green", c[0], c[1], c[2]);

    // blue, with the texture bound again in a new frame
    glUseProgram(comp);
    glUniform3f(glGetUniformLocation(comp, "colour"), 0, 0, 1);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    glUseProgram(prog);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glViewport(0, 0, SW, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    busyPixel(&t, SW / 2, SH / 2, c);
    CHECK_MSG(TBO_IS(c, 0, 0, 1), "after the second dispatch gave %d,%d,%d, want blue", c[0], c[1], c[2]);

    // a barrier of any kind before the write must not use up the next one:
    // GL_ALL_BARRIER_BITS, then glTextureBarrier, each before a dispatch
    for (int k = 0; k < 2; k++)
    {
        static const GLfloat want[2][3] = { { 1, 1, 0 }, { 1, 0, 1 } };

        if (k == 0)
            glMemoryBarrier(GL_ALL_BARRIER_BITS);
        else
            glTextureBarrier();
        glUseProgram(comp);
        glUniform3f(glGetUniformLocation(comp, "colour"), want[k][0], want[k][1], want[k][2]);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
        glUseProgram(prog);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        busyPixel(&t, SW / 2, SH / 2, c);
        CHECK_MSG(TBO_IS(c, want[k][0], want[k][1], want[k][2]),
                  "after %s and a dispatch gave %d,%d,%d, want %g,%g,%g",
                  k == 0 ? "glMemoryBarrier(GL_ALL_BARRIER_BITS)" : "glTextureBarrier",
                  c[0], c[1], c[2], want[k][0], want[k][1], want[k][2]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(prog);
    glDeleteProgram(comp);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// The RGB32 copy of a buffer a shader writes is made again after a barrier
// however the buffer got there: re-specified by glBufferData or
// glBufferStorage after its view was made, or holding a name a deleted
// buffer had, whose old view is deleted afterwards
GPU_TEST(buffer_texture, an_rgb32_buffer_respecified_or_named_again_is_read_after_a_barrier)
{
    static const char *cs =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer B { float v[]; };\n"
        "uniform vec3 colour;\n"
        "void main() { v[0] = colour.r; v[1] = colour.g; v[2] = colour.b; }\n";
    static const char *what[4] = { "glBufferData after the view", "glBufferStorage after the view",
                                   "a deleted buffer's name, its view deleted after", "nothing extra" };
    static const float red[3] = { 1, 0, 0 };
    char log[1024];
    MGLTestTarget t;
    GLuint prog, comp, vao, vbo;
    unsigned char c[4];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    prog = mgl_build_program(BUSY_VS, FS_TBO_RGB, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    comp = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(comp, "%s", log);
    if (!prog || !comp) { mgl_target_destroy(&t); return; }
    vao = mgl_fullscreen_quad(&vbo);
    glActiveTexture(GL_TEXTURE0);

    for (int m = 0; m < 4; m++)
    {
        GLuint buf, tex, old = 0, oldtex = 0;

        if (m == 2)
        {
            glGenBuffers(1, &old);
            glBindBuffer(GL_TEXTURE_BUFFER, old);
            glBufferData(GL_TEXTURE_BUFFER, 4096, NULL, GL_DYNAMIC_DRAW);
            glGenTextures(1, &oldtex);
            glBindTexture(GL_TEXTURE_BUFFER, oldtex);
            glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, old);
            glDeleteBuffers(1, &old);
        }
        glGenBuffers(1, &buf);
        if (m == 2)
            CHECK_MSG(buf == old, "the new buffer is %u, not the deleted %u: the case is not made", buf, old);
        glBindBuffer(GL_TEXTURE_BUFFER, buf);
        glBufferData(GL_TEXTURE_BUFFER, 4096, NULL, GL_DYNAMIC_DRAW);
        glBufferSubData(GL_TEXTURE_BUFFER, 0, sizeof red, red);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_BUFFER, tex);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, buf);
        if (m == 0)
        {
            glBufferData(GL_TEXTURE_BUFFER, 4096, NULL, GL_DYNAMIC_DRAW);
            glBufferSubData(GL_TEXTURE_BUFFER, 0, sizeof red, red);
        }
        else if (m == 1)
            glBufferStorage(GL_TEXTURE_BUFFER, 4096, red, GL_DYNAMIC_STORAGE_BIT);
        else if (m == 2)
            glDeleteTextures(1, &oldtex);

        mgl_target_bind(&t);
        glBindVertexArray(vao);
        glUseProgram(prog);
        glViewport(0, 0, SW, SH);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        busyPixel(&t, SW / 2, SH / 2, c);
        CHECK_MSG(TBO_IS(c, 1, 0, 0), "%s: first draw gave %d,%d,%d, want red", what[m], c[0], c[1], c[2]);

        glUseProgram(comp);
        glUniform3f(glGetUniformLocation(comp, "colour"), 0, 1, 0);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
        glUseProgram(prog);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        busyPixel(&t, SW / 2, SH / 2, c);
        CHECK_MSG(TBO_IS(c, 0, 1, 0), "%s: after the dispatch gave %d,%d,%d, want green", what[m], c[0], c[1],
                  c[2]);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
        glDeleteTextures(1, &tex);
        glDeleteBuffers(1, &buf);
    }

    glDeleteProgram(prog);
    glDeleteProgram(comp);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A store through a resident bindless image handle over another view of the
// buffer is a GPU write the RGB32 copy has to be made again after: the
// barrier waits for it like one through a bound image unit
GPU_TEST(buffer_texture, an_rgb32_buffer_written_through_a_bindless_image_is_read_after_a_barrier)
{
    static const char *cs =
        "#version 460 core\n"
        "#extension GL_ARB_bindless_texture : require\n"
        "layout(local_size_x = 1) in;\n"
        "layout(bindless_image, rgba32f) writeonly uniform imageBuffer img;\n"
        "uniform vec4 colour;\n"
        "void main() { imageStore(img, 0, colour); }\n";
    static const float red[4] = { 1, 0, 0, 0 };
    char log[1024];
    MGLTestTarget t;
    GLuint prog, comp, vao, vbo, buf, tex[2];
    GLuint64 h;
    unsigned char c[4];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    prog = mgl_build_program(BUSY_VS, FS_TBO_RGB, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    comp = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(comp, "%s", log);
    if (!prog || !comp) { mgl_target_destroy(&t); return; }
    vao = mgl_fullscreen_quad(&vbo);

    // the handle made resident before the RGB32 view is made, then after
    for (int k = 0; k < 2; k++)
    {
        glGenBuffers(1, &buf);
        glBindBuffer(GL_TEXTURE_BUFFER, buf);
        glBufferData(GL_TEXTURE_BUFFER, 4096, NULL, GL_DYNAMIC_DRAW);
        glBufferSubData(GL_TEXTURE_BUFFER, 0, sizeof red, red);
        glGenTextures(2, tex);
        glBindTexture(GL_TEXTURE_BUFFER, tex[1]);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, buf);
        h = glGetImageHandleARB(tex[1], 0, GL_FALSE, 0, GL_RGBA32F);
        if (k == 0)
            glMakeImageHandleResidentARB(h, GL_WRITE_ONLY);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_BUFFER, tex[0]);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, buf);
        if (k == 1)
            glMakeImageHandleResidentARB(h, GL_WRITE_ONLY);

        mgl_target_bind(&t);
        glBindVertexArray(vao);
        glUseProgram(prog);
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glViewport(0, 0, SW / 2, SH);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        glUseProgram(comp);
        glUniformHandleui64ARB(glGetUniformLocation(comp, "img"), h);
        glUniform4f(glGetUniformLocation(comp, "colour"), 0, 1, 0, 0);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
        glUseProgram(prog);
        glViewport(SW / 2, 0, SW / 2, SH);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        busyPixel(&t, SW / 4, SH / 2, c);
        CHECK_MSG(TBO_IS(c, 1, 0, 0), "%s: first draw gave %d,%d,%d, want red", k ? "after" : "before", c[0], c[1],
                  c[2]);
        busyPixel(&t, 3 * SW / 4, SH / 2, c);
        CHECK_MSG(TBO_IS(c, 0, 1, 0), "resident %s the view: after the bindless store gave %d,%d,%d, want green",
                  k ? "after" : "before", c[0], c[1], c[2]);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        glMakeImageHandleNonResidentARB(h);
        glDeleteTextures(2, tex);
        glDeleteBuffers(1, &buf);
    }

    glDeleteProgram(prog);
    glDeleteProgram(comp);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// The texel-fetch barrier waits for the GPU only when a buffer an RGB32 buffer
// texture copies may have been written by it: an RGB32 texture alone, one
// made and deleted, or a written buffer since deleted, costs nothing.
GPU_TEST(buffer_texture, texel_fetch_barriers_with_no_shader_writes_do_not_wait)
{
    static const float red[3] = { 1, 0, 0 };
    char log[1024];
    MGLTestTarget t;
    GLuint prog, vao, vbo, buf[3], tex[3];
    unsigned char c[4];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    prog = mgl_build_program(BUSY_VS, FS_TBO_RGB, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);
    glGenBuffers(3, buf);
    glGenTextures(3, tex);
    glActiveTexture(GL_TEXTURE0);
    for (int i = 0; i < 3; i++)
    {
        glBindBuffer(GL_TEXTURE_BUFFER, buf[i]);
        glBufferData(GL_TEXTURE_BUFFER, 4096, NULL, GL_DYNAMIC_DRAW);
        glBufferSubData(GL_TEXTURE_BUFFER, 0, sizeof red, red);
        glBindTexture(GL_TEXTURE_BUFFER, tex[i]);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, buf[i]);
    }

    // the third was bound where a shader writes it, then deleted with its
    // texture; the second goes with its texture, never written
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf[2]);
    glBindTexture(GL_TEXTURE_BUFFER, tex[0]);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glViewport(0, 0, SW, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDeleteTextures(2, &tex[1]);
    glDeleteBuffers(2, &buf[1]);
    glFinish();

    GLuint waits = busyStat(MGL_STAT_GPU_WAITS), commits = busyStat(MGL_STAT_COMMITS);

    // each with a draw recorded before it, as in a frame
    for (int i = 0; i < 100; i++)
    {
        glDrawArrays(GL_TRIANGLES, 0, 6);
        if (i & 1)
            glTextureBarrier();
        else
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    }
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);
    CHECK_EQ_UINT(busyStat(MGL_STAT_COMMITS) - commits, 0);

    // and the texture still reads its buffer
    glDrawArrays(GL_TRIANGLES, 0, 6);
    busyPixel(&t, SW / 2, SH / 2, c);
    CHECK_MSG(TBO_IS(c, 1, 0, 0), "after the barriers gave %d,%d,%d, want red", c[0], c[1], c[2]);

    // a buffer that stays bound where a dispatch writes it, once its RGB32
    // view is gone, has no copy for a barrier to wait for; a new view on it,
    // still bound, makes it count again
    {
        static const char *cs =
            "#version 460 core\n"
            "layout(local_size_x = 1) in;\n"
            "layout(std430, binding = 2) buffer B { float v[]; };\n"
            "uniform vec3 colour;\n"
            "void main() { v[0] = colour.r; v[1] = colour.g; v[2] = colour.b; }\n";
        GLuint comp = mgl_build_compute_program(cs, log, sizeof log), wbuf, wtex;
        GLuint w0, c0;

        CHECK_MSG(comp, "%s", log);
        glGenBuffers(1, &wbuf);
        glBindBuffer(GL_TEXTURE_BUFFER, wbuf);
        glBufferData(GL_TEXTURE_BUFFER, 4096, NULL, GL_DYNAMIC_DRAW);
        glGenTextures(1, &wtex);
        glBindTexture(GL_TEXTURE_BUFFER, wtex);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, wbuf);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, wbuf);
        glUseProgram(comp);
        glUniform3f(glGetUniformLocation(comp, "colour"), 1, 0, 1);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
        glDeleteTextures(1, &wtex);

        // the reading texture is tex[0]'s, over buf[0], which nothing writes now
        glBindTexture(GL_TEXTURE_BUFFER, tex[0]);
        glUseProgram(prog);
        glFinish();
        w0 = busyStat(MGL_STAT_GPU_WAITS);
        c0 = busyStat(MGL_STAT_COMMITS);
        for (int i = 0; i < 100; i++)
        {
            glDrawArrays(GL_TRIANGLES, 0, 6);
            glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
        }
        CHECK_MSG(busyStat(MGL_STAT_GPU_WAITS) - w0 == 0, "with the written buffer's view deleted: %u waits",
                  busyStat(MGL_STAT_GPU_WAITS) - w0);
        CHECK_MSG(busyStat(MGL_STAT_COMMITS) - c0 == 0, "with the written buffer's view deleted: %u commits",
                  busyStat(MGL_STAT_COMMITS) - c0);

        // a new view on it, still bound: the next write is read after a barrier
        glGenTextures(1, &wtex);
        glBindTexture(GL_TEXTURE_BUFFER, wtex);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, wbuf);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glUseProgram(comp);
        glUniform3f(glGetUniformLocation(comp, "colour"), 0, 1, 1);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
        glUseProgram(prog);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        busyPixel(&t, SW / 2, SH / 2, c);
        CHECK_MSG(TBO_IS(c, 0, 1, 1), "a new view on the still-bound buffer gave %d,%d,%d, want 0,1,1",
                  c[0], c[1], c[2]);

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, 0);
        glDeleteTextures(1, &wtex);
        glDeleteBuffers(1, &wbuf);
        glDeleteProgram(comp);
    }

    // an image store through another view of the buffer is a GPU write the
    // barrier has to wait for
    {
        static const char *cs =
            "#version 460 core\n"
            "layout(local_size_x = 1) in;\n"
            "layout(rgba32f, binding = 1) uniform writeonly imageBuffer img;\n"
            "void main() { imageStore(img, 0, vec4(0.0, 1.0, 0.0, 0.0)); }\n";
        GLuint comp = mgl_build_compute_program(cs, log, sizeof log), view;

        CHECK_MSG(comp, "%s", log);
        glGenTextures(1, &view);
        glBindTexture(GL_TEXTURE_BUFFER, view);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, buf[0]);
        glBindImageTexture(1, view, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
        glBindTexture(GL_TEXTURE_BUFFER, tex[0]);
        glUseProgram(comp);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
        glUseProgram(prog);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        busyPixel(&t, SW / 2, SH / 2, c);
        CHECK_MSG(TBO_IS(c, 0, 1, 0), "after an image store gave %d,%d,%d, want green", c[0], c[1], c[2]);
        glBindImageTexture(1, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA32F);
        glDeleteTextures(1, &view);
        glDeleteProgram(comp);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(prog);
    glDeleteTextures(1, &tex[0]);
    glDeleteBuffers(1, &buf[0]);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Transform feedback writes its buffers in command order, so a draw after
// glEndTransformFeedback reads what was captured with no barrier (§13.3).
// An RGB32 buffer texture reads a copy of its buffer: the capture has to reach
// the copy, with the texture left bound and with it bound again.
GPU_TEST(buffer_texture, an_rgb32_buffer_transform_feedback_captured_into_is_read_after_end)
{
    static const char *vs =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "uniform vec3 colour;\n"
        "out vec3 captured;\n"
        "void main() { captured = colour; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *varyings[] = { "captured" };
    static const float red[3] = { 1, 0, 0 };
    static const GLfloat colours[2][3] = { { 0, 1, 0 }, { 0, 0, 1 } };
    char log[1024];
    MGLTestTarget t;
    GLuint prog, cap, vs_obj, vao, vbo, buf, tex;
    GLint ok = 0;
    unsigned char c[4];

    if (!mgl_target_create(&t, SW, SH, GL_RGBA8, 0)) SKIP("no target");
    prog = mgl_build_program(BUSY_VS, FS_TBO_RGB, log, sizeof log);
    CHECK_MSG(prog, "%s", log);

    {
        const char *src = vs;

        vs_obj = glCreateShader(GL_VERTEX_SHADER);
        glShaderSource(vs_obj, 1, &src, NULL);
        glCompileShader(vs_obj);
        cap = glCreateProgram();
        glAttachShader(cap, vs_obj);
        glTransformFeedbackVaryings(cap, 1, varyings, GL_INTERLEAVED_ATTRIBS);
        glLinkProgram(cap);
        glGetProgramiv(cap, GL_LINK_STATUS, &ok);
        CHECK_MSG(ok, "capture program did not link");
    }

    vao = mgl_fullscreen_quad(&vbo);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, 4096, NULL, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_TEXTURE_BUFFER, 0, sizeof red, red);
    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, buf);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buf);

    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "colours"), 0);
    glViewport(0, 0, SW, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    busyPixel(&t, SW / 2, SH / 2, c);
    CHECK_MSG(TBO_IS(c, 1, 0, 0), "before any capture gave %d,%d,%d, want red", c[0], c[1], c[2]);

    for (int rebind = 0; rebind < 2; rebind++)
    {
        glUseProgram(cap);
        glUniform3fv(glGetUniformLocation(cap, "colour"), 1, colours[rebind]);
        glEnable(GL_RASTERIZER_DISCARD);
        glBeginTransformFeedback(GL_POINTS);
        glDrawArrays(GL_POINTS, 0, 1);
        glEndTransformFeedback();
        glDisable(GL_RASTERIZER_DISCARD);

        glUseProgram(prog);
        if (rebind)
            glBindTexture(GL_TEXTURE_BUFFER, tex);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        busyPixel(&t, SW / 2, SH / 2, c);
        CHECK_MSG(TBO_IS(c, colours[rebind][0], colours[rebind][1], colours[rebind][2]),
                  "after a capture%s gave %d,%d,%d, want %g,%g,%g", rebind ? ", rebound" : "",
                  c[0], c[1], c[2], colours[rebind][0], colours[rebind][1], colours[rebind][2]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(prog);
    glDeleteProgram(cap);
    glDeleteShader(vs_obj);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

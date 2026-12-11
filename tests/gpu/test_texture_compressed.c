/*
 * test_texture_compressed.c
 * MGL
 *
 * Compressed texture upload, readback and sampling. The blocks below are
 * hand-built rather than produced by an encoder, so the expected texels are
 * known exactly and a decode can be checked against them.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"
#include <stdlib.h>
#include <string.h>

#ifndef GL_COMPRESSED_RED_RGTC1
#define GL_COMPRESSED_RED_RGTC1 0x8DBB
#endif
#ifndef GL_COMPRESSED_RGB_S3TC_DXT1_EXT
#define GL_COMPRESSED_RGB_S3TC_DXT1_EXT 0x83F0
#endif
#ifndef GL_COMPRESSED_RGB8_ETC2
#define GL_COMPRESSED_RGB8_ETC2 0x9274
#endif

/* A BC4 block is 8 bytes: two red endpoints then sixteen 3-bit indices.
   Index 0 selects red0, so an all-zero index field paints the whole 4x4
   block with red0. */
static const unsigned char bc4_white[8]  = { 0xFF, 0x00, 0, 0, 0, 0, 0, 0 };
static const unsigned char bc4_black[8]  = { 0x00, 0xFF, 0, 0, 0, 0, 0, 0 };

/* A BC1 block is 8 bytes: two RGB565 endpoints then sixteen 2-bit indices.
   Index 0 selects colour0. 0xFFFF is white, 0x0000 black. */
static const unsigned char bc1_white[8]  = { 0xFF, 0xFF, 0x00, 0x00, 0, 0, 0, 0 };

static int format_is_advertised(GLenum fmt)
{
    GLint n = 0, i;
    GLint list[128];

    glGetIntegerv(GL_NUM_COMPRESSED_TEXTURE_FORMATS, &n);
    if (n <= 0 || n > (GLint)(sizeof(list) / sizeof(list[0])))
        return 0;

    glGetIntegerv(GL_COMPRESSED_TEXTURE_FORMATS, list);
    for (i = 0; i < n; i++)
        if ((GLenum)list[i] == fmt)
            return 1;

    return 0;
}

/* ---------- what the driver claims to support ---------- */

GPU_TEST(texture_compressed, advertises_a_usable_format_list)
{
    GLint n = 0;

    glGetIntegerv(GL_NUM_COMPRESSED_TEXTURE_FORMATS, &n);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(n > 0);

    // Metal guarantees ETC2 and ASTC on Apple silicon; one of the three
    // families below must be present or nothing here can be tested at all.
    CHECK(format_is_advertised(GL_COMPRESSED_RED_RGTC1) ||
          format_is_advertised(GL_COMPRESSED_RGB_S3TC_DXT1_EXT) ||
          format_is_advertised(GL_COMPRESSED_RGB8_ETC2));
}

GPU_TEST(texture_compressed, format_list_holds_only_specific_formats)
{
    // GL 4.6 core, table 23.53: COMPRESSED_TEXTURE_FORMATS is "the list of
    // supported specific compressed texture formats". The generic formats
    // below are a request to pick a format, not a format, and must not appear.
    static const GLenum generic[] = {
        GL_COMPRESSED_RED, GL_COMPRESSED_RG,
        GL_COMPRESSED_RGB, GL_COMPRESSED_RGBA,
        GL_COMPRESSED_SRGB, GL_COMPRESSED_SRGB_ALPHA,
    };

    for (size_t i = 0; i < sizeof(generic) / sizeof(generic[0]); i++)
        CHECK(!format_is_advertised(generic[i]));
}

/* ---------- upload and byte-exact readback ---------- */

GPU_TEST(texture_compressed, bc4_round_trips_its_bytes)
{
    GLuint t = 0;
    unsigned char got[8];

    if (!format_is_advertised(GL_COMPRESSED_RED_RGTC1))
        SKIP("BC4/RGTC not supported by this device");

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);

    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1,
                           4, 4, 0, sizeof(bc4_white), bc4_white);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    memset(got, 0xCD, sizeof(got));
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(memcmp(got, bc4_white, sizeof(bc4_white)) == 0);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_compressed, bc1_round_trips_its_bytes)
{
    GLuint t = 0;
    unsigned char got[8];

    if (!format_is_advertised(GL_COMPRESSED_RGB_S3TC_DXT1_EXT))
        SKIP("BC1/S3TC not supported by this device");

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);

    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB_S3TC_DXT1_EXT,
                           4, 4, 0, sizeof(bc1_white), bc1_white);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    memset(got, 0xCD, sizeof(got));
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(memcmp(got, bc1_white, sizeof(bc1_white)) == 0);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_compressed, sub_image_lands_in_the_addressed_block)
{
    GLuint t = 0;
    unsigned char src[4 * 8];   /* 16x4 = four 4x4 blocks in a row */
    unsigned char got[4 * 8];
    int b;

    if (!format_is_advertised(GL_COMPRESSED_RED_RGTC1))
        SKIP("BC4/RGTC not supported by this device");

    for (b = 0; b < 4; b++)
        memcpy(src + b * 8, bc4_black, 8);

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1,
                           16, 4, 0, sizeof(src), src);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // replace only the third block, at x = 8
    glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 8, 0, 4, 4,
                              GL_COMPRESSED_RED_RGTC1, 8, bc4_white);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetCompressedTexImage(GL_TEXTURE_2D, 0, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK(memcmp(got + 0 * 8, bc4_black, 8) == 0);
    CHECK(memcmp(got + 1 * 8, bc4_black, 8) == 0);
    CHECK(memcmp(got + 2 * 8, bc4_white, 8) == 0);   /* the one we wrote */
    CHECK(memcmp(got + 3 * 8, bc4_black, 8) == 0);

    glDeleteTextures(1, &t);
}

/* ---------- the level queries ---------- */

GPU_TEST(texture_compressed, level_query_reports_compressed_and_size)
{
    GLuint t = 0;
    GLint is_compressed = -1, size = -1, fmt = 0;

    if (!format_is_advertised(GL_COMPRESSED_RED_RGTC1))
        SKIP("BC4/RGTC not supported by this device");

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1,
                           16, 16, 0, 16 * 8, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED, &is_compressed);
    CHECK_EQ_INT(is_compressed, GL_TRUE);

    // 16x16 at 4x4 blocks is 16 blocks of 8 bytes
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED_IMAGE_SIZE, &size);
    CHECK_EQ_INT(size, 16 * 8);

    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &fmt);
    CHECK_EQ_INT(fmt, GL_COMPRESSED_RED_RGTC1);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_compressed, uncompressed_level_reports_not_compressed)
{
    GLuint t = 0;
    GLint is_compressed = -1;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED, &is_compressed);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(is_compressed, GL_FALSE);

    glDeleteTextures(1, &t);
}

/* ---------- validation ---------- */

GPU_TEST(texture_compressed, rejects_wrong_image_size)
{
    GLuint t = 0;

    if (!format_is_advertised(GL_COMPRESSED_RED_RGTC1))
        SKIP("BC4/RGTC not supported by this device");

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);

    // a 4x4 BC4 level is exactly 8 bytes; anything else is INVALID_VALUE
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1,
                           4, 4, 0, 7, bc4_white);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1,
                           4, 4, 0, 9, bc4_white);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_compressed, rejects_unaligned_sub_image)
{
    GLuint t = 0;

    if (!format_is_advertised(GL_COMPRESSED_RED_RGTC1))
        SKIP("BC4/RGTC not supported by this device");

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1,
                           16, 16, 0, 16 * 8, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // an offset has to sit on a block boundary
    glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 2, 0, 4, 4,
                              GL_COMPRESSED_RED_RGTC1, 8, bc4_white);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 0, 1, 4, 4,
                              GL_COMPRESSED_RED_RGTC1, 8, bc4_white);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_compressed, rejects_generic_internal_format)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);

    // a generic format names no block layout, so it cannot describe the data
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA,
                           4, 4, 0, 8, bc4_white);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDeleteTextures(1, &t);
}

/* ---------- the part that proves the data reached the GPU ---------- */

static const char *kQuadVS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "out vec2 uv;\n"
    "void main() { uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *kSampleFS =
    "#version 460 core\n"
    "in vec2 uv;\n"
    "layout(binding = 0) uniform sampler2D tex;\n"
    "out vec4 frag;\n"
    "void main() { frag = vec4(texture(tex, uv).rgb, 1.0); }\n";

GPU_TEST(texture_compressed, bc4_decodes_when_sampled)
{
    MGLTestTarget target;
    GLuint t = 0, prog = 0, vao = 0, vbo = 0;
    unsigned char *px = NULL, rgba[4];
    char log[512] = { 0 };

    if (!format_is_advertised(GL_COMPRESSED_RED_RGTC1))
        SKIP("BC4/RGTC not supported by this device");

    if (!mgl_target_create(&target, 16, 16, GL_RGBA8, 0))
        SKIP("could not create a render target");

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    // red0 = 0xFF with all-zero indices, so every texel decodes to red = 1.0
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1,
                           4, 4, 0, sizeof(bc4_white), bc4_white);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    prog = mgl_build_program(kQuadVS, kSampleFS, log, sizeof(log));
    if (!prog)
        SKIP("sampler program did not build");

    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&target);
    glViewport(0, 0, target.width, target.height);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, t);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&target);
    if (px)
    {
        mgl_pixel_at(px, &target, 8, 8, rgba);
        // BC4 is single-channel: red comes from the block, green and blue
        // read as 0 and alpha as 1.
        CHECK_EQ_INT(rgba[0], 255);
        CHECK_EQ_INT(rgba[1], 0);
        CHECK_EQ_INT(rgba[2], 0);
        free(px);
    }
    else
    {
        CHECK(0);
    }

    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &t);
    mgl_target_destroy(&target);
}

/* GL reads a compressed texture back through glGetTexImage as plain pixels.
   MGL used to refuse outright, so every RGTC readback in the CTS errored. */
GPU_TEST(texture_compressed, rgtc_reads_back_as_plain_pixels)
{
    const GLsizei w = 8, h = 8;
    GLubyte src[8 * 8], got[8 * 8];
    GLuint tex = 0;
    int worst = 0;

    for (GLsizei y = 0; y < h; y++)
        for (GLsizei x = 0; x < w; x++)
            src[y * w + x] = (GLubyte)(x * 32);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    mgl_drain_errors();

    glTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1, w, h, 0,
                 GL_RED, GL_UNSIGNED_BYTE, src);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    memset(got, 0xAB, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_BYTE, got);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    /* BC4 keeps a 4x4 block to eight levels between two endpoints, so a
       horizontal ramp comes back close but not exact */
    for (GLsizei i = 0; i < w * h; i++)
    {
        int d = (int)got[i] - (int)src[i];

        if (d < 0) d = -d;
        if (d > worst) worst = d;
    }

    CHECK_MSG(worst <= 16, "worst texel is off by %d", worst);

    glDeleteTextures(1, &tex);
}

GPU_TEST(texture_compressed, signed_rgtc2_reads_back_as_plain_pixels)
{
    const GLsizei w = 8, h = 4;
    GLbyte src[8 * 4 * 2], got[8 * 4 * 2];
    GLuint tex = 0;
    int worst = 0;

    for (GLsizei y = 0; y < h; y++)
        for (GLsizei x = 0; x < w; x++)
        {
            src[(y * w + x) * 2 + 0] = (GLbyte)(-120 + x * 30);
            src[(y * w + x) * 2 + 1] = (GLbyte)(100 - y * 40);
        }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    mgl_drain_errors();

    glTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_SIGNED_RG_RGTC2, w, h, 0,
                 GL_RG, GL_BYTE, src);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    memset(got, 0xAB, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RG, GL_BYTE, got);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    for (GLsizei i = 0; i < w * h * 2; i++)
    {
        int d = (int)got[i] - (int)src[i];

        if (d < 0) d = -d;
        if (d > worst) worst = d;
    }

    CHECK_MSG(worst <= 16, "worst texel is off by %d", worst);

    glDeleteTextures(1, &tex);
}

/* glTexStorage2D names a compressed internal format and no client format at
   all. Sizing that through the uncompressed path failed, so the level was
   never allocated and every glCompressedTexSubImage2D into it was refused --
   which is how a glTF scene full of BC5 and BC7 textures loaded nothing. */
GPU_TEST(texture_compressed, immutable_storage_takes_compressed_formats)
{
    static const struct { GLenum fmt; const char *name; } cases[] = {
        { GL_COMPRESSED_RG_RGTC2,               "GL_COMPRESSED_RG_RGTC2" },
        { GL_COMPRESSED_RGBA_BPTC_UNORM,        "GL_COMPRESSED_RGBA_BPTC_UNORM" },
        { GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM,  "GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM" },
    };
    const GLsizei w = 16, h = 16;
    const GLsizei blocks = (w / 4) * (h / 4);
    GLubyte src[16 * 16], got[16 * 16];

    for (GLsizei i = 0; i < (GLsizei)sizeof src; i++)
        src[i] = (GLubyte)(i * 7);

    for (int c = 0; c < 3; c++)
    {
        GLuint tex = 0;
        GLint bytes = blocks * 16;

        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        mgl_drain_errors();

        glTexStorage2D(GL_TEXTURE_2D, 3, cases[c].fmt, w, h);
        CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR, "storage for %s", cases[c].name);

        glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, cases[c].fmt, bytes, src);
        CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR, "sub-image for %s", cases[c].name);

        memset(got, 0, sizeof got);
        glGetCompressedTexImage(GL_TEXTURE_2D, 0, got);
        CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR, "readback for %s", cases[c].name);
        CHECK_MSG(memcmp(src, got, (size_t)bytes) == 0, "%s did not round trip", cases[c].name);

        glDeleteTextures(1, &tex);
    }
}

/* ---------- pixel storage on compressed data ---------- */

// glPixelStorei refused the block parameters outright, and nothing in the
// pixel store could be read back through glGet at all.
GPU_TEST(texture_compressed, block_pixel_store_is_kept_and_answered)
{
    static const GLenum names[] = {
        GL_UNPACK_COMPRESSED_BLOCK_WIDTH, GL_UNPACK_COMPRESSED_BLOCK_HEIGHT,
        GL_UNPACK_COMPRESSED_BLOCK_DEPTH, GL_UNPACK_COMPRESSED_BLOCK_SIZE,
        GL_PACK_COMPRESSED_BLOCK_WIDTH,   GL_PACK_COMPRESSED_BLOCK_HEIGHT,
        GL_PACK_COMPRESSED_BLOCK_DEPTH,   GL_PACK_COMPRESSED_BLOCK_SIZE,
        GL_UNPACK_ROW_LENGTH,             GL_PACK_SKIP_ROWS,
    };

    for (unsigned i = 0; i < sizeof names / sizeof *names; i++)
    {
        GLint got = -1;

        glPixelStorei(names[i], 4 + (GLint)i);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        glGetIntegerv(names[i], &got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_MSG(got == 4 + (GLint)i, "pname 0x%x read back %d, want %d", names[i], got, 4 + (GLint)i);

        glPixelStorei(names[i], 0);
    }
}

// With a block size set, row length and the skips count whole blocks, so a
// 4x4 upload can be taken from the middle of a wider compressed image.
GPU_TEST(texture_compressed, a_block_rectangle_comes_out_of_a_wider_image)
{
    GLuint t = 0;
    unsigned char src[4 * 8], got[8];

    if (!format_is_advertised(GL_COMPRESSED_RED_RGTC1))
        SKIP("BC4/RGTC not supported by this device");

    // a 16x4 image is one row of four 8-byte blocks; each block holds its index
    for (int b = 0; b < 4; b++)
        memset(src + b * 8, 0x10 * (b + 1), 8);

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);

    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_SIZE, 8);
    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_WIDTH, 4);
    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_HEIGHT, 4);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 16);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 8);   // the third block

    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1, 4, 4, 0, 8, src);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_SIZE, 0);
    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_WIDTH, 0);
    glPixelStorei(GL_UNPACK_COMPRESSED_BLOCK_HEIGHT, 0);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);

    memset(got, 0xCD, sizeof got);
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(got[0] == 0x30 && got[7] == 0x30,
              "uploaded block starts 0x%02x - want the third block, 0x30", got[0]);

    glDeleteTextures(1, &t);
}

// A compressed level keeps one row per row of 4x4 blocks. The array upload
// stepped from layer to layer by pixel rows, so every layer after the first
// was read from four times too far in.
GPU_TEST(texture_compressed, each_layer_of_a_compressed_array_is_its_own)
{
    static const char *vs =
        "#version 430 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 430 core\n"
        "uniform sampler2DArray t;\n"
        "uniform int layer;\n"
        "out vec4 o;\n"
        "void main() { o = texture(t, vec3(0.5, 0.5, float(layer))); }\n";
    // one solid colour a layer: red, green, blue, as DXT1 blocks whose every
    // index picks colour 0
    static const GLushort colours[3] = { 0xF800, 0x07E0, 0x001F };
    GLubyte data[3 * 4 * 8];
    GLuint tex = 0, prog, vao, vbo;
    MGLTestTarget t;
    char log[1024];

    for (int l = 0; l < 3; l++)
        for (int b = 0; b < 4; b++)
        {
            GLubyte *blk = data + (l * 4 + b) * 8;

            memset(blk, 0, 8);
            blk[0] = (GLubyte)(colours[l] & 0xFF);
            blk[1] = (GLubyte)(colours[l] >> 8);
        }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glCompressedTexImage3D(GL_TEXTURE_2D_ARRAY, 0, 0x83F0 /* RGB_S3TC_DXT1 */, 8, 8, 3, 0, sizeof data, data);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "program did not build: %s", log);

    if (prog && mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
    {
        mgl_target_bind(&t);
        glViewport(0, 0, 8, 8);
        vao = mgl_fullscreen_quad(&vbo);
        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog, "t"), 0);

        for (int l = 0; l < 3; l++)
        {
            unsigned char c[4] = { 0 };
            unsigned char *px;

            glUniform1i(glGetUniformLocation(prog, "layer"), l);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            px = mgl_read_rgba8(&t);

            if (px)
            {
                mgl_pixel_at(px, &t, 4, 4, c);
                CHECK_MSG(c[l] > 200 && c[(l + 1) % 3] < 50 && c[(l + 2) % 3] < 50,
                          "layer %d drew %d,%d,%d", l, c[0], c[1], c[2]);
                free(px);
            }
        }

        glUseProgram(0);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
        mgl_target_destroy(&t);
    }

    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
}

/* Plain pixels compressed on upload still start where the unpack skips say. */
GPU_TEST(texture_compressed, rgtc_upload_honours_unpack_skips)
{
    GLubyte src[9 * 9], got[8 * 8];
    GLuint tex = 0;

    /* the first row and column are skipped; the 8x8 image is all 200 */
    for (int y = 0; y < 9; y++)
        for (int x = 0; x < 9; x++)
            src[y * 9 + x] = (x == 0 || y == 0) ? 0 : 200;

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 9);
    glPixelStorei(GL_UNPACK_SKIP_ROWS, 1);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 1);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1, 8, 8, 0, GL_RED, GL_UNSIGNED_BYTE, src);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);

    memset(got, 0, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_BYTE, got);

    for (int k = 0; k < 64; k++)
        if (got[k] < 198 || got[k] > 202)
        {
            CHECK_MSG(0, "texel %d read %u, want 200", k, got[k]);
            break;
        }

    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glDeleteTextures(1, &tex);
}

/* GL 4.6 8.5 and table 8.17: no depth, stencil or RGTC in a 3D texture. */
GPU_TEST(texture_compressed, three_d_refuses_depth_and_rgtc)
{
    GLuint tex = 0;
    GLubyte zeros[64] = {0};

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_3D, tex);
    mgl_drain_errors();

    glTexImage3D(GL_TEXTURE_3D, 0, GL_COMPRESSED_RED_RGTC1, 4, 4, 1, 0, GL_RED, GL_UNSIGNED_BYTE, zeros);
    CHECK_EQ_UINT(GL_INVALID_OPERATION, glGetError());
    glTexImage3D(GL_TEXTURE_3D, 0, GL_DEPTH_COMPONENT24, 4, 4, 1, 0, GL_DEPTH_COMPONENT, GL_FLOAT, NULL);
    CHECK_EQ_UINT(GL_INVALID_OPERATION, glGetError());
    glTexStorage3D(GL_TEXTURE_3D, 1, GL_DEPTH24_STENCIL8, 4, 4, 1);
    CHECK_EQ_UINT(GL_INVALID_OPERATION, glGetError());
    glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8, 4, 4, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, zeros);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glDeleteTextures(1, &tex);
}

/* UNPACK_SWAP_BYTES applies to pixels compressed on upload too. */
GPU_TEST(texture_compressed, rgtc_upload_honours_swap_bytes)
{
    GLushort src[8 * 8];
    GLubyte got[8 * 8];
    GLuint tex = 0;

    /* 0x8080 is the same either way round, so use one that is not */
    for (int k = 0; k < 64; k++)
        src[k] = 0x00c8;    /* stored swapped: reads as 0xc800 */

    glPixelStorei(GL_UNPACK_SWAP_BYTES, GL_TRUE);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1, 8, 8, 0, GL_RED, GL_UNSIGNED_SHORT, src);
    glPixelStorei(GL_UNPACK_SWAP_BYTES, GL_FALSE);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    memset(got, 0, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_BYTE, got);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);

    /* 0xc800 / 0xffff is about 200 / 255 */
    CHECK_MSG(got[0] >= 198 && got[0] <= 202, "texel 0 read %u, want about 200", got[0]);

    glDeleteTextures(1, &tex);
}

/* ASTC is advertised, since Apple GPUs decode it themselves. One constant-
   colour block ("void extent") of magenta has to sample as magenta. */
GPU_TEST(texture_compressed, astc_decodes_when_sampled)
{
    static const unsigned char magenta[16] = {
        0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0xFF, 0xFF, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
    };
    MGLTestTarget target;
    GLuint t = 0, prog = 0, vao = 0, vbo = 0;
    unsigned char *px = NULL, rgba[4] = { 0 };
    char log[512] = { 0 };
    int listed = 0;
    GLint n = 0;

    glGetIntegerv(GL_NUM_EXTENSIONS, &n);
    for (GLint i = 0; i < n; i++)
        if (!strcmp((const char *)glGetStringi(GL_EXTENSIONS, (GLuint)i), "GL_KHR_texture_compression_astc_ldr"))
            listed = 1;
    CHECK(listed);

    if (!mgl_target_create(&target, 16, 16, GL_RGBA8, 0))
        SKIP("could not create a render target");

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, 0x93B0 /* GL_COMPRESSED_RGBA_ASTC_4x4_KHR */,
                           4, 4, 0, sizeof(magenta), magenta);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    prog = mgl_build_program(kQuadVS, kSampleFS, log, sizeof(log));
    CHECK_MSG(prog != 0, "sampler program did not build: %s", log);

    vao = mgl_fullscreen_quad(&vbo);

    mgl_target_bind(&target);
    glViewport(0, 0, target.width, target.height);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, t);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&target);
    if (px)
    {
        mgl_pixel_at(px, &target, 8, 8, rgba);
        free(px);
    }
    CHECK_MSG(rgba[0] == 255 && rgba[1] == 0 && rgba[2] == 255, "sampled %d,%d,%d", rgba[0], rgba[1], rgba[2]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &t);
    mgl_target_destroy(&target);
}

/* Plain pixels given to glTexSubImage2D on an RGTC texture are compressed on
   the way in, as glTexImage2D already did; it was refused instead. */
GPU_TEST(texture_compressed, rgtc_sub_image_compresses_plain_pixels)
{
    GLubyte red[8 * 8], back[8 * 8];
    GLuint t = 0;

    for (int i = 0; i < 8 * 8; i++)
        red[i] = (GLubyte)(i < 32 ? 255 : 0);

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_COMPRESSED_RED_RGTC1, 8, 8);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 8, 8, GL_RED, GL_UNSIGNED_BYTE, red);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    memset(back, 7, sizeof back);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_BYTE, back);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(back[0], 255);
    CHECK_EQ_INT(back[63], 0);

    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glDeleteTextures(1, &t);
}

// Plain pixels into a BPTC texture are compressed by MGL, as GL asks of the
// driver; sampling one flat colour gives that colour back
static void bptcRoundTrip(GLenum internalformat, GLenum target_format, const GLfloat want[3], GLfloat tol)
{
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 410\n"
        "uniform sampler2D t;\n"
        "out vec4 o;\n"
        "void main() { o = texture(t, vec2(0.5)); }\n";
    GLfloat src[8 * 8 * 4], got[4] = { -1, -1, -1, -1 };
    GLuint tex, fbo, rb, prog, vao, vbo;
    char log[1024];

    for (int i = 0; i < 8 * 8; i++)
    {
        src[i * 4 + 0] = want[0];
        src[i * 4 + 1] = want[1];
        src[i * 4 + 2] = want[2];
        src[i * 4 + 3] = 1.0f;
    }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, internalformat, 8, 8, 0, GL_RGBA, GL_FLOAT, src);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // and a sub-image into it, the call the CTS makes
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 8, 8, GL_RGBA, GL_FLOAT, src);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorage(GL_RENDERBUFFER, target_format, 4, 4);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    glViewport(0, 0, 4, 4);

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "t"), 0);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glReadPixels(1, 1, 1, 1, GL_RGBA, GL_FLOAT, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    for (int c = 0; c < 3; c++)
        CHECK_MSG(fabsf(got[c] - want[c]) <= tol * fmaxf(1.0f, fabsf(want[c])),
                  "0x%x channel %d read %g, want %g", internalformat, c, got[c], want[c]);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteRenderbuffers(1, &rb);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
}

GPU_TEST(texture_compressed, bptc_compresses_plain_pixels)
{
    bptcRoundTrip(GL_COMPRESSED_RGBA_BPTC_UNORM, GL_RGBA8, (const GLfloat[3]){ 0.8f, 0.4f, 0.2f }, 2.0f / 255.0f);
    // one BC6H endpoint step is 31 half-float steps unsigned and 62 signed
    bptcRoundTrip(GL_COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT, GL_RGBA32F, (const GLfloat[3]){ 1.5f, 0.25f, 3.0f }, 0.02f);
    bptcRoundTrip(GL_COMPRESSED_RGB_BPTC_SIGNED_FLOAT, GL_RGBA32F, (const GLfloat[3]){ -1.5f, 0.25f, 3.0f }, 0.04f);
}

/* Plain pixels into an S3TC format are compressed on the way in, as Apple's
   driver does; PrusaSlicer's toolbars upload their textures this way. */
GPU_TEST(texture_compressed, s3tc_compresses_plain_pixels)
{
    static const GLenum formats[4] = { GL_COMPRESSED_RGB_S3TC_DXT1_EXT, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT,
                                       GL_COMPRESSED_RGBA_S3TC_DXT3_EXT, GL_COMPRESSED_RGBA_S3TC_DXT5_EXT };
    const GLsizei w = 12, h = 7;
    GLubyte src[12 * 7 * 4], got[12 * 7 * 4];

    for (GLsizei i = 0; i < w * h; i++)
    {
        src[i * 4 + 0] = (GLubyte)(i % w * 20);
        src[i * 4 + 1] = 100;
        src[i * 4 + 2] = 50;
        src[i * 4 + 3] = 200;
    }

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);

    for (int f = 0; f < 4; f++)
    {
        GLuint tex = 0;
        int worst = 0;

        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        mgl_drain_errors();
        glTexImage2D(GL_TEXTURE_2D, 0, formats[f], w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
        CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

        memset(got, 0, sizeof got);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);
        CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

        /* the colour is kept to 5:6:5 points on a line, the alpha to steps */
        for (GLsizei i = 0; i < w * h * 4; i++)
        {
            int d = abs((int)got[i] - (int)src[i]);

            if (f < 2 && (i & 3) == 3)
                continue;
            if (d > worst)
                worst = d;
        }
        CHECK_MSG(worst <= 24, "format 0x%x: worst channel is off by %d", formats[f], worst);
        glDeleteTextures(1, &tex);
    }
}

/* ---------- readback into a pack buffer a pending draw reads ---------- */

// Reading a texture into a pack buffer is a CPU write into that buffer: a draw
// recorded before it still reads the old bytes. The buffer here is a 1 MiB
// uniform buffer, too large to be renamed, so a write is staged or waits.

#define PK_W 32
#define PK_H 32

typedef struct {
    MGLTestTarget t;
    GLuint prog, vao, vbo, buf, tex;
} PackScene;

static GLuint pkStat(GLenum which)
{
    GLuint v = 0;

    MGLget(NULL, which, &v);
    return v;
}

// a draw that is green where the uniform block's first word is want, else red,
// and a 4x4 RGTC1 texture made of block
static int pkSceneMake(PackScene *s, GLuint want, const unsigned char block[8])
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    char fs[512], log[1024];
    void *zeros = calloc(1, 1 << 20);

    snprintf(fs, sizeof fs,
             "#version 460 core\n"
             "layout(std140, binding = 0) uniform B { uvec4 w; };\n"
             "layout(location = 0) out vec4 frag;\n"
             "void main() { frag = w.x == %uu ? vec4(0, 1, 0, 1) : vec4(1, 0, 0, 1); }\n", want);

    memset(s, 0, sizeof *s);
    if (!mgl_target_create(&s->t, PK_W, PK_H, GL_RGBA8, 0))
    {
        free(zeros);
        return 0;
    }

    s->prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(s->prog, "%s", log);
    s->vao = mgl_fullscreen_quad(&s->vbo);

    glGenBuffers(1, &s->buf);
    glBindBuffer(GL_UNIFORM_BUFFER, s->buf);
    glBufferData(GL_UNIFORM_BUFFER, 1 << 20, zeros, GL_DYNAMIC_DRAW);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, s->buf, 0, 16);
    free(zeros);

    glGenTextures(1, &s->tex);
    glBindTexture(GL_TEXTURE_2D, s->tex);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1, 4, 4, 0, 8, block);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    mgl_target_bind(&s->t);
    glBindVertexArray(s->vao);
    glUseProgram(s->prog);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    return 1;
}

static void pkDraw(int right)
{
    glViewport(right ? PK_W / 2 : 0, 0, PK_W / 2, PK_H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

// 1 green, 0 red, -1 anything else
static int pkHalf(const PackScene *s, int right)
{
    unsigned char *px, c[4] = { 0, 0, 0, 0 };

    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    px = mgl_read_rgba8(&s->t);

    if (px)
        mgl_pixel_at(px, &s->t, right ? 3 * PK_W / 4 : PK_W / 4, PK_H / 2, c);
    free(px);

    if (c[0] < 64 && c[1] > 192)
        return 1;
    if (c[0] > 192 && c[1] < 64)
        return 0;
    return -1;
}

static void pkSceneFree(PackScene *s)
{
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glDeleteTextures(1, &s->tex);
    glDeleteBuffers(1, &s->buf);
    glDeleteProgram(s->prog);
    glDeleteVertexArrays(1, &s->vao);
    glDeleteBuffers(1, &s->vbo);
    mgl_target_destroy(&s->t);
}

GPU_TEST(texture_compressed, a_compressed_image_read_into_a_pack_buffer_lands_after_draws_that_read_it)
{
    static const unsigned char block[8] = { 0x11, 0x22, 0x33, 0x44, 0, 0, 0, 0 };
    PackScene s;

    if (!format_is_advertised(GL_COMPRESSED_RED_RGTC1))
        SKIP("RGTC1 not advertised");
    if (!pkSceneMake(&s, 0x44332211u, block)) SKIP("no target");

    pkDraw(0);

    GLuint staged = pkStat(MGL_STAT_STAGED_BUFFER_WRITES), waits = pkStat(MGL_STAT_GPU_WAITS);

    glBindBuffer(GL_PIXEL_PACK_BUFFER, s.buf);
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, (void *)0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    pkDraw(1);

    CHECK_EQ_UINT(pkStat(MGL_STAT_STAGED_BUFFER_WRITES) - staged, 1);
    CHECK_EQ_UINT(pkStat(MGL_STAT_GPU_WAITS) - waits, 0);
    CHECK_MSG(pkHalf(&s, 0) == 0, "the draw before the read saw its blocks, want the old zero (red)");
    CHECK_MSG(pkHalf(&s, 1) == 1, "the draw after the read did not see its blocks (want green)");

    pkSceneFree(&s);
}

GPU_TEST(texture_compressed, an_rgtc_image_read_into_a_pack_buffer_lands_after_draws_that_read_it)
{
    static const unsigned char block[8] = { 0x80, 0x80, 0, 0, 0, 0, 0, 0 };
    PackScene s;

    if (!format_is_advertised(GL_COMPRESSED_RED_RGTC1))
        SKIP("RGTC1 not advertised");
    if (!pkSceneMake(&s, 0x80808080u, block)) SKIP("no target");

    pkDraw(0);

    GLuint waits = pkStat(MGL_STAT_GPU_WAITS);

    // every texel is 0x80, so each 4-byte row of the read is 0x80808080
    glBindBuffer(GL_PIXEL_PACK_BUFFER, s.buf);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_BYTE, (void *)0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // a pack buffer too large to rename waits once for the draw; a bound, as
    // the wait counts only if the buffer it commits is still running when
    // checked; the left half below shows the draw kept its bytes
    CHECK_MSG(pkStat(MGL_STAT_GPU_WAITS) - waits <= 1, "the read waited %u times, want at most 1",
              pkStat(MGL_STAT_GPU_WAITS) - waits);
    pkDraw(1);

    CHECK_MSG(pkHalf(&s, 0) == 0, "the draw before the read saw its texels, want the old zero (red)");
    CHECK_MSG(pkHalf(&s, 1) == 1, "the draw after the read did not see its texels (want green)");

    pkSceneFree(&s);
}

// With a pixel pack buffer bound, glGetCompressedTextureSubImage takes its
// pointer as an offset into the buffer, like every other read-back (GL 4.6
// section 8.11). It used to write through the offset as an address.
GPU_TEST(texture_compressed, a_compressed_sub_image_lands_in_the_bound_pack_buffer)
{
    static const unsigned char blocks[16] = { 0x11, 0x22, 0, 0, 0, 0, 0, 0,
                                              0x33, 0x44, 0, 0, 0, 0, 0, 0 };
    static const unsigned char fill[24] = { 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE,
                                            0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE,
                                            0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE, 0xEE };
    unsigned char got[24];
    GLuint tex = 0, pbo = 0;

    if (!format_is_advertised(GL_COMPRESSED_RED_RGTC1))
        SKIP("RGTC1 not advertised");

    // an 8x4 level: two blocks side by side
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1, 8, 4, 0, sizeof blocks, blocks);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_PACK_BUFFER, sizeof fill, fill, GL_STREAM_READ);

    // the second block at offset 8, the first at offset 0 (a NULL pointer)
    glGetCompressedTextureSubImage(tex, 0, 4, 0, 0, 4, 4, 1, 8, (void *)(uintptr_t)8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetCompressedTextureSubImage(tex, 0, 0, 0, 0, 4, 4, 1, 8, (void *)0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // past the end of the buffer: nothing written
    glGetCompressedTextureSubImage(tex, 0, 0, 0, 0, 4, 4, 1, 8, (void *)(uintptr_t)20);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glBindBuffer(GL_COPY_READ_BUFFER, pbo);
    glGetBufferSubData(GL_COPY_READ_BUFFER, 0, sizeof got, got);
    CHECK(memcmp(got, blocks + 0, 8) == 0);
    CHECK(memcmp(got + 8, blocks + 8, 8) == 0);
    CHECK(memcmp(got + 16, fill + 16, 8) == 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteBuffers(1, &pbo);
    glDeleteTextures(1, &tex);
}

// GL 4.6 section 6.3.2: a buffer mapped with GL_MAP_PERSISTENT_BIT may be
// used by other commands, as a pack buffer too. Each texture read-back takes
// one (glReadPixels already did), and the bytes are seen through the map; an
// ordinary map is still refused.
GPU_TEST(texture_compressed, every_read_back_packs_into_a_persistently_mapped_buffer)
{
    static const unsigned char blocks[16] = { 0x11, 0x22, 0, 0, 0, 0, 0, 0,
                                              0x33, 0x44, 0, 0, 0, 0, 0, 0 };
    const GLbitfield flags = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    unsigned char want_plain[32];
    GLuint tex = 0, pbo = 0, plain = 0;
    const unsigned char *map;

    if (!format_is_advertised(GL_COMPRESSED_RED_RGTC1))
        SKIP("RGTC1 not advertised");

    // an 8x4 level: two blocks side by side, every texel of the first 0x11
    // and of the second 0x33
    for (int i = 0; i < 32; i++)
        want_plain[i] = (i % 8) < 4 ? 0x11 : 0x33;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1, 8, 4, 0, sizeof blocks, blocks);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo);
    glBufferStorage(GL_PIXEL_PACK_BUFFER, 80, NULL, flags);
    map = (const unsigned char *)glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, 80, flags);
    CHECK(map != NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    if (!map)
    {
        glDeleteBuffers(1, &pbo);
        glDeleteTextures(1, &tex);
        return;
    }

    glGetCompressedTexImage(GL_TEXTURE_2D, 0, (void *)0);
    CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR, "glGetCompressedTexImage refused the persistent map");
    glGetCompressedTextureSubImage(tex, 0, 4, 0, 0, 4, 4, 1, 8, (void *)(uintptr_t)16);
    CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR, "glGetCompressedTextureSubImage refused the persistent map");
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_BYTE, (void *)(uintptr_t)24);
    CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR, "glGetTexImage refused the persistent map");
    glGetTextureSubImage(tex, 0, 4, 0, 0, 4, 4, 1, GL_RED, GL_UNSIGNED_BYTE, 16, (void *)(uintptr_t)56);
    CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR, "glGetTextureSubImage refused the persistent map");
    glFinish();

    CHECK_MSG(memcmp(map, blocks, 16) == 0, "glGetCompressedTexImage's blocks are not in the map");
    CHECK_MSG(memcmp(map + 16, blocks + 8, 8) == 0, "glGetCompressedTextureSubImage's block is not in the map");
    CHECK_MSG(memcmp(map + 24, want_plain, 32) == 0, "glGetTexImage's texels are not in the map");
    for (int i = 0; i < 16; i++)
        CHECK_MSG(map[56 + i] == 0x33, "glGetTextureSubImage texel %d is 0x%x, want 0x33", i, map[56 + i]);
    glUnmapBuffer(GL_PIXEL_PACK_BUFFER);

    // an ordinary map is still in the way
    glGenBuffers(1, &plain);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, plain);
    glBufferData(GL_PIXEL_PACK_BUFFER, 80, NULL, GL_STREAM_READ);
    glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, 80, GL_MAP_READ_BIT);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, (void *)0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glGetCompressedTextureSubImage(tex, 0, 4, 0, 0, 4, 4, 1, 8, (void *)0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_BYTE, (void *)0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glGetTextureSubImage(tex, 0, 4, 0, 0, 4, 4, 1, GL_RED, GL_UNSIGNED_BYTE, 16, (void *)0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glUnmapBuffer(GL_PIXEL_PACK_BUFFER);

    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glDeleteBuffers(1, &plain);
    glDeleteBuffers(1, &pbo);
    glDeleteTextures(1, &tex);
}

/* ---------- a sub-image over blocks the GPU wrote ---------- */

// A compressed sub-image replaces its own blocks and no others. Blocks the GPU
// copied into the level stay as they are, and the copy lands after the draws
// recorded before it. MGL used to make the whole texture again from its CPU
// copy, which never saw what the GPU copied in.

#define DX_RED   0xF800
#define DX_GREEN 0x07E0
#define DX_BLUE  0x001F
#define DX_MAX(a, b) ((a) > (b) ? (a) : (b))

// DXT1 blocks of one colour: every index picks colour 0
static void dxSolid(GLubyte *blocks, int n, GLushort colour)
{
    for (int b = 0; b < n; b++)
    {
        memset(blocks + b * 8, 0, 8);
        blocks[b * 8 + 0] = (GLubyte)(colour & 0xFF);
        blocks[b * 8 + 1] = (GLubyte)(colour >> 8);
    }
}

// a 16x8 target; a draw fetches one image of the texture texel for pixel into
// the 8x8 square at origin x
typedef struct {
    MGLTestTarget t;
    GLuint prog, vao, vbo;
} DxScene;

static int dxSceneMake(DxScene *s, int array)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    char fs[512], log[1024];

    snprintf(fs, sizeof fs,
             "#version 460 core\n"
             "uniform %s t;\n"
             "uniform int lod, layer, origin;\n"
             "out vec4 o;\n"
             "void main() { ivec2 p = ivec2(gl_FragCoord.xy) - ivec2(origin, 0);\n"
             "    o = texelFetch(t, %s, lod); }\n",
             array ? "sampler2DArray" : "sampler2D", array ? "ivec3(p, layer)" : "p");

    memset(s, 0, sizeof *s);
    if (!mgl_target_create(&s->t, 16, 8, GL_RGBA8, 0))
        return 0;

    s->prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(s->prog, "%s", log);
    s->vao = mgl_fullscreen_quad(&s->vbo);
    return s->prog != 0;
}

static void dxDraw(DxScene *s, GLenum target, GLuint tex, int lod, int layer, int origin, int size)
{
    mgl_target_bind(&s->t);
    glViewport(origin, 0, size, size);
    glUseProgram(s->prog);
    glBindVertexArray(s->vao);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(target, tex);
    glUniform1i(glGetUniformLocation(s->prog, "t"), 0);
    glUniform1i(glGetUniformLocation(s->prog, "lod"), lod);
    glUniform1i(glGetUniformLocation(s->prog, "layer"), layer);
    glUniform1i(glGetUniformLocation(s->prog, "origin"), origin);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

// 'r', 'g', 'b' or '?' at x, y of the last read
static char dxColour(const unsigned char *px, const MGLTestTarget *t, int x, int y)
{
    unsigned char c[4];

    mgl_pixel_at(px, t, x, y, c);
    if (c[0] > 200 && c[1] < 60 && c[2] < 60) return 'r';
    if (c[1] > 200 && c[0] < 60 && c[2] < 60) return 'g';
    if (c[2] > 200 && c[0] < 60 && c[1] < 60) return 'b';
    return '?';
}

static void dxSceneFree(DxScene *s)
{
    glUseProgram(0);
    glDeleteProgram(s->prog);
    glDeleteVertexArrays(1, &s->vao);
    glDeleteBuffers(1, &s->vbo);
    mgl_target_destroy(&s->t);
}

// a 2D texture of w x h, levels levels, every level blue; level copied red by
// the GPU from another texture
static GLuint dxCopiedRed(int w, int h, int levels, int level)
{
    GLubyte blocks[64 * 8];
    GLuint tex, red;
    int lw = w >> level, lh = h >> level;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    for (int l = 0; l < levels; l++)
    {
        int bw = DX_MAX(((w >> l) + 3) / 4, 1), bh = DX_MAX(((h >> l) + 3) / 4, 1);

        dxSolid(blocks, bw * bh, DX_BLUE);
        glCompressedTexImage2D(GL_TEXTURE_2D, l, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, DX_MAX(w >> l, 1), DX_MAX(h >> l, 1),
                               0, bw * bh * 8, blocks);
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, levels - 1);

    glGenTextures(1, &red);
    glBindTexture(GL_TEXTURE_2D, red);
    dxSolid(blocks, ((lw + 3) / 4) * ((lh + 3) / 4), DX_RED);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, lw, lh, 0,
                           ((lw + 3) / 4) * ((lh + 3) / 4) * 8, blocks);
    // a copy needs a complete source
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glCopyImageSubData(red, GL_TEXTURE_2D, 0, 0, 0, 0, tex, GL_TEXTURE_2D, level, 0, 0, 0, lw, lh, 1);
    glDeleteTextures(1, &red);
    glBindTexture(GL_TEXTURE_2D, tex);
    return tex;
}

GPU_TEST(texture_compressed, a_compressed_sub_image_keeps_blocks_the_gpu_copied_in)
{
    DxScene s;
    GLubyte green[8];
    GLuint tex;
    unsigned char *px;

    if (!format_is_advertised(GL_COMPRESSED_RGB_S3TC_DXT1_EXT))
        SKIP("BC1/S3TC not supported by this device");
    if (!dxSceneMake(&s, 0)) { CHECK(0); return; }

    tex = dxCopiedRed(8, 8, 1, 0);
    glFinish();
    dxSolid(green, 1, DX_GREEN);
    glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 4, 4, 4, 4, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    dxDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 0, 8);

    px = mgl_read_rgba8(&s.t);
    CHECK(px != NULL);
    if (px)
    {
        CHECK_MSG(dxColour(px, &s.t, 1, 1) == 'r', "a copied block reads %c, want r", dxColour(px, &s.t, 1, 1));
        CHECK_MSG(dxColour(px, &s.t, 5, 1) == 'r', "a copied block reads %c, want r", dxColour(px, &s.t, 5, 1));
        CHECK_MSG(dxColour(px, &s.t, 6, 6) == 'g', "the replaced block reads %c, want g", dxColour(px, &s.t, 6, 6));
        free(px);
    }

    glDeleteTextures(1, &tex);
    dxSceneFree(&s);
}

GPU_TEST(texture_compressed, a_compressed_sub_image_lands_between_draws_that_sample_it)
{
    DxScene s;
    GLubyte green[8];
    GLuint tex;
    unsigned char *px;

    if (!format_is_advertised(GL_COMPRESSED_RGB_S3TC_DXT1_EXT))
        SKIP("BC1/S3TC not supported by this device");
    if (!dxSceneMake(&s, 0)) { CHECK(0); return; }

    tex = dxCopiedRed(8, 8, 1, 0);
    dxSolid(green, 1, DX_GREEN);

    // nothing waits between the draws and the sub-image
    dxDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 0, 8);
    glCompressedTextureSubImage2D(tex, 0, 4, 4, 4, 4, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
    dxDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 8, 8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&s.t);
    CHECK(px != NULL);
    if (px)
    {
        CHECK_MSG(dxColour(px, &s.t, 6, 6) == 'r', "the first draw read %c, want the copied r", dxColour(px, &s.t, 6, 6));
        CHECK_MSG(dxColour(px, &s.t, 9, 1) == 'r', "the second draw read %c, want the copied r", dxColour(px, &s.t, 9, 1));
        CHECK_MSG(dxColour(px, &s.t, 14, 6) == 'g', "the second draw read %c, want the new g", dxColour(px, &s.t, 14, 6));
        free(px);
    }

    glDeleteTextures(1, &tex);
    dxSceneFree(&s);
}

GPU_TEST(texture_compressed, a_compressed_sub_image_reaches_a_mip_level)
{
    DxScene s;
    GLubyte green[8];
    GLuint tex;
    unsigned char *px;

    if (!format_is_advertised(GL_COMPRESSED_RGB_S3TC_DXT1_EXT))
        SKIP("BC1/S3TC not supported by this device");
    if (!dxSceneMake(&s, 0)) { CHECK(0); return; }

    // level 1 of a 16x16 texture is 8x8, copied red
    tex = dxCopiedRed(16, 16, 3, 1);
    glFinish();
    dxSolid(green, 1, DX_GREEN);
    glCompressedTexSubImage2D(GL_TEXTURE_2D, 1, 4, 0, 4, 4, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    dxDraw(&s, GL_TEXTURE_2D, tex, 1, 0, 0, 8);
    dxDraw(&s, GL_TEXTURE_2D, tex, 2, 0, 8, 4);

    px = mgl_read_rgba8(&s.t);
    CHECK(px != NULL);
    if (px)
    {
        CHECK_MSG(dxColour(px, &s.t, 1, 6) == 'r', "level 1 kept %c, want r", dxColour(px, &s.t, 1, 6));
        CHECK_MSG(dxColour(px, &s.t, 6, 1) == 'g', "level 1 replaced %c, want g", dxColour(px, &s.t, 6, 1));
        CHECK_MSG(dxColour(px, &s.t, 9, 1) == 'b', "level 2 reads %c, want its own b", dxColour(px, &s.t, 9, 1));
        free(px);
    }

    glDeleteTextures(1, &tex);
    dxSceneFree(&s);
}

GPU_TEST(texture_compressed, a_compressed_sub_image_reaches_one_array_layer)
{
    DxScene s;
    GLubyte blocks[3 * 4 * 8], green[8];
    GLuint tex, red;
    unsigned char *px;

    if (!format_is_advertised(GL_COMPRESSED_RGB_S3TC_DXT1_EXT))
        SKIP("BC1/S3TC not supported by this device");
    if (!dxSceneMake(&s, 1)) { CHECK(0); return; }

    // three 8x8 blue layers; the GPU copies red into layers 1 and 2
    dxSolid(blocks, 3 * 4, DX_BLUE);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    glCompressedTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, 8, 3, 0, sizeof blocks, blocks);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    dxSolid(blocks, 4, DX_RED);
    glGenTextures(1, &red);
    glBindTexture(GL_TEXTURE_2D, red);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, 8, 0, 4 * 8, blocks);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glCopyImageSubData(red, GL_TEXTURE_2D, 0, 0, 0, 0, tex, GL_TEXTURE_2D_ARRAY, 0, 0, 0, 1, 8, 8, 1);
    glCopyImageSubData(red, GL_TEXTURE_2D, 0, 0, 0, 0, tex, GL_TEXTURE_2D_ARRAY, 0, 0, 0, 2, 8, 8, 1);
    glDeleteTextures(1, &red);
    glFinish();

    dxSolid(green, 1, DX_GREEN);
    glCompressedTextureSubImage3D(tex, 0, 0, 4, 2, 4, 4, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    dxDraw(&s, GL_TEXTURE_2D_ARRAY, tex, 0, 2, 0, 8);
    dxDraw(&s, GL_TEXTURE_2D_ARRAY, tex, 0, 1, 8, 8);

    px = mgl_read_rgba8(&s.t);
    CHECK(px != NULL);
    if (px)
    {
        CHECK_MSG(dxColour(px, &s.t, 1, 6) == 'g', "layer 2's replaced block reads %c, want g", dxColour(px, &s.t, 1, 6));
        CHECK_MSG(dxColour(px, &s.t, 6, 1) == 'r', "layer 2 kept %c, want r", dxColour(px, &s.t, 6, 1));
        CHECK_MSG(dxColour(px, &s.t, 9, 6) == 'r', "layer 1 reads %c, want r", dxColour(px, &s.t, 9, 6));
        free(px);
    }

    glDeleteTextures(1, &tex);
    dxSceneFree(&s);
}

// the edge blocks of a 6x6 level hold 2x2 texels
GPU_TEST(texture_compressed, a_compressed_sub_image_at_the_edge_of_an_npot_level)
{
    DxScene s;
    GLubyte green[8];
    GLuint tex;
    unsigned char *px;

    if (!format_is_advertised(GL_COMPRESSED_RGB_S3TC_DXT1_EXT))
        SKIP("BC1/S3TC not supported by this device");
    if (!dxSceneMake(&s, 0)) { CHECK(0); return; }

    tex = dxCopiedRed(6, 6, 1, 0);
    glFinish();
    dxSolid(green, 1, DX_GREEN);
    glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 4, 4, 2, 2, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    dxDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 0, 6);

    px = mgl_read_rgba8(&s.t);
    CHECK(px != NULL);
    if (px)
    {
        CHECK_MSG(dxColour(px, &s.t, 1, 1) == 'r', "a copied block reads %c, want r", dxColour(px, &s.t, 1, 1));
        CHECK_MSG(dxColour(px, &s.t, 5, 1) == 'r', "a copied edge block reads %c, want r", dxColour(px, &s.t, 5, 1));
        CHECK_MSG(dxColour(px, &s.t, 5, 5) == 'g', "the replaced corner reads %c, want g", dxColour(px, &s.t, 5, 5));
        free(px);
    }

    glDeleteTextures(1, &tex);
    dxSceneFree(&s);
}

GPU_TEST(texture_compressed, a_compressed_sub_image_does_not_make_the_texture_again)
{
    DxScene s;
    GLubyte green[8];
    GLuint tex, before;

    if (!format_is_advertised(GL_COMPRESSED_RGB_S3TC_DXT1_EXT))
        SKIP("BC1/S3TC not supported by this device");
    if (!dxSceneMake(&s, 0)) { CHECK(0); return; }

    tex = dxCopiedRed(8, 8, 1, 0);
    dxDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 0, 8);
    dxSolid(green, 1, DX_GREEN);

    before = pkStat(MGL_STAT_TEXTURE_REFILLS);
    for (int i = 0; i < 4; i++)
    {
        glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, (i & 1) * 4, (i >> 1) * 4, 4, 4,
                                  GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
        dxDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 8, 8);
    }
    glFinish();
    CHECK_EQ_UINT(pkStat(MGL_STAT_TEXTURE_REFILLS) - before, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &tex);
    dxSceneFree(&s);
}

// BC7 mode 6 blocks of one colour: both endpoints the colour, every index 0.
// Each channel is 7 bits plus a shared p-bit, here 1, so 0x7F reads 255.
static void bc7Solid(GLubyte *blocks, int n, GLushort colour)
{
    unsigned r = colour == DX_RED ? 0x7F : 0, g = colour == DX_GREEN ? 0x7F : 0, b = colour == DX_BLUE ? 0x7F : 0;
    unsigned fields[8] = { r, r, g, g, b, b, 0x7F, 0x7F };

    for (int k = 0; k < n; k++)
    {
        GLubyte *blk = blocks + k * 16;
        int pos = 7;

        memset(blk, 0, 16);
        blk[0] = 0x40;                                  // mode 6
        for (int f = 0; f < 8; f++)
            for (int bit = 0; bit < 7; bit++, pos++)
                if (fields[f] >> bit & 1)
                    blk[pos / 8] |= (GLubyte)(1u << (pos % 8));
        blk[63 / 8] |= (GLubyte)(1u << (63 % 8));      // p-bits
        blk[64 / 8] |= (GLubyte)(1u << (64 % 8));
    }
}

// immutable w x w BPTC storage of ifmt, levels levels and layers layers,
// every block blue; then the GPU copies red over one level and layer
static GLuint bc7StorageCopiedRed(GLenum target, GLenum ifmt, int w, int levels, int layers, int level, int layer)
{
    GLubyte blocks[64 * 16];
    GLuint tex, red;
    int lw = w >> level;

    glGenTextures(1, &tex);
    glBindTexture(target, tex);
    if (target == GL_TEXTURE_2D)
        glTexStorage2D(target, levels, ifmt, w, w);
    else
        glTexStorage3D(target, levels, ifmt, w, w, layers);
    for (int l = 0; l < levels; l++)
    {
        int n = DX_MAX((w >> l) / 4, 1);

        bc7Solid(blocks, n * n, DX_BLUE);
        for (int z = 0; z < layers; z++)
        {
            if (target == GL_TEXTURE_2D)
                glCompressedTexSubImage2D(target, l, 0, 0, w >> l, w >> l, ifmt, n * n * 16, blocks);
            else
                glCompressedTexSubImage3D(target, l, 0, 0, z, w >> l, w >> l, 1, ifmt, n * n * 16, blocks);
        }
    }
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    glGenTextures(1, &red);
    glBindTexture(GL_TEXTURE_2D, red);
    bc7Solid(blocks, (lw / 4) * (lw / 4), DX_RED);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, ifmt, lw, lw, 0, (lw / 4) * (lw / 4) * 16, blocks);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glCopyImageSubData(red, GL_TEXTURE_2D, 0, 0, 0, 0, tex, target, level, 0, 0, layer, lw, lw, 1);
    glDeleteTextures(1, &red);
    return tex;
}

// A view of the other sRGB-ness holds its blocks in a Metal format other than
// the original's. A sub-image through it still replaces only its own block, and
// the original and the view both see it.
GPU_TEST(texture_compressed, a_compressed_sub_image_through_a_view_of_another_format_keeps_the_gpu_copy)
{
    static const GLenum pairs[2][2] = {
        { GL_COMPRESSED_RGBA_BPTC_UNORM, GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM },
        { GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM, GL_COMPRESSED_RGBA_BPTC_UNORM },
    };
    DxScene s;

    if (!format_is_advertised(GL_COMPRESSED_RGBA_BPTC_UNORM))
        SKIP("BPTC not supported by this device");
    if (!dxSceneMake(&s, 0)) { CHECK(0); return; }

    for (int p = 0; p < 2; p++)
    {
        GLubyte green[16];
        GLuint orig = bc7StorageCopiedRed(GL_TEXTURE_2D, pairs[p][0], 8, 1, 1, 0, 0), view;
        unsigned char *px;

        glGenTextures(1, &view);
        glTextureView(view, GL_TEXTURE_2D, orig, pairs[p][1], 0, 1, 0, 1);
        glBindTexture(GL_TEXTURE_2D, view);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glFinish();

        bc7Solid(green, 1, DX_GREEN);
        glCompressedTextureSubImage2D(view, 0, 4, 4, 4, 4, pairs[p][1], 16, green);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        dxDraw(&s, GL_TEXTURE_2D, orig, 0, 0, 0, 8);
        dxDraw(&s, GL_TEXTURE_2D, view, 0, 0, 8, 8);

        px = mgl_read_rgba8(&s.t);
        CHECK(px != NULL);
        if (px)
        {
            CHECK_MSG(dxColour(px, &s.t, 1, 1) == 'r', "pair %d: the original kept %c, want r", p, dxColour(px, &s.t, 1, 1));
            CHECK_MSG(dxColour(px, &s.t, 6, 6) == 'g', "pair %d: the original's new block %c, want g", p, dxColour(px, &s.t, 6, 6));
            CHECK_MSG(dxColour(px, &s.t, 9, 1) == 'r', "pair %d: the view kept %c, want r", p, dxColour(px, &s.t, 9, 1));
            CHECK_MSG(dxColour(px, &s.t, 14, 6) == 'g', "pair %d: the view's new block %c, want g", p, dxColour(px, &s.t, 14, 6));
            free(px);
        }

        glDeleteTextures(1, &view);
        glDeleteTextures(1, &orig);
    }

    dxSceneFree(&s);
}

// The view starts at level 1 and layer 2 of the original: its level 0 is
// their level 1, layer 2
GPU_TEST(texture_compressed, a_compressed_sub_image_through_a_view_lands_at_the_views_level_and_layer)
{
    DxScene flat, layered;
    GLubyte green[16];
    GLuint orig, view;
    unsigned char *px;

    if (!format_is_advertised(GL_COMPRESSED_RGBA_BPTC_UNORM))
        SKIP("BPTC not supported by this device");
    if (!dxSceneMake(&flat, 0) || !dxSceneMake(&layered, 1)) { CHECK(0); return; }

    orig = bc7StorageCopiedRed(GL_TEXTURE_2D_ARRAY, GL_COMPRESSED_RGBA_BPTC_UNORM, 16, 2, 3, 1, 2);
    glGenTextures(1, &view);
    glTextureView(view, GL_TEXTURE_2D, orig, GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM, 1, 1, 2, 1);
    glBindTexture(GL_TEXTURE_2D, view);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glFinish();

    bc7Solid(green, 1, DX_GREEN);
    glCompressedTextureSubImage2D(view, 0, 4, 0, 4, 4, GL_COMPRESSED_SRGB_ALPHA_BPTC_UNORM, 16, green);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    dxDraw(&flat, GL_TEXTURE_2D, view, 0, 0, 0, 8);
    dxDraw(&layered, GL_TEXTURE_2D_ARRAY, orig, 1, 2, 0, 8);
    dxDraw(&layered, GL_TEXTURE_2D_ARRAY, orig, 1, 1, 8, 8);

    px = mgl_read_rgba8(&flat.t);
    CHECK(px != NULL);
    if (px)
    {
        CHECK_MSG(dxColour(px, &flat.t, 1, 6) == 'r', "the view kept %c, want r", dxColour(px, &flat.t, 1, 6));
        CHECK_MSG(dxColour(px, &flat.t, 6, 1) == 'g', "the view's new block %c, want g", dxColour(px, &flat.t, 6, 1));
        free(px);
    }
    px = mgl_read_rgba8(&layered.t);
    CHECK(px != NULL);
    if (px)
    {
        CHECK_MSG(dxColour(px, &layered.t, 1, 6) == 'r', "level 1 layer 2 kept %c, want r", dxColour(px, &layered.t, 1, 6));
        CHECK_MSG(dxColour(px, &layered.t, 6, 1) == 'g', "level 1 layer 2 new block %c, want g", dxColour(px, &layered.t, 6, 1));
        CHECK_MSG(dxColour(px, &layered.t, 14, 1) == 'b', "level 1 layer 1 reads %c, want its own b", dxColour(px, &layered.t, 14, 1));
        free(px);
    }

    glDeleteTextures(1, &view);
    glDeleteTextures(1, &orig);
    dxSceneFree(&flat);
    dxSceneFree(&layered);
}

// GL 4.6 section 8.17: a mutable texture may be given a level of a size its
// chain does not have; the texture is then incomplete, but the level is kept
// and reads back. The Metal texture has the chain's shape, so neither making
// it again nor a sub-image into that level may copy past the end of the
// Metal level. Under validation such a copy aborts the process.
GPU_TEST(texture_compressed, a_level_of_a_size_the_chain_lacks_is_kept_and_reads_back_under_validation)
{
    GLubyte blocks[16 * 8], got[9 * 8], green[8];
    static GLubyte pixels[12 * 12 * 4];
    GLint width = 0;
    unsigned char *px;
    DxScene s;
    GLuint tex;

    if (!mgl_run_in_child("texture_compressed.a_level_of_a_size_the_chain_lacks_is_kept_and_reads_back_under_validation",
                          mgl_metal_validation_env))
        return;
    if (!format_is_advertised(GL_COMPRESSED_RGB_S3TC_DXT1_EXT))
        SKIP("BC1/S3TC not supported by this device");
    if (!dxSceneMake(&s, 0)) { CHECK(0); return; }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    dxSolid(blocks, 16, DX_BLUE);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 16, 16, 0, 16 * 8, blocks);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    dxDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 0, 8);
    glFinish();

    // the chain says 8x8 for level 1
    glBindTexture(GL_TEXTURE_2D, tex);
    dxSolid(blocks, 9, DX_RED);
    glCompressedTexImage2D(GL_TEXTURE_2D, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 12, 12, 0, 9 * 8, blocks);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    dxDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 0, 8);

    // the last block, past the end of an 8x8 level
    dxSolid(green, 1, DX_GREEN);
    glBindTexture(GL_TEXTURE_2D, tex);
    glCompressedTexSubImage2D(GL_TEXTURE_2D, 1, 8, 8, 4, 4, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    dxDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 8, 8);

    px = mgl_read_rgba8(&s.t);
    CHECK(px != NULL);
    if (px)
    {
        CHECK_MSG(dxColour(px, &s.t, 2, 2) == 'b', "level 0 after the remake reads %c, want b", dxColour(px, &s.t, 2, 2));
        CHECK_MSG(dxColour(px, &s.t, 10, 2) == 'b', "level 0 after the sub-image reads %c, want b", dxColour(px, &s.t, 10, 2));
        free(px);
    }

    glBindTexture(GL_TEXTURE_2D, tex);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 1, GL_TEXTURE_WIDTH, &width);
    CHECK_EQ_INT(width, 12);

    memset(got, 0, sizeof got);
    glGetCompressedTexImage(GL_TEXTURE_2D, 1, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(got[0] == (DX_RED & 0xFF) && got[1] == (DX_RED >> 8), "the first block of level 1 is %02x%02x, want red",
              got[1], got[0]);
    CHECK_MSG(got[8 * 8] == (DX_GREEN & 0xFF) && got[8 * 8 + 1] == (DX_GREEN >> 8),
              "the last block of level 1 is %02x%02x, want green", got[8 * 8 + 1], got[8 * 8]);

    memset(pixels, 0, sizeof pixels);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTexImage(GL_TEXTURE_2D, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    {
        const GLubyte *a = pixels + (1 * 12 + 1) * 4, *b = pixels + (10 * 12 + 10) * 4;

        CHECK_MSG(a[0] > 200 && a[1] < 60 && a[2] < 60, "level 1 at (1,1) decodes to %d,%d,%d, want red", a[0], a[1], a[2]);
        CHECK_MSG(b[1] > 200 && b[0] < 60 && b[2] < 60, "level 1 at (10,10) decodes to %d,%d,%d, want green",
                  b[0], b[1], b[2]);
    }

    glDeleteTextures(1, &tex);
    dxSceneFree(&s);
}

static GLushort dxBlockAt(const GLubyte *b)
{
    return (GLushort)(b[0] | b[1] << 8);
}

// GL 4.6 section 8.18: a view's layers are its original's, and a cube map's
// layers are its faces. A 2D array view of one takes a sub-image, and reads
// back, at every layer it has, and refuses one past its last.
GPU_TEST(texture_compressed, a_sub_image_through_an_array_view_of_a_cube_map_reaches_every_layer)
{
    GLubyte blocks[4 * 8], green[8], got[6 * 4 * 8], one[8];
    GLuint cube, view, part;
    unsigned char *px;
    DxScene s;

    if (!format_is_advertised(GL_COMPRESSED_RGB_S3TC_DXT1_EXT))
        SKIP("BC1/S3TC not supported by this device");
    if (!dxSceneMake(&s, 1)) { CHECK(0); return; }

    glGenTextures(1, &cube);
    glBindTexture(GL_TEXTURE_CUBE_MAP, cube);
    glTexStorage2D(GL_TEXTURE_CUBE_MAP, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, 8);
    dxSolid(blocks, 4, DX_BLUE);
    for (int f = 0; f < 6; f++)
        glCompressedTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, 0, 0, 0, 8, 8, GL_COMPRESSED_RGB_S3TC_DXT1_EXT,
                                  32, blocks);

    glGenTextures(1, &view);
    glTextureView(view, GL_TEXTURE_2D_ARRAY, cube, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 0, 1, 0, 6);
    glBindTexture(GL_TEXTURE_2D_ARRAY, view);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    dxDraw(&s, GL_TEXTURE_2D_ARRAY, view, 0, 0, 0, 8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    dxSolid(green, 1, DX_GREEN);
    glBindTexture(GL_TEXTURE_2D_ARRAY, view);
    for (int layer = 1; layer < 6; layer++)
    {
        glCompressedTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 4, 4, layer, 4, 4, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
        CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR, "a sub-image at layer %d of the view raised an error", layer);
    }
    glCompressedTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 4, 4, 6, 4, 4, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    dxDraw(&s, GL_TEXTURE_2D_ARRAY, view, 0, 3, 0, 8);
    px = mgl_read_rgba8(&s.t);
    CHECK(px != NULL);
    if (px)
    {
        CHECK_MSG(dxColour(px, &s.t, 1, 1) == 'b', "layer 3 kept %c, want b", dxColour(px, &s.t, 1, 1));
        CHECK_MSG(dxColour(px, &s.t, 6, 6) == 'g', "layer 3 new block %c, want g", dxColour(px, &s.t, 6, 6));
        free(px);
    }

    // the face itself, read through the original
    glBindTexture(GL_TEXTURE_CUBE_MAP, cube);
    memset(got, 0, sizeof got);
    glGetCompressedTexImage(GL_TEXTURE_CUBE_MAP_POSITIVE_X + 3, 0, got);
    CHECK_MSG(dxBlockAt(got + 3 * 8) == DX_GREEN, "face 3 of the original has %04x at its last block, want green",
              dxBlockAt(got + 3 * 8));

    // and read back through the view: one layer, then all of them
    memset(one, 0, sizeof one);
    glGetCompressedTextureSubImage(view, 0, 4, 4, 5, 4, 4, 1, sizeof one, one);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(dxBlockAt(one) == DX_GREEN, "the view's layer 5 reads %04x, want green", dxBlockAt(one));
    memset(got, 0, sizeof got);
    glGetCompressedTextureImage(view, 0, sizeof got, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(dxBlockAt(got) == DX_BLUE && dxBlockAt(got + 3 * 8) == DX_BLUE,
              "layer 0 of the view reads %04x %04x, want blue blue", dxBlockAt(got), dxBlockAt(got + 3 * 8));
    CHECK_MSG(dxBlockAt(got + 2 * 32 + 3 * 8) == DX_GREEN, "layer 2 of the view reads %04x at its last block, want green",
              dxBlockAt(got + 2 * 32 + 3 * 8));

    // a view of the last three faces counts its layers from 0
    glGenTextures(1, &part);
    glTextureView(part, GL_TEXTURE_2D_ARRAY, cube, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 0, 1, 3, 3);
    dxSolid(green, 1, DX_RED);
    glCompressedTextureSubImage3D(part, 0, 0, 0, 2, 4, 4, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glCompressedTextureSubImage3D(part, 0, 0, 0, 3, 4, 4, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    memset(one, 0, sizeof one);
    glGetCompressedTextureSubImage(cube, 0, 0, 0, 5, 4, 4, 1, sizeof one, one);
    CHECK_MSG(dxBlockAt(one) == DX_RED, "face 5 of the original reads %04x, want red", dxBlockAt(one));

    // the cube map itself takes its faces as zoffset
    glCompressedTextureSubImage3D(cube, 0, 0, 0, 4, 4, 4, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    memset(one, 0, sizeof one);
    glGetCompressedTextureSubImage(view, 0, 0, 0, 4, 4, 4, 1, sizeof one, one);
    CHECK_MSG(dxBlockAt(one) == DX_RED, "the view's layer 4 reads %04x, want red", dxBlockAt(one));

    glDeleteTextures(1, &part);
    glDeleteTextures(1, &view);
    glDeleteTextures(1, &cube);
    dxSceneFree(&s);
}

// The same through a 2D array view that starts part way into a cube map
// array: its layer n is the original's layer-face 7 + n.
GPU_TEST(texture_compressed, a_sub_image_through_an_array_view_of_a_cube_map_array_lands_in_its_layer)
{
    GLubyte blocks[4 * 8], green[8], got[4 * 4 * 8], one[8];
    GLuint orig, view;
    unsigned char *px;
    DxScene s;

    if (!format_is_advertised(GL_COMPRESSED_RGB_S3TC_DXT1_EXT))
        SKIP("BC1/S3TC not supported by this device");
    if (!dxSceneMake(&s, 1)) { CHECK(0); return; }

    glGenTextures(1, &orig);
    glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, orig);
    glTexStorage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, 8, 12);
    dxSolid(blocks, 4, DX_BLUE);
    for (int l = 0; l < 12; l++)
        glCompressedTexSubImage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 0, 0, 0, l, 8, 8, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT,
                                  32, blocks);

    glGenTextures(1, &view);
    glTextureView(view, GL_TEXTURE_2D_ARRAY, orig, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 0, 1, 7, 4);
    glBindTexture(GL_TEXTURE_2D_ARRAY, view);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    dxDraw(&s, GL_TEXTURE_2D_ARRAY, view, 0, 0, 0, 8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    dxSolid(green, 1, DX_GREEN);
    glCompressedTextureSubImage3D(view, 0, 4, 4, 2, 4, 4, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    // the original has a layer 11, the view no layer 4
    glCompressedTextureSubImage3D(view, 0, 4, 4, 4, 4, 4, 1, GL_COMPRESSED_RGB_S3TC_DXT1_EXT, 8, green);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    dxDraw(&s, GL_TEXTURE_2D_ARRAY, view, 0, 2, 0, 8);
    px = mgl_read_rgba8(&s.t);
    CHECK(px != NULL);
    if (px)
    {
        CHECK_MSG(dxColour(px, &s.t, 1, 1) == 'b', "view layer 2 kept %c, want b", dxColour(px, &s.t, 1, 1));
        CHECK_MSG(dxColour(px, &s.t, 6, 6) == 'g', "view layer 2 new block %c, want g", dxColour(px, &s.t, 6, 6));
        free(px);
    }

    memset(one, 0, sizeof one);
    glGetCompressedTextureSubImage(orig, 0, 4, 4, 9, 4, 4, 1, sizeof one, one);
    CHECK_MSG(dxBlockAt(one) == DX_GREEN, "layer-face 9 of the original reads %04x, want green", dxBlockAt(one));
    glGetCompressedTextureSubImage(orig, 0, 4, 4, 11, 4, 4, 1, sizeof one, one);
    CHECK_MSG(dxBlockAt(one) == DX_BLUE, "layer-face 11 of the original reads %04x, want blue", dxBlockAt(one));

    memset(one, 0, sizeof one);
    glGetCompressedTextureSubImage(view, 0, 4, 4, 2, 4, 4, 1, sizeof one, one);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(dxBlockAt(one) == DX_GREEN, "the view's layer 2 reads %04x, want green", dxBlockAt(one));
    memset(got, 0, sizeof got);
    glGetCompressedTextureImage(view, 0, sizeof got, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(dxBlockAt(got + 2 * 32 + 3 * 8) == DX_GREEN && dxBlockAt(got + 3 * 32) == DX_BLUE,
              "the whole view reads %04x at layer 2 and %04x at layer 3, want green and blue",
              dxBlockAt(got + 2 * 32 + 3 * 8), dxBlockAt(got + 3 * 32));

    glDeleteTextures(1, &view);
    glDeleteTextures(1, &orig);
    dxSceneFree(&s);
}

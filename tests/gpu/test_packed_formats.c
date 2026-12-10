/*
 * test_packed_formats.c
 * Copyright (C) The MooGL Project
 *
 * Formats whose components do not land on byte boundaries. Each one is a
 * separate encode and decode in pixel_convert.c, and a missing one shows up
 * as glTexImage2D refusing data GL says is legal.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

/* GL lets the client data format and type differ from the internal format;
   the driver converts. These three had no converter and were refused. */
static void upload_accepts(GLenum internalformat, const char *name)
{
    GLubyte px[4 * 4 * 4];
    GLuint tex = 0;

    for (int i = 0; i < 16; i++)
    {
        px[i * 4 + 0] = (GLubyte)(i * 16);
        px[i * 4 + 1] = (GLubyte)(255 - i * 16);
        px[i * 4 + 2] = 77;
        px[i * 4 + 3] = 255;
    }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    mgl_drain_errors();

    glTexImage2D(GL_TEXTURE_2D, 0, (GLint)internalformat, 4, 4, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, px);

    CHECK_MSG(glGetError() == GL_NO_ERROR, "%s rejected an RGBA/UNSIGNED_BYTE upload", name);

    glDeleteTextures(1, &tex);
}

GPU_TEST(packed_formats, upload_converts_into_narrow_formats)
{
    upload_accepts(GL_RGB5_A1, "GL_RGB5_A1");
    upload_accepts(GL_RGBA4, "GL_RGBA4");
    upload_accepts(GL_RGB9_E5, "GL_RGB9_E5");
    upload_accepts(GL_RGB10_A2, "GL_RGB10_A2");
    upload_accepts(GL_R11F_G11F_B10F, "GL_R11F_G11F_B10F");
}

/* Round trip through a 4-bit-per-channel format: what comes back has to be
   the input quantised to 4 bits, not zero and not the input unchanged. */
GPU_TEST(packed_formats, rgba4_round_trips_quantised)
{
    GLubyte in[4 * 4 * 4], out[4 * 4 * 4];
    GLuint tex = 0;

    for (int i = 0; i < 16; i++)
    {
        in[i * 4 + 0] = 0xFF;
        in[i * 4 + 1] = 0x00;
        in[i * 4 + 2] = 0x88;
        in[i * 4 + 3] = 0xFF;
    }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    mgl_drain_errors();

    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA4, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, in);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    memset(out, 0xAB, sizeof out);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    /* 4 bits each: 0xFF stays 0xFF, 0x00 stays 0x00, 0x88 lands on 0x88 or 0x99 */
    CHECK_EQ_INT(0xFF, out[0]);
    CHECK_EQ_INT(0x00, out[1]);
    CHECK(out[2] == 0x88 || out[2] == 0x99);
    CHECK_EQ_INT(0xFF, out[3]);

    glDeleteTextures(1, &tex);
}

/* One shared exponent across three channels; the encoder has to pick it from
   the largest of them. */
GPU_TEST(packed_formats, rgb9e5_round_trips)
{
    GLfloat in[4 * 4 * 3], out[4 * 4 * 3];
    GLuint tex = 0;

    for (int i = 0; i < 16; i++)
    {
        in[i * 3 + 0] = 1.0f;
        in[i * 3 + 1] = 0.5f;
        in[i * 3 + 2] = 0.25f;
    }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    mgl_drain_errors();

    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB9_E5, 4, 4, 0, GL_RGB, GL_FLOAT, in);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    memset(out, 0, sizeof out);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGB, GL_FLOAT, out);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    CHECK_NEAR(1.0f,  out[0], 0.01f);
    CHECK_NEAR(0.5f,  out[1], 0.01f);
    CHECK_NEAR(0.25f, out[2], 0.01f);

    glDeleteTextures(1, &tex);
}

GPU_TEST(packed_formats, rgb5_a1_keeps_one_alpha_bit)
{
    GLubyte in[4 * 4 * 4], out[4 * 4 * 4];
    GLuint tex = 0;

    for (int i = 0; i < 16; i++)
    {
        in[i * 4 + 0] = 0xFF;
        in[i * 4 + 1] = 0x00;
        in[i * 4 + 2] = 0xFF;
        in[i * 4 + 3] = (i & 1) ? 0xFF : 0x00;
    }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    mgl_drain_errors();

    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB5_A1, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, in);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    memset(out, 0xAB, sizeof out);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    CHECK_EQ_INT(0xFF, out[0]);
    CHECK_EQ_INT(0x00, out[1]);
    CHECK_EQ_INT(0xFF, out[2]);
    CHECK_EQ_INT(0x00, out[3]);
    CHECK_EQ_INT(0xFF, out[7]);

    glDeleteTextures(1, &tex);
}

/* GL 4.6 section 8.5: an application may hand uncompressed pixels to a
   compressed internal format and the driver compresses them. MGL refused. */
GPU_TEST(packed_formats, uncompressed_upload_into_a_compressed_format)
{
    static const struct { GLenum f; const char *n; GLsizei bytes; } cases[] = {
        {GL_COMPRESSED_RED_RGTC1,        "GL_COMPRESSED_RED_RGTC1",        32},
        {GL_COMPRESSED_SIGNED_RED_RGTC1, "GL_COMPRESSED_SIGNED_RED_RGTC1", 32},
        {GL_COMPRESSED_RG_RGTC2,         "GL_COMPRESSED_RG_RGTC2",         64},
        {GL_COMPRESSED_SIGNED_RG_RGTC2,  "GL_COMPRESSED_SIGNED_RG_RGTC2",  64},
    };
    GLubyte px[8 * 8 * 4];

    for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++)
        {
            size_t i = ((size_t)y * 8 + x) * 4;
            px[i + 0] = (GLubyte)(x * 36);
            px[i + 1] = (GLubyte)(y * 36);
            px[i + 2] = 0;
            px[i + 3] = 0xFF;
        }

    for (unsigned c = 0; c < sizeof cases / sizeof *cases; c++)
    {
        GLuint tex = 0;
        GLint compressed = -1, size = -1, ifmt = 0;

        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        mgl_drain_errors();

        glTexImage2D(GL_TEXTURE_2D, 0, (GLint)cases[c].f, 8, 8, 0,
                     GL_RGBA, GL_UNSIGNED_BYTE, px);
        CHECK_MSG(glGetError() == GL_NO_ERROR, "%s refused an RGBA upload", cases[c].n);

        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED, &compressed);
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_COMPRESSED_IMAGE_SIZE, &size);
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &ifmt);

        CHECK_MSG(compressed == GL_TRUE, "%s did not report itself compressed", cases[c].n);
        CHECK_MSG(size == cases[c].bytes, "%s: image size %d, expected %d",
                  cases[c].n, size, cases[c].bytes);
        CHECK_MSG(ifmt == (GLint)cases[c].f, "%s: internal format came back 0x%x",
                  cases[c].n, ifmt);

        glDeleteTextures(1, &tex);
    }
}

/* The endpoints of a block are the extremes of the texels in it. */
GPU_TEST(packed_formats, rgtc_blocks_carry_the_right_endpoints)
{
    GLubyte px[8 * 8 * 4];
    GLubyte blocks[64];
    GLuint tex = 0;

    for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++)
        {
            size_t i = ((size_t)y * 8 + x) * 4;
            px[i + 0] = (GLubyte)(x * 36);   /* 0, 36, 72, 108 in the first block */
            px[i + 1] = (GLubyte)(y * 36);
            px[i + 2] = 0;
            px[i + 3] = 0xFF;
        }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    mgl_drain_errors();

    glTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RG_RGTC2, 8, 8, 0,
                 GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    memset(blocks, 0xAB, sizeof blocks);
    glGetCompressedTexImage(GL_TEXTURE_2D, 0, blocks);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    CHECK_EQ_INT(108, blocks[0]);   /* red high  */
    CHECK_EQ_INT(0,   blocks[1]);   /* red low   */
    CHECK_EQ_INT(108, blocks[8]);   /* green high */
    CHECK_EQ_INT(0,   blocks[9]);   /* green low  */

    glDeleteTextures(1, &tex);
}

/* A compressed colour format is not an integer format, and it is not depth. */
GPU_TEST(packed_formats, compressed_formats_refuse_integer_and_depth_uploads)
{
    static const struct { GLenum ifmt; GLenum cf; GLenum ct; GLenum want; const char *n; } cases[] = {
        {GL_COMPRESSED_RED_RGTC1, GL_RED,             GL_UNSIGNED_BYTE, GL_NO_ERROR,
         "RGTC1 from GL_RED"},
        {GL_COMPRESSED_RED_RGTC1, GL_RED_INTEGER,     GL_UNSIGNED_BYTE, GL_INVALID_OPERATION,
         "RGTC1 from GL_RED_INTEGER"},
        {GL_COMPRESSED_RG_RGTC2,  GL_RGBA_INTEGER,    GL_UNSIGNED_BYTE, GL_INVALID_OPERATION,
         "RGTC2 from GL_RGBA_INTEGER"},
        {GL_COMPRESSED_RG_RGTC2,  GL_DEPTH_COMPONENT, GL_FLOAT,         GL_INVALID_OPERATION,
         "RGTC2 from GL_DEPTH_COMPONENT"},
        {GL_COMPRESSED_RG_RGTC2,  GL_RG,              GL_FLOAT,         GL_NO_ERROR,
         "RGTC2 from GL_RG"},
    };
    GLubyte px[8 * 8 * 16] = {0};

    for (unsigned c = 0; c < sizeof cases / sizeof *cases; c++)
    {
        GLuint tex = 0;

        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        mgl_drain_errors();

        glTexImage2D(GL_TEXTURE_2D, 0, (GLint)cases[c].ifmt, 8, 8, 0,
                     cases[c].cf, cases[c].ct, px);

        CHECK_MSG(glGetError() == cases[c].want, "%s", cases[c].n);

        glDeleteTextures(1, &tex);
    }
}

/* Metal names the components of a packed format from the low bits up, so
   MTLPixelFormatABGR4Unorm holds red at the top -- the same place GL's
   4_4_4_4 puts it. Reading the name left to right stored every channel
   backwards. */
GPU_TEST(packed_formats, rgba4_keeps_channel_order)
{
    GLushort src = (GLushort)((0xAu << 12) | (0x5u << 8) | (0x3u << 4) | 0xFu);
    GLushort got = 0;
    GLuint tex = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    mgl_drain_errors();

    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA4, 1, 1, 0,
                 GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4, &src);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4, &got);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());
    CHECK_EQ_UINT((unsigned)src, (unsigned)got);

    {
        GLubyte rgba[4] = { 0, 0, 0, 0 };

        glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        CHECK_EQ_UINT(0xAAu, rgba[0]);
        CHECK_EQ_UINT(0x55u, rgba[1]);
        CHECK_EQ_UINT(0x33u, rgba[2]);
        CHECK_EQ_UINT(0xFFu, rgba[3]);
    }

    glDeleteTextures(1, &tex);
}

GPU_TEST(packed_formats, rgb5_a1_keeps_channel_order)
{
    GLushort src = (GLushort)((0x15u << 11) | (0x0Au << 6) | (0x05u << 1) | 1u);
    GLushort got = 0;
    GLuint tex = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    mgl_drain_errors();

    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB5_A1, 1, 1, 0,
                 GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, &src);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, &got);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());
    CHECK_EQ_UINT((unsigned)src, (unsigned)got);

    glDeleteTextures(1, &tex);
}

/* GL_RGB10 was stored in an 8-bit texture while GL_TEXTURE_RED_SIZE claimed
   ten, so anything reading it back at more than 8 bits saw the quantisation. */
GPU_TEST(packed_formats, rgb10_really_has_ten_bits)
{
    const GLushort src[3] = { 0xAAAA, 0x5555, 0x3333 };
    GLushort got[3] = { 0, 0, 0 };
    GLint red_bits = 0;
    GLuint tex = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    mgl_drain_errors();

    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB10, 1, 1, 0, GL_RGB, GL_UNSIGNED_SHORT, src);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_RED_SIZE, &red_bits);
    CHECK_EQ_UINT(10u, (unsigned)red_bits);

    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGB, GL_UNSIGNED_SHORT, got);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    /* ten bits gets within a thousandth; eight bits would not */
    for (int i = 0; i < 3; i++)
    {
        int d = (int)got[i] - (int)src[i];

        if (d < 0) d = -d;
        CHECK_MSG(d <= 64, "channel %d: %u for %u", i, got[i], src[i]);
    }

    glDeleteTextures(1, &tex);
}

/* Table 8.5 pairs the 3_3_2 and 5_6_5 families with GL_RGB *and*
   GL_RGB_INTEGER. MGL only accepted GL_RGB, so every integer format the CTS
   fed a packed type came back as INVALID_OPERATION. */
GPU_TEST(packed_formats, rgb_integer_takes_the_packed_rgb_types)
{
    static const GLenum types[4] = {
        GL_UNSIGNED_BYTE_3_3_2, GL_UNSIGNED_BYTE_2_3_3_REV,
        GL_UNSIGNED_SHORT_5_6_5, GL_UNSIGNED_SHORT_5_6_5_REV
    };
    static const GLenum ifmts[3] = { GL_RGBA8UI, GL_RGBA16UI, GL_RGBA32UI };
    GLubyte data[8 * 8 * 4];
    GLuint tex = 0;

    memset(data, 0x24, sizeof data);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    mgl_drain_errors();

    for (int f = 0; f < 3; f++)
        for (int t = 0; t < 4; t++)
        {
            glTexImage2D(GL_TEXTURE_2D, 0, (GLint)ifmts[f], 8, 8, 0,
                         GL_RGB_INTEGER, types[t], data);
            CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR,
                      "internalformat 0x%x with type 0x%x", ifmts[f], types[t]);
        }

    /* and a non-integer format with an integer client format is still wrong */
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0,
                 GL_RGB_INTEGER, GL_UNSIGNED_BYTE_3_3_2, data);
    CHECK_EQ_UINT(GL_INVALID_OPERATION, mgl_drain_errors());

    glDeleteTextures(1, &tex);
}

/* RGB9_E5 can spell the same colour more than one way -- any exponent works
   when all three channels are zero -- so a driver that decodes to float and
   re-encodes hands back different bits than it was given. The stored layout is
   already what the client type spells, so the bytes have to travel untouched. */
GPU_TEST(packed_formats, rgb9e5_keeps_the_bits_it_was_given)
{
    static const GLuint in[4] = { 0x60000000u, 0x60000030u, 0x0BADF00Du, 0x1234ABCDu };
    GLuint out[4] = { 0u, 0u, 0u, 0u };
    GLuint tex = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    mgl_drain_errors();

    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB9_E5, 2, 2, 0,
                 GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV, in);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV, out);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    for (int i = 0; i < 4; i++)
        CHECK_MSG(out[i] == in[i], "texel %d went in as 0x%08X and came back 0x%08X",
                  i, in[i], out[i]);

    glDeleteTextures(1, &tex);
}

/* The same rule for the other packed float format. */
GPU_TEST(packed_formats, r11f_g11f_b10f_keeps_the_bits_it_was_given)
{
    static const GLuint in[4] = { 0x11223344u, 0x55667788u, 0x0BADF00Du, 0x1234ABCDu };
    GLuint out[4] = { 0u, 0u, 0u, 0u };
    GLuint tex = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    mgl_drain_errors();

    glTexImage2D(GL_TEXTURE_2D, 0, GL_R11F_G11F_B10F, 2, 2, 0,
                 GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV, in);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV, out);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    for (int i = 0; i < 4; i++)
        CHECK_MSG(out[i] == in[i], "texel %d went in as 0x%08X and came back 0x%08X",
                  i, in[i], out[i]);

    glDeleteTextures(1, &tex);
}

/* GL_RGB10_A2UI is what GL_ARB_texture_rgb10_a2ui names, and the packed type
   is what GL_EXT_texture_type_2_10_10_10_REV names. Both are advertised, so
   both have to work. */
GPU_TEST(packed_formats, rgb10_a2ui_keeps_the_bits_it_was_given)
{
    static const GLuint in[4] = { 0xC0000001u, 0x3FF00000u, 0x000FFC00u, 0x12345678u };
    GLuint out[4] = { 0u, 0u, 0u, 0u };
    GLuint tex = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    mgl_drain_errors();

    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB10_A2UI, 2, 2, 0,
                 GL_RGBA_INTEGER, GL_UNSIGNED_INT_2_10_10_10_REV, in);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA_INTEGER, GL_UNSIGNED_INT_2_10_10_10_REV, out);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    for (int i = 0; i < 4; i++)
        CHECK_MSG(out[i] == in[i], "texel %d went in as 0x%08X and came back 0x%08X",
                  i, in[i], out[i]);

    glDeleteTextures(1, &tex);
}

// A combined depth-stencil level kept no copy of its own, so glTexImage2D's
// pixels were dropped and every glTexSubImage2D failed with no message. The
// depth half is sampled here, which only works if it reached the Metal
// texture and not just the level's copy.
GPU_TEST(packed_formats, depth_stencil_uploads_reach_the_texture)
{
    static const char *vs =
        "#version 430 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 430 core\n"
        "uniform sampler2D d;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(texelFetch(d, ivec2(1, 1), 0).r); }\n";
    GLuint packed[4 * 4], got[4 * 4];
    GLuint tex = 0, prog, vao, vbo;
    MGLTestTarget t;
    unsigned char c[4] = { 0 };
    unsigned char *px;
    char log[1024];

    for (int i = 0; i < 16; i++)
        packed[i] = (0x800000u << 8) | (GLuint)(i + 1);   // depth 0.5 on top, stencil i+1 below

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, 4, 4, 0,
                 GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, NULL);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, packed);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    memset(got, 0, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, got);
    CHECK_MSG(got[5] == packed[5], "texel 5 read back 0x%08x, wrote 0x%08x", got[5], packed[5]);

    prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "depth sampling program did not build: %s", log);

    if (prog && mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
    {
        mgl_target_bind(&t);
        glViewport(0, 0, 8, 8);
        glClearColor(0, 0, 0, 0);
        glClear(GL_COLOR_BUFFER_BIT);

        vao = mgl_fullscreen_quad(&vbo);
        glUseProgram(prog);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex);
        glUniform1i(glGetUniformLocation(prog, "d"), 0);
        glDrawArrays(GL_TRIANGLES, 0, 6);

        px = mgl_read_rgba8(&t);

        if (px)
        {
            mgl_pixel_at(px, &t, 4, 4, c);
            CHECK_MSG(c[0] >= 125 && c[0] <= 130, "sampled depth %d/255, want about 128", c[0]);
            free(px);
        }

        glUseProgram(0);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
        mgl_target_destroy(&t);
    }

    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
}

/* Stencil reads back as any non-packed type, floats included. */
GPU_TEST(packed_formats, stencil_reads_back_as_float_and_half)
{
    GLuint fbo = 0, tex = 0, color = 0;
    GLuint packed[4];
    GLfloat f[4] = {0};
    GLushort h[4] = {0};

    for (int k = 0; k < 4; k++)
        packed[k] = (0x800000u << 8) | (GLuint)(10 + k);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, 2, 2, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, packed);

    glGenTextures(1, &color);
    glBindTexture(GL_TEXTURE_2D, color);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 2, 2);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color, 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, tex, 0);
    mgl_drain_errors();

    glReadPixels(0, 0, 2, 2, GL_STENCIL_INDEX, GL_FLOAT, f);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());
    glReadPixels(0, 0, 2, 2, GL_STENCIL_INDEX, GL_HALF_FLOAT, h);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    for (int k = 0; k < 4; k++)
        CHECK_MSG(f[k] == (GLfloat)(10 + k), "float texel %d read %f", k, f[k]);

    /* 10.0 as a half is 0x4900 */
    CHECK_MSG(h[0] == 0x4900, "half texels read %04x %04x %04x %04x", h[0], h[1], h[2], h[3]);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    GLuint t[2] = {tex, color};
    glDeleteTextures(2, t);
}

// Between-endpoint RGTC values read back rounded, as sampling gives them
GPU_TEST(packed_formats, rgtc_readback_rounds_between_endpoints)
{
    // endpoints 100 and 0, every selector 2: (6 * 100 + 0) / 7 = 85.7
    static const GLubyte block[8] = { 100, 0, 0x92, 0x24, 0x49, 0x92, 0x24, 0x49 };
    static const GLubyte sblock[8] = { 100, 0, 0x92, 0x24, 0x49, 0x92, 0x24, 0x49 };
    GLubyte u[16] = { 0 };
    GLbyte sg[16] = { 0 };
    GLuint tex[2];

    glGenTextures(2, tex);
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RED_RGTC1, 4, 4, 0, 8, block);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_UNSIGNED_BYTE, u);
    CHECK_MSG(u[0] == 86 && u[15] == 86, "unsigned read %u and %u, want 86", u[0], u[15]);

    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_SIGNED_RED_RGTC1, 4, 4, 0, 8, sblock);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED, GL_BYTE, sg);
    CHECK_MSG(sg[0] == 86, "signed read %d, want 86", sg[0]);

    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glDeleteTextures(2, tex);
}

/* A glTexSubImage2D into a sampled D24S8 texture between two draws in one
   pass: the upload goes through the CPU copy (Metal's packed depth-stencil
   format cannot take it in place), and the second draw still samples the
   new depth (§8.6, §5.3.3 rule 1). */
GPU_TEST(packed_formats, a_depth_stencil_sub_image_between_draws_reaches_the_next_draw)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "uniform sampler2D d;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() { o = vec4(texelFetch(d, ivec2(0), 0).r, 0.0, 0.0, 1.0); }\n";
    GLuint quarter[16], full[16];
    MGLTestTarget t;
    GLuint prog, vao, vbo, tex;
    char log[1024];
    unsigned char *px, c[4];

    for (int i = 0; i < 16; i++)
    {
        quarter[i] = (0x400000u << 8) | 0x01u;      // depth 0.25, stencil 1
        full[i] = 0xFFFFFF00u | 0x07u;              // depth 1.0, stencil 7
    }

    if (!mgl_target_create(&t, 16, 16, GL_RGBA8, 0)) { CHECK(0); return; }
    prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);
    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, 4, 4, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, quarter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "d"), 0);

    glViewport(0, 0, 8, 16);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, full);
    glViewport(8, 0, 8, 16);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    px = mgl_read_rgba8(&t);
    CHECK(px != NULL);
    if (px)
    {
        mgl_pixel_at(px, &t, 4, 8, c);
        CHECK_MSG(c[0] > 55 && c[0] < 75, "first draw sampled %d, want 0.25 (64)", c[0]);
        mgl_pixel_at(px, &t, 12, 8, c);
        CHECK_MSG(c[0] > 250, "second draw sampled %d, want the uploaded 1.0", c[0]);
        free(px);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

/* ---------- a sub-image over depth and stencil the GPU wrote ---------- */

// A depth-stencil sub-image replaces its own texels and no others. Depth and
// stencil the GPU wrote into the rest of the image stay, and the sub-image
// lands after the draws recorded before it. MGL used to make the whole
// texture again from its CPU copy, which never saw what the GPU wrote.

// the GPU writes depth 0.25 and stencil 5 into a whole n x n image
static void dsGPUWrite(GLuint tex, GLenum target, int level, int layer, int n)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, -0.5, 1.0); }\n";
    static const char *fs = "#version 460 core\nvoid main() { }\n";
    char log[1024];
    GLuint fbo, prog = mgl_build_program(vs, fs, log, sizeof log), vao, vbo;

    CHECK_MSG(prog, "%s", log);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    if (target == GL_TEXTURE_2D)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, tex, level);
    else
        glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, tex, level, layer);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    glViewport(0, 0, n, n);
    glClearDepth(1.0);
    glClearStencil(5);
    glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
}

// one texel of depth 1.0 and stencil 7, in the type the format takes
static size_t dsTexel(GLenum type, GLubyte *out)
{
    if (type == GL_UNSIGNED_INT_24_8)
    {
        GLuint w = 0xFFFFFF00u | 7u;

        memcpy(out, &w, 4);
        return 4;
    }

    GLfloat one = 1.0f;
    GLuint s = 7;

    memcpy(out, &one, 4);
    memcpy(out + 4, &s, 4);
    return 8;
}

// draws into a 16x8 target: depth (stencil 0) or stencil (stencil 1) of one
// image, texel for pixel, into the 8x8 square at origin x, as red/255
typedef struct {
    MGLTestTarget t;
    GLuint depth, stencil, vao, vbo;
} DsScene;

static GLuint dsProgram(const char *sampler, const char *fetch)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    char fs[640], log[1024];
    GLuint prog;

    snprintf(fs, sizeof fs,
             "#version 460 core\n"
             "uniform %s t;\n"
             "uniform int lod, layer, origin;\n"
             "out vec4 o;\n"
             "void main() { ivec2 p = ivec2(gl_FragCoord.xy) - ivec2(origin, 0);\n"
             "    o = vec4(%s, 0.0, 0.0, 1.0); }\n", sampler, fetch);
    prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    return prog;
}

static int dsSceneMake(DsScene *s, int array)
{
    memset(s, 0, sizeof *s);
    if (!mgl_target_create(&s->t, 16, 8, GL_RGBA8, 0))
        return 0;
    s->depth = array ? dsProgram("sampler2DArray", "texelFetch(t, ivec3(p, layer), lod).r")
                     : dsProgram("sampler2D", "texelFetch(t, p, lod).r");
    s->stencil = array ? dsProgram("usampler2DArray", "float(texelFetch(t, ivec3(p, layer), lod).r) / 255.0")
                       : dsProgram("usampler2D", "float(texelFetch(t, p, lod).r) / 255.0");
    s->vao = mgl_fullscreen_quad(&s->vbo);
    return s->depth && s->stencil;
}

static void dsDraw(DsScene *s, GLenum target, GLuint tex, int stencil, int lod, int layer, int origin, int n)
{
    GLuint prog = stencil ? s->stencil : s->depth;

    mgl_target_bind(&s->t);
    glViewport(origin, 0, n, n);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(target, tex);
    glTexParameteri(target, GL_DEPTH_STENCIL_TEXTURE_MODE, stencil ? GL_STENCIL_INDEX : GL_DEPTH_COMPONENT);
    glUseProgram(prog);
    glBindVertexArray(s->vao);
    glUniform1i(glGetUniformLocation(prog, "t"), 0);
    glUniform1i(glGetUniformLocation(prog, "lod"), lod);
    glUniform1i(glGetUniformLocation(prog, "layer"), layer);
    glUniform1i(glGetUniformLocation(prog, "origin"), origin);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

static int dsRed(const unsigned char *px, const MGLTestTarget *t, int x, int y)
{
    unsigned char c[4];

    mgl_pixel_at(px, t, x, y, c);
    return c[0];
}

static void dsSceneFree(DsScene *s)
{
    glUseProgram(0);
    glDeleteProgram(s->depth);
    glDeleteProgram(s->stencil);
    glDeleteVertexArrays(1, &s->vao);
    glDeleteBuffers(1, &s->vbo);
    mgl_target_destroy(&s->t);
}

static GLuint dsTexture(GLenum target, GLenum ifmt, GLenum type, int n, int levels, int layers)
{
    GLuint tex;

    glGenTextures(1, &tex);
    glBindTexture(target, tex);
    for (int l = 0; l < levels; l++)
    {
        if (target == GL_TEXTURE_2D)
            glTexImage2D(target, l, ifmt, n >> l, n >> l, 0, GL_DEPTH_STENCIL, type, NULL);
        else
            glTexImage3D(target, l, ifmt, n >> l, n >> l, layers, 0, GL_DEPTH_STENCIL, type, NULL);
    }
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAX_LEVEL, levels - 1);
    return tex;
}

// the upper-right quarter of an n x n image is 1.0 / 7, the rest the GPU's 0.25 / 5
static void dsCheckQuarter(const unsigned char *px, const MGLTestTarget *t, int origin, int n, int stencil,
                           const char *what)
{
    int kept = dsRed(px, t, origin, 0), fresh = dsRed(px, t, origin + n - 1, n - 1);

    if (stencil)
    {
        CHECK_MSG(kept == 5, "%s: stencil the GPU wrote reads %d, want 5", what, kept);
        CHECK_MSG(fresh == 7, "%s: uploaded stencil reads %d, want 7", what, fresh);
    }
    else
    {
        CHECK_MSG(kept > 55 && kept < 75, "%s: depth the GPU wrote reads %d/255, want 0.25 (64)", what, kept);
        CHECK_MSG(fresh > 250, "%s: uploaded depth reads %d/255, want 1.0", what, fresh);
    }
}

GPU_TEST(packed_formats, a_depth_stencil_sub_image_keeps_what_the_gpu_wrote_around_it)
{
    static const GLenum formats[2][2] = { { GL_DEPTH24_STENCIL8, GL_UNSIGNED_INT_24_8 },
                                          { GL_DEPTH32F_STENCIL8, GL_FLOAT_32_UNSIGNED_INT_24_8_REV } };
    DsScene s;

    if (!dsSceneMake(&s, 0)) { CHECK(0); return; }

    for (int f = 0; f < 2; f++)
    {
        GLubyte quarter[16 * 8];
        size_t texel = formats[f][1] == GL_UNSIGNED_INT_24_8 ? 4 : 8;
        GLuint tex = dsTexture(GL_TEXTURE_2D, formats[f][0], formats[f][1], 8, 1, 1);
        unsigned char *px;

        for (int i = 0; i < 16; i++)
            dsTexel(formats[f][1], quarter + i * texel);
        dsGPUWrite(tex, GL_TEXTURE_2D, 0, 0, 8);
        glFinish();
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 4, 4, 4, 4, GL_DEPTH_STENCIL, formats[f][1], quarter);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        dsDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 0, 0, 8);
        dsDraw(&s, GL_TEXTURE_2D, tex, 1, 0, 0, 8, 8);

        px = mgl_read_rgba8(&s.t);
        CHECK(px != NULL);
        if (px)
        {
            dsCheckQuarter(px, &s.t, 0, 8, 0, f ? "DEPTH32F_STENCIL8" : "DEPTH24_STENCIL8");
            dsCheckQuarter(px, &s.t, 8, 8, 1, f ? "DEPTH32F_STENCIL8" : "DEPTH24_STENCIL8");
            free(px);
        }
        glDeleteTextures(1, &tex);
    }

    dsSceneFree(&s);
}

GPU_TEST(packed_formats, a_depth_stencil_sub_image_lands_between_draws_that_sample_it)
{
    GLubyte quarter[16 * 4];
    DsScene s;
    GLuint tex;
    unsigned char *px;

    if (!dsSceneMake(&s, 0)) { CHECK(0); return; }

    for (int i = 0; i < 16; i++)
        dsTexel(GL_UNSIGNED_INT_24_8, quarter + i * 4);
    tex = dsTexture(GL_TEXTURE_2D, GL_DEPTH24_STENCIL8, GL_UNSIGNED_INT_24_8, 8, 1, 1);
    dsGPUWrite(tex, GL_TEXTURE_2D, 0, 0, 8);

    // nothing waits between the draws and the sub-image
    dsDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 0, 0, 8);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 4, 4, 4, 4, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, quarter);
    dsDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 0, 8, 8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&s.t);
    CHECK(px != NULL);
    if (px)
    {
        int before = dsRed(px, &s.t, 7, 7);

        CHECK_MSG(before > 55 && before < 75, "the draw before the sub-image read %d/255, want 0.25 (64)", before);
        dsCheckQuarter(px, &s.t, 8, 8, 0, "the draw after");
        free(px);
    }

    glDeleteTextures(1, &tex);
    dsSceneFree(&s);
}

GPU_TEST(packed_formats, a_depth_stencil_sub_image_reaches_a_mip_level)
{
    GLubyte quarter[4 * 8];
    DsScene s;
    GLuint tex;
    unsigned char *px;

    if (!dsSceneMake(&s, 0)) { CHECK(0); return; }

    for (int i = 0; i < 4; i++)
        dsTexel(GL_FLOAT_32_UNSIGNED_INT_24_8_REV, quarter + i * 8);
    // level 1 of an 8x8 texture is 4x4
    tex = dsTexture(GL_TEXTURE_2D, GL_DEPTH32F_STENCIL8, GL_FLOAT_32_UNSIGNED_INT_24_8_REV, 8, 2, 1);
    dsGPUWrite(tex, GL_TEXTURE_2D, 1, 0, 4);
    glFinish();
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexSubImage2D(GL_TEXTURE_2D, 1, 2, 2, 2, 2, GL_DEPTH_STENCIL, GL_FLOAT_32_UNSIGNED_INT_24_8_REV, quarter);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    dsDraw(&s, GL_TEXTURE_2D, tex, 0, 1, 0, 0, 4);
    dsDraw(&s, GL_TEXTURE_2D, tex, 1, 1, 0, 8, 4);

    px = mgl_read_rgba8(&s.t);
    CHECK(px != NULL);
    if (px)
    {
        dsCheckQuarter(px, &s.t, 0, 4, 0, "level 1");
        dsCheckQuarter(px, &s.t, 8, 4, 1, "level 1");
        free(px);
    }

    glDeleteTextures(1, &tex);
    dsSceneFree(&s);
}

GPU_TEST(packed_formats, a_depth_stencil_sub_image_reaches_one_array_layer)
{
    GLubyte quarter[16 * 4];
    DsScene s;
    GLuint tex;
    unsigned char *px;

    if (!dsSceneMake(&s, 1)) { CHECK(0); return; }

    for (int i = 0; i < 16; i++)
        dsTexel(GL_UNSIGNED_INT_24_8, quarter + i * 4);
    tex = dsTexture(GL_TEXTURE_2D_ARRAY, GL_DEPTH24_STENCIL8, GL_UNSIGNED_INT_24_8, 8, 1, 2);
    dsGPUWrite(tex, GL_TEXTURE_2D_ARRAY, 0, 0, 8);
    dsGPUWrite(tex, GL_TEXTURE_2D_ARRAY, 0, 1, 8);
    glFinish();
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 4, 4, 1, 4, 4, 1, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, quarter);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    dsDraw(&s, GL_TEXTURE_2D_ARRAY, tex, 0, 0, 1, 0, 8);
    dsDraw(&s, GL_TEXTURE_2D_ARRAY, tex, 0, 0, 0, 8, 8);

    px = mgl_read_rgba8(&s.t);
    CHECK(px != NULL);
    if (px)
    {
        int other = dsRed(px, &s.t, 15, 7);

        dsCheckQuarter(px, &s.t, 0, 8, 0, "layer 1");
        CHECK_MSG(other > 55 && other < 75, "layer 0 reads %d/255 where layer 1 was written, want 0.25 (64)", other);
        free(px);
    }

    glDeleteTextures(1, &tex);
    dsSceneFree(&s);
}

GPU_TEST(packed_formats, a_depth_stencil_sub_image_from_an_unpack_buffer_keeps_the_pixel_store)
{
    // a 6-texel-wide image in the buffer; the quarter starts 2 in and 1 down
    GLuint image[6 * 6], pbo, tex;
    DsScene s;
    unsigned char *px;

    if (!dsSceneMake(&s, 0)) { CHECK(0); return; }

    memset(image, 0, sizeof image);
    for (int y = 1; y < 5; y++)
        for (int x = 2; x < 6; x++)
            dsTexel(GL_UNSIGNED_INT_24_8, (GLubyte *)&image[y * 6 + x]);
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, sizeof image, image, GL_STATIC_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    tex = dsTexture(GL_TEXTURE_2D, GL_DEPTH24_STENCIL8, GL_UNSIGNED_INT_24_8, 8, 1, 1);
    dsGPUWrite(tex, GL_TEXTURE_2D, 0, 0, 8);
    glFinish();

    glBindTexture(GL_TEXTURE_2D, tex);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 6);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 2);
    glPixelStorei(GL_UNPACK_SKIP_ROWS, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 4, 4, 4, 4, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, (void *)0);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
    glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    dsDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 0, 0, 8);
    dsDraw(&s, GL_TEXTURE_2D, tex, 1, 0, 0, 8, 8);

    px = mgl_read_rgba8(&s.t);
    CHECK(px != NULL);
    if (px)
    {
        dsCheckQuarter(px, &s.t, 0, 8, 0, "from the unpack buffer");
        dsCheckQuarter(px, &s.t, 8, 8, 1, "from the unpack buffer");
        CHECK_MSG(dsRed(px, &s.t, 4, 4) > 250, "the quarter's first texel reads %d/255, want 1.0",
                  dsRed(px, &s.t, 4, 4));
        free(px);
    }

    glDeleteBuffers(1, &pbo);
    glDeleteTextures(1, &tex);
    dsSceneFree(&s);
}

GPU_TEST(packed_formats, a_depth_stencil_sub_image_does_not_make_the_texture_again)
{
    GLubyte quarter[4 * 4];
    DsScene s;
    GLuint tex, before = 0, after = 0;

    if (!dsSceneMake(&s, 0)) { CHECK(0); return; }

    for (int i = 0; i < 4; i++)
        dsTexel(GL_UNSIGNED_INT_24_8, quarter + i * 4);
    tex = dsTexture(GL_TEXTURE_2D, GL_DEPTH24_STENCIL8, GL_UNSIGNED_INT_24_8, 8, 1, 1);
    dsGPUWrite(tex, GL_TEXTURE_2D, 0, 0, 8);
    dsDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 0, 0, 8);

    MGLget(NULL, MGL_STAT_TEXTURE_REFILLS, &before);
    for (int i = 0; i < 4; i++)
    {
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, i * 2, 0, 2, 2, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, quarter);
        dsDraw(&s, GL_TEXTURE_2D, tex, 0, 0, 0, 8, 8);
    }
    glFinish();
    MGLget(NULL, MGL_STAT_TEXTURE_REFILLS, &after);
    CHECK_EQ_UINT(after - before, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &tex);
    dsSceneFree(&s);
}

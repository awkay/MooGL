/*
 * test_texture_storage.c
 * MGL
 *
 * Immutable and mutable texture storage: 1D/3D images, DSA texture creation
 * and binding, texture views, texture buffers, and image unit binding.
 */

#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <unistd.h>
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

/* ---------- DSA texture creation ---------- */

GPU_TEST(texture_storage, create_textures_makes_objects)
{
    GLuint t[3] = { 0 };

    glCreateTextures(GL_TEXTURE_2D, 3, t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(t[0] != 0 && t[1] != 0 && t[2] != 0);
    CHECK(t[0] != t[1] && t[1] != t[2] && t[0] != t[2]);

    CHECK_EQ_INT(glIsTexture(t[0]), GL_TRUE);
    CHECK_EQ_INT(glIsTexture(t[1]), GL_TRUE);
    CHECK_EQ_INT(glIsTexture(t[2]), GL_TRUE);

    glDeleteTextures(3, t);
    CHECK_EQ_INT(glIsTexture(t[0]), GL_FALSE);
}

GPU_TEST(texture_storage, create_textures_rejects_bad_target)
{
    GLuint t = 0;

    glCreateTextures(0x9999, 1, &t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glCreateTextures(GL_TEXTURE_2D, -1, &t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
}

GPU_TEST(texture_storage, create_textures_creates_1D_and_3D)
{
    GLuint t1d = 0, t3d = 0;

    glCreateTextures(GL_TEXTURE_1D, 1, &t1d);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(glIsTexture(t1d), GL_TRUE);

    glCreateTextures(GL_TEXTURE_3D, 1, &t3d);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(glIsTexture(t3d), GL_TRUE);

    glDeleteTextures(1, &t1d);
    glDeleteTextures(1, &t3d);
}

// GL 4.6 8.19: storage of more levels than the largest dimension has is
// INVALID_OPERATION, and leaves the texture without storage. An array's layer
// count does not add levels.
GPU_TEST(texture_storage, storage_refuses_more_levels_than_the_size_has)
{
    GLuint t[6];
    GLint fixed = -1;

    glCreateTextures(GL_TEXTURE_1D, 1, &t[0]);
    glTextureStorage1D(t[0], 5, GL_RGBA8, 8);               // 8 has 4 levels
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glCreateTextures(GL_TEXTURE_1D_ARRAY, 1, &t[1]);
    glTextureStorage2D(t[1], 5, GL_RGBA8, 8, 64);           // 64 layers add none
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glCreateTextures(GL_TEXTURE_2D, 1, &t[2]);
    glTextureStorage2D(t[2], 6, GL_RGBA8, 8, 16);           // 16 has 5
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glCreateTextures(GL_TEXTURE_3D, 1, &t[3]);
    glTextureStorage3D(t[3], 7, GL_RGBA8, 8, 16, 32);       // 32 has 6
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &t[4]);
    glTextureStorage3D(t[4], 6, GL_RGBA8, 8, 16, 64);       // 64 layers add none
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glGenTextures(1, &t[5]);
    glBindTexture(GL_TEXTURE_2D, t[5]);
    glTexStorage2D(GL_TEXTURE_2D, 5, GL_RGBA8, 8, 8);       // 8 has 4
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glBindTexture(GL_TEXTURE_2D, 0);

    // each refusal left the texture as it was: still without immutable storage
    for (int i = 0; i < 5; i++)
    {
        fixed = -1;
        glGetTextureParameteriv(t[i], GL_TEXTURE_IMMUTABLE_FORMAT, &fixed);
        CHECK_MSG(fixed == GL_FALSE, "texture %d reports immutable format %d after a refused storage call", i, fixed);
    }

    // and exactly as many levels as the size has is accepted
    glTextureStorage2D(t[2], 5, GL_RGBA8, 8, 16);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glTextureStorage3D(t[3], 6, GL_RGBA8, 8, 16, 32);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glTextureStorage3D(t[4], 5, GL_RGBA8, 8, 16, 64);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(6, t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

/* ---------- immutable 1D storage ---------- */

GPU_TEST(texture_storage, tex_storage_1D_round_trips)
{
    GLuint t = 0;
    GLint w = 0, fmt = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_1D, t);

    glTexStorage1D(GL_TEXTURE_1D, 1, GL_RGBA8, 64);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTexLevelParameteriv(GL_TEXTURE_1D, 0, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ_INT(w, 64);

    glGetTexLevelParameteriv(GL_TEXTURE_1D, 0, GL_TEXTURE_INTERNAL_FORMAT, &fmt);
    CHECK_EQ_INT(fmt, GL_RGBA8);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, tex_storage_1D_validates)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_1D, t);

    // levels must be > 0
    glTexStorage1D(GL_TEXTURE_1D, 0, GL_RGBA8, 64);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    // width must be > 0
    glTexStorage1D(GL_TEXTURE_1D, 1, GL_RGBA8, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    // bad target
    glTexStorage1D(GL_TEXTURE_2D, 1, GL_RGBA8, 64);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, texture_storage_1D_dsa_round_trips)
{
    GLuint t = 0;
    GLint w = 0, fmt = 0;

    glCreateTextures(GL_TEXTURE_1D, 1, &t);

    glTextureStorage1D(t, 1, GL_RGBA8, 64);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTextureLevelParameteriv(t, 0, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ_INT(w, 64);

    glGetTextureLevelParameteriv(t, 0, GL_TEXTURE_INTERNAL_FORMAT, &fmt);
    CHECK_EQ_INT(fmt, GL_RGBA8);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, texture_storage_1D_dsa_validates)
{
    GLuint t = 0;

    glCreateTextures(GL_TEXTURE_1D, 1, &t);

    glTextureStorage1D(t, 0, GL_RGBA8, 64);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glTextureStorage1D(t, 1, GL_RGBA8, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glTextureStorage1D(999999, 1, GL_RGBA8, 64);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDeleteTextures(1, &t);
}

/* ---------- immutable 3D storage ---------- */

GPU_TEST(texture_storage, tex_storage_3D_round_trips)
{
    GLuint t = 0;
    GLint w = 0, h = 0, d = 0, fmt = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_3D, t);

    glTexStorage3D(GL_TEXTURE_3D, 1, GL_RGBA8, 16, 8, 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTexLevelParameteriv(GL_TEXTURE_3D, 0, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ_INT(w, 16);
    glGetTexLevelParameteriv(GL_TEXTURE_3D, 0, GL_TEXTURE_HEIGHT, &h);
    CHECK_EQ_INT(h, 8);
    glGetTexLevelParameteriv(GL_TEXTURE_3D, 0, GL_TEXTURE_DEPTH, &d);
    CHECK_EQ_INT(d, 4);
    glGetTexLevelParameteriv(GL_TEXTURE_3D, 0, GL_TEXTURE_INTERNAL_FORMAT, &fmt);
    CHECK_EQ_INT(fmt, GL_RGBA8);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, texture_storage_3D_dsa)
{
    GLuint t = 0;
    GLint d = 0;

    glCreateTextures(GL_TEXTURE_3D, 1, &t);

    glTextureStorage3D(t, 1, GL_RGBA8, 16, 8, 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTextureLevelParameteriv(t, 0, GL_TEXTURE_DEPTH, &d);
    CHECK_EQ_INT(d, 4);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, tex_storage_3D_validates)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_3D, t);

    glTexStorage3D(GL_TEXTURE_3D, 1, GL_RGBA8, 0, 8, 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glTexStorage3D(GL_TEXTURE_3D, 0, GL_RGBA8, 16, 8, 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glTexStorage3D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 8, 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDeleteTextures(1, &t);
}

/* ---------- mutable 1D image via TexImage1D ---------- */

GPU_TEST(texture_storage, tex_image_1D_upload_and_readback)
{
    GLuint t = 0;
    GLint w = 0, fmt = 0;
    unsigned char src[64 * 4];
    unsigned char dst[64 * 4];

    for (int i = 0; i < 64; i++) {
        src[i * 4 + 0] = (unsigned char)i;
        src[i * 4 + 1] = (unsigned char)(255 - i);
        src[i * 4 + 2] = 128;
        src[i * 4 + 3] = 255;
    }

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_1D, t);

    glTexImage1D(GL_TEXTURE_1D, 0, GL_RGBA8, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTexLevelParameteriv(GL_TEXTURE_1D, 0, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ_INT(w, 64);
    glGetTexLevelParameteriv(GL_TEXTURE_1D, 0, GL_TEXTURE_INTERNAL_FORMAT, &fmt);
    CHECK_EQ_INT(fmt, GL_RGBA8);

    glGetTexImage(GL_TEXTURE_1D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(dst[0], 0);
    CHECK_EQ_INT(dst[4], 1);
    CHECK_EQ_INT(dst[1], 255);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, tex_image_1D_validates)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_1D, t);

    // border must be 0
    glTexImage1D(GL_TEXTURE_1D, 0, GL_RGBA8, 64, 1, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    // bad target
    glTexImage1D(GL_TEXTURE_2D, 0, GL_RGBA8, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    // negative level
    glTexImage1D(GL_TEXTURE_1D, -1, GL_RGBA8, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteTextures(1, &t);
}

/* ---------- mutable 3D image via TexImage3D ---------- */

GPU_TEST(texture_storage, tex_image_3D_upload_and_readback)
{
    GLuint t = 0;
    GLint w = 0, h = 0, d = 0;
    unsigned char src[4 * 4 * 4 * 4];

    memset(src, 0, sizeof src);
    // set one pixel in the middle
    src[2 * 4 * 4 + 2 * 4 + 0] = 42;  // slice 2, row 2, col 0
    src[2 * 4 * 4 + 2 * 4 + 1] = 43;
    src[2 * 4 * 4 + 2 * 4 + 2] = 44;
    src[2 * 4 * 4 + 2 * 4 + 3] = 255;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_3D, t);

    glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8, 4, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTexLevelParameteriv(GL_TEXTURE_3D, 0, GL_TEXTURE_WIDTH, &w);
    CHECK_EQ_INT(w, 4);
    glGetTexLevelParameteriv(GL_TEXTURE_3D, 0, GL_TEXTURE_HEIGHT, &h);
    CHECK_EQ_INT(h, 4);
    glGetTexLevelParameteriv(GL_TEXTURE_3D, 0, GL_TEXTURE_DEPTH, &d);
    CHECK_EQ_INT(d, 4);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, tex_image_3D_validates)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_3D, t);

    glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8, 4, 4, 4, 1, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glTexImage3D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDeleteTextures(1, &t);
}

/* ---------- sub-image updates ---------- */

GPU_TEST(texture_storage, tex_sub_image_1D_modifies_pixels)
{
    GLuint t = 0;
    unsigned char src[16 * 4];
    unsigned char patch[4 * 4];
    unsigned char dst[16 * 4];

    memset(src, 128, sizeof src);
    memset(patch, 0, sizeof patch);
    patch[0] = 77; patch[1] = 88; patch[2] = 99; patch[3] = 255;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_1D, t);
    glTexImage1D(GL_TEXTURE_1D, 0, GL_RGBA8, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);

    glTexSubImage1D(GL_TEXTURE_1D, 0, 4, 1, GL_RGBA, GL_UNSIGNED_BYTE, patch);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTexImage(GL_TEXTURE_1D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_EQ_INT(dst[0], 128);     // untouched
    CHECK_EQ_INT(dst[12], 128);    // untouched (pixel 3)
    CHECK_EQ_INT(dst[4 * 4 + 0], 77);  // patched pixel
    CHECK_EQ_INT(dst[4 * 4 + 3], 255);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, texture_sub_image_1D_dsa)
{
    GLuint t = 0;
    unsigned char src[16 * 4];
    unsigned char dst[16 * 4];

    memset(src, 64, sizeof src);

    glCreateTextures(GL_TEXTURE_1D, 1, &t);
    glTextureStorage1D(t, 1, GL_RGBA8, 16);
    glTextureSubImage1D(t, 0, 0, 16, GL_RGBA, GL_UNSIGNED_BYTE, src);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // check via target-based readback
    glBindTexture(GL_TEXTURE_1D, t);
    glGetTexImage(GL_TEXTURE_1D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_EQ_INT(dst[0], 64);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, texture_sub_image_2D_dsa)
{
    GLuint t = 0;
    unsigned char src[4 * 4 * 4];
    unsigned char dst[4 * 4 * 4];

    memset(src, 33, sizeof src);

    glCreateTextures(GL_TEXTURE_2D, 1, &t);
    glTextureStorage2D(t, 1, GL_RGBA8, 4, 4);
    glTextureSubImage2D(t, 0, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, src);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindTexture(GL_TEXTURE_2D, t);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_EQ_INT(dst[0], 33);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, tex_sub_image_3D_and_dsa)
{
    GLuint t = 0;
    unsigned char src[4 * 4 * 4 * 4];
    unsigned char patch[2 * 2 * 2 * 4];

    memset(src, 100, sizeof src);
    memset(patch, 200, sizeof patch);

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_3D, t);
    glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8, 4, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);

    // target-based sub-image
    glTexSubImage3D(GL_TEXTURE_3D, 0, 1, 1, 1, 2, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, patch);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // DSA sub-image on a different texture
    GLuint t2 = 0;
    glCreateTextures(GL_TEXTURE_3D, 1, &t2);
    glTextureStorage3D(t2, 1, GL_RGBA8, 4, 4, 4);
    glTextureSubImage3D(t2, 0, 0, 0, 0, 4, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, src);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &t);
    glDeleteTextures(1, &t2);
}

GPU_TEST(texture_storage, sub_image_validates)
{
    GLuint t = 0;
    unsigned char data[16] = { 0 };

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_1D, t);

    // no image defined yet
    glTexSubImage1D(GL_TEXTURE_1D, 0, 0, 4, GL_RGBA, GL_UNSIGNED_BYTE, data);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glTexImage1D(GL_TEXTURE_1D, 0, GL_RGBA8, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

    // offset + width exceeds texture bounds
    glTexSubImage1D(GL_TEXTURE_1D, 0, 14, 4, GL_RGBA, GL_UNSIGNED_BYTE, data);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteTextures(1, &t);
}

/* ---------- image unit binding ---------- */

GPU_TEST(texture_storage, bind_image_texture_round_trip)
{
    GLuint t = 0;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 32, 32);

    glBindImageTexture(0, t, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, bind_image_texture_validates)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 32, 32);

    // bad access
    glBindImageTexture(0, t, 0, GL_FALSE, 0, 0x9999, GL_RGBA8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    // bad unit
    glBindImageTexture(9999, t, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    // non-existent texture
    glBindImageTexture(0, 999999, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, bind_image_textures_batch)
{
    GLuint t[2] = { 0 };

    glGenTextures(2, t);
    glBindTexture(GL_TEXTURE_2D, t[0]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16);
    glBindTexture(GL_TEXTURE_2D, t[1]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16);

    glBindImageTextures(0, 2, t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindImageTextures(0, 0, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(2, t);
}

GPU_TEST(texture_storage, bind_image_textures_takes_buffer_textures)
{
    GLuint t, b, got = 0;

    glGenBuffers(1, &b);
    glBindBuffer(GL_TEXTURE_BUFFER, b);
    glBufferData(GL_TEXTURE_BUFFER, 64, NULL, GL_STATIC_DRAW);
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_BUFFER, t);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA8, b);

    glBindImageTextures(0, 1, &t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetIntegeri_v(GL_IMAGE_BINDING_NAME, 0, (GLint *)&got);
    CHECK_EQ_UINT(got, t);

    glBindImageTextures(0, 1, NULL);
    glDeleteTextures(1, &t);
    glDeleteBuffers(1, &b);
}

/* ---------- batch texture binding ---------- */

GPU_TEST(texture_storage, bind_textures_batch)
{
    GLuint t[2] = { 0 };

    glGenTextures(2, t);
    glBindTexture(GL_TEXTURE_2D, t[0]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16);
    glBindTexture(GL_TEXTURE_2D, t[1]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16);

    glBindTextures(0, 2, t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // unbind with NULL
    glBindTextures(0, 2, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(2, t);
}

GPU_TEST(texture_storage, bind_texture_unit)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16);

    glBindTextureUnit(0, t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // unbind
    glBindTextureUnit(0, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &t);
}

/* ---------- multisample stubs ---------- */

GPU_TEST(texture_storage, tex_image_2D_multisample_stub)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, t);

    glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 16, 16, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, tex_image_3D_multisample_stub)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, t);

    glTexImage3DMultisample(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, 4, GL_RGBA8, 16, 16, 4, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, tex_storage_2D_multisample_stub)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, t);

    glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 16, 16, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, tex_storage_3D_multisample_stub)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, t);

    glTexStorage3DMultisample(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, 4, GL_RGBA8, 16, 16, 4, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, texture_storage_2D_multisample_dsa)
{
    GLuint t = 0;

    glCreateTextures(GL_TEXTURE_2D_MULTISAMPLE, 1, &t);

    glTextureStorage2DMultisample(t, 4, GL_RGBA8, 16, 16, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, texture_storage_3D_multisample_dsa)
{
    GLuint t = 0;

    glCreateTextures(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, 1, &t);

    glTextureStorage3DMultisample(t, 4, GL_RGBA8, 16, 16, 4, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &t);
}

/* ---------- texture buffer stubs ---------- */

GPU_TEST(texture_storage, texture_buffer_stubs)
{
    GLuint tex = 0, buf = 0;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glBufferData(GL_ARRAY_BUFFER, 256, NULL, GL_STATIC_DRAW);

    glCreateTextures(GL_TEXTURE_BUFFER, 1, &tex);

    glTextureBuffer(tex, GL_RGBA8, buf);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glTextureBufferRange(tex, GL_RGBA8, buf, 0, 128);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &tex);
}

/* ---------- texture view stub ---------- */

GPU_TEST(texture_storage, texture_view_stub)
{
    GLuint src = 0, dst = 0;

    glCreateTextures(GL_TEXTURE_2D, 1, &src);
    glTextureStorage2D(src, 1, GL_RGBA8, 32, 32);

    glGenTextures(1, &dst);

    glTextureView(dst, GL_TEXTURE_2D, src, GL_RGBA8, 0, 1, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &src);
    glDeleteTextures(1, &dst);
}

// glTextureStorage2D on a cube map allocated one face, so Metal refused the
// texture and every shadow map and sky box in a DSA engine went missing
GPU_TEST(texture_storage, dsa_cube_map_gets_six_faces)
{
    GLuint tex = 0;
    unsigned char face3[4 * 4 * 4], back[6 * 4 * 4 * 4];

    for (int i = 0; i < (int)sizeof(face3); i++)
        face3[i] = (unsigned char)(i * 3);

    glCreateTextures(GL_TEXTURE_CUBE_MAP, 1, &tex);
    glTextureStorage2D(tex, 1, GL_RGBA8, 4, 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glTextureSubImage3D(tex, 0, 0, 0, 3, 4, 4, 1, GL_RGBA, GL_UNSIGNED_BYTE, face3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetTextureImage(tex, 0, GL_RGBA, GL_UNSIGNED_BYTE, sizeof(back), back);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(memcmp(back + 3 * sizeof(face3), face3, sizeof(face3)) == 0);

    glDeleteTextures(1, &tex);
}

/* Every layer of a 3D texture has to come back the way it went in. A copy into
   one layer must leave the others alone, which is what glCopyImageSubData's
   functional cases check and what this pins down without them. */
GPU_TEST(texture_storage, tex_image_3D_layers_round_trip)
{
    enum { W = 7, H = 7, D = 4 };
    GLuint t = 0;
    unsigned char src[W * H * D * 4];
    unsigned char dst[W * H * D * 4];

    for (int z = 0; z < D; z++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
            {
                int i = ((z * H + y) * W + x) * 4;

                src[i + 0] = (unsigned char)(x * 10);
                src[i + 1] = (unsigned char)(y * 10);
                src[i + 2] = (unsigned char)(z * 10 + 1);
                src[i + 3] = 255;
            }

    memset(dst, 0, sizeof dst);

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_3D, t);
    glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8, W, H, D, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTexImage(GL_TEXTURE_3D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    /* the corner of every layer, which is where a wrong image stride shows */
    for (int z = 0; z < D; z++)
    {
        int i = ((z * H + (H - 1)) * W + (W - 1)) * 4;

        CHECK_EQ_INT(dst[i + 0], (W - 1) * 10);
        CHECK_EQ_INT(dst[i + 1], (H - 1) * 10);
        CHECK_EQ_INT(dst[i + 2], z * 10 + 1);
    }

    CHECK(memcmp(src, dst, sizeof src) == 0);

    glDeleteTextures(1, &t);
}

/* A copy into one layer of a 3D texture leaves every other layer as it was. */
GPU_TEST(texture_storage, copy_into_one_3D_layer_spares_the_rest)
{
    enum { W = 7, H = 7, D = 4 };
    GLuint src_tex = 0, dst_tex = 0;
    unsigned char fill[W * H * D * 4];
    unsigned char one[4] = { 9, 9, 9, 255 };
    unsigned char dst[W * H * D * 4];

    for (size_t i = 0; i < sizeof fill; i += 4)
    {
        fill[i + 0] = (unsigned char)(i / 4);
        fill[i + 1] = 7;
        fill[i + 2] = (unsigned char)(i / (4 * W * H) + 1);
        fill[i + 3] = 255;
    }

    glGenTextures(1, &dst_tex);
    glBindTexture(GL_TEXTURE_3D, dst_tex);
    glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8, W, H, D, 0, GL_RGBA, GL_UNSIGNED_BYTE, fill);
    /* one level only, so the texture counts as complete to copy from */
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAX_LEVEL, 0);

    glGenTextures(1, &src_tex);
    glBindTexture(GL_TEXTURE_3D, src_tex);
    glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8, 1, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, one);
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAX_LEVEL, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glCopyImageSubData(src_tex, GL_TEXTURE_3D, 0, 0, 0, 0,
                       dst_tex, GL_TEXTURE_3D, 0, 6, 6, 0, 1, 1, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    memset(dst, 0, sizeof dst);
    glBindTexture(GL_TEXTURE_3D, dst_tex);
    glGetTexImage(GL_TEXTURE_3D, 0, GL_RGBA, GL_UNSIGNED_BYTE, dst);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    /* the one texel that was copied */
    {
        int i = ((0 * H + 6) * W + 6) * 4;
        CHECK_EQ_INT(dst[i + 0], 9);
    }

    /* and every layer above it, untouched */
    for (int z = 1; z < D; z++)
    {
        int i = ((z * H + 6) * W + 6) * 4;

        CHECK_EQ_INT(dst[i + 1], 7);
        CHECK_EQ_INT(dst[i + 2], z + 1);
    }

    glDeleteTextures(1, &src_tex);
    glDeleteTextures(1, &dst_tex);
}

// glTexSubImage changes only the texels it names. It used to make the Metal
// texture again from the CPU copy, which wiped whatever had been drawn into it.
GPU_TEST(texture_storage, sub_image_keeps_what_was_drawn)
{
    static const GLubyte red[4] = { 255, 0, 0, 255 };
    GLuint tex, fb;
    GLubyte px[4 * 4 * 4] = { 0 };

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);

    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glViewport(0, 0, 4, 4);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glTexSubImage2D(GL_TEXTURE_2D, 0, 1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_MSG(px[(1 * 4 + 1) * 4] == 255 && px[(1 * 4 + 1) * 4 + 1] == 0, "the new texel is %d,%d",
              px[20], px[21]);
    CHECK_MSG(px[1] == 255 && px[0] == 0, "a drawn texel is now %d,%d,%d", px[0], px[1], px[2]);

    glDeleteFramebuffers(1, &fb);
    glDeleteTextures(1, &tex);
}

// A mip chain given an unsized format at every level is one format. Level 0
// stored GL_RGB as GL_RGB8, so every later level looked different and was
// refused.
GPU_TEST(texture_storage, unsized_levels_build_one_chain)
{
    GLuint tex;
    GLubyte px[16 * 16 * 3] = { 0 };

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    for (GLint l = 0, s = 16; s > 0; l++, s >>= 1)
        glTexImage2D(GL_TEXTURE_2D, l, GL_RGB, s, s, 0, GL_RGB, GL_UNSIGNED_BYTE, px);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &tex);
}

// One texel gathered or sampled by a compute shader, written to a buffer
static int gatherProbe(const char *decl, const char *expr, GLuint tex, GLenum target, float out[4])
{
    char src[1024], log[2048] = { 0 };
    GLuint prog, ssbo;

    snprintf(src, sizeof src,
             "#version 460 core\nlayout(local_size_x = 1) in;\n"
             "layout(std430, binding = 0) buffer Out { vec4 r; };\n%s\n"
             "void main() { r = %s; }\n", decl, expr);
    prog = mgl_build_compute_program(src, log, sizeof log);
    if (!prog)
    {
        fprintf(stderr, "%s\n", log);
        return 0;
    }

    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 16, NULL, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(target, tex);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "t"), 0);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 16, out);
    glUseProgram(0);
    glDeleteBuffers(1, &ssbo);
    glDeleteProgram(prog);
    return 1;
}

// A gather that names its component on a rectangle texture. Metal wants an
// offset in front of the component, and rectangles were not given one, so
// the shader did not build.
GPU_TEST(texture_storage, rectangle_gathers_a_chosen_component)
{
    GLuint tex;
    GLfloat px[2 * 2 * 4] = { 0.1f, 0.2f, 0.3f, 0.4f,  0.1f, 0.2f, 0.3f, 0.4f,
                              0.1f, 0.2f, 0.3f, 0.4f,  0.1f, 0.2f, 0.3f, 0.4f };
    float r[4] = { -1, -1, -1, -1 };

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_RECTANGLE, tex);
    glTexImage2D(GL_TEXTURE_RECTANGLE, 0, GL_RGBA32F, 2, 2, 0, GL_RGBA, GL_FLOAT, px);
    CHECK(gatherProbe("uniform sampler2DRect t;", "textureGather(t, vec2(1.0), 1)", tex, GL_TEXTURE_RECTANGLE, r));
    CHECK_NEAR(r[0], 0.2f, 1e-5f);
    CHECK_NEAR(r[3], 0.2f, 1e-5f);
    CHECK(gatherProbe("uniform sampler2DRect t;", "textureGatherOffset(t, vec2(1.0), ivec2(0), 2)", tex,
                      GL_TEXTURE_RECTANGLE, r));
    CHECK_NEAR(r[0], 0.3f, 1e-5f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteTextures(1, &tex);
}

// A mip level defined at the wrong size is legal and leaves the texture
// incomplete, which samples as (0, 0, 0, 1). The level was refused, so the
// texture stayed complete and sampled its data.
GPU_TEST(texture_storage, a_wrong_size_level_makes_the_texture_incomplete)
{
    GLuint tex;
    static GLfloat px[4 * 4 * 4];
    float r[4] = { -1, -1, -1, -1 };

    for (int i = 0; i < 4 * 4 * 4; i++)
        px[i] = 0.5f;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, 4, 4, 0, GL_RGBA, GL_FLOAT, px);
    glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, 2, 2, 0, GL_RGBA, GL_FLOAT, px);
    glTexImage2D(GL_TEXTURE_2D, 2, GL_RGBA32F, 1, 1, 0, GL_RGBA, GL_FLOAT, px);
    glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, 1, 1, 0, GL_RGBA, GL_FLOAT, px);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK(gatherProbe("uniform sampler2D t;", "textureLod(t, vec2(0.5), 0.0)", tex, GL_TEXTURE_2D, r));
    CHECK_MSG(r[0] == 0.0f && r[3] == 1.0f, "sampled %g %g %g %g, want 0 0 0 1", r[0], r[1], r[2], r[3]);

    // the right size makes it complete again
    glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, 2, 2, 0, GL_RGBA, GL_FLOAT, px);
    CHECK(gatherProbe("uniform sampler2D t;", "textureLod(t, vec2(0.5), 0.0)", tex, GL_TEXTURE_2D, r));
    CHECK_NEAR(r[0], 0.5f, 1e-5f);
    glDeleteTextures(1, &tex);
}

// glGetTextureSubImage counts a 1D array's layers as rows, and reads every
// slice its depth asks for
GPU_TEST(texture_storage, sub_image_reads_layers_and_slices)
{
    GLuint t1 = 0, t2 = 0;
    GLubyte src[3 * 4 * 4], got[2 * 2 * 4 * 2];

    for (int i = 0; i < (int)sizeof src; i++)
        src[i] = (GLubyte)i;

    glCreateTextures(GL_TEXTURE_1D_ARRAY, 1, &t1);
    glTextureStorage2D(t1, 1, GL_RGBA8, 4, 3);
    glTextureSubImage2D(t1, 0, 0, 0, 4, 3, GL_RGBA, GL_UNSIGNED_BYTE, src);

    memset(got, 0xEE, sizeof got);
    glGetTextureSubImage(t1, 0, 1, 1, 0, 2, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, sizeof got, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    // layer 1 texel 1 starts at byte (1 * 4 + 1) * 4, layer 2 texel 1 at (2 * 4 + 1) * 4
    CHECK_MSG(got[0] == 20 && got[8] == 36, "1D array: first bytes %d and %d, want 20 and 36", got[0], got[8]);

    // a 2D array, two layers of a 2 x 2 corner
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &t2);
    glTextureStorage3D(t2, 1, GL_RGBA8, 2, 2, 3);
    glTextureSubImage3D(t2, 0, 0, 0, 0, 2, 2, 3, GL_RGBA, GL_UNSIGNED_BYTE, src);

    memset(got, 0xEE, sizeof got);
    glGetTextureSubImage(t2, 0, 0, 0, 1, 2, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, sizeof got, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(got[0] == 16 && got[16] == 32, "2D array: layer starts %d and %d, want 16 and 32", got[0], got[16]);

    glDeleteTextures(1, &t1);
    glDeleteTextures(1, &t2);
}

// A compressed level keeps each layer as rows of blocks, so a sub-image read
// or write of layer 1 starts right after layer 0's blocks
GPU_TEST(texture_storage, compressed_layers_line_up)
{
    GLuint t = 0;
    GLubyte all[2 * 2 * 2 * 16], got[2 * 2 * 16], mine[2 * 2 * 16];

    for (int i = 0; i < (int)sizeof all; i++)
        all[i] = (GLubyte)(i * 7 + 1);

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D_ARRAY, t);
    glCompressedTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_COMPRESSED_RGBA8_ETC2_EAC, 8, 8, 2, 0, sizeof all, all);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetCompressedTextureSubImage(t, 0, 0, 0, 1, 8, 8, 1, sizeof got, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(memcmp(got, all + sizeof got, sizeof got) == 0, "layer 1 read back as layer %s",
              memcmp(got, all, sizeof got) == 0 ? "0" : "garbage");

    for (int i = 0; i < (int)sizeof mine; i++)
        mine[i] = (GLubyte)(255 - i);

    glCompressedTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 1, 8, 8, 1, GL_COMPRESSED_RGBA8_ETC2_EAC,
                              sizeof mine, mine);
    glGetCompressedTextureSubImage(t, 0, 0, 0, 1, 8, 8, 1, sizeof got, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(memcmp(got, mine, sizeof got) == 0, "layer 1 written and read back differ");

    glGetCompressedTextureSubImage(t, 0, 0, 0, 0, 8, 8, 1, sizeof got, got);
    CHECK_MSG(memcmp(got, all, sizeof got) == 0, "writing layer 1 changed layer 0");

    glDeleteTextures(1, &t);
}

// Immutable compressed storage filled whole with glCompressedTexSubImage
GPU_TEST(texture_storage, compressed_storage_takes_a_full_sub_image)
{
    static GLubyte blocks[16 * 16 * 16];
    GLuint t2 = 0, ta = 0;

    glGenTextures(1, &t2);
    glBindTexture(GL_TEXTURE_2D, t2);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_COMPRESSED_RGBA8_ETC2_EAC, 64, 64);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glCompressedTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 64, 64, GL_COMPRESSED_RGBA8_ETC2_EAC, sizeof blocks, blocks);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGenTextures(1, &ta);
    glBindTexture(GL_TEXTURE_2D_ARRAY, ta);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_COMPRESSED_RGBA8_ETC2_EAC, 32, 32, 4);
    glCompressedTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 32, 32, 4, GL_COMPRESSED_RGBA8_ETC2_EAC,
                              sizeof blocks, blocks);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &t2);
    glDeleteTextures(1, &ta);
}

// A cube map array is layer-faces in a row: z counts faces, six to a layer.
// Each one written on its own has to read back in its own place.
GPU_TEST(texture_storage, cube_array_layer_faces_round_trip)
{
    enum { W = 4, LF = 12 };
    GLubyte src[W * W * 4 * LF], got[W * W * 4 * LF];
    GLuint t = 0, pbo = 0;

    for (int z = 0; z < LF; z++)
        for (int i = 0; i < W * W * 4; i++)
            src[z * W * W * 4 + i] = (GLubyte)(z * 16 + (i & 15));

    for (int use_pbo = 0; use_pbo < 2; use_pbo++)
    {
        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, t);
        glTexStorage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 1, GL_RGBA8, W, W, LF);

        if (use_pbo)
        {
            glGenBuffers(1, &pbo);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
            glBufferData(GL_PIXEL_UNPACK_BUFFER, sizeof src, src, GL_STATIC_DRAW);
        }

        // first half as one call, the rest one layer-face at a time
        glTexSubImage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 0, 0, 0, 0, W, W, 6, GL_RGBA, GL_UNSIGNED_BYTE,
                        use_pbo ? (const void *)0 : src);
        for (int z = 6; z < LF; z++)
            glTexSubImage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 0, 0, 0, z, W, W, 1, GL_RGBA, GL_UNSIGNED_BYTE,
                            use_pbo ? (const void *)(uintptr_t)(z * W * W * 4) : src + z * W * W * 4);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        if (use_pbo)
        {
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
            glDeleteBuffers(1, &pbo);
        }

        memset(got, 0, sizeof got);
        glGetTexImage(GL_TEXTURE_CUBE_MAP_ARRAY, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        for (int z = 0; z < LF; z++)
            CHECK_MSG(got[z * W * W * 4] == src[z * W * W * 4] &&
                      got[z * W * W * 4 + W * W * 4 - 1] == src[z * W * W * 4 + W * W * 4 - 1],
                      "%s: layer-face %d reads %d, want %d", use_pbo ? "pbo" : "client",
                      z, got[z * W * W * 4], src[z * W * W * 4]);

        glDeleteTextures(1, &t);
    }
}

// Each layer-face of a cube map array reads back through a framebuffer,
// before and after mipmaps are made from it
GPU_TEST(texture_storage, cube_array_layer_faces_read_through_a_framebuffer)
{
    enum { W = 8, LF = 12 };
    static GLubyte src[W * W * 4 * LF];
    GLubyte got[W * W * 4];
    GLuint t = 0, fbo = 0;

    for (int z = 0; z < LF; z++)
        for (int i = 0; i < W * W * 4; i++)
            src[z * W * W * 4 + i] = (GLubyte)(z * 16 + (i & 7));

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, t);
    glTexStorage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 4, GL_RGBA8, W, W, LF);
    glTexSubImage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 0, 0, 0, 0, W, W, LF, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);

    for (int pass = 0; pass < 2; pass++)
    {
        if (pass)
            glGenerateMipmap(GL_TEXTURE_CUBE_MAP_ARRAY);

        for (int z = 0; z < LF; z++)
        {
            glFramebufferTextureLayer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, z);
            memset(got, 0, sizeof got);
            glReadPixels(0, 0, W, W, GL_RGBA, GL_UNSIGNED_BYTE, got);
            CHECK_MSG(memcmp(got, src + z * W * W * 4, sizeof got) == 0,
                      "%s mipmaps: layer-face %d reads %d, want %d", pass ? "after" : "before",
                      z, got[0], src[z * W * W * 4]);
        }
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &t);
}

GPU_TEST(texture_storage, array_layers_survive_generated_mipmaps)
{
    enum { W = 8, LF = 12 };
    static GLubyte src[W * W * 4 * LF];
    GLubyte got[W * W * 4];
    GLuint t = 0, fbo = 0;

    for (int z = 0; z < LF; z++)
        for (int i = 0; i < W * W * 4; i++)
            src[z * W * W * 4 + i] = (GLubyte)(z * 16 + (i & 7));

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D_ARRAY, t);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 4, GL_RGBA8, W, W, LF);
    glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, W, W, LF, GL_RGBA, GL_UNSIGNED_BYTE, src);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);

    for (int pass = 0; pass < 2; pass++)
    {
        if (pass)
        {
            static GLubyte all[W * W * 4 * LF];
            glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
            glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA, GL_UNSIGNED_BYTE, all);
            CHECK_MSG(memcmp(all, src, sizeof all) == 0, "GetTexImage after mipmaps differs (first %d %d)", all[0], all[W * W * 4]);
        }

        for (int z = 0; z < LF; z++)
        {
            glFramebufferTextureLayer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, 0, z);
            memset(got, 0, sizeof got);
            glReadPixels(0, 0, W, W, GL_RGBA, GL_UNSIGNED_BYTE, got);
            CHECK_MSG(memcmp(got, src + z * W * W * 4, sizeof got) == 0,
                      "%s mipmaps: layer-face %d reads %d, want %d", pass ? "after" : "before",
                      z, got[0], src[z * W * W * 4]);
        }
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &t);
}

// A 1D array keeps its layers at every level, so each level attaches whole
GPU_TEST(texture_storage, a_1d_array_keeps_its_layers_at_every_level)
{
    GLuint t, f;
    GLint h = -1;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_1D_ARRAY, t);
    glTexStorage2D(GL_TEXTURE_1D_ARRAY, 3, GL_RGBA8, 4, 4);
    glGetTexLevelParameteriv(GL_TEXTURE_1D_ARRAY, 2, GL_TEXTURE_HEIGHT, &h);
    CHECK_EQ_INT(h, 4);

    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    for (int lv = 0; lv < 3; lv++)
    {
        glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t, lv);
        CHECK_MSG(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE, "level %d incomplete", lv);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &f);
    glDeleteTextures(1, &t);
}

// A small texture is filled straight from the CPU when it is made; every level
// and layer has to land, and a later update, after the GPU has drawn with it,
// has to land too
GPU_TEST(texture_storage, a_small_texture_keeps_every_level_and_later_updates)
{
    static const char *VS =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 460 core\n"
        "uniform sampler2DArray t;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = texture(t, vec3(0.5, 0.5, 1.0)); }\n";
    // a level reads back with both layers
    GLuint tex, p, vao, vbo, px[16 * 16], back[2 * 16 * 16];
    MGLTestTarget t;
    char log[1024];

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 3, GL_RGBA8, 16, 16, 2);
    for (int l = 0; l < 3; l++)
        for (int z = 0; z < 2; z++)
        {
            for (int i = 0; i < 256; i++)
                px[i] = 0xff000000u | (GLuint)(l * 16 + z);
            glTexSubImage3D(GL_TEXTURE_2D_ARRAY, l, 0, 0, z, 16 >> l, 16 >> l, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        }

    for (int l = 0; l < 3; l++)
    {
        int n = (16 >> l) * (16 >> l);

        glGetTexImage(GL_TEXTURE_2D_ARRAY, l, GL_RGBA, GL_UNSIGNED_BYTE, back);
        CHECK_MSG(back[0] == (0xff000000u | (GLuint)(l * 16)) && back[n] == (0xff000000u | (GLuint)(l * 16 + 1)),
                  "level %d holds %08x and %08x", l, back[0], back[n]);
    }

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS, log, sizeof log);
    CHECK(p);
    vao = mgl_fullscreen_quad(&vbo);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    mgl_target_bind(&t);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    for (int i = 0; i < 256; i++)
        px[i] = 0xff0000ffu;
    glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 1, 16, 16, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA, GL_UNSIGNED_BYTE, back);
    CHECK_MSG(back[256] == 0xff0000ffu && back[0] == 0xff000000u, "after the update %08x %08x", back[256], back[0]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// RGB9_E5 copied with glCopyImageSubData, also into R11F_G11F_B10F: with
// Metal's lossless compression on them, the bits came back changed
GPU_TEST(texture_storage, rgb9_e5_copies_arrive_whole)
{
    static unsigned char src[16 * 16 * 4], dst[16 * 16 * 4], back[16 * 16 * 4];
    GLuint tex[2];

    for (int i = 0; i < (int)sizeof src; i++)
    {
        src[i] = (unsigned char)(i * 37 + 11);
        dst[i] = (unsigned char)(i * 13 + 200);
    }

    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glGenTextures(2, tex);
    for (int t = 0; t < 2; t++)
    {
        glBindTexture(GL_TEXTURE_2D, tex[t]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB9_E5, 16, 16, 0, GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV, t ? dst : src);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    }
    glCopyImageSubData(tex[0], GL_TEXTURE_2D, 0, 0, 0, 0, tex[1], GL_TEXTURE_2D, 0, 0, 0, 0, 16, 16, 1);

    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV, back);
    CHECK_MSG(!memcmp(src, back, sizeof src), "the source changed");
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV, back);
    CHECK_MSG(!memcmp(src, back, sizeof src), "the copy arrived changed");

    // the same bits copied into the other packed float format
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R11F_G11F_B10F, 16, 16, 0, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV, dst);
    glCopyImageSubData(tex[0], GL_TEXTURE_2D, 0, 0, 0, 0, tex[1], GL_TEXTURE_2D, 0, 0, 0, 0, 16, 16, 1);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV, back);
    CHECK_MSG(!memcmp(src, back, sizeof src), "the copy into R11F_G11F_B10F arrived changed");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glDeleteTextures(2, tex);
}

// what was drawn into level 0 survives glGenerateMipmap making room for the rest
GPU_TEST(texture_storage, a_drawn_level_survives_generating_mipmaps)
{
    GLuint tex, fbo;
    GLfloat px[4] = { 0 };

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R11F_G11F_B10F, 1708, 960, 0, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    glViewport(0, 0, 1708, 960);
    glClearColor(0.5f, 0.25f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glGenerateMipmap(GL_TEXTURE_2D);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLfloat *all = malloc(1708 * 960 * 3 * sizeof(GLfloat));

        glGetTexImage(GL_TEXTURE_2D, 0, GL_RGB, GL_FLOAT, all);
        CHECK_MSG(all[0] == 0.5f && all[1] == 0.25f && all[2] == 1.0f, "level 0 read %g %g %g", all[0], all[1], all[2]);
        free(all);
    }
    glGetTexImage(GL_TEXTURE_2D, 10, GL_RGB, GL_FLOAT, px);
    CHECK_MSG(px[0] == 0.5f && px[1] == 0.25f && px[2] == 1.0f, "level 10 read %g %g %g", px[0], px[1], px[2]);

    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

/* ---------- new textures start out zeroed ---------- */

// Mac drivers hand out a texture made without data zeroed, and games show
// whatever is left in it. A magenta texture is deleted first, so the new one
// tends to get its memory.
GPU_TEST(texture_storage, new_texture_without_data_reads_zero)
{
    enum { S = 256 };
    static GLubyte px[S * S * 4];
    GLuint t = 0;
    int bad = 0;

    for (int i = 0; i < S * S; i++)
        memcpy(px + i * 4, (GLubyte[4]){ 255, 0, 255, 255 }, 4);

    for (int pass = 0; pass < 2; pass++)
    {
        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_2D, t);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, S, S, 0, GL_RGBA, GL_UNSIGNED_BYTE, pass ? NULL : px);
        glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA8, S / 2, S / 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, pass ? NULL : px);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 1);
        if (pass == 0)
        {
            // make the Metal texture before it is deleted
            glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
            glFinish();
            glDeleteTextures(1, &t);
        }
    }

    for (int level = 0; level < 2; level++)
    {
        int n = (S >> level) * (S >> level) * 4;

        memset(px, 0xAB, sizeof px);
        glGetTexImage(GL_TEXTURE_2D, level, GL_RGBA, GL_UNSIGNED_BYTE, px);
        for (int i = 0; i < n; i++)
            bad += px[i] != 0;
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(bad == 0, "%d bytes not zero across levels 0 and 1", bad);

    glDeleteTextures(1, &t);
}

/* ---------- uploads and waiting clears ---------- */

static const char *UPLOAD_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *UPLOAD_FS =
    "#version 460 core\n"
    "uniform sampler2D s;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() { o = texture(s, vec2(0.5)); }\n";

static void uploadRgbaAt(int x, int y, GLubyte out[4])
{
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, out);
}

// An upload into a texture a waiting glClear is for lands after that clear
GPU_TEST(texture_storage, an_upload_into_an_attachment_comes_after_a_waiting_clear)
{
    GLuint t, fbo;
    GLubyte blue[8 * 8 * 4], c[4];

    for (int i = 0; i < 8 * 8; i++)
    {
        blue[i * 4 + 0] = 0; blue[i * 4 + 1] = 0; blue[i * 4 + 2] = 255; blue[i * 4 + 3] = 255;
    }

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, 0);
    glViewport(0, 0, 16, 16);

    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 8, 8, GL_RGBA, GL_UNSIGNED_BYTE, blue);

    uploadRgbaAt(4, 4, c);
    CHECK_MSG(c[0] == 0 && c[2] == 255, "the upload at (4,4) is %d,%d,%d, want blue", c[0], c[1], c[2]);
    uploadRgbaAt(12, 12, c);
    CHECK_MSG(c[0] == 255 && c[2] == 0, "the clear at (12,12) is %d,%d,%d, want red", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &t);
}

// Draws before glTexSubImage2D see the old texels and draws after it the new,
// with no glFinish between them, upload after upload
GPU_TEST(texture_storage, an_upload_between_two_draws_sampling_the_texture)
{
    MGLTestTarget tg;
    char log[1024];
    GLuint prog, vao, vbo, s;
    GLubyte px[2 * 2 * 4], c[4];

    prog = mgl_build_program(UPLOAD_VS, UPLOAD_FS, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    if (!prog || !mgl_target_create(&tg, 64, 64, GL_RGBA8, 0)) { CHECK(0); return; }
    vao = mgl_fullscreen_quad(&vbo);

    for (int i = 0; i < 4; i++)
    {
        px[i * 4 + 0] = 255; px[i * 4 + 1] = 0; px[i * 4 + 2] = 0; px[i * 4 + 3] = 255;
    }
    glGenTextures(1, &s);
    glBindTexture(GL_TEXTURE_2D, s);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    mgl_target_bind(&tg);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "s"), 0);
    glBindVertexArray(vao);

    glViewport(0, 0, 32, 64);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    for (int i = 0; i < 4; i++)
    {
        px[i * 4 + 0] = 0; px[i * 4 + 1] = 255;
    }
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glViewport(32, 0, 32, 64);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    uploadRgbaAt(16, 32, c);
    CHECK_MSG(c[0] == 255 && c[1] == 0, "left %d,%d,%d, want red", c[0], c[1], c[2]);
    uploadRgbaAt(48, 32, c);
    CHECK_MSG(c[0] == 0 && c[1] == 255, "right %d,%d,%d, want green", c[0], c[1], c[2]);

    // 32 uploads, each drawn into a tile of its own before the next
    for (int k = 0; k < 32; k++)
    {
        for (int i = 0; i < 4; i++)
        {
            px[i * 4 + 0] = (GLubyte)(k * 8);
            px[i * 4 + 1] = (GLubyte)(255 - k * 8);
            px[i * 4 + 2] = (GLubyte)((k * 37) & 0xFF);
        }
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, px);
        glViewport((k % 8) * 8, (k / 8) * 8, 8, 8);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    for (int k = 0; k < 32; k++)
    {
        uploadRgbaAt((k % 8) * 8 + 4, (k / 8) * 8 + 4, c);
        CHECK_MSG(c[0] == (GLubyte)(k * 8) && c[1] == (GLubyte)(255 - k * 8) && c[2] == (GLubyte)((k * 37) & 0xFF),
                  "tile %d is %d,%d,%d, want %d,%d,%d", k, c[0], c[1], c[2], k * 8, 255 - k * 8, (k * 37) & 0xFF);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &s);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&tg);
}

/* glGenerateMipmap of the image a dispatch, a draw, a clear or a fence was
   working on, with its encoder still open: level 1 is level 0 halved, so
   the clear's 2x2 corner is its corner texel. */
GPU_TEST(texture_storage, generate_mipmap_after_work_left_open)
{
    int how = mgl_open_work_child("texture_storage.generate_mipmap_after_work_left_open");
    GLubyte got[8 * 8 * 4];
    GLuint tex, fbo;
    const char *why;

    if (how < 0)
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 4, GL_RGBA8, 8, 8);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    glViewport(0, 0, 8, 8);
    mgl_drain_errors();

    mgl_leave_open((MGLOpenWork)how);
    glBindTexture(GL_TEXTURE_2D, tex);
    glGenerateMipmap(GL_TEXTURE_2D);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    memset(got, 0xAB, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);
    why = mgl_open_work_check((MGLOpenWork)how, got, 8, 8);
    CHECK_MSG(why == NULL, "level 0: %s", why);

    memset(got, 0xAB, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 1, GL_RGBA, GL_UNSIGNED_BYTE, got);
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++)
        {
            GLubyte want[4], *p = got + (y * 4 + x) * 4;

            mgl_open_work_pixel((MGLOpenWork)how, 2 * x, 2 * y, want);
            CHECK_MSG(abs(p[0] - want[0]) <= 2 && abs(p[1] - want[1]) <= 2 && abs(p[2] - want[2]) <= 2,
                      "after %s, level 1 texel %d,%d is %d,%d,%d, want %d,%d,%d", mgl_open_work_names[how],
                      x, y, p[0], p[1], p[2], want[0], want[1], want[2]);
        }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

// ---------------------------------------------------------------------------
// Levels of a size the chain does not have (GL 4.6 section 8.17): legal in a
// mutable texture, kept as given, and the texture is mipmap-incomplete until
// the chain agrees with them.

static GLubyte oddPixels[16 * 16 * 16 * 4];

// w x w (x layers, or x w for 3D) RGBA8 of one red value, every face of a
// cube; through an unpack buffer when pbo is set
static void oddLevel(GLenum target, GLint level, int w, int layers, GLubyte red, GLuint pbo)
{
    int d = target == GL_TEXTURE_3D ? w : target == GL_TEXTURE_2D_ARRAY ? layers : 1;
    size_t n = (size_t)w * w * d;
    const void *src = oddPixels;

    for (size_t i = 0; i < n; i++)
    {
        oddPixels[i * 4] = red; oddPixels[i * 4 + 1] = 0; oddPixels[i * 4 + 2] = 0; oddPixels[i * 4 + 3] = 255;
    }
    if (pbo)
    {
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
        glBufferData(GL_PIXEL_UNPACK_BUFFER, (GLsizeiptr)(n * 4), oddPixels, GL_STREAM_DRAW);
        src = NULL;
    }

    if (target == GL_TEXTURE_2D)
        glTexImage2D(target, level, GL_RGBA8, w, w, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
    else if (target == GL_TEXTURE_CUBE_MAP)
        for (int f = 0; f < 6; f++)
            glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f, level, GL_RGBA8, w, w, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);
    else
        glTexImage3D(target, level, GL_RGBA8, w, w, d, 0, GL_RGBA, GL_UNSIGNED_BYTE, src);

    if (pbo)
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
}

static const char *oddDecl(GLenum target)
{
    return target == GL_TEXTURE_2D ? "uniform sampler2D t;" : target == GL_TEXTURE_CUBE_MAP ? "uniform samplerCube t;" :
           target == GL_TEXTURE_2D_ARRAY ? "uniform sampler2DArray t;" : "uniform sampler3D t;";
}

static const char *oddName(GLenum target)
{
    return target == GL_TEXTURE_2D ? "2D" : target == GL_TEXTURE_CUBE_MAP ? "cube" :
           target == GL_TEXTURE_2D_ARRAY ? "2D array" : "3D";
}

static float oddSample(GLenum target, GLuint tex, int lod)
{
    char expr[128];
    float r[4] = { -1, -1, -1, -1 };
    const char *at = target == GL_TEXTURE_2D ? "vec2(0.3)" : target == GL_TEXTURE_CUBE_MAP ? "vec3(1.0, 0.1, 0.1)" :
                     target == GL_TEXTURE_2D_ARRAY ? "vec3(0.3, 0.3, 1.0)" : "vec3(0.3)";

    snprintf(expr, sizeof expr, "textureLod(t, %s, %d.0)", at, lod);
    CHECK(gatherProbe(oddDecl(target), expr, tex, target, r));
    return r[0] * 255.0f;
}

static const GLenum oddTargets[4] = { GL_TEXTURE_2D, GL_TEXTURE_CUBE_MAP, GL_TEXTURE_2D_ARRAY, GL_TEXTURE_3D };

// A loader that gives a texture new levels smallest first: until level 0
// arrives each one is the wrong size for the old chain, or past its end.
// None of them may be lost.
GPU_TEST(texture_storage, levels_given_smallest_first_at_a_new_size_are_all_kept)
{
    GLuint pbo;

    glGenBuffers(1, &pbo);
    for (int t = 0; t < 4; t++)
        for (int use_pbo = 0; use_pbo < 2; use_pbo++)
        {
            GLenum target = oddTargets[t];
            GLuint tex;

            glGenTextures(1, &tex);
            glBindTexture(target, tex);
            for (int k = 0; k < 3; k++)
                oddLevel(target, k, 4 >> k, 2, 5, 0);
            glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
            glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            CHECK_NEAR(oddSample(target, tex, 0), 5.0f, 1.5f);

            glBindTexture(target, tex);
            for (int k = 4; k >= 0; k--)
                oddLevel(target, k, 16 >> k, 2, (GLubyte)((k + 1) * 40), use_pbo ? pbo : 0);
            CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR, "%s%s: defining the levels raised an error",
                      oddName(target), use_pbo ? " from a buffer" : "");

            for (int k = 0; k < 5; k++)
            {
                float got = oddSample(target, tex, k);

                CHECK_MSG(got > (k + 1) * 40 - 2 && got < (k + 1) * 40 + 2, "%s%s: level %d samples %.0f, want %d",
                          oddName(target), use_pbo ? " from a buffer" : "", k, got, (k + 1) * 40);
            }

            glDeleteTextures(1, &tex);
        }
    glDeleteBuffers(1, &pbo);
}

// A level of the wrong size keeps what it is given and what is written into
// it afterwards, and reads back at its own size.
GPU_TEST(texture_storage, a_level_of_the_wrong_size_keeps_its_texels_and_sub_images)
{
    static GLubyte got[6 * 6 * 6 * 4];
    GLubyte sub[2 * 2 * 4];
    GLuint pbo;

    for (int i = 0; i < 4; i++)
    {
        sub[i * 4] = 200; sub[i * 4 + 1] = 0; sub[i * 4 + 2] = 0; sub[i * 4 + 3] = 255;
    }
    glGenBuffers(1, &pbo);

    for (int t = 0; t < 4; t++)
        for (int use_pbo = 0; use_pbo < 2; use_pbo++)
        {
            GLenum target = oddTargets[t];
            bool layered = target == GL_TEXTURE_2D_ARRAY || target == GL_TEXTURE_3D;
            int images = target == GL_TEXTURE_3D ? 6 : target == GL_TEXTURE_2D_ARRAY ? 2 : 1;
            GLenum face = target == GL_TEXTURE_CUBE_MAP ? GL_TEXTURE_CUBE_MAP_POSITIVE_Y : target;
            const void *src = sub;
            GLint width = 0;
            GLuint tex;

            glGenTextures(1, &tex);
            glBindTexture(target, tex);
            oddLevel(target, 0, 16, 2, 10, 0);
            glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            CHECK_NEAR(oddSample(target, tex, 0), 10.0f, 1.5f);

            // the chain says 8 for level 1
            glBindTexture(target, tex);
            oddLevel(target, 1, 6, 2, 50, use_pbo ? pbo : 0);
            if (use_pbo)
            {
                glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
                glBufferData(GL_PIXEL_UNPACK_BUFFER, sizeof sub, sub, GL_STREAM_DRAW);
                src = NULL;
            }
            if (layered)
                glTexSubImage3D(target, 1, 2, 2, 1, 2, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, src);
            else
                glTexSubImage2D(face, 1, 2, 2, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, src);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
            CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR, "%s%s: the level or its sub-image raised an error",
                      oddName(target), use_pbo ? " from a buffer" : "");

            glGetTexLevelParameteriv(face, 1, GL_TEXTURE_WIDTH, &width);
            CHECK_EQ_INT(width, 6);

            memset(got, 0, sizeof got);
            glPixelStorei(GL_PACK_ALIGNMENT, 1);
            glGetTexImage(face, 1, GL_RGBA, GL_UNSIGNED_BYTE, got);
            glPixelStorei(GL_PACK_ALIGNMENT, 4);
            CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
            {
                int z = layered ? 1 : 0;
                const GLubyte *in = got + ((size_t)z * 36 + 3 * 6 + 3) * 4, *out = got + ((size_t)z * 36) * 4;
                const GLubyte *other = got + ((size_t)(images - 1 == z ? 0 : images - 1) * 36 + 3 * 6 + 3) * 4;

                CHECK_MSG(in[0] == 200 && out[0] == 50, "%s%s: level 1 reads %d inside the sub-image and %d outside, "
                          "want 200 and 50", oddName(target), use_pbo ? " from a buffer" : "", in[0], out[0]);
                if (layered)
                    CHECK_MSG(other[0] == 50, "%s%s: another image of level 1 reads %d, want 50",
                              oddName(target), use_pbo ? " from a buffer" : "", other[0]);
            }

            // the base level samples as before
            CHECK_NEAR(oddSample(target, tex, 0), 10.0f, 1.5f);
            glDeleteTextures(1, &tex);
        }

    // depth-stencil, where the CPU copy keeps its own layout
    {
        GLuint tex, d[16 * 16], one[4] = { 0xFFFFFF07u, 0xFFFFFF07u, 0xFFFFFF07u, 0xFFFFFF07u }, back[6 * 6];

        for (int i = 0; i < 16 * 16; i++)
            d[i] = (0x400000u << 8) | 5;
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, 16, 16, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, d);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        CHECK(gatherProbe("uniform sampler2D t;", "textureLod(t, vec2(0.5), 0.0)", tex, GL_TEXTURE_2D,
                          (float[4]){ 0 }));
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 1, GL_DEPTH24_STENCIL8, 6, 6, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, d);
        glTexSubImage2D(GL_TEXTURE_2D, 1, 2, 2, 2, 2, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, one);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        memset(back, 0, sizeof back);
        glGetTexImage(GL_TEXTURE_2D, 1, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, back);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_MSG((back[3 * 6 + 3] >> 8) > 0xFFFF00u && (back[3 * 6 + 3] & 0xFF) == 7,
                  "depth-stencil level 1 reads %08x inside the sub-image, want ffffff07", back[3 * 6 + 3]);
        CHECK_MSG((back[0] >> 8) > 0x3FFF00u && (back[0] >> 8) < 0x400100u && (back[0] & 0xFF) == 5,
                  "depth-stencil level 1 reads %08x outside it, want 40000005", back[0]);
        glDeleteTextures(1, &tex);
    }

    glDeleteBuffers(1, &pbo);
}

// GL 4.6 section 11.1.3.5: an incomplete texture samples as (0, 0, 0, 1).
// Once level 0 is given again at the size that makes level 1 fit, the
// texture is complete and level 1 samples what it was given.
GPU_TEST(texture_storage, a_wrong_size_level_samples_zero_until_the_chain_agrees_with_it)
{
    for (int t = 0; t < 4; t++)
    {
        GLenum target = oddTargets[t];
        bool layered = target == GL_TEXTURE_2D_ARRAY || target == GL_TEXTURE_3D;
        GLenum face = target == GL_TEXTURE_CUBE_MAP ? GL_TEXTURE_CUBE_MAP_POSITIVE_X : target;
        GLubyte sub[4 * 4 * 4];
        GLuint tex;
        float got;

        for (int i = 0; i < 16; i++)
        {
            sub[i * 4] = 220; sub[i * 4 + 1] = 0; sub[i * 4 + 2] = 0; sub[i * 4 + 3] = 255;
        }

        glGenTextures(1, &tex);
        glBindTexture(target, tex);
        oddLevel(target, 0, 16, 2, 10, 0);
        glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
        glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(target, GL_TEXTURE_MAX_LEVEL, 1);
        oddLevel(target, 1, 8, 2, 10, 0);
        CHECK_NEAR(oddSample(target, tex, 1), 10.0f, 1.5f);

        // level 1 at 6 where the chain says 8, part of it written again
        glBindTexture(target, tex);
        oddLevel(target, 1, 6, 2, 120, 0);
        if (layered)
            glTexSubImage3D(target, 1, 0, 0, 1, 4, 4, 1, GL_RGBA, GL_UNSIGNED_BYTE, sub);
        else
            glTexSubImage2D(face, 1, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, sub);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        got = oddSample(target, tex, 0);
        CHECK_MSG(got < 0.5f, "%s with a wrong-size level 1 samples %.0f at level 0, want 0 (incomplete)",
                  oddName(target), got);

        // a 12 texel base makes 6 the chain's size for level 1
        glBindTexture(target, tex);
        oddLevel(target, 0, 12, 2, 30, 0);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        got = oddSample(target, tex, 0);
        CHECK_MSG(got > 28 && got < 32, "%s once the chain agrees samples %.0f at level 0, want 30", oddName(target), got);
        got = oddSample(target, tex, 1);
        CHECK_MSG(got > 218 && got < 222, "%s once the chain agrees samples %.0f in level 1's sub-image, want 220",
                  oddName(target), got);
        {
            char expr[128];
            float r[4] = { -1, -1, -1, -1 };
            const char *at = target == GL_TEXTURE_2D ? "vec2(0.9)" : target == GL_TEXTURE_CUBE_MAP ? "vec3(1.0, -0.9, -0.9)" :
                             target == GL_TEXTURE_2D_ARRAY ? "vec3(0.9, 0.9, 0.0)" : "vec3(0.9, 0.9, 0.1)";

            snprintf(expr, sizeof expr, "textureLod(t, %s, 1.0)", at);
            CHECK(gatherProbe(oddDecl(target), expr, tex, target, r));
            CHECK_MSG(r[0] * 255.0f > 118 && r[0] * 255.0f < 122, "%s level 1 outside the sub-image samples %.0f, want 120",
                      oddName(target), r[0] * 255.0f);
        }

        glDeleteTextures(1, &tex);
    }
}

// Commits n command buffers that fail as after a GPU hang, and checks they went
static void failCommandBuffers(int n)
{
    int sent = mgl_fail_command_buffers(n, 0);

    CHECK_MSG(sent >= n, "%d command buffers committed, want %d", sent, n);
}

// A command buffer that fails says nothing about memory. After three failed
// in a row, texture creation was refused for 15 seconds and glTexStorage3D
// answered GL_OUT_OF_MEMORY, which ended conformance runs: the system kills
// the long vertex-stage loop of KHR-GL46.texture_cube_map_array.image_op_*
// as a GPU hang now and then, and ignores the next few submissions.
GPU_TEST(texture_storage, storage_after_failed_command_buffers)
{
    enum { W = 32, LF = 6, N = W * W * 4 * LF };
    static GLfloat data[N], got[N];
    GLuint tex;

    for (int i = 0; i < N; i++)
        data[i] = (GLfloat)i;

    failCommandBuffers(4);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, tex);
    glTexStorage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 1, GL_RGBA32F, W, W, LF);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glTexSubImage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 0, 0, 0, 0, W, W, LF, GL_RGBA, GL_FLOAT, data);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    memset(got, 0, sizeof got);
    glGetTexImage(GL_TEXTURE_CUBE_MAP_ARRAY, 0, GL_RGBA, GL_FLOAT, got);
    CHECK_MSG(memcmp(got, data, sizeof got) == 0, "read back %g at [1], want 1", got[1]);

    glDeleteTextures(1, &tex);
}

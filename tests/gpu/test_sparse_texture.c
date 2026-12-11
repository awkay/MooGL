/*
 * test_sparse_texture.c
 * Copyright (C) The MooGL Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * GL_ARB_sparse_texture: pages committed and decommitted on a Metal sparse heap.
 */

#include <dlfcn.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

typedef void (*CommitFn)(GLenum, GLint, GLint, GLint, GLint, GLsizei, GLsizei, GLsizei, GLboolean);

static CommitFn commitFn(void)
{
    return (CommitFn)dlsym(RTLD_DEFAULT, "glTexPageCommitmentARB");
}

static GLuint *fill(GLuint value, int n)
{
    GLuint *p = malloc(n * sizeof *p);

    for (int i = 0; i < n; i++)
        p[i] = value;
    return p;
}

// count of texels in [x, x+w) x [y, y+h) of a 256-wide level holding value
static int countValue(const GLuint *px, int stride, int x, int y, int w, int h, GLuint value)
{
    int n = 0;

    for (int j = y; j < y + h; j++)
        for (int i = x; i < x + w; i++)
            n += px[j * stride + i] == value;
    return n;
}

GPU_TEST(sparse_texture, rgba8_pages_are_128_square_and_two_levels_are_sparse)
{
    GLint n = 0, x = 0, y = 0, z = 0, levels = -1, sparse = -1;
    GLuint tex;

    glGetInternalformativ(GL_TEXTURE_2D, GL_RGBA8, GL_NUM_VIRTUAL_PAGE_SIZES_ARB, 1, &n);
    glGetInternalformativ(GL_TEXTURE_2D, GL_RGBA8, GL_VIRTUAL_PAGE_SIZE_X_ARB, 1, &x);
    glGetInternalformativ(GL_TEXTURE_2D, GL_RGBA8, GL_VIRTUAL_PAGE_SIZE_Y_ARB, 1, &y);
    glGetInternalformativ(GL_TEXTURE_2D, GL_RGBA8, GL_VIRTUAL_PAGE_SIZE_Z_ARB, 1, &z);
    CHECK_EQ_INT(n, 1);
    CHECK(x == 128 && y == 128 && z == 1);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, GL_TRUE);
    glTexStorage2D(GL_TEXTURE_2D, 3, GL_RGBA8, 256, 256);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, &sparse);
    glGetTexParameteriv(GL_TEXTURE_2D, GL_NUM_SPARSE_LEVELS_ARB, &levels);
    CHECK_EQ_INT(sparse, GL_TRUE);
    CHECK_EQ_INT(levels, 2);

    // fixed once storage exists
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, GL_FALSE);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);

    glDeleteTextures(1, &tex);

    // not a multiple of the page
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, GL_TRUE);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 200, 128);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_VALUE);
    glDeleteTextures(1, &tex);
}

// A committed page keeps what is written to it; the tail commits as a unit.
GPU_TEST(sparse_texture, committed_pages_and_the_tail_hold_their_texels)
{
    CommitFn commit = commitFn();
    GLuint tex, *green = fill(0xFF00FF00u, 256 * 256), *got = calloc(256 * 256, 4);
    GLuint blue = 0xFFFF0000u;

    CHECK(commit != NULL);
    if (!commit)
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, GL_TRUE);
    glTexStorage2D(GL_TEXTURE_2D, 3, GL_RGBA8, 256, 256);

    commit(GL_TEXTURE_2D, 0, 128, 0, 0, 128, 128, 1, GL_TRUE);
    commit(GL_TEXTURE_2D, 2, 0, 0, 0, 64, 64, 1, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 256, GL_RGBA, GL_UNSIGNED_BYTE, green);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);
    CHECK_EQ_INT(countValue(got, 256, 128, 0, 128, 128, 0xFF00FF00u), 128 * 128);

    {
        GLuint *b = fill(blue, 64 * 64);

        glTexSubImage2D(GL_TEXTURE_2D, 2, 0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, b);
        memset(got, 0, 64 * 64 * 4);
        glGetTexImage(GL_TEXTURE_2D, 2, GL_RGBA, GL_UNSIGNED_BYTE, got);
        CHECK_EQ_INT(countValue(got, 64, 0, 0, 64, 64, blue), 64 * 64);
        free(b);
    }

    // off the page grid, and past the edge of the level
    commit(GL_TEXTURE_2D, 0, 64, 0, 0, 128, 128, 1, GL_TRUE);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_VALUE);
    commit(GL_TEXTURE_2D, 0, 128, 0, 0, 256, 128, 1, GL_TRUE);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);

    commit(GL_TEXTURE_2D, 0, 128, 0, 0, 128, 128, 1, GL_FALSE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &tex);

    // a texture that is not sparse has nothing to commit
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 256, 256);
    commit(GL_TEXTURE_2D, 0, 0, 0, 0, 128, 128, 1, GL_TRUE);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);
    glDeleteTextures(1, &tex);

    free(green);
    free(got);
}

// GL_ARB_sparse_texture2: a shader learns whether it read a committed page,
// and an uncommitted one reads as zero.
GPU_TEST(sparse_texture, a_shader_sees_residency_and_zero_for_missing_pages)
{
    static const char *cs =
        "#version 450 core\n"
        "#extension GL_ARB_sparse_texture2 : require\n"
        "layout(local_size_x = 1) in;\n"
        "layout(binding = 0) uniform sampler2D t;\n"
        "layout(std430, binding = 0) buffer O { uvec4 o[]; };\n"
        "void main() {\n"
        "    vec4 a, b, c;\n"
        "    int ca = sparseTexelFetchARB(t, ivec2(130, 5), 0, a);\n"
        "    int cb = sparseTexelFetchARB(t, ivec2(5, 5), 0, b);\n"
        "    int cc = sparseTextureLodARB(t, vec2(0.75, 0.25), 0.0, c);\n"
        "    o[0] = uvec4(sparseTexelsResidentARB(ca), sparseTexelsResidentARB(cb), packUnorm4x8(a), packUnorm4x8(b));\n"
        "    o[1] = uvec4(sparseTexelsResidentARB(cc), packUnorm4x8(c), 0u, 0u);\n"
        "}\n";
    CommitFn commit = commitFn();
    GLuint tex, buf, prog, out[8] = { 0 }, *green = fill(0xFF00FF00u, 256 * 256);
    char log[4096];

    CHECK(commit != NULL);
    prog = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "compute program did not link: %s", log);
    if (!prog || !commit)
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, GL_TRUE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 256, 256);
    commit(GL_TEXTURE_2D, 0, 128, 0, 0, 128, 128, 1, GL_TRUE);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 256, GL_RGBA, GL_UNSIGNED_BYTE, green);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, out, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_EQ_UINT(out[0], 1);
    CHECK_EQ_UINT(out[1], 0);
    CHECK_EQ_UINT(out[2], 0xFF00FF00u);
    CHECK_EQ_UINT(out[3], 0);
    CHECK_EQ_UINT(out[4], 1);
    CHECK_EQ_UINT(out[5], 0xFF00FF00u);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    free(green);
}

// A compute shader's image stores land in the committed pages.
GPU_TEST(sparse_texture, image_stores_fill_committed_pages)
{
    static const char *cs =
        "#version 450 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(rgba8, binding = 0) writeonly uniform image2D img;\n"
        "void main() { imageStore(img, ivec2(gl_WorkGroupID.xy), vec4(1.0)); }\n";
    CommitFn commit = commitFn();
    GLuint tex, prog, *got = calloc(256 * 256, 4);
    char log[4096];

    prog = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "compute program did not link: %s", log);
    if (!prog || !commit)
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, GL_TRUE);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 256, 256);
    commit(GL_TEXTURE_2D, 0, 0, 0, 0, 128, 256, 1, GL_TRUE);

    glUseProgram(prog);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
    glDispatchCompute(256, 256, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_EQ_INT(countValue(got, 256, 0, 0, 128, 256, 0xFFFFFFFFu), 128 * 256);
    CHECK_EQ_INT(countValue(got, 256, 128, 0, 128, 256, 0), 128 * 256);

    // and a shader reads them back
    {
        static const char *rs =
            "#version 450 core\n"
            "layout(local_size_x = 1) in;\n"
            "layout(binding = 0) uniform sampler2D t;\n"
            "layout(std430, binding = 0) buffer O { uint o[]; };\n"
            "void main() { o[0] = packUnorm4x8(texelFetch(t, ivec2(5, 5), 0)); }\n";
        GLuint rp = mgl_build_compute_program(rs, log, sizeof log), buf, v = 7;

        glGenBuffers(1, &buf);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
        glBufferData(GL_SHADER_STORAGE_BUFFER, 4, &v, GL_DYNAMIC_COPY);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
        glUseProgram(rp);
        glBindTexture(GL_TEXTURE_2D, tex);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 4, &v);
        CHECK_EQ_UINT(v, 0xFFFFFFFFu);
        glDeleteBuffers(1, &buf);
        glDeleteProgram(rp);
    }

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    free(got);
}

// sparseImageLoadARB through a read-only image unit reports which texels are
// resident, as a texture lookup does.
GPU_TEST(sparse_texture, image_loads_report_residency)
{
    static const char *cs =
        "#version 450 core\n"
        "#extension GL_ARB_sparse_texture2 : require\n"
        "layout(local_size_x = 1) in;\n"
        "layout(rgba8, binding = 0) uniform image2D img;\n"
        "layout(std430, binding = 0) buffer O { uvec4 o[]; };\n"
        "void main() {\n"
        "    vec4 a, b;\n"
        "    int ca = sparseImageLoadARB(img, ivec2(130, 5), a);\n"
        "    int cb = sparseImageLoadARB(img, ivec2(5, 5), b);\n"
        "    o[0] = uvec4(sparseTexelsResidentARB(ca), sparseTexelsResidentARB(cb), packUnorm4x8(a), packUnorm4x8(b));\n"
        "}\n";
    CommitFn commit = commitFn();
    GLuint tex, buf, prog, out[4] = { 0 }, *green = fill(0xFF00FF00u, 256 * 256);
    char log[4096];

    prog = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "compute program did not link: %s", log);
    if (!prog || !commit)
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, GL_TRUE);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 256, 256);
    commit(GL_TEXTURE_2D, 0, 128, 0, 0, 128, 128, 1, GL_TRUE);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 256, GL_RGBA, GL_UNSIGNED_BYTE, green);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, out, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_EQ_UINT(out[0], 1);
    CHECK_EQ_UINT(out[1], 0);
    CHECK_EQ_UINT(out[2], 0xFF00FF00u);
    CHECK_EQ_UINT(out[3], 0);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    free(green);
}

// Pages come back to the pool when a texture is deleted: more than the pool
// holds, made and dropped one after another, still commits and holds data.
GPU_TEST(sparse_texture, deleted_textures_give_their_pages_back)
{
    CommitFn commit = commitFn();
    GLuint *green = fill(0xFF00FF00u, 1024 * 1024), *got = calloc(1024 * 1024, 4);
    int good = 0;

    if (!commit)
        return;

    // 4 MB a texture, 96 of them
    for (int n = 0; n < 96; n++)
    {
        GLuint tex;

        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, GL_TRUE);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1024, 1024);
        commit(GL_TEXTURE_2D, 0, 0, 0, 0, 1024, 1024, 1, GL_TRUE);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1024, 1024, GL_RGBA, GL_UNSIGNED_BYTE, green);

        if (n == 95)
        {
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            // read back through the GPU, not the CPU copy
            GLuint fb;
            glGenFramebuffers(1, &fb);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, fb);
            glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            glReadPixels(0, 0, 1024, 1024, GL_RGBA, GL_UNSIGNED_BYTE, got);
            good = countValue(got, 1024, 0, 0, 1024, 1024, 0xFF00FF00u);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
            glDeleteFramebuffers(1, &fb);
        }

        glDeleteTextures(1, &tex);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(good, 1024 * 1024);
    free(green);
    free(got);
}

// Zero gradients on a shadow sampler read level 0, or the clamp level; offset gathers compile.
GPU_TEST(sparse_texture, shadow_lookups_with_zero_gradients_and_offset_gathers)
{
    static const char *cs =
        "#version 450 core\n"
        "#extension GL_ARB_sparse_texture_clamp : require\n"
        "layout(local_size_x = 1) in;\n"
        "layout(binding = 0) uniform sampler2DShadow t;\n"
        "layout(std430, binding = 0) buffer O { uvec4 o[2]; };\n"
        "void main() {\n"
        "    const ivec2 offs[4] = ivec2[](ivec2(0), ivec2(1, 0), ivec2(0, 1), ivec2(1));\n"
        "    vec3 p = vec3(0.5, 0.5, 0.5);\n"
        "    vec4 g;\n"
        "    int gc = sparseTextureGatherOffsetsARB(t, p.xy, 0.5, offs, g);\n"
        "    float b;\n"
        "    float a = textureGrad(t, p, vec2(0), vec2(0));\n"
        "    int code = sparseTextureGradClampARB(t, p, vec2(0), vec2(0), 1.0, b);\n"
        "    float c = textureGradClampARB(t, p, vec2(0), vec2(0), 1.0);\n"
        "    o[0] = uvec4(uint(a), uint(b), uint(c), uint(sparseTexelsResidentARB(code)));\n"
        "    o[1] = uvec4(uint(dot(g, vec4(1))), uint(sparseTexelsResidentARB(gc)), 0u, 0u);\n"
        "}\n";
    static const float one[16] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    static const float zero[4] = { 0 };
    GLuint tex, buf, prog, out[8] = { 9, 9, 9, 9, 9, 9, 9, 9 };
    char log[4096];

    prog = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "compute program did not link: %s", log);
    if (!prog)
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 2, GL_DEPTH_COMPONENT32F, 4, 4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_DEPTH_COMPONENT, GL_FLOAT, one);
    glTexSubImage2D(GL_TEXTURE_2D, 1, 0, 0, 2, 2, GL_DEPTH_COMPONENT, GL_FLOAT, zero);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, out, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_EQ_UINT(out[0], 1);
    CHECK_EQ_UINT(out[1], 0);
    CHECK_EQ_UINT(out[2], 0);
    CHECK_EQ_UINT(out[3], 1);
    CHECK_EQ_UINT(out[4], 4);
    CHECK_EQ_UINT(out[5], 1);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
}

// An uncommitted texel stays zero inside one shader: an atomic or a store to
// it goes nowhere and a load of it after reads 0, while a committed texel
// keeps what was done to it.
GPU_TEST(sparse_texture, uncommitted_texels_ignore_atomics_and_stores)
{
    static const char *cs =
        "#version 450 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(r32ui, binding = 0) uniform uimage2D img;\n"
        "layout(std430, binding = 0) buffer O { uvec4 o; };\n"
        "void main() {\n"
        "    uint a = imageAtomicAdd(img, ivec2(5, 5), 7u);\n"
        "    uint b = imageAtomicAdd(img, ivec2(130, 5), 7u);\n"
        "    imageStore(img, ivec2(131, 5), uvec4(9u));\n"
        "    o = uvec4(imageLoad(img, ivec2(5, 5)).x, imageLoad(img, ivec2(130, 5)).x,\n"
        "              imageLoad(img, ivec2(131, 5)).x, a + b * 1000u);\n"
        "}\n";
    CommitFn commit = commitFn();
    GLuint tex, buf, prog, out[4] = { 9, 9, 9, 9 }, *three = fill(3u, 256 * 256);
    char log[4096];

    prog = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "compute program did not link: %s", log);
    if (!prog || !commit)
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, GL_TRUE);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 256, 256);
    commit(GL_TEXTURE_2D, 0, 0, 0, 0, 128, 256, 1, GL_TRUE);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 128, 256, GL_RED_INTEGER, GL_UNSIGNED_INT, three);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, out, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_EQ_UINT(out[0], 10);
    CHECK_EQ_UINT(out[1], 0);
    CHECK_EQ_UINT(out[2], 0);
    CHECK_EQ_UINT(out[3], 3);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    free(three);
}

// A view of a sparse texture is sparse too (ARB_sparse_texture, 8.18: "a view
// of a sparse texture ... is considered to be sparse"), so through a view the
// same holds as through the texture: atomics and stores to a page that is not
// committed do nothing and loads from it read zero, and the committed page
// takes the atomic.
GPU_TEST(sparse_texture, a_view_of_a_sparse_texture_keeps_missing_pages_missing)
{
    static const char *cs =
        "#version 450 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(r32ui, binding = 0) uniform uimage2D img;\n"
        "layout(std430, binding = 0) buffer O { uvec4 o; };\n"
        "void main() {\n"
        "    uint a = imageAtomicAdd(img, ivec2(5, 5), 7u);\n"
        "    uint b = imageAtomicAdd(img, ivec2(130, 5), 7u);\n"
        "    imageStore(img, ivec2(131, 5), uvec4(9u));\n"
        "    o = uvec4(imageLoad(img, ivec2(5, 5)).x, imageLoad(img, ivec2(130, 5)).x,\n"
        "              imageLoad(img, ivec2(131, 5)).x, a + b * 1000u);\n"
        "}\n";
    CommitFn commit = commitFn();
    GLuint tex, view, buf, prog, out[4] = { 9, 9, 9, 9 }, *three = fill(3u, 256 * 256);
    GLint sparse = 0;
    char log[4096];

    prog = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "compute program did not link: %s", log);
    if (!prog || !commit)
    {
        free(three);
        return;
    }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, GL_TRUE);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 256, 256);
    commit(GL_TEXTURE_2D, 0, 0, 0, 0, 128, 256, 1, GL_TRUE);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 128, 256, GL_RED_INTEGER, GL_UNSIGNED_INT, three);

    glGenTextures(1, &view);
    glTextureView(view, GL_TEXTURE_2D, tex, GL_R32UI, 0, 1, 0, 1);
    glBindTexture(GL_TEXTURE_2D, view);
    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, &sparse);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, out, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBindImageTexture(0, view, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_MSG(sparse == GL_TRUE, "the view says GL_TEXTURE_SPARSE_ARB %d", sparse);
    CHECK_MSG(out[0] == 10, "committed texel after the atomic: %u, want 10", out[0]);
    CHECK_MSG(out[1] == 0, "missing texel after an atomic: %u, want 0", out[1]);
    CHECK_MSG(out[2] == 0, "missing texel after a store: %u, want 0", out[2]);
    CHECK_MSG(out[3] == 3, "atomics returned %u, want 3 (3 and 0)", out[3]);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    glDeleteTextures(1, &view);
    glDeleteTextures(1, &tex);
    free(three);
}

// The same through a view of the second layer of a sparse array, whose first
// layer is all committed: the view's pages are the second layer's.
GPU_TEST(sparse_texture, a_view_of_a_later_layer_takes_that_layers_pages)
{
    static const char *cs =
        "#version 450 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(r32ui, binding = 0) uniform uimage2D img;\n"
        "layout(std430, binding = 0) buffer O { uvec4 o; };\n"
        "void main() {\n"
        "    uint a = imageAtomicAdd(img, ivec2(5, 5), 7u);\n"
        "    imageStore(img, ivec2(131, 5), uvec4(9u));\n"
        "    o = uvec4(imageLoad(img, ivec2(5, 5)).x, imageLoad(img, ivec2(131, 5)).x, a, 0u);\n"
        "}\n";
    CommitFn commit = commitFn();
    GLuint tex, view, buf, prog, out[4] = { 9, 9, 9, 9 }, *five = fill(5u, 256 * 256), *three = fill(3u, 256 * 256);
    char log[4096];

    prog = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "compute program did not link: %s", log);
    if (!prog || !commit)
    {
        free(five); free(three);
        return;
    }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_SPARSE_ARB, GL_TRUE);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_R32UI, 256, 256, 2);
    commit(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 256, 256, 1, GL_TRUE);
    commit(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 1, 128, 256, 1, GL_TRUE);
    glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 256, 256, 1, GL_RED_INTEGER, GL_UNSIGNED_INT, five);
    glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 1, 128, 256, 1, GL_RED_INTEGER, GL_UNSIGNED_INT, three);

    glGenTextures(1, &view);
    glTextureView(view, GL_TEXTURE_2D, tex, GL_R32UI, 0, 1, 1, 1);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, out, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBindImageTexture(0, view, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_MSG(out[0] == 10 && out[2] == 3, "committed texel of layer 1: atomic returned %u, then %u; want 3, then 10",
              out[2], out[0]);
    CHECK_MSG(out[1] == 0, "missing texel of layer 1 after a store: %u, want 0", out[1]);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    glDeleteTextures(1, &view);
    glDeleteTextures(1, &tex);
    free(five); free(three);
}

// ARB_sparse_texture section 8.20.2: a view of a sparse texture is sparse, and
// committing through it commits its root's pages: the view's level n and
// layer k are the root's view_min_level + n and view_min_layer + k, and a
// level in the tail takes the root's whole tail, also outside the view.
// NUM_SPARSE_LEVELS counts from the view's first level. The commit raised
// INVALID_OPERATION and the count was 0.
GPU_TEST(sparse_texture, a_view_commits_its_roots_pages_and_counts_its_own_levels)
{
    CommitFn commit = commitFn();
    GLuint tex, view, *four = fill(4u, 128 * 128 * 2), *six = fill(6u, 64 * 64 * 2), *got = calloc(128 * 128 * 2, 4);
    GLint levels = -1;

    CHECK(commit != NULL);
    if (!commit)
    {
        free(four); free(six); free(got);
        return;
    }

    // levels of 256, 128 and 64 on two layers: 128 square pages, so the
    // first two levels are sparse and the third is the tail
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_SPARSE_ARB, GL_TRUE);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 3, GL_R32UI, 256, 256, 2);

    // the root's levels 1 and 2 of layer 1
    glGenTextures(1, &view);
    glTextureView(view, GL_TEXTURE_2D, tex, GL_R32UI, 1, 2, 1, 1);
    glBindTexture(GL_TEXTURE_2D, view);
    glGetTexParameteriv(GL_TEXTURE_2D, GL_NUM_SPARSE_LEVELS_ARB, &levels);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(levels == 1, "NUM_SPARSE_LEVELS of the view: %d, want 1", levels);

    commit(GL_TEXTURE_2D, 0, 0, 0, 0, 128, 128, 1, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    commit(GL_TEXTURE_2D, 1, 0, 0, 0, 64, 64, 1, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // checked against the view: it has one layer and two levels
    commit(GL_TEXTURE_2D, 0, 0, 0, 0, 128, 128, 2, GL_TRUE);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);
    commit(GL_TEXTURE_2D, 2, 0, 0, 0, 32, 32, 1, GL_TRUE);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_VALUE);

    // the root's level 1: layer 1 holds what is written, layer 0 has no pages
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 1, 0, 0, 0, 128, 128, 2, GL_RED_INTEGER, GL_UNSIGNED_INT, four);
    glGetTexImage(GL_TEXTURE_2D_ARRAY, 1, GL_RED_INTEGER, GL_UNSIGNED_INT, got);
    CHECK_EQ_INT(countValue(got + 128 * 128, 128, 0, 0, 128, 128, 4u), 128 * 128);
    CHECK_EQ_INT(countValue(got, 128, 0, 0, 128, 128, 4u), 0);

    // the root's tail, on layer 0 too, which the view does not reach
    glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 2, 0, 0, 0, 64, 64, 2, GL_RED_INTEGER, GL_UNSIGNED_INT, six);
    memset(got, 0, 64 * 64 * 2 * 4);
    glGetTexImage(GL_TEXTURE_2D_ARRAY, 2, GL_RED_INTEGER, GL_UNSIGNED_INT, got);
    CHECK_EQ_INT(countValue(got, 64, 0, 0, 64, 128, 6u), 64 * 64 * 2);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &view);
    glDeleteTextures(1, &tex);
    free(four); free(six); free(got);
}

// The shader the next tests run, as a kernel or a fragment stage: a store to
// texel (131, 5), in the second page across, then a load of it and of (5, 5)
// in the first. o.x is what the store left at (131, 5), o.y the first page.
#define PAGE_PROBE_BODY \
    "    imageStore(img, ivec2(131, 5), uvec4(9u));\n" \
    "    o = uvec4(imageLoad(img, ivec2(131, 5)).x, imageLoad(img, ivec2(5, 5)).x, 0u, 0u);\n"

// a 256x256 R32UI texture holding 3, sparse with only its left half committed,
// or plain
static GLuint pageProbeTexture(CommitFn commit, bool sparse)
{
    GLuint tex, *three = fill(3u, 256 * 256);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    if (sparse)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SPARSE_ARB, GL_TRUE);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 256, 256);
    if (sparse)
    {
        commit(GL_TEXTURE_2D, 0, 0, 0, 0, 128, 256, 1, GL_TRUE);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 128, 256, GL_RED_INTEGER, GL_UNSIGNED_INT, three);
    }
    else
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 256, GL_RED_INTEGER, GL_UNSIGNED_INT, three);
    glBindTexture(GL_TEXTURE_2D, 0);
    free(three);
    return tex;
}

// one run of the bound program over unit 0 holding tex: compute when
// target is NULL, else a draw of the quad into it
static void pageProbeRun(GLuint tex, GLuint buf, const MGLTestTarget *target, GLuint out[4])
{
    static const GLuint nine[4] = { 99, 99, 99, 99 };

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof nine, nine);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    if (target)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    else
        glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 4 * sizeof(GLuint), out);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// One program, its unit holding a plain texture, then a sparse one, then the
// plain one again, with nothing else changed between runs. A stage runs
// without its page checks while no unit it uses needs them, so the run on the
// sparse texture has to switch to the checked function and the next one back:
// on the sparse texture the store to the missing page is ignored and loads as
// zero (ARB_sparse_texture2), on the plain one it lands.
static void pageProbeAcrossUnits(bool draw)
{
    static const char *cs =
        "#version 450 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(r32ui, binding = 0) uniform uimage2D img;\n"
        "layout(std430, binding = 0) buffer O { uvec4 o; };\n"
        "void main() {\n" PAGE_PROBE_BODY "}\n";
    static const char *vs =
        "#version 450 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    // a draw into a third of the target writes its own o
    static const char *fs =
        "#version 450 core\n"
        "layout(r32ui, binding = 0) uniform uimage2D img;\n"
        "layout(std430, binding = 0) buffer O { uvec4 r[3]; };\n"
        "out vec4 c;\n"
        "void main() {\n"
        "    uvec4 o;\n" PAGE_PROBE_BODY
        "    r[int(gl_FragCoord.x)] = o;\n"
        "    c = vec4(1.0);\n}\n";
    static const char *what[3] = { "plain", "sparse", "plain again" };
    CommitFn commit = commitFn();
    MGLTestTarget t;
    GLuint plain, sparse, buf, prog, vao = 0, vbo = 0, out[12];
    char log[4096];

    if (!commit)
        return;
    prog = draw ? mgl_build_program(vs, fs, log, sizeof log) : mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "program did not link: %s", log);
    if (!prog)
        return;
    if (draw && !mgl_target_create(&t, 3, 1, GL_RGBA8, 0)) { glDeleteProgram(prog); SKIP("no target"); }

    plain = pageProbeTexture(commit, false);
    sparse = pageProbeTexture(commit, true);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    if (draw)
    {
        mgl_target_bind(&t);
        vao = mgl_fullscreen_quad(&vbo);
    }
    glUseProgram(prog);

    // a dispatch is read back after each; the draws go into one pass, a pixel
    // each, and are read back together, so that nothing but the unit changes
    // from one draw to the next
    for (int k = 0; k < 3; k++)
    {
        if (draw)
        {
            glViewport(k, 0, 1, 1);
            glBindImageTexture(0, k == 1 ? sparse : plain, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            continue;
        }
        pageProbeRun(k == 1 ? sparse : plain, buf, NULL, out + 4 * k);
    }
    if (draw)
    {
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    }
    for (int k = 0; k < 3; k++)
        CHECK_MSG(out[4 * k] == (k == 1 ? 0u : 9u) && out[4 * k + 1] == 3u, "%s %s: o = %u, %u - want %u, 3",
                  draw ? "draw" : "dispatch", what[k], out[4 * k], out[4 * k + 1], k == 1 ? 0u : 9u);

    glUseProgram(0);
    if (draw)
    {
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
        mgl_target_destroy(&t);
    }
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    glDeleteTextures(1, &plain);
    glDeleteTextures(1, &sparse);
}

GPU_TEST(sparse_texture, one_kernel_follows_its_unit_from_plain_to_sparse_and_back)
{
    pageProbeAcrossUnits(false);
}

GPU_TEST(sparse_texture, one_draw_program_follows_its_unit_from_plain_to_sparse_and_back)
{
    pageProbeAcrossUnits(true);
}

// One kernel and one sparse texture; the page under (131, 5) is committed,
// then decommitted, between dispatches. The store lands while the page is
// there and is ignored once it is gone.
GPU_TEST(sparse_texture, a_store_follows_commitment_between_dispatches)
{
    static const char *cs =
        "#version 450 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(r32ui, binding = 0) uniform uimage2D img;\n"
        "layout(std430, binding = 0) buffer O { uvec4 o; };\n"
        "void main() {\n" PAGE_PROBE_BODY "}\n";
    static const char *what[3] = { "missing", "committed", "decommitted" };
    CommitFn commit = commitFn();
    GLuint tex, buf, prog, out[4];
    char log[4096];

    if (!commit)
        return;
    prog = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "compute program did not link: %s", log);
    if (!prog)
        return;

    tex = pageProbeTexture(commit, true);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 4 * sizeof(GLuint), NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glUseProgram(prog);

    for (int k = 0; k < 3; k++)
    {
        if (k > 0)
        {
            glBindTexture(GL_TEXTURE_2D, tex);
            commit(GL_TEXTURE_2D, 0, 128, 0, 0, 128, 128, 1, k == 1 ? GL_TRUE : GL_FALSE);
            glBindTexture(GL_TEXTURE_2D, 0);
        }
        pageProbeRun(tex, buf, NULL, out);
        CHECK_MSG(out[0] == (k == 1 ? 9u : 0u) && out[1] == 3u, "page %s: o = %u, %u - want %u, 3",
                  what[k], out[0], out[1], k == 1 ? 9u : 0u);
    }

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
}

// A stage whose page-checked function cannot be compiled is not run in its
// plain form on a sparse unit, which would let the store to the missing page
// land: the dispatch, or the draw, is left out, with no GL error. Ran plain,
// storing 9. Sources of their own: a variant compiled before would be reused.
GPU_TEST(sparse_texture, a_run_whose_checked_form_cannot_be_compiled_is_left_out)
{
    static const char *cs =
        "#version 450 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(r32ui, binding = 0) uniform uimage2D img;\n"
        "layout(std430, binding = 0) buffer O { uvec4 o; };\n"
        "void main() {\n" PAGE_PROBE_BODY "    o.w = 41u;\n}\n";
    static const char *vs =
        "#version 450 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 450 core\n"
        "layout(r32ui, binding = 0) uniform uimage2D img;\n"
        "layout(std430, binding = 0) buffer O { uvec4 o; };\n"
        "out vec4 c;\n"
        "void main() {\n" PAGE_PROBE_BODY "    o.w = 43u;\n    c = vec4(1.0);\n}\n";
    CommitFn commit = commitFn();
    MGLTestTarget t;
    GLuint tex, buf, kern, prog, vao, vbo, out[4];
    char log[4096];

    if (!commit)
        return;
    kern = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(kern != 0, "compute program did not link: %s", log);
    prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "program did not link: %s", log);
    if (!kern || !prog || !mgl_target_create(&t, 1, 1, GL_RGBA8, 0))
        return;

    tex = pageProbeTexture(commit, true);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 4 * sizeof(GLuint), NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    mgl_target_bind(&t);
    vao = mgl_fullscreen_quad(&vbo);

    MGLset(NULL, MGL_TEST_FAIL_FN_VARIANTS, 1);
    glUseProgram(kern);
    pageProbeRun(tex, buf, NULL, out);
    CHECK_MSG(out[0] == 99u && out[3] == 99u, "dispatch: o = %u, %u, %u, %u - want it left out (99)",
              out[0], out[1], out[2], out[3]);
    glUseProgram(prog);
    pageProbeRun(tex, buf, &t, out);
    CHECK_MSG(out[0] == 99u && out[3] == 99u, "draw: o = %u, %u, %u, %u - want it left out (99)",
              out[0], out[1], out[2], out[3]);
    MGLset(NULL, MGL_TEST_FAIL_FN_VARIANTS, 0);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(kern);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
}

// The page checks are fenced under a preprocessor macro in the generated MSL,
// and an application identifier reaches the MSL under its own name, so one
// spelled like the macro was turned into the macro's value: the stage stopped
// linking ("Metal rejected the generated MSL"), or its checked form stopped
// compiling. The macro is named gl_MGL...: an application cannot declare such
// a name (GLSL 4.60 section 3.7), and its old name is an ordinary identifier.
// Each spelling is tried as a uniform, a function and a local, in a kernel and
// a fragment stage, on a plain unit and on a sparse one (the checked form).
GPU_TEST(sparse_texture, application_names_do_not_collide_with_the_page_check_macro)
{
    static const char *names[] = { "MGL_PAGE_CHECKS", "gl_MGLPageChecks" };
    // each leaves o.z = 7
    static const char *const decl[3] = { "uniform uint %s;\n", "uint %s(uint v) { return v + 7u; }\n", "" };
    static const char *const use[3] = {
        "    o.z = %s + 7u;\n", "    o.z = %s(0u);\n",
        "    uint %s = imageLoad(img, ivec2(5, 5)).x + 4u;\n    o.z = %s;\n",
    };
    static const char *vs =
        "#version 450 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    CommitFn commit = commitFn();
    MGLTestTarget t;
    GLuint plain, sparse, buf, vao, vbo, out[4];

    if (!commit || !mgl_target_create(&t, 1, 1, GL_RGBA8, 0))
        return;
    plain = pageProbeTexture(commit, false);
    sparse = pageProbeTexture(commit, true);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 4 * sizeof(GLuint), NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    mgl_target_bind(&t);
    vao = mgl_fullscreen_quad(&vbo);

    for (int n = 0; n < 2; n++)
        for (int k = 0; k < 3; k++)
            for (int draw = 0; draw < 2; draw++)
            {
                char d[128], u[256], src[2048], log[4096];
                const char *id = names[n];
                GLuint prog;

                snprintf(d, sizeof d, decl[k], id);
                snprintf(u, sizeof u, use[k], id, id);
                snprintf(src, sizeof src,
                         "#version 450 core\n%s"
                         "layout(r32ui, binding = 0) uniform uimage2D img;\n"
                         "layout(std430, binding = 0) buffer O { uvec4 o; };\n%s%s"
                         "void main() {\n" PAGE_PROBE_BODY "%s%s}\n",
                         draw ? "" : "layout(local_size_x = 1) in;\n", draw ? "out vec4 c;\n" : "", d, u,
                         draw ? "    c = vec4(1.0);\n" : "");
                prog = draw ? mgl_build_program(vs, src, log, sizeof log)
                            : mgl_build_compute_program(src, log, sizeof log);
                mgl_drain_errors();

                // gl_ names are the GL's own: declaring one is an error
                if (n == 1)
                {
                    CHECK_MSG(prog == 0, "%s as a %s in a %s: built, want a compile error (GLSL 4.60 3.7)",
                              id, k == 0 ? "uniform" : k == 1 ? "function" : "local", draw ? "draw" : "kernel");
                    if (prog)
                        glDeleteProgram(prog);
                    continue;
                }
                CHECK_MSG(prog != 0, "%s as a %s in a %s did not link: %s", id,
                          k == 0 ? "uniform" : k == 1 ? "function" : "local", draw ? "draw" : "kernel", log);
                if (!prog)
                    continue;

                glUseProgram(prog);
                for (int s = 0; s < 2; s++)
                {
                    pageProbeRun(s ? sparse : plain, buf, draw ? &t : NULL, out);
                    CHECK_MSG(out[0] == (s ? 0u : 9u) && out[1] == 3u && out[2] == 7u,
                              "%s as a %s in a %s, %s unit: o = %u, %u, %u - want %u, 3, 7", id,
                              k == 0 ? "uniform" : k == 1 ? "function" : "local", draw ? "draw" : "kernel",
                              s ? "sparse" : "plain", out[0], out[1], out[2], s ? 0u : 9u);
                }
                glUseProgram(0);
                glDeleteProgram(prog);
            }

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &plain);
    glDeleteTextures(1, &sparse);
}

// MGL_TEST_PAGE_CHECKS_OFF makes every stage skip its page checks: the wrong
// choice. The store to the missing page then lands, which is what the tests
// above would catch.
GPU_TEST(sparse_texture, the_page_checks_off_switch_lets_a_missing_page_store_through)
{
    static const char *cs =
        "#version 450 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(r32ui, binding = 0) uniform uimage2D img;\n"
        "layout(std430, binding = 0) buffer O { uvec4 o; };\n"
        "void main() {\n" PAGE_PROBE_BODY "}\n";
    CommitFn commit = commitFn();
    GLuint tex, buf, prog, out[4];
    char log[4096];

    if (!commit)
        return;
    prog = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "compute program did not link: %s", log);
    if (!prog)
        return;

    tex = pageProbeTexture(commit, true);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 4 * sizeof(GLuint), NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glUseProgram(prog);

    MGLset(NULL, MGL_TEST_PAGE_CHECKS_OFF, 1);
    pageProbeRun(tex, buf, NULL, out);
    MGLset(NULL, MGL_TEST_PAGE_CHECKS_OFF, 0);
    CHECK_MSG(out[0] == 9u, "with the checks off the store to the missing page read back %u, want 9", out[0]);

    pageProbeRun(tex, buf, NULL, out);
    CHECK_MSG(out[0] == 0u, "with the checks back on it read back %u, want 0", out[0]);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
}

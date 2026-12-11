/*
 * test_bindless.c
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
 * GL_ARB_bindless_texture: textures reached through handles stored in blocks,
 * in plain uniforms and made on the spot, plus images written by handle.
 */

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

static GLuint solidTexture(const unsigned char rgba[4])
{
    unsigned char texels[4 * 4];
    GLuint tex = 0;

    for (int i = 0; i < 4; i++)
        memcpy(texels + i * 4, rgba, 4);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 2, 2);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2, 2, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glBindTexture(GL_TEXTURE_2D, 0);

    return tex;
}

static bool hasBindless(void)
{
    GLint n = 0;

    glGetIntegerv(GL_NUM_EXTENSIONS, &n);

    for (GLint i = 0; i < n; i++)
        if (!strcmp((const char *)glGetStringi(GL_EXTENSIONS, (GLuint)i), "GL_ARB_bindless_texture"))
            return true;

    return false;
}

GPU_TEST(bindless, advertised)
{
    CHECK_MSG(hasBindless(), "GL_ARB_bindless_texture is not in the extension list");
}

GPU_TEST(bindless, handles_follow_the_rules)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 };
    GLuint tex = solidTexture(red);
    GLuint smp = 0;

    GLuint64 a = glGetTextureHandleARB(tex);
    GLuint64 b = glGetTextureHandleARB(tex);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(a != 0);
    CHECK(a == b);      // the same texture gives the same handle

    glGenSamplers(1, &smp);
    glSamplerParameteri(smp, GL_TEXTURE_MIN_FILTER, GL_LINEAR);

    GLuint64 c = glGetTextureSamplerHandleARB(tex, smp);

    CHECK(c != 0 && c != a);
    CHECK(!glIsTextureHandleResidentARB(a));
    glMakeTextureHandleResidentARB(a);
    CHECK(glIsTextureHandleResidentARB(a));
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // resident twice, or a handle nobody made, is an error
    glMakeTextureHandleResidentARB(a);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glMakeTextureHandleResidentARB(0x1234);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // texture zero has no handle
    CHECK(glGetTextureHandleARB(0) == 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glMakeTextureHandleNonResidentARB(a);
    CHECK(!glIsTextureHandleResidentARB(a));

    glMakeImageHandleResidentARB(glGetImageHandleARB(tex, 0, GL_FALSE, 0, GL_RGBA8), GL_BLEND);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glDeleteSamplers(1, &smp);
    glDeleteTextures(1, &tex);
}

// ARB_bindless_texture's errors for GetImageHandleARB: INVALID_VALUE for a
// level whose image does not exist, or for one layer (layered FALSE) at or
// past the layers of the image at that level, which for a target without
// layers is one; INVALID_OPERATION for an incomplete texture, or for
// layered TRUE on a target other than 3D, 1D array, 2D array, cube map and
// cube map array. Each returns zero. They were all handles, which then
// reached a level or layer clamped into range.
GPU_TEST(bindless, image_handles_need_a_level_and_layer_that_exist_of_a_complete_texture)
{
    static const struct { GLenum target; GLint level; GLboolean layered; GLint layer; GLenum error; const char *what; } c[] = {
        { GL_TEXTURE_2D_ARRAY, 1, GL_FALSE, 2, GL_NO_ERROR, "last layer of the last level of a 3-layer array" },
        { GL_TEXTURE_2D_ARRAY, 2, GL_FALSE, 0, GL_INVALID_VALUE, "level 2 of a 2-level array" },
        { GL_TEXTURE_2D_ARRAY, 0, GL_FALSE, 3, GL_INVALID_VALUE, "layer 3 of a 3-layer array" },
        { GL_TEXTURE_2D_ARRAY, 0, GL_TRUE, 3, GL_NO_ERROR, "a whole array level, layer ignored" },
        { GL_TEXTURE_3D, 1, GL_FALSE, 1, GL_NO_ERROR, "slice 1 of level 1 (depth 2) of a 3D texture" },
        { GL_TEXTURE_3D, 1, GL_FALSE, 2, GL_INVALID_VALUE, "slice 2 of level 1 (depth 2) of a 3D texture" },
        { GL_TEXTURE_CUBE_MAP, 0, GL_FALSE, 5, GL_NO_ERROR, "face 5 of a cube map" },
        { GL_TEXTURE_CUBE_MAP, 0, GL_FALSE, 6, GL_INVALID_VALUE, "face 6 of a cube map" },
        { GL_TEXTURE_2D, 0, GL_FALSE, 1, GL_INVALID_VALUE, "layer 1 of a 2D texture" },
        { GL_TEXTURE_2D, 0, GL_TRUE, 0, GL_INVALID_OPERATION, "a 2D texture taken layered" },
        { 0, 0, GL_FALSE, 0, GL_INVALID_OPERATION, "an incomplete texture" },
    };
    GLuint tex[5];

    if (!hasBindless())
        SKIP("no GL_ARB_bindless_texture");

    glGenTextures(5, tex);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex[0]);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 2, GL_RGBA8, 4, 4, 3);
    glBindTexture(GL_TEXTURE_3D, tex[1]);
    glTexStorage3D(GL_TEXTURE_3D, 2, GL_RGBA8, 4, 4, 4);
    glBindTexture(GL_TEXTURE_CUBE_MAP, tex[2]);
    glTexStorage2D(GL_TEXTURE_CUBE_MAP, 1, GL_RGBA8, 4, 4);
    glBindTexture(GL_TEXTURE_2D, tex[3]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);
    // one level, and a minification filter that wants mipmaps
    glBindTexture(GL_TEXTURE_2D, tex[4]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    glBindTexture(GL_TEXTURE_2D, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    for (size_t i = 0; i < sizeof c / sizeof c[0]; i++)
    {
        GLuint t = c[i].target == GL_TEXTURE_2D_ARRAY ? tex[0] : c[i].target == GL_TEXTURE_3D ? tex[1] :
                   c[i].target == GL_TEXTURE_CUBE_MAP ? tex[2] : c[i].target == GL_TEXTURE_2D ? tex[3] : tex[4];
        GLuint64 h = glGetImageHandleARB(t, c[i].level, c[i].layered, c[i].layer, GL_RGBA8);
        GLenum e = mgl_drain_errors();

        CHECK_MSG(e == c[i].error, "%s: error 0x%x, want 0x%x", c[i].what, e, c[i].error);
        CHECK_MSG((h != 0) == (c[i].error == GL_NO_ERROR), "%s: handle %s", c[i].what, h ? "given" : "zero");
    }

    glDeleteTextures(5, tex);
}

// Handles reach the shader three ways: in a uniform block, in a storage block
// indexed by a value the GPU picks, and built from a plain uvec2 uniform.
GPU_TEST(bindless, compute_samples_through_handles)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 };
    static const unsigned char green[4] = { 0, 255, 0, 255 };
    static const unsigned char blue[4] = { 0, 0, 255, 255 };
    static const char *src =
        "#version 460 core\n"
        "#extension GL_ARB_bindless_texture : require\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std140, binding = 0) uniform Ubo { sampler2D fromUbo; };\n"
        "layout(std430, binding = 1) buffer Table { uint pick; sampler2D list[]; };\n"
        "layout(std430, binding = 2) buffer Out { vec4 got[3]; };\n"
        "uniform uvec2 raw;\n"
        "void main() {\n"
        "    got[0] = texture(fromUbo, vec2(0.5));\n"
        "    got[1] = textureLod(list[pick], vec2(0.5), 0.0);\n"
        "    got[2] = texelFetch(sampler2D(raw), ivec2(1, 1), 0);\n"
        "}\n";
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(src, log, sizeof log);

    CHECK_MSG(prog != 0, "did not build: %s", log);

    if (prog == 0)
        return;

    GLuint tex[3] = { solidTexture(red), solidTexture(green), solidTexture(blue) };
    GLuint64 h[3];

    for (int i = 0; i < 3; i++)
    {
        h[i] = glGetTextureHandleARB(tex[i]);
        glMakeTextureHandleResidentARB(h[i]);
    }

    GLuint bufs[3];
    GLuint table[2 + 2 * 3] = { 1, 0 };     // pick = 1, then padding to 8 bytes

    memcpy(table + 2, h, sizeof(h));
    glGenBuffers(3, bufs);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, bufs[0]);
    glBufferData(GL_UNIFORM_BUFFER, 16, NULL, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, 8, &h[0]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, bufs[1]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(table), table, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, bufs[2]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 3 * 16, NULL, GL_DYNAMIC_READ);

    glUseProgram(prog);
    glUniform2ui(glGetUniformLocation(prog, "raw"), (GLuint)h[2], (GLuint)(h[2] >> 32));
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    float got[12] = { 0 };

    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(got), got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    static const float want[12] = { 1, 0, 0, 1,   0, 1, 0, 1,   0, 0, 1, 1 };

    for (int i = 0; i < 12; i++)
        CHECK_MSG(got[i] == want[i], "component %d read %g, not %g", i, got[i], want[i]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteBuffers(3, bufs);
    glDeleteTextures(3, tex);
}

GPU_TEST(bindless, compute_writes_an_image_by_handle)
{
    static const char *src =
        "#version 460 core\n"
        "#extension GL_ARB_bindless_texture : require\n"
        "layout(local_size_x = 1) in;\n"
        "uniform uvec2 target;\n"
        "void main() { imageStore(layout(rgba8) image2D(target), ivec2(1, 0), vec4(0, 1, 0, 1)); }\n";
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(src, log, sizeof log);

    if (prog == 0)
    {
        // some front ends want the format on the declaration instead
        src =
            "#version 460 core\n"
            "#extension GL_ARB_bindless_texture : require\n"
            "layout(local_size_x = 1) in;\n"
            "uniform uvec2 target;\n"
            "void main() { imageStore(image2D(target), ivec2(1, 0), vec4(0, 1, 0, 1)); }\n";
        prog = mgl_build_compute_program(src, log, sizeof log);
    }

    CHECK_MSG(prog != 0, "did not build: %s", log);

    if (prog == 0)
        return;

    GLuint tex = 0;
    unsigned char texels[2 * 4] = { 0 };

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 2, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    // made now, before it is an image, so the handle has to have it made again
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);

    GLuint64 h = glGetImageHandleARB(tex, 0, GL_FALSE, 0, GL_RGBA8);

    glMakeImageHandleResidentARB(h, GL_WRITE_ONLY);
    glUseProgram(prog);
    glUniform2ui(glGetUniformLocation(prog, "target"), (GLuint)h, (GLuint)(h >> 32));
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glFinish();

    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_UINT(texels[0], 0);
    CHECK_EQ_UINT(texels[4], 0);
    CHECK_EQ_UINT(texels[5], 255);
    CHECK_EQ_UINT(texels[7], 255);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
}

// The same lookup from a fragment shader, handle in a uniform block
GPU_TEST(bindless, fragment_samples_through_a_handle)
{
    static const unsigned char blue[4] = { 0, 0, 255, 255 };
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0, 1); }\n";
    static const char *fs =
        "#version 460 core\n"
        "#extension GL_ARB_bindless_texture : require\n"
        "layout(std140, binding = 3) uniform Mat { sampler2D albedo; };\n"
        "out vec4 color;\n"
        "void main() { color = texture(albedo, vec2(0.5)); }\n";
    char log[2048] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "did not build: %s", log);

    if (prog == 0)
        return;

    MGLTestTarget t;

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
    {
        CHECK_MSG(0, "no render target");
        glDeleteProgram(prog);
        return;
    }

    GLuint tex = solidTexture(blue);
    GLuint64 h = glGetTextureHandleARB(tex);
    GLuint ubo, vao, vbo;

    glMakeTextureHandleResidentARB(h);
    glGenBuffers(1, &ubo);
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, ubo);
    glBufferData(GL_UNIFORM_BUFFER, 16, NULL, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, 8, &h);

    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glUseProgram(prog);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    unsigned char *px = mgl_read_rgba8(&t);
    unsigned char rgba[4] = { 0 };

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(px != NULL);

    if (px)
    {
        mgl_pixel_at(px, &t, 4, 4, rgba);
        free(px);
    }

    CHECK_EQ_UINT(rgba[0], 0);
    CHECK_EQ_UINT(rgba[2], 255);

    mgl_target_destroy(&t);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteBuffers(1, &ubo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteTextures(1, &tex);
}

// GL_EXT_shader_image_load_formatted: an image read without a format qualifier
// takes its format from the image that is bound
GPU_TEST(bindless, image_loads_without_a_format)
{
    static const char *src =
        "#version 460 core\n"
        "#extension GL_EXT_shader_image_load_formatted : require\n"
        "layout(local_size_x = 1) in;\n"
        "layout(binding = 0) uniform image2D img;\n"
        "layout(std430, binding = 1) buffer Out { vec4 got; };\n"
        "void main() { got = imageLoad(img, ivec2(1, 0)); }\n";
    static const unsigned char texels[8] = { 0, 0, 0, 0,   0, 255, 0, 255 };
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(src, log, sizeof log);

    CHECK_MSG(prog != 0, "did not build: %s", log);

    if (prog == 0)
        return;

    GLuint tex = 0, buf = 0;
    float got[4] = { 0 };

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 2, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);

    glGenBuffers(1, &buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 16, NULL, GL_DYNAMIC_READ);

    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(got), got);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(got[0] == 0.0f && got[1] == 1.0f && got[3] == 1.0f,
              "read %g %g %g %g", got[0], got[1], got[2], got[3]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &tex);
}

// ARB_bindless_texture: once a texture has a handle its state is immutable,
// so glTexBuffer / glTexBufferRange on it is INVALID_OPERATION and the handle
// keeps reading the buffer it was made with.
GPU_TEST(bindless, a_buffer_texture_with_a_handle_cannot_change_its_buffer)
{
    GLuint tex = 0, bufs[2] = { 0, 0 };
    GLint store = 0;
    GLuint64 h;

    glGenBuffers(2, bufs);
    for (int i = 0; i < 2; i++)
    {
        glBindBuffer(GL_TEXTURE_BUFFER, bufs[i]);
        glBufferData(GL_TEXTURE_BUFFER, 4096, NULL, GL_STATIC_DRAW);
    }
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA8, bufs[0]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    h = glGetTextureHandleARB(tex);
    CHECK(h != 0);
    glMakeTextureHandleResidentARB(h);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA8, bufs[1]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glTexBufferRange(GL_TEXTURE_BUFFER, GL_RGBA8, bufs[1], 0, 256);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA8, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glGetTexLevelParameteriv(GL_TEXTURE_BUFFER, 0, GL_TEXTURE_BUFFER_DATA_STORE_BINDING, &store);
    CHECK_EQ_UINT((GLuint)store, bufs[0]);

    glMakeTextureHandleNonResidentARB(h);
    glBindTexture(GL_TEXTURE_BUFFER, 0);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(2, bufs);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// A program whose fragment stage samples through a handle puts its ID table
// in a fragment buffer slot; the next program's uniform block in that slot
// has to be sent again, not taken as still there (§7.6, §5.3.3 rule 1). One
// pass: B, A, B; the last B draw reads its own block. 16 bytes go inline,
// 64 KB as a buffer.
GPU_TEST(bindless, a_handle_program_between_two_block_draws_leaves_the_block_alone)
{
    static const unsigned char blue[4] = { 0, 0, 255, 255 };
    static const float green[4] = { 0, 1, 0, 1 };
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0, 1); }\n";
    static const char *fs_handle =
        "#version 460 core\n"
        "#extension GL_ARB_bindless_texture : require\n"
        "layout(bindless_sampler) uniform sampler2D albedo;\n"
        "out vec4 color;\n"
        "void main() { color = texture(albedo, vec2(0.5)); }\n";
    static const char *fs_block =
        "#version 460 core\n"
        "layout(std140, binding = 0) uniform C { vec4 colour; };\n"
        "out vec4 color;\n"
        "void main() { color = colour; }\n";
    static const GLsizeiptr sizes[2] = { 16, 65536 };
    char log[2048] = "";
    GLuint a = mgl_build_program(vs, fs_handle, log, sizeof log);
    GLuint b = mgl_build_program(vs, fs_block, log, sizeof log);
    MGLTestTarget t;
    GLuint tex, ubo, vao, vbo;
    GLuint64 h;

    CHECK_MSG(a && b, "did not build: %s", log);
    if (!a || !b || !mgl_target_create(&t, 24, 8, GL_RGBA8, 0))
        return;

    tex = solidTexture(blue);
    h = glGetTextureHandleARB(tex);
    glMakeTextureHandleResidentARB(h);
    glUseProgram(a);
    glUniformHandleui64ARB(glGetUniformLocation(a, "albedo"), h);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);

    for (int k = 0; k < 2; k++)
    {
        unsigned char *px, c[4];

        glGenBuffers(1, &ubo);
        glBindBuffer(GL_UNIFORM_BUFFER, ubo);
        glBufferData(GL_UNIFORM_BUFFER, sizes[k], NULL, GL_STATIC_DRAW);
        glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof green, green);
        glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);

        for (int col = 0; col < 3; col++)
        {
            glUseProgram(col == 1 ? a : b);
            glViewport(col * 8, 0, 8, 8);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        px = mgl_read_rgba8(&t);
        CHECK(px != NULL);
        for (int col = 0; px && col < 3; col++)
        {
            int want_blue = col == 1;

            mgl_pixel_at(px, &t, col * 8 + 4, 4, c);
            CHECK_MSG(want_blue ? (c[2] > 250 && c[1] < 5) : (c[1] > 250 && c[2] < 5),
                      "%ld bytes: draw %d is %d,%d,%d, want %s", (long)sizes[k], col, c[0], c[1], c[2],
                      want_blue ? "blue" : "green");
        }
        free(px);

        glBindBufferBase(GL_UNIFORM_BUFFER, 0, 0);
        glDeleteBuffers(1, &ubo);
    }

    glUseProgram(0);
    glMakeTextureHandleNonResidentARB(h);
    glDeleteTextures(1, &tex);
    glDeleteProgram(a);
    glDeleteProgram(b);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A buffer texture read only through a resident handle has no binding a draw
// records, so a glBufferSubData into the bytes a pending draw reads has to be
// done as a GPU copy ordered after that draw, never in place: the draw sees
// the old bytes and the next draw the new ones (§7.6, §5.3.3 rule 1).
static GLuint bindlessStat(GLenum which)
{
    GLuint v = 0;

    MGLget(NULL, which, &v);
    return v;
}

GPU_TEST(bindless, a_write_into_a_buffer_a_pending_draw_reads_by_handle_is_staged)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0, 1); }\n";
    static const char *fs =
        "#version 460 core\n"
        "#extension GL_ARB_bindless_texture : require\n"
        "layout(bindless_sampler) uniform samplerBuffer colours;\n"
        "out vec4 color;\n"
        "void main() { color = texelFetch(colours, 0); }\n";
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    static const unsigned char junk[16] = { 0 };
    char log[2048] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);
    MGLTestTarget t;
    GLuint buf, tex, vao, vbo, s0, d0;
    GLuint64 h;
    unsigned char *px, l[4] = { 0 }, r[4] = { 0 };

    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&t, 16, 8, GL_RGBA8, 0))
        return;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, 1 << 20, NULL, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_TEXTURE_BUFFER, 0, sizeof red, red);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA32F, buf);
    glBindTexture(GL_TEXTURE_BUFFER, 0);
    h = glGetTextureHandleARB(tex);
    glMakeTextureHandleResidentARB(h);

    glUseProgram(prog);
    glUniformHandleui64ARB(glGetUniformLocation(prog, "colours"), h);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    // the first write after a draw takes the whole buffer as busy; after the
    // finish the busy ranges are exact
    glViewport(0, 0, 8, 8);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBufferSubData(GL_TEXTURE_BUFFER, (1 << 20) - 16, 16, junk);
    glFinish();

    glDrawArrays(GL_TRIANGLES, 0, 6);
    s0 = bindlessStat(MGL_STAT_STAGED_BUFFER_WRITES);
    d0 = bindlessStat(MGL_STAT_DIRECT_BUFFER_WRITES);
    glBufferSubData(GL_TEXTURE_BUFFER, 0, sizeof green, green);
    CHECK_MSG(bindlessStat(MGL_STAT_STAGED_BUFFER_WRITES) - s0 == 1 && bindlessStat(MGL_STAT_DIRECT_BUFFER_WRITES) - d0 == 0,
              "the write was staged +%u direct +%u, want +1 +0",
              bindlessStat(MGL_STAT_STAGED_BUFFER_WRITES) - s0, bindlessStat(MGL_STAT_DIRECT_BUFFER_WRITES) - d0);
    glViewport(8, 0, 8, 8);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 4, 4, l);
        mgl_pixel_at(px, &t, 12, 4, r);
        free(px);
    }
    CHECK_MSG(l[0] > 250 && l[1] < 5, "the first draw read %d,%d,%d, want red", l[0], l[1], l[2]);
    CHECK_MSG(r[1] > 250 && r[0] < 5, "the second draw read %d,%d,%d, want green", r[0], r[1], r[2]);

    glUseProgram(0);
    glMakeTextureHandleNonResidentARB(h);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// ARB_bindless_texture: once a texture or image handle names a texture, its
// parameters and the size and format of its images are fixed. TexImage*,
// CopyTexImage*, CompressedTexImage*, TexStorage*, TexBuffer* and
// TexParameter* on it raise INVALID_OPERATION and change nothing, and so does
// SamplerParameter* on a sampler a handle names. Texel data may still change.
GPU_TEST(bindless, a_texture_or_sampler_with_a_handle_cannot_be_redefined)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 };
    unsigned char px[16] = { 0 }, block[8] = { 0 };
    GLuint tex = 0, img = 0, ms = 0, smp = 0;
    GLint iv[4] = { GL_NEAREST, 0, 0, 0 }, got = 0;
    GLfloat fv[4] = { 1, 1, 1, 1 };
    GLuint64 h, hi, hs, hm;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    h = glGetTextureHandleARB(tex);
    CHECK(h != 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

#define REFUSED(call) do { call; CHECK_MSG(mgl_drain_errors() == GL_INVALID_OPERATION, "%s was not refused", #call); } while (0)
    REFUSED(glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL));
    REFUSED(glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL));
    REFUSED(glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4));
    REFUSED(glTextureStorage2D(tex, 1, GL_RGBA8, 4, 4));
    REFUSED(glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 0, 0, 4, 4, 0));
    REFUSED(glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 4, 4, 0, 8, block));
    REFUSED(glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST));
    REFUSED(glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MIN_LOD, 1.0f));
    REFUSED(glTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, iv));
    REFUSED(glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, fv));
    REFUSED(glTexParameterIiv(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, iv));
    REFUSED(glTexParameterIuiv(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, (const GLuint *)iv));
    REFUSED(glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER, GL_NEAREST));
    REFUSED(glTextureParameterf(tex, GL_TEXTURE_MIN_LOD, 1.0f));
    REFUSED(glTextureParameteriv(tex, GL_TEXTURE_MIN_FILTER, iv));
    REFUSED(glTextureParameterfv(tex, GL_TEXTURE_BORDER_COLOR, fv));
    REFUSED(glTextureParameterIiv(tex, GL_TEXTURE_MIN_FILTER, iv));
    REFUSED(glTextureParameterIuiv(tex, GL_TEXTURE_MIN_FILTER, (const GLuint *)iv));

    // nothing changed, and the texels still may
    glGetTexParameteriv(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, &got);
    CHECK_EQ_INT(got, GL_LINEAR);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &got);
    CHECK_EQ_INT(got, 2);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &got);
    CHECK_EQ_INT(got, GL_RGBA8);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, red);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // an image handle fixes its texture too
    glGenTextures(1, &img);
    glBindTexture(GL_TEXTURE_2D, img);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    // complete, or there is no image handle (ARB_bindless_texture)
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    hi = glGetImageHandleARB(img, 0, GL_FALSE, 0, GL_RGBA8);
    CHECK(hi != 0);
    REFUSED(glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL));
    REFUSED(glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST));

    // a multisample texture made by TexImage2DMultisample
    glGenTextures(1, &ms);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, ms);
    glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 4, 4, GL_TRUE);
    hm = glGetTextureHandleARB(ms);
    CHECK(hm != 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    REFUSED(glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 8, 8, GL_TRUE));
    REFUSED(glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 8, 8, GL_TRUE));
    glGetTexLevelParameteriv(GL_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_WIDTH, &got);
    CHECK_EQ_INT(got, 4);

    // a sampler a handle names
    glGenSamplers(1, &smp);
    glSamplerParameteri(smp, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    hs = glGetTextureSamplerHandleARB(tex, smp);
    CHECK(hs != 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    REFUSED(glSamplerParameteri(smp, GL_TEXTURE_MIN_FILTER, GL_LINEAR));
    REFUSED(glSamplerParameterf(smp, GL_TEXTURE_MIN_LOD, 1.0f));
    REFUSED(glSamplerParameteriv(smp, GL_TEXTURE_MIN_FILTER, iv));
    REFUSED(glSamplerParameterfv(smp, GL_TEXTURE_BORDER_COLOR, fv));
    REFUSED(glSamplerParameterIiv(smp, GL_TEXTURE_MIN_FILTER, iv));
    REFUSED(glSamplerParameterIuiv(smp, GL_TEXTURE_MIN_FILTER, (const GLuint *)iv));
    glGetSamplerParameteriv(smp, GL_TEXTURE_MIN_FILTER, &got);
    CHECK_EQ_INT(got, GL_NEAREST);
#undef REFUSED

    glBindTexture(GL_TEXTURE_2D, 0);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, 0);
    glDeleteSamplers(1, &smp);
    glDeleteTextures(1, &tex);
    glDeleteTextures(1, &img);
    glDeleteTextures(1, &ms);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// A draw keeps the texture its handle named when it was issued. Deleting the
// texture frees the handle's table slot and the next handle takes it; a draw
// recorded before, not yet run, still samples the first texture.
GPU_TEST(bindless, a_reused_table_slot_leaves_an_earlier_draw_its_texture)
{
    static const unsigned char red[4] = { 255, 0, 0, 255 }, green[4] = { 0, 255, 0, 255 };
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0, 1); }\n";
    static const char *fs =
        "#version 460 core\n"
        "#extension GL_ARB_bindless_texture : require\n"
        "layout(bindless_sampler) uniform sampler2D albedo;\n"
        "out vec4 color;\n"
        "void main() { color = texture(albedo, vec2(0.5)); }\n";
    char log[2048] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);
    MGLTestTarget t;
    GLuint a, b, vao, vbo;
    GLuint64 ha, hb;
    GLint loc;
    unsigned char *px;
    unsigned char left[4] = { 0 }, right[4] = { 0 };

    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (prog == 0 || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        return;

    vao = mgl_fullscreen_quad(&vbo);
    loc = glGetUniformLocation(prog, "albedo");
    a = solidTexture(red);
    ha = glGetTextureHandleARB(a);
    glMakeTextureHandleResidentARB(ha);
    glFinish();

    mgl_target_bind(&t);
    glUseProgram(prog);
    glBindVertexArray(vao);
    glUniformHandleui64ARB(loc, ha);
    glViewport(0, 0, 4, 8);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glMakeTextureHandleNonResidentARB(ha);
    glDeleteTextures(1, &a);
    b = solidTexture(green);
    hb = glGetTextureHandleARB(b);
    CHECK_MSG((GLuint)hb == (GLuint)ha, "the new handle did not take the freed slot: %llx %llx",
              (unsigned long long)hb, (unsigned long long)ha);
    glMakeTextureHandleResidentARB(hb);
    glUniformHandleui64ARB(loc, hb);
    glViewport(4, 0, 4, 8);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    CHECK(px != NULL);
    if (px)
    {
        mgl_pixel_at(px, &t, 1, 4, left);
        mgl_pixel_at(px, &t, 6, 4, right);
        free(px);
    }
    CHECK_MSG(left[0] == 255 && left[1] == 0, "the first draw sampled %u,%u,%u, want the deleted texture's red",
              left[0], left[1], left[2]);
    CHECK_MSG(right[0] == 0 && right[1] == 255, "the second draw sampled %u,%u,%u", right[0], right[1], right[2]);

    glMakeTextureHandleNonResidentARB(hb);
    mgl_target_destroy(&t);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteTextures(1, &b);
}

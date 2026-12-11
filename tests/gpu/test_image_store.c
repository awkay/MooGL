/*
 * test_image_store.c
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
 * A compute shader writes an image and the value comes back. Metal fixes a
 * texture's usage when it is made, so these also cover a texture that already
 * existed before it was bound as an image.
 */

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

typedef struct { GLint v[4]; } ivec4_t;

static GLuint storeProgram(const char *layout, const char *type, const char *value)
{
    char src[512], log[2048] = "";

    snprintf(src, sizeof src,
             "#version 460 core\n"
             "layout(local_size_x = 1) in;\n"
             "layout(%s, binding = 0) uniform %s img;\n"
             "void main() { imageStore(img, ivec2(0, 0), %s); }\n",
             layout, type, value);

    GLuint prog = mgl_build_compute_program(src, log, sizeof log);

    CHECK_MSG(prog != 0, "%s program did not build: %s", layout, log);
    return prog;
}

static void storeAndRead(GLuint prog, GLenum ifmt, GLenum rfmt, GLenum rtype,
                         bool read_first, void *out, size_t out_size)
{
    GLuint tex = 0;
    unsigned char scratch[64];

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, ifmt, 4, 1);

    /* reading makes the Metal texture before GL asks to write to it */
    if (read_first)
        glGetTexImage(GL_TEXTURE_2D, 0, rfmt, rtype, scratch);

    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, ifmt);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glFinish();

    memset(out, 0, out_size);
    glGetTexImage(GL_TEXTURE_2D, 0, rfmt, rtype, out);

    glUseProgram(0);
    glDeleteTextures(1, &tex);
}

GPU_TEST(image_store, compute_writes_every_kind_of_image)
{
    for (int read_first = 0; read_first < 2; read_first++)
    {
        GLuint prog;
        unsigned char c[16];
        GLuint u[4];
        GLint i[4];
        GLfloat f[4];

        if ((prog = storeProgram("rgba8", "image2D", "vec4(0.2, 0.4, 0.6, 1.0)")))
        {
            storeAndRead(prog, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, read_first, c, sizeof c);
            CHECK_MSG(c[0] == 0x33 && c[1] == 0x66 && c[2] == 0x99 && c[3] == 0xff,
                      "rgba8 (made first=%d): %02x %02x %02x %02x", read_first, c[0], c[1], c[2], c[3]);
            glDeleteProgram(prog);
        }

        if ((prog = storeProgram("r32ui", "uimage2D", "uvec4(1234u)")))
        {
            storeAndRead(prog, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, read_first, u, sizeof u);
            CHECK_MSG(u[0] == 1234u, "r32ui (made first=%d): %u", read_first, u[0]);
            glDeleteProgram(prog);
        }

        if ((prog = storeProgram("r32i", "iimage2D", "ivec4(-5)")))
        {
            storeAndRead(prog, GL_R32I, GL_RED_INTEGER, GL_INT, read_first, i, sizeof i);
            CHECK_MSG(i[0] == -5, "r32i (made first=%d): %d", read_first, i[0]);
            glDeleteProgram(prog);
        }

        if ((prog = storeProgram("r32f", "image2D", "vec4(3.5)")))
        {
            storeAndRead(prog, GL_R32F, GL_RED, GL_FLOAT, read_first, f, sizeof f);
            CHECK_MSG(f[0] == 3.5f, "r32f (made first=%d): %f", read_first, f[0]);
            glDeleteProgram(prog);
        }
    }
}

/* Binding a texture as an image must not disturb what is already in it. */
GPU_TEST(image_store, binding_as_an_image_keeps_contents)
{
    GLuint tex = 0, in[4] = {5, 6, 7, 8}, before[4] = {0}, after[4] = {0};

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 4, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 1, GL_RED_INTEGER, GL_UNSIGNED_INT, in);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, before);

    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, after);

    for (int k = 0; k < 4; k++)
        CHECK_MSG(before[k] == in[k] && after[k] == in[k],
                  "texel %d: uploaded %u, before binding %u, after %u", k, in[k], before[k], after[k]);

    glDeleteTextures(1, &tex);
}

static const char *QUAD_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 p;\n"
    "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";

/* Metal numbers a shader's textures by declaration order; GL picks them by
   unit. Two samplers on units 5 and 2 read back in the order GL says. */
GPU_TEST(image_store, samplers_read_the_unit_they_are_set_to)
{
    static const char *fs =
        "#version 460 core\n"
        "uniform sampler2D first;\n"
        "uniform sampler2D second;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(texture(first, vec2(0.5)).r, texture(second, vec2(0.5)).r, 0.0, 1.0); }\n";
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    GLubyte red = 200, dark = 40;
    GLuint tex[2];

    glGenTextures(2, tex);

    for (int t = 0; t < 2; t++)
    {
        glActiveTexture(t ? GL_TEXTURE2 : GL_TEXTURE5);
        glBindTexture(GL_TEXTURE_2D, tex[t]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, 1, 1, 0, GL_RED, GL_UNSIGNED_BYTE, t ? &dark : &red);
    }

    glActiveTexture(GL_TEXTURE0);

    MGLTestTarget target;
    GLuint vbo = 0, vao;

    CHECK(mgl_target_create(&target, 4, 4, GL_RGBA8, 0));
    mgl_target_bind(&target);
    vao = mgl_fullscreen_quad(&vbo);

    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "first"), 5);
    glUniform1i(glGetUniformLocation(prog, "second"), 2);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();

    unsigned char *px = mgl_read_rgba8(&target);
    unsigned char rgba[4] = {0};

    if (px)
        mgl_pixel_at(px, &target, 2, 2, rgba);

    CHECK_MSG(abs(rgba[0] - 200) <= 2 && abs(rgba[1] - 40) <= 2,
              "first read %u (want 200), second read %u (want 40)", rgba[0], rgba[1]);

    free(px);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(2, tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&target);
}

/* A fragment shader writes an image too, not only a compute shader. */
GPU_TEST(image_store, fragment_shader_writes_an_image)
{
    static const char *fs =
        "#version 460 core\n"
        "layout(r32ui, binding = 3) uniform uimage2D img;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    imageStore(img, ivec2(gl_FragCoord.xy), uvec4(77u));\n"
        "    o = vec4(1.0);\n"
        "}\n";
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    GLuint tex = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 4, 4);
    glBindImageTexture(3, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);

    MGLTestTarget target;
    GLuint vbo = 0, vao;

    CHECK(mgl_target_create(&target, 4, 4, GL_RGBA8, 0));
    mgl_target_bind(&target);
    vao = mgl_fullscreen_quad(&vbo);

    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();

    GLuint got[16] = {0};

    glBindTexture(GL_TEXTURE_2D, tex);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, got);
    CHECK_MSG(got[0] == 77 && got[15] == 77, "image holds %u and %u, want 77", got[0], got[15]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&target);
}

// GL lets an image unit name a format other than the texture's own; one of
// the same size reads the texels as that format. It was refused outright.
GPU_TEST(image_store, binding_as_another_format_is_not_an_error)
{
    GLuint tex = 0;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);

    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32UI);
    glDeleteTextures(1, &tex);
}

// Metal has atomics on cube textures only from MSL 4.0. Before that the
// shader holds a storage cube as a 2D array of its faces -- which is how GL
// numbers the texels anyway -- and the unit is bound as that view. imageSize
// still answers as a cube.
GPU_TEST(image_store, atomics_on_cube_and_cube_array_images)
{
    static const char *cs =
        "#version 450\n"
        "layout(local_size_x = 1) in;\n"
        "layout(r32ui, binding = 0) uniform uimageCube c;\n"
        "layout(r32ui, binding = 1) uniform uimageCubeArray ca;\n"
        "layout(std430, binding = 0) buffer Out { ivec2 cs; ivec3 cas; };\n"
        "void main() {\n"
        "  imageAtomicAdd(c, ivec3(1, 2, 4), 5u);\n"
        "  imageAtomicMax(ca, ivec3(3, 0, 6 * 1 + 2), 9u);\n"
        "  imageStore(c, ivec3(0, 0, 1), uvec4(7u));\n"
        "  cs = imageSize(c);\n"
        "  cas = imageSize(ca);\n"
        "}\n";
    static const GLuint zero = 0;
    GLuint prog, cube = 0, arr = 0, ssbo = 0;
    GLuint face[16], all[4 * 4 * 12];
    GLint sizes[8] = { 0 };
    char log[2048];

    prog = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "cube atomics kernel did not build: %s", log);

    if (!prog) return;

    glGenTextures(1, &cube);
    glBindTexture(GL_TEXTURE_CUBE_MAP, cube);
    glTexStorage2D(GL_TEXTURE_CUBE_MAP, 1, GL_R32UI, 4, 4);
    glClearTexImage(cube, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);

    glGenTextures(1, &arr);
    glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, arr);
    glTexStorage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 1, GL_R32UI, 4, 4, 12);
    glClearTexImage(arr, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);

    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof sizes, sizes, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);

    glBindImageTexture(0, cube, 0, GL_TRUE, 0, GL_READ_WRITE, GL_R32UI);
    glBindImageTexture(1, arr, 0, GL_TRUE, 0, GL_READ_WRITE, GL_R32UI);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // face 4 is +Z; two dispatches of +5
    glBindTexture(GL_TEXTURE_CUBE_MAP, cube);
    glGetTexImage(GL_TEXTURE_CUBE_MAP_POSITIVE_Z, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, face);
    CHECK_MSG(face[2 * 4 + 1] == 10, "+Z texel (1,2) holds %u, want 10", face[2 * 4 + 1]);

    glGetTexImage(GL_TEXTURE_CUBE_MAP_NEGATIVE_X, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, face);
    CHECK_MSG(face[0] == 7, "-X texel (0,0) holds %u, want 7", face[0]);

    // layer 1, face 2 is layer-face 8
    glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, arr);
    glGetTexImage(GL_TEXTURE_CUBE_MAP_ARRAY, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, all);
    CHECK_MSG(all[8 * 16 + 3] == 9, "layer-face 8 texel (3,0) holds %u, want 9", all[8 * 16 + 3]);
    CHECK_MSG(all[2 * 16 + 3] == 0, "layer-face 2 was written too: %u", all[2 * 16 + 3]);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof sizes, sizes);
    CHECK_MSG(sizes[0] == 4 && sizes[1] == 4, "cube size %d x %d, want 4 x 4", sizes[0], sizes[1]);
    // cas is an ivec3 at offset 16 in std430
    CHECK_MSG(sizes[4] == 4 && sizes[5] == 4 && sizes[6] == 2,
              "cube array size %d x %d x %d, want 4 x 4 x 2", sizes[4], sizes[5], sizes[6]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &cube);
    glDeleteTextures(1, &arr);
    glDeleteBuffers(1, &ssbo);
}

// A texture bound to an image unit as another format of its size reads its
// texels as that format. Metal needs the texture made for such views, so
// the first cast remakes it and carries its contents across.
GPU_TEST(image_store, a_cast_reads_the_same_bytes_as_another_format)
{
    static const char *cs =
        "#version 450\n"
        "layout(local_size_x = 1) in;\n"
        "layout(r32ui, binding = 0) uniform readonly uimage2D img;\n"
        "layout(std430, binding = 0) buffer Out { uint got; };\n"
        "void main() { got = imageLoad(img, ivec2(1, 0)).x; }\n";
    static const GLubyte texels[2 * 4] = { 0, 0, 0, 0,  0x11, 0x22, 0x33, 0x44 };
    GLuint prog, tex = 0, ssbo = 0, got = 0;
    char log[1024];

    prog = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "cast kernel did not build: %s", log);

    if (!prog) return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 2, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, texels);

    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof got, &got, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);

    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32UI);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, &got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(got == 0x44332211u, "read 0x%08x, want 0x44332211", got);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &ssbo);
}

static GLuint filledImage(GLuint unit, GLuint rgba)
{
    GLuint tex = 0, texels[16];

    for (int k = 0; k < 16; k++)
        texels[k] = rgba;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    glBindImageTexture(unit, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
    return tex;
}

/* An image with no binding sits on unit 0 beside ones whose layout names
   their units, and each reads the texture on its own unit. */
GPU_TEST(image_store, declared_bindings_pick_units)
{
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "writeonly uniform image2D result;\n"
        "layout(binding = 1, rgba8) uniform image2D a;\n"
        "layout(binding = 2, rgba8) uniform image2D b;\n"
        "layout(binding = 4, rgba8) uniform image2D c;\n"
        "void main() {\n"
        "    vec4 x = imageLoad(a, ivec2(0)), y = imageLoad(b, ivec2(0)), z = imageLoad(c, ivec2(0));\n"
        "    imageStore(result, ivec2(0, 0), x);\n"
        "    imageStore(result, ivec2(1, 0), y);\n"
        "    imageStore(result, ivec2(2, 0), z);\n"
        "}\n", log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    GLuint out = filledImage(0, 0);
    GLuint ta = filledImage(1, 0x000000ffu), tb = filledImage(2, 0x0000ff00u), tc = filledImage(4, 0x00ff0000u);
    GLuint got[16] = {0};

    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "result"), 0);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glBindTexture(GL_TEXTURE_2D, out);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);

    CHECK_MSG(got[0] == 0x000000ffu && got[1] == 0x0000ff00u && got[2] == 0x00ff0000u,
              "read %08x %08x %08x", got[0], got[1], got[2]);

    glUseProgram(0);
    glDeleteProgram(prog);
    GLuint all[4] = {out, ta, tb, tc};
    glDeleteTextures(4, all);
}

/* layout(binding = 1) on an image array gives element i unit 1 + i. */
GPU_TEST(image_store, image_array_elements_take_consecutive_units)
{
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "writeonly uniform image2D result;\n"
        "layout(binding = 1, rgba8) uniform image2D a[3];\n"
        "void main() {\n"
        "    for (int i = 0; i < 3; i++)\n"
        "        imageStore(result, ivec2(i, 0), imageLoad(a[i], ivec2(0)));\n"
        "}\n", log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    GLuint colors[3] = {0x000000ffu, 0x0000ff00u, 0x00ff0000u};
    GLuint tex[4] = {filledImage(0, 0), filledImage(1, colors[0]), filledImage(2, colors[1]), filledImage(3, colors[2])};
    GLuint got[16] = {0};
    GLint unit = -1;

    for (int i = 0; i < 3; i++)
    {
        char name[16];

        snprintf(name, sizeof name, "a[%d]", i);
        glGetUniformiv(prog, glGetUniformLocation(prog, name), &unit);
        CHECK_MSG(unit == 1 + i, "%s reports unit %d", name, unit);
    }

    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);

    for (int i = 0; i < 3; i++)
        CHECK_MSG(got[i] == colors[i], "element %d read %08x", i, got[i]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(4, tex);
}

/* Atomics on RGBA8 textures bound as R32I and R32UI images, from a fragment
   shader, land in the texture's own bytes. */
GPU_TEST(image_store, fragment_atomics_through_a_cast)
{
    static const char *vs =
        "#version 420 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 420 core\n"
        "layout(location = 0) out vec4 o_color;\n"
        "layout(r32i) coherent uniform iimage2D g_image0;\n"
        "layout(r32ui) coherent uniform uimage2D g_image1;\n"
        "void main() {\n"
        "  o_color = vec4(0.0, 1.0, 0.0, 1.0);\n"
        "  ivec2 coord = ivec2(gl_FragCoord);\n"
        "  if (imageAtomicAdd(g_image0, coord, 2) != 0) o_color = vec4(1.0, 0.0, 0.0, 1.0);\n"
        "  if (imageAtomicAdd(g_image0, coord, -1) != 2) o_color = vec4(1.0, 0.0, 0.0, 1.0);\n"
        "  if (imageAtomicAdd(g_image1, coord, 1) != 0) o_color = vec4(1.0, 0.0, 0.0, 1.0);\n"
        "  if (imageAtomicAdd(g_image1, coord, 2) != 1) o_color = vec4(1.0, 0.0, 0.0, 1.0);\n"
        "}\n";
    char log[2048] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    enum { W = 16, H = 16 };
    GLubyte zeros[W * H * 4] = {0}, got[W * H * 4];
    GLuint tex[2], vbo = 0, vao = mgl_fullscreen_quad(&vbo);
    MGLTestTarget t;

    CHECK(mgl_target_create(&t, W, H, GL_RGBA8, 0));
    mgl_target_bind(&t);
    glViewport(0, 0, W, H);

    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "g_image0"), 0);
    glUniform1i(glGetUniformLocation(prog, "g_image1"), 1);

    glGenTextures(2, tex);
    for (int i = 0; i < 2; i++)
    {
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, zeros);
    }
    glBindTexture(GL_TEXTURE_2D, 0);

    glBindImageTexture(0, tex[0], 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32I);
    glBindImageTexture(1, tex[1], 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    const GLubyte want[2] = { 1, 3 };

    for (int i = 0; i < 2; i++)
    {
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
        memset(got, 0xee, sizeof got);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, got);

        for (int k = 0; k < W * H; k++)
            if (got[k * 4] != want[i] || got[k * 4 + 1] || got[k * 4 + 2] || got[k * 4 + 3])
            {
                CHECK_MSG(0, "image %d texel %d is %u %u %u %u, want %u 0 0 0", i, k,
                          got[k * 4], got[k * 4 + 1], got[k * 4 + 2], got[k * 4 + 3], want[i]);
                break;
            }
    }

    unsigned char *px = mgl_read_rgba8(&t), c[4];

    mgl_pixel_at(px, &t, 3, 3, c);
    CHECK_MSG(c[0] == 0 && c[1] == 255, "fragment wrote %u %u %u", c[0], c[1], c[2]);
    free(px);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(2, tex);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

// An empty image unit reports GL's defaults, a unit past GL_MAX_IMAGE_UNITS
// is refused, an image uniform reports an image type, and the texture says
// its formats match by size. Each of these read back wrong.
GPU_TEST(image_store, unit_state_and_types_follow_the_spec)
{
    static const char *CS =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(r32i, binding = 0) uniform iimage2D ii;\n"
        "layout(rgba8, binding = 1) uniform image1D fi;\n"
        "void main() { imageStore(ii, ivec2(0), ivec4(1)); imageStore(fi, 0, vec4(1)); }\n";
    GLint v = 0, max = 0, size = 0;
    GLenum type = 0;
    GLuint tex, prog;
    char log[2048] = { 0 }, name[32];

    glGetIntegeri_v(GL_IMAGE_BINDING_ACCESS, 3, &v);
    CHECK_EQ_INT(v, GL_READ_ONLY);
    glGetIntegeri_v(GL_IMAGE_BINDING_FORMAT, 3, &v);
    CHECK_EQ_INT(v, GL_R8);

    glGetIntegerv(GL_MAX_IMAGE_UNITS, &max);
    glBindImageTexture((GLuint)max, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
    glGetTexParameteriv(GL_TEXTURE_2D, GL_IMAGE_FORMAT_COMPATIBILITY_TYPE, &v);
    CHECK_EQ_INT(v, GL_IMAGE_FORMAT_COMPATIBILITY_BY_SIZE);
    glBindTexture(GL_TEXTURE_2D, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    prog = mgl_build_compute_program(CS, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);
    if (prog)
    {
        GLint n = 0;

        glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &n);
        for (GLint i = 0; i < n; i++)
        {
            glGetActiveUniform(prog, (GLuint)i, sizeof name, NULL, &size, &type, name);
            if (!strcmp(name, "ii"))
                CHECK_EQ_INT((GLint)type, GL_INT_IMAGE_2D);
            if (!strcmp(name, "fi"))
                CHECK_EQ_INT((GLint)type, GL_IMAGE_1D);
        }
        glDeleteProgram(prog);
    }

    glDeleteTextures(1, &tex);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// A stage that declares more image uniforms than its limit does not link;
// each array element counts. Only Metal's own refusal stopped some stages,
// and a stage whose limit is 0 linked one anyway.
GPU_TEST(image_store, too_many_image_uniforms_fails_the_link)
{
    static const char *VS =
        "#version 430 core\n"
        "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    char fs[512];
    char log[2048] = { 0 };
    GLint max = 0;
    GLuint prog;

    glGetIntegerv(GL_MAX_FRAGMENT_IMAGE_UNIFORMS, &max);

    snprintf(fs, sizeof fs,
             "#version 430 core\n"
             "layout(r32i) uniform iimage2D imgs[%d];\n"
             "out vec4 o;\n"
             "void main() { int s = 0; for (int i = 0; i < %d; i++) s += imageLoad(imgs[i], ivec2(0)).x; o = vec4(s); }\n",
             max + 1, max + 1);

    prog = mgl_build_program(VS, fs, log, sizeof log);
    CHECK_MSG(prog == 0, "linked with %d image uniforms in a stage allowed %d", max + 1, max);
    if (prog)
        glDeleteProgram(prog);
    mgl_drain_errors();
}

// Two textures cast to R32I and R32UI, counted into by atomics and read back
// by a second compute pass. kind 0 counts from a compute shader, kind 1 from a
// fragment shader, as the CTS cast cases do.
static void castRound(int kind, ivec4_t *out)
{
    static const char *count_cs =
        "#version 460 core\n"
        "layout(local_size_x = 11, local_size_y = 11) in;\n"
        "layout(r32i, binding = 0) coherent uniform iimage2D g_image0;\n"
        "layout(r32ui, binding = 1) coherent uniform uimage2D g_image1;\n"
        "void main() {\n"
        "  ivec2 coord = ivec2(gl_LocalInvocationID);\n"
        "  imageAtomicAdd(g_image0, coord, 2); imageAtomicAdd(g_image0, coord, -1);\n"
        "  imageAtomicAdd(g_image1, coord, 1u); imageAtomicAdd(g_image1, coord, 2u);\n"
        "}\n";
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *count_fs =
        "#version 460 core\n"
        "layout(r32i, binding = 0) coherent uniform iimage2D g_image0;\n"
        "layout(r32ui, binding = 1) coherent uniform uimage2D g_image1;\n"
        "void main() {\n"
        "  ivec2 coord = ivec2(gl_FragCoord.xy);\n"
        "  imageAtomicAdd(g_image0, coord, 2); imageAtomicAdd(g_image0, coord, -1);\n"
        "  imageAtomicAdd(g_image1, coord, 1u); imageAtomicAdd(g_image1, coord, 2u);\n"
        "}\n";
    static const char *read_cs =
        "#version 460 core\n"
        "layout(local_size_x = 11, local_size_y = 11) in;\n"
        "layout(r32i, binding = 0) uniform iimage2D gi_image;\n"
        "layout(r32ui, binding = 1) uniform uimage2D gu_image;\n"
        "layout(std430, binding = 0) buffer out_data { ivec4 data[121]; };\n"
        "void main() {\n"
        "  ivec2 coord = ivec2(gl_LocalInvocationID);\n"
        "  data[gl_LocalInvocationIndex] = ivec4(imageLoad(gi_image, coord).x, int(imageLoad(gu_image, coord).x), 0, 0);\n"
        "}\n";
    enum { K = 11 };
    static GLubyte zeros[K * K * 16];
    char log[2048] = "";
    GLuint count = kind ? mgl_build_program(vs, count_fs, log, sizeof log)
                        : mgl_build_compute_program(count_cs, log, sizeof log);
    GLuint reader = mgl_build_compute_program(read_cs, log, sizeof log);
    GLuint tex[2], buf, vao = 0, vbo = 0;
    MGLTestTarget t;

    CHECK_MSG(count && reader, "programs did not build: %s", log);
    if (!count || !reader)
        return;

    glGenTextures(2, tex);
    glGenBuffers(1, &buf);

    for (int i = 0; i < 2; i++)
    {
        glActiveTexture(i ? GL_TEXTURE15 : GL_TEXTURE11);
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, K, K);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, K, K, GL_RGBA, GL_UNSIGNED_BYTE, zeros);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }

    glBindImageTexture(0, tex[0], 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32I);
    glBindImageTexture(1, tex[1], 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof zeros, zeros, GL_STATIC_DRAW);

    glUseProgram(count);

    if (kind)
    {
        vao = mgl_fullscreen_quad(&vbo);
        mgl_target_create(&t, 64, 64, GL_RGBA8, 0);
        mgl_target_bind(&t);
        glViewport(0, 0, K, K);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    else
    {
        glDispatchCompute(1, 1, 1);
    }

    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    glUseProgram(reader);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(ivec4_t), out);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(2, tex);
    if (vao)
    {
        glDeleteBuffers(1, &vbo);
        glDeleteVertexArrays(1, &vao);
        mgl_target_destroy(&t);
    }
    glActiveTexture(GL_TEXTURE0);
}

// The fragment-shader round came back with nothing counted on its unsigned
// image whenever an earlier round had run in the same context.
GPU_TEST(image_store, a_cast_round_after_another_still_counts)
{
    ivec4_t got;

    for (int kind = 0; kind < 2; kind++)
    {
        memset(&got, 0, sizeof got);
        castRound(kind, &got);
        CHECK_MSG(got.v[0] == 1 && got.v[1] == 3, "round %d counted %d and %d, want 1 and 3",
                  kind, got.v[0], got.v[1]);
    }
}

// A vertex shader writes an image with rasterizing off, as the CTS
// image-size tests do from every stage.
static void vertexStore(bool separable, GLint *out)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(rgba32i, binding = 0) writeonly uniform iimage2D result;\n"
        "layout(rgba32f, binding = 1) uniform image2D sized;\n"
        "void main() {\n"
        "    imageStore(result, ivec2(gl_VertexID, 0), ivec4(imageSize(sized), 5, 6));\n"
        "}\n";
    static const char *fs =
        "#version 460 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(1.0); }\n";
    char log[2048] = "";
    GLuint prog = 0, progs[2] = {0}, pipe = 0;

    if (separable)
    {
        progs[0] = glCreateShaderProgramv(GL_VERTEX_SHADER, 1, &vs);
        // no fragment stage at all, which is legal with rasterizing off
        glGenProgramPipelines(1, &pipe);
        glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, progs[0]);
        glBindProgramPipeline(pipe);
    }
    else
    {
        prog = mgl_build_program(vs, fs, log, sizeof log);
        CHECK_MSG(prog != 0, "program did not build: %s", log);
        glUseProgram(prog);
    }

    MGLTestTarget target;
    GLuint tex[2], vao;

    CHECK(mgl_target_create(&target, 4, 4, GL_RGBA8, 0));
    mgl_target_bind(&target);

    GLint fill[8];

    for (int i = 0; i < 8; i++)
        fill[i] = 100000;

    glGenTextures(2, tex);
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32I, 2, 1, 0, GL_RGBA_INTEGER, GL_INT, fill);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, 16, 8);
    glBindTexture(GL_TEXTURE_2D, 0);
    glBindImageTexture(0, tex[0], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32I);
    glBindImageTexture(1, tex[1], 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA32F);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glEnable(GL_RASTERIZER_DISCARD);
    glDrawArrays(GL_POINTS, 0, 1);
    glDisable(GL_RASTERIZER_DISCARD);
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);

    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA_INTEGER, GL_INT, out);

    glUseProgram(0);
    glBindProgramPipeline(0);
    glDeleteProgram(prog);
    glDeleteProgram(progs[0]);
    glDeleteProgram(progs[1]);
    glDeleteProgramPipelines(1, &pipe);
    glDeleteTextures(2, tex);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&target);
}

GPU_TEST(image_store, a_vertex_shader_writes_an_image_with_rasterizing_off)
{
    GLint got[8];

    vertexStore(false, got);
    CHECK_MSG(got[0] == 16 && got[1] == 8 && got[2] == 5 && got[3] == 6,
              "linked program wrote %d %d %d %d, want 16 8 5 6", got[0], got[1], got[2], got[3]);

    vertexStore(true, got);
    CHECK_MSG(got[0] == 16 && got[1] == 8 && got[2] == 5 && got[3] == 6,
              "vertex-only pipeline wrote %d %d %d %d, want 16 8 5 6", got[0], got[1], got[2], got[3]);
}

// Pipelines with no fragment stage, writing from geometry and from an
// evaluation stage with no control stage. The vertex stage redeclares
// gl_PerVertex with only gl_Position, as the CTS ones do.
static GLint laterStageStore(GLenum type, GLbitfield bit, const char *src)
{
    static const char *vs =
        "#version 430 core\n"
        "out gl_PerVertex { vec4 gl_Position; };\n"
        "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    GLuint pv = glCreateShaderProgramv(GL_VERTEX_SHADER, 1, &vs);
    GLuint ps = glCreateShaderProgramv(type, 1, &src);
    GLuint pipe, tex, vao;
    GLint fill[4] = {100000, 100000, 100000, 100000}, got[4] = {0};
    MGLTestTarget target;

    glGenProgramPipelines(1, &pipe);
    glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, pv);
    glUseProgramStages(pipe, bit, ps);
    glBindProgramPipeline(pipe);

    CHECK(mgl_target_create(&target, 4, 4, GL_RGBA8, 0));
    mgl_target_bind(&target);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32I, 1, 1, 0, GL_RGBA_INTEGER, GL_INT, fill);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32I);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glEnable(GL_RASTERIZER_DISCARD);

    if (type == GL_TESS_EVALUATION_SHADER)
    {
        glPatchParameteri(GL_PATCH_VERTICES, 1);
        glDrawArrays(GL_PATCHES, 0, 1);
        glPatchParameteri(GL_PATCH_VERTICES, 3);
    }
    else
        glDrawArrays(GL_POINTS, 0, 1);

    glDisable(GL_RASTERIZER_DISCARD);
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA_INTEGER, GL_INT, got);

    glBindProgramPipeline(0);
    glDeleteProgramPipelines(1, &pipe);
    glDeleteProgram(pv);
    glDeleteProgram(ps);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&target);

    return got[0];
}

GPU_TEST(image_store, geometry_and_evaluation_stages_write_without_a_fragment_stage)
{
    static const char *gs =
        "#version 430 core\n"
        "layout(binding = 0, rgba32i) writeonly uniform iimage2D result;\n"
        "layout(points) in;\n"
        "layout(points, max_vertices = 1) out;\n"
        "void main() { imageStore(result, ivec2(gl_PrimitiveIDIn, 0), ivec4(7)); }\n";
    static const char *tes =
        "#version 430 core\n"
        "layout(binding = 0, rgba32i) writeonly uniform iimage2D result;\n"
        "layout(quads, point_mode) in;\n"
        "void main() { imageStore(result, ivec2(gl_PrimitiveID, 0), ivec4(9)); }\n";
    GLint got;

    got = laterStageStore(GL_GEOMETRY_SHADER, GL_GEOMETRY_SHADER_BIT, gs);
    CHECK_MSG(got == 7, "geometry stage wrote %d, want 7", got);

    got = laterStageStore(GL_TESS_EVALUATION_SHADER, GL_TESS_EVALUATION_SHADER_BIT, tes);
    CHECK_MSG(got == 9, "evaluation stage wrote %d, want 9", got);
}

// A linked program of a vertex and a geometry shader with no fragment shader
// could not be used at all, and its uniform initialisers were never applied.
GPU_TEST(image_store, a_geometry_program_without_a_fragment_shader_runs)
{
    static const char *vs = "#version 420 core\nvoid main() {}\n";
    static const char *gs =
        "#version 420 core\n"
        "layout(rgba32i, binding = 0) writeonly uniform iimage2D result;\n"
        "uniform int g_value = 11;\n"
        "layout(points) in;\n"
        "layout(points, max_vertices = 1) out;\n"
        "void main() { imageStore(result, ivec2(gl_PrimitiveIDIn, 0), ivec4(g_value)); }\n";
    GLuint prog = glCreateProgram(), v, g, tex, vao;
    GLint ok = 0, fill[4] = {0}, got[4] = {0};
    MGLTestTarget target;

    v = glCreateShader(GL_VERTEX_SHADER);
    g = glCreateShader(GL_GEOMETRY_SHADER);
    glShaderSource(v, 1, &vs, NULL);
    glShaderSource(g, 1, &gs, NULL);
    glCompileShader(v);
    glCompileShader(g);
    glAttachShader(prog, v);
    glAttachShader(prog, g);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);

    mgl_drain_errors();
    glUseProgram(prog);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    CHECK(mgl_target_create(&target, 4, 4, GL_RGBA8, 0));
    mgl_target_bind(&target);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32I, 1, 1, 0, GL_RGBA_INTEGER, GL_INT, fill);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32I);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glEnable(GL_RASTERIZER_DISCARD);
    glDrawArrays(GL_POINTS, 0, 1);
    glDisable(GL_RASTERIZER_DISCARD);
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA_INTEGER, GL_INT, got);
    CHECK_MSG(got[0] == 11, "geometry stage wrote %d, want 11", got[0]);

    glUseProgram(0);
    glDeleteShader(v);
    glDeleteShader(g);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&target);
}

// imageLoad and imageStore on a cube map array address a layer-face with z
GPU_TEST(image_store, cube_array_copies_layer_faces)
{
    static const char *CS =
        "#version 450\n"
        "layout(local_size_x = 1) in;\n"
        "layout(rgba32f, binding = 0) readonly uniform imageCubeArray src;\n"
        "layout(rgba32f, binding = 1) writeonly uniform imageCubeArray dst;\n"
        "void main() {\n"
        "  for (int x = 0; x < 4; x++) for (int y = 0; y < 4; y++) for (int z = 0; z < 12; z++)\n"
        "    imageStore(dst, ivec3(x, y, z), imageLoad(src, ivec3(x, y, z)));\n"
        "}\n";
    enum { W = 4, LF = 12 };
    static GLfloat data[W * W * 4 * LF], got[W * W * 4];
    GLuint t[2], fbo, prog;
    char log[1024];

    for (int i = 0; i < W * W * 4 * LF; i++)
        data[i] = (GLfloat)i;

    prog = mgl_build_compute_program(CS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog) return;

    glGenTextures(2, t);
    for (int i = 0; i < 2; i++)
    {
        glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, t[i]);
        glTexStorage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 1, GL_RGBA32F, W, W, LF);
    }
    glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, t[0]);
    glTexSubImage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 0, 0, 0, 0, W, W, LF, GL_RGBA, GL_FLOAT, data);

    glBindImageTexture(0, t[0], 0, GL_TRUE, 0, GL_READ_ONLY, GL_RGBA32F);
    glBindImageTexture(1, t[1], 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA32F);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    for (int z = 0; z < LF; z++)
    {
        glFramebufferTextureLayer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t[1], 0, z);
        glReadPixels(0, 0, W, W, GL_RGBA, GL_FLOAT, got);
        CHECK_MSG(got[0] == data[z * W * W * 4] && got[W * W * 4 - 1] == data[z * W * W * 4 + W * W * 4 - 1],
                  "layer-face %d reads %g, want %g", z, got[0], data[z * W * W * 4]);
    }

    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(2, t);
    glDeleteProgram(prog);
}

// The same copy from a vertex shader run once by a single point
GPU_TEST(image_store, cube_array_copies_from_a_vertex_shader)
{
    static const char *VS =
        "#version 450\n"
        "layout(rgba32f, binding = 0) readonly uniform imageCubeArray src;\n"
        "layout(rgba32f, binding = 1) writeonly uniform imageCubeArray dst;\n"
        "layout(rgba32ui, binding = 2) writeonly uniform uimageCubeArray udst;\n"
        "uniform ivec3 dims;\n"
        "void main() {\n"
        "  gl_PointSize = 1.0;\n"
        "  for (int x = 0; x < dims.x; x++) for (int y = 0; y < dims.y; y++) for (int z = 0; z < dims.z; z++)\n"
        "  { imageStore(dst, ivec3(x, y, z), imageLoad(src, ivec3(x, y, z)));\n"
        "    imageStore(udst, ivec3(x, y, z), uvec4(z + 1)); }\n"
        "}\n";
    static const char *FS = "#version 450\nout vec4 c;\nvoid main() { c = vec4(1.0); }\n";
    enum { W = 4, LF = 12 };
    static GLfloat data[W * W * 4 * LF], got[W * W * 4];
    GLuint t[2], ut = 0, fbo, prog, vao;
    GLuint ugot[W * W * 4];
    MGLTestTarget target;
    char log[1024];

    for (int i = 0; i < W * W * 4 * LF; i++)
        data[i] = (GLfloat)i;

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&target, 4, 4, GL_RGBA8, 0)) return;

    glGenTextures(2, t);
    for (int i = 0; i < 2; i++)
    {
        glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, t[i]);
        glTexStorage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 1, GL_RGBA32F, W, W, LF);
    }
    glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, t[0]);
    glTexSubImage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 0, 0, 0, 0, W, W, LF, GL_RGBA, GL_FLOAT, data);

    glBindImageTexture(0, t[0], 0, GL_TRUE, 0, GL_READ_ONLY, GL_RGBA32F);
    glBindImageTexture(1, t[1], 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA32F);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);

    // an earlier draw leaves its render encoder open
    glUniform3i(glGetUniformLocation(prog, "dims"), 0, 0, 0);
    glDrawArrays(GL_POINTS, 0, 1);

    // made for the first time while the next draw is being set up
    glGenTextures(1, &ut);
    glBindTexture(GL_TEXTURE_CUBE_MAP_ARRAY, ut);
    glTexStorage3D(GL_TEXTURE_CUBE_MAP_ARRAY, 1, GL_RGBA32UI, W, W, LF);
    glBindImageTexture(2, ut, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA32UI);
    glUniform3i(glGetUniformLocation(prog, "dims"), W, W, LF);
    glDrawArrays(GL_POINTS, 0, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    for (int z = 0; z < LF; z++)
    {
        glFramebufferTextureLayer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t[1], 0, z);
        glReadPixels(0, 0, W, W, GL_RGBA, GL_FLOAT, got);
        CHECK_MSG(got[0] == data[z * W * W * 4], "layer-face %d reads %g, want %g", z, got[0], data[z * W * W * 4]);

        glFramebufferTextureLayer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, ut, 0, z);
        glReadPixels(0, 0, W, W, GL_RGBA_INTEGER, GL_UNSIGNED_INT, ugot);
        CHECK_MSG(ugot[0] == (GLuint)z + 1, "unsigned layer-face %d reads %u, want %d", z, ugot[0], z + 1);
    }

    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteTextures(2, t);
    glDeleteTextures(1, &ut);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

// one layer of an array or 3D texture bound as a 2D image, rebound layer by
// layer with no barrier between the draws
GPU_TEST(image_store, single_layers_copy_as_2d_images)
{
    static const char *fs =
        "#version 460 core\n"
        "layout(rgba8, binding = 1) readonly uniform image2D src;\n"
        "layout(rgba8, binding = 0) writeonly uniform image2D dst;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    imageStore(dst, ivec2(gl_FragCoord.xy), imageLoad(src, ivec2(gl_FragCoord.xy)));\n"
        "    o = vec4(1.0);\n"
        "    discard;\n"
        "}\n";
    static const GLenum targets[3] = { GL_TEXTURE_2D_ARRAY, GL_TEXTURE_CUBE_MAP_ARRAY, GL_TEXTURE_3D };
    enum { E = 64, L = 6 };
    static GLubyte in[E * E * L * 4], out[E * E * L * 4];
    char log[2048] = "";
    GLuint prog = mgl_build_program(QUAD_VS, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    for (int i = 0; i < (int)sizeof in; i++)
        in[i] = (GLubyte)(i * 7 + 1);

    MGLTestTarget target;
    GLuint vbo = 0, vao;

    CHECK(mgl_target_create(&target, E, E, GL_RGBA8, 0));
    mgl_target_bind(&target);
    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);

    for (int t = 0; t < 3; t++)
    {
        GLuint tex[2];

        glGenTextures(2, tex);
        for (int k = 0; k < 2; k++)
        {
            glBindTexture(targets[t], tex[k]);
            glTexImage3D(targets[t], 0, GL_RGBA8, E, E, L, 0, GL_RGBA, GL_UNSIGNED_BYTE, k ? NULL : in);
        }

        for (int layer = 0; layer < L; layer++)
        {
            glBindImageTexture(1, tex[0], 0, GL_FALSE, layer, GL_READ_WRITE, GL_RGBA8);
            glBindImageTexture(0, tex[1], 0, GL_FALSE, layer, GL_READ_WRITE, GL_RGBA8);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }

        memset(out, 0, sizeof out);
        glBindTexture(targets[t], tex[1]);
        glGetTexImage(targets[t], 0, GL_RGBA, GL_UNSIGNED_BYTE, out);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        int bad = -1;

        for (int i = 0; i < (int)sizeof out && bad < 0; i++)
            if (out[i] != in[i])
                bad = i;

        CHECK_MSG(bad < 0, "target %d: byte %d (layer %d) is %d, want %d", t, bad,
                  bad / (E * E * 4), bad >= 0 ? out[bad] : 0, bad >= 0 ? in[bad] : 0);
        glDeleteTextures(2, tex);
    }

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&target);
}

// Two separable fragment programs write image arrays whose elements point at
// alternate layers of one 2D array.
GPU_TEST(image_store, separable_image_arrays_write_their_own_layers)
{
    static const char *vs =
        "#version 420 core\n"
        "out gl_PerVertex { vec4 gl_Position; };\n"
        "void main() { gl_Position = vec4(float(gl_VertexID & 1) * 4.0 - 1.0, float(gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0); }\n";
    static const char *fs0 =
        "#version 420 core\n"
        "layout(rgba32f) uniform image2D g_image[4];\n"
        "void main() { for (int i = 0; i < g_image.length(); ++i) imageStore(g_image[i], ivec2(gl_FragCoord), vec4(1.0)); discard; }\n";
    static const char *fs1 =
        "#version 420 core\n"
        "writeonly uniform image2D g_image[4];\n"
        "void main() { for (int i = 0; i < g_image.length(); ++i) imageStore(g_image[i], ivec2(gl_FragCoord), vec4(2.0)); discard; }\n";
    GLuint vsp = glCreateShaderProgramv(GL_VERTEX_SHADER, 1, &vs);
    GLuint fsp[2] = { glCreateShaderProgramv(GL_FRAGMENT_SHADER, 1, &fs0),
                      glCreateShaderProgramv(GL_FRAGMENT_SHADER, 1, &fs1) };
    GLuint pipe[2], tex, vao;
    static GLfloat data[4 * 4 * 8 * 4];
    MGLTestTarget target;
    char name[16];

    CHECK(mgl_target_create(&target, 4, 4, GL_RGBA8, 0));
    mgl_target_bind(&target);

    for (int i = 0; i < 4; i++)
    {
        snprintf(name, sizeof name, "g_image[%d]", i);
        glProgramUniform1i(fsp[0], glGetUniformLocation(fsp[0], name), 2 * i);
        glProgramUniform1i(fsp[1], glGetUniformLocation(fsp[1], name), 2 * i + 1);
    }

    glGenProgramPipelines(2, pipe);
    for (int i = 0; i < 2; i++)
    {
        glUseProgramStages(pipe[i], GL_VERTEX_SHADER_BIT, vsp);
        glUseProgramStages(pipe[i], GL_FRAGMENT_SHADER_BIT, fsp[i]);
    }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA32F, 4, 4, 8, 0, GL_RGBA, GL_FLOAT, NULL);
    for (int i = 0; i < 8; i++)
        glBindImageTexture((GLuint)i, tex, 0, GL_FALSE, i, GL_READ_WRITE, GL_RGBA32F);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glViewport(0, 0, 4, 4);
    glBindProgramPipeline(pipe[0]);
    glDrawArraysInstancedBaseInstance(GL_TRIANGLE_STRIP, 0, 4, 1, 0);
    glBindProgramPipeline(pipe[1]);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);

    glGetTexImage(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA, GL_FLOAT, data);
    for (int layer = 0; layer < 8; layer++)
    {
        GLfloat want = layer % 2 ? 2.0f : 1.0f, got = data[layer * 64];
        CHECK_MSG(got == want, "layer %d read %g, want %g", layer, got, want);
    }

    glBindProgramPipeline(0);
    glDeleteProgramPipelines(2, pipe);
    glDeleteProgram(vsp);
    glDeleteProgram(fsp[0]);
    glDeleteProgram(fsp[1]);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&target);
}

// A multisampled image unit stores and loads each sample on its own, and what
// it stored is what sampling the texture then sees
GPU_TEST(image_store, multisampled_images_keep_each_sample)
{
    static const char *store =
        "#version 450\nlayout(local_size_x = 4, local_size_y = 4) in;\n"
        "layout(binding = 0, rgba8) uniform writeonly image2DMS img;\n"
        "void main() { ivec2 p = ivec2(gl_GlobalInvocationID.xy);\n"
        "  for (int s = 0; s < imageSamples(img); s++) imageStore(img, p, s, vec4(float(s + 1) / 8.0, 0.0, 0.0, 1.0)); }\n";
    static const char *load =
        "#version 450\nlayout(local_size_x = 1) in;\n"
        "layout(binding = 0, rgba8) uniform readonly image2DMS img;\n"
        "uniform sampler2DMS tex;\n"
        "layout(std430, binding = 0) buffer O { vec4 o[9]; };\n"
        "void main() { for (int s = 0; s < 4; s++) { o[s] = imageLoad(img, ivec2(2, 1), s); o[4 + s] = texelFetch(tex, ivec2(2, 1), s); }\n"
        "  o[8] = vec4(imageSamples(img), imageSize(img), 0.0); }\n";
    char log[2048] = "";
    GLuint ps = mgl_build_compute_program(store, log, sizeof log);
    GLuint pl = mgl_build_compute_program(load, log, sizeof log);
    GLuint tex, buf;
    GLfloat out[36] = { 0 };
    GLint max_samples = 0;

    CHECK_MSG(ps && pl, "did not build: %s", log);
    if (!ps || !pl)
        return;

    glGetIntegerv(GL_MAX_IMAGE_SAMPLES, &max_samples);
    CHECK(max_samples >= 4);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex);
    glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 4, 4, GL_TRUE);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);

    glUseProgram(ps);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);

    glGenBuffers(1, &buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, out, GL_DYNAMIC_DRAW);
    glUseProgram(pl);
    glUniform1i(glGetUniformLocation(pl, "tex"), 0);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);

    for (int s = 0; s < 4; s++)
    {
        GLfloat want = (GLfloat)(s + 1) / 8.0f;

        CHECK_MSG(fabsf(out[s * 4] - want) < 0.01f, "sample %d loaded %g, want %g", s, out[s * 4], want);
        CHECK_MSG(fabsf(out[16 + s * 4] - want) < 0.01f, "sample %d fetched %g, want %g", s, out[16 + s * 4], want);
    }
    CHECK_MSG(out[32] == 4.0f && out[33] == 4.0f && out[34] == 4.0f, "samples and size read %g %g %g, want 4 4 4",
              out[32], out[33], out[34]);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &tex);
    glDeleteProgram(ps);
    glDeleteProgram(pl);
}

// An imageBuffer unit with nothing valid on it, empty or holding a buffer
// texture with no buffer, gets a stand-in texture buffer. The page checks
// that make such a unit load zero and drop stores (GL 4.6 §8.26) are not
// made for buffer images, so the stand-in takes the stores; it was one
// stand-in for every program, and another program's empty unit loaded them.
// Each binding now gets a zeroed one that no recorded work uses: a stand-in
// is reused once its command buffer is done, zeroed again. The glFinish
// between the two programs makes the writer's free for the reader, so this
// fails without the zeroing too. (A store is still visible to loads of the
// same unit until it is bound again: a known limit.)
GPU_TEST(image_store, an_empty_image_buffer_unit_does_not_load_another_programs_stores)
{
    static const char *writer =
        "#version 450\nlayout(local_size_x = 1) in;\n"
        "layout(binding = 2, rgba8) uniform writeonly imageBuffer w;\n"
        "void main() { imageStore(w, 0, vec4(1.0)); imageStore(w, 1, vec4(1.0)); }\n";
    static const char *reader =
        "#version 450\nlayout(local_size_x = 1) in;\n"
        "layout(binding = 3, rgba8) uniform readonly imageBuffer empty;\n"
        "layout(binding = 4, rgba8) uniform readonly imageBuffer bufferless;\n"
        "layout(std430, binding = 0) buffer O { vec4 o[2]; };\n"
        "void main() { o[0] = imageLoad(empty, 0); o[1] = imageLoad(bufferless, 1); }\n";
    char log[2048] = "";
    GLuint pw = mgl_build_compute_program(writer, log, sizeof log);
    GLuint pr = mgl_build_compute_program(reader, log, sizeof log);
    GLuint tex, buf;
    GLfloat out[8];

    CHECK_MSG(pw && pr, "did not build: %s", log);
    if (!pw || !pr)
        return;

    for (int i = 0; i < 8; i++)
        out[i] = 0.5f;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glBindTexture(GL_TEXTURE_BUFFER, 0);
    glBindImageTexture(4, tex, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);

    glUseProgram(pw);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glFinish();

    glGenBuffers(1, &buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, out, GL_DYNAMIC_DRAW);
    glUseProgram(pr);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_MSG(out[0] == 0.0f && out[3] == 0.0f, "empty unit loaded %g,%g,%g,%g - want zero", out[0], out[1], out[2],
              out[3]);
    CHECK_MSG(out[4] == 0.0f && out[7] == 0.0f, "unit with a buffer-less buffer texture loaded %g,%g,%g,%g - want zero",
              out[4], out[5], out[6], out[7]);

    glUseProgram(0);
    glBindImageTexture(4, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &tex);
    glDeleteProgram(pw);
    glDeleteProgram(pr);
}

// The stand-ins above are kept in the order they were bound and reused from
// the oldest, and a context keeps at most 16 of a kind; past that a binding's
// stand-in goes with its command buffer. Every bind used to look through all
// of them, and inside one command buffer, where none is free, each made
// another that was kept: 20,000 dispatches cost 214 us each and kept 20,000.
// 2,000 dispatches to an empty unit in one command buffer keep at most 16,
// and once they are done the next ones reuse those and make none.
GPU_TEST(image_store, dispatches_to_an_empty_image_buffer_unit_keep_a_bounded_number_of_stand_ins)
{
    static const char *cs =
        "#version 450\nlayout(local_size_x = 1) in;\n"
        "layout(binding = 2, r32ui) uniform uimageBuffer empty;\n"
        "layout(std430, binding = 0) buffer O { uint mx; };\n"
        "void main() { uint v = imageLoad(empty, 0).x; imageStore(empty, 0, uvec4(v + 1u)); atomicMax(mx, v); }\n";
    char log[2048] = "";
    GLuint p = mgl_build_compute_program(cs, log, sizeof log), buf;
    GLuint zero = 0, seen = 1, before = 0, kept = 0, again = 0;

    CHECK_MSG(p != 0, "did not build: %s", log);
    if (!p)
        return;

    glGenBuffers(1, &buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof zero, &zero, GL_DYNAMIC_DRAW);
    glBindImageTexture(2, 0, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glUseProgram(p);
    // other tests' stand-ins, of this kind or another, stay with the context
    MGLget(NULL, MGL_STAT_IMAGE_BUFFER_STAND_INS, &before);

    for (int i = 0; i < 2000; i++)
        glDispatchCompute(1, 1, 1);
    MGLget(NULL, MGL_STAT_IMAGE_BUFFER_STAND_INS, &kept);
    glFinish();

    for (int i = 0; i < 16; i++)
        glDispatchCompute(1, 1, 1);
    MGLget(NULL, MGL_STAT_IMAGE_BUFFER_STAND_INS, &again);

    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof seen, &seen);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_MSG(kept - before <= 16, "2,000 dispatches in one command buffer keep %u more stand-ins - want at most 16",
              kept - before);
    CHECK_MSG(again == kept, "16 more after they were done keep %u stand-ins - want the same %u", again, kept);
    // each dispatch binds its unit anew, so each starts at zero
    CHECK_MSG(seen == 0, "a dispatch loaded %u through its empty unit - want zero", seen);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(p);
}

// imageSize from a helper function, on one layer of a multisampled array and
// on a whole one
GPU_TEST(image_store, multisampled_array_image_sizes)
{
    static const char *cs =
        "#version 450\nlayout(local_size_x = 1) in;\n"
        "layout(binding = 0, rgba32i) uniform readonly iimage2DMS one;\n"
        "layout(binding = 1, rgba32i) uniform readonly iimage2DMSArray all;\n"
        "layout(std430, binding = 0) buffer O { ivec4 o[2]; };\n"
        "void sizes() { o[0] = ivec4(imageSize(one), imageSamples(one), 0); o[1] = ivec4(imageSize(all), imageSamples(all)); }\n"
        "void main() { sizes(); }\n";
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(cs, log, sizeof log);
    GLuint tex[2], buf;
    GLint out[8] = { 0 };

    CHECK_MSG(prog, "did not build: %s", log);
    if (!prog)
        return;

    glGenTextures(2, tex);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, tex[0]);
    glTexImage3DMultisample(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, 4, GL_RGBA32I, 7, 9, 3, GL_FALSE);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, tex[1]);
    glTexImage3DMultisample(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, 4, GL_RGBA32I, 5, 6, 3, GL_FALSE);
    glBindImageTexture(0, tex[0], 0, GL_FALSE, 1, GL_READ_ONLY, GL_RGBA32I);
    glBindImageTexture(1, tex[1], 0, GL_TRUE, 0, GL_READ_ONLY, GL_RGBA32I);

    glGenBuffers(1, &buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof out, out, GL_DYNAMIC_DRAW);
    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof out, out);

    CHECK_MSG(out[0] == 7 && out[1] == 9 && out[2] == 4, "one layer read %d %d, %d samples, want 7 9, 4",
              out[0], out[1], out[2]);
    CHECK_MSG(out[4] == 5 && out[5] == 6 && out[6] == 3 && out[7] == 4,
              "whole array read %d %d %d, %d samples, want 5 6 3, 4", out[4], out[5], out[6], out[7]);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(2, tex);
    glDeleteProgram(prog);
}

// A fragment shader loads every sample of a cleared multisampled texture and
// of both layers of a multisampled array bound whole
GPU_TEST(image_store, fragment_loads_multisampled_images)
{
    static const char *vs =
        "#version 420 core\nlayout(location = 0) in vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 420 core\nlayout(location = 0) out vec4 o;\n"
        "layout(rgba32f) readonly uniform image2DMS a;\n"
        "layout(rgba32f) readonly uniform image2DMSArray b;\n"
        "void main() { ivec2 c = ivec2(gl_FragCoord.xy); vec4 want = vec4(-1.0, 10.0, -200.0, 3000.0); o = vec4(0, 1, 0, 1);\n"
        "  for (int s = 0; s < 4; s++) {\n"
        "    if (imageLoad(a, c, s) != want) o = vec4(1, 0, 0, 1);\n"
        "    if (imageLoad(b, ivec3(c, 0), s) != want) o = vec4(1, 0, 1, 1);\n"
        "    if (imageLoad(b, ivec3(c, 1), s) != want) o = vec4(1, 1, 0, 1); } }\n";
    static const GLfloat value[4] = { -1.0f, 10.0f, -200.0f, 3000.0f };
    static const GLenum bufs[3] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2 };
    char log[1024] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log), tex[2], fbo, vao, vbo;
    MGLTestTarget target;
    GLubyte px[4];
    unsigned char *img;

    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&target, 8, 8, GL_RGBA8, 0))
        return;

    glGenTextures(2, tex);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex[0]);
    glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA32F, 8, 8, GL_FALSE);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, tex[1]);
    glTexImage3DMultisample(GL_TEXTURE_2D_MULTISAMPLE_ARRAY, 4, GL_RGBA32F, 8, 8, 2, GL_FALSE);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, tex[0], 0);
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, tex[1], 0, 0);
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT2, tex[1], 0, 1);
    glDrawBuffers(3, bufs);
    for (int i = 0; i < 3; i++)
        glClearBufferfv(GL_COLOR, i, value);
    glDeleteFramebuffers(1, &fbo);

    glBindImageTexture(1, tex[0], 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA32F);
    glBindImageTexture(4, tex[1], 0, GL_TRUE, 0, GL_READ_ONLY, GL_RGBA32F);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 8, 8);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "a"), 1);
    glUniform1i(glGetUniformLocation(prog, "b"), 4);
    vao = mgl_fullscreen_quad(&vbo);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glReadPixels(3, 3, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    (void)img;
    CHECK_MSG(px[0] == 0 && px[1] == 255 && px[2] == 0, "read %u %u %u, want green", px[0], px[1], px[2]);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(2, tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

// A depth texture written through an image unit as R16, which Metal will not
// view a depth texture as, then read back as depth.
GPU_TEST(image_store, a_depth_texture_takes_image_stores_as_r16)
{
    static const char *cs =
        "#version 450 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(r16, binding = 0) writeonly uniform image2D img;\n"
        "void main() { imageStore(img, ivec2(gl_WorkGroupID.xy), vec4(0.5)); }\n";
    GLuint tex, prog;
    GLushort got[16 * 16];
    char log[4096];
    int good = 0;

    prog = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(prog != 0, "compute program did not link: %s", log);
    if (!prog)
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT16, 16, 16);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R16);
    glUseProgram(prog);
    glDispatchCompute(16, 16, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    memset(got, 0, sizeof got);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    for (int i = 0; i < 16 * 16; i++)
        good += got[i] >= 32766 && got[i] <= 32769;
    CHECK_EQ_INT(good, 16 * 16);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
}

// A texture made before its first image binding is made again so shaders can
// write it, through a unit and through a view, keeping what it held.
GPU_TEST(image_store, a_texture_made_before_its_first_image_binding_can_be_written)
{
    static const char *CS =
        "#version 430 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(rgba8, binding = 0) writeonly uniform image2D img;\n"
        "void main() { imageStore(img, ivec2(1, 0), vec4(0, 1, 0, 1)); }\n";
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(CS, log, sizeof log);

    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (prog == 0)
        return;

    for (int view = 0; view < 2; view++)
    {
        GLuint tex[2] = {0};
        unsigned char texels[3 * 4];

        memset(texels, 200, sizeof texels);
        glGenTextures(2, tex);
        glBindTexture(GL_TEXTURE_2D, tex[0]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 3, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 3, 1, GL_RGBA, GL_UNSIGNED_BYTE, texels);
        // reading it back makes the Metal texture now
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);

        if (view)
            glTextureView(tex[1], GL_TEXTURE_2D, tex[0], GL_RGBA8, 0, 1, 0, 1);

        glBindImageTexture(0, tex[view], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
        glUseProgram(prog);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);

        glBindTexture(GL_TEXTURE_2D, tex[0]);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
        CHECK_EQ_UINT(GL_NO_ERROR, mgl_drain_errors());
        CHECK_MSG(texels[0] == 200 && texels[8] == 200, "%s: kept %u %u, expected 200",
                  view ? "view" : "texture", texels[0], texels[8]);
        CHECK_MSG(texels[4] == 0 && texels[5] == 255, "%s: wrote %u %u, expected 0 255",
                  view ? "view" : "texture", texels[4], texels[5]);

        glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
        glDeleteTextures(2, tex);
    }

    glUseProgram(0);
    glDeleteProgram(prog);
}

// GL 4.6 §8.26: an image unit with nothing valid bound loads zero and ignores
// stores; the draw still happens. (Only RGB is checked: the page guard that
// does this gives an integer load alpha 1.)
GPU_TEST(image_store, a_draw_with_unbound_image_units_still_draws)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(rgba8, binding = 1) uniform image2D a;\n"
        "layout(r32ui, binding = 2) uniform uimage2D b;\n"
        "layout(rgba32i, binding = 3) uniform iimage2DArray c;\n"
        "layout(rgba8, binding = 4) uniform image3D d;\n"
        "layout(r32i, binding = 5) uniform iimageCube e;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    vec4 l = imageLoad(a, ivec2(0)) + vec4(imageLoad(b, ivec2(0))) +\n"
        "             vec4(imageLoad(c, ivec3(0))) + imageLoad(d, ivec3(0)) +\n"
        "             vec4(imageAtomicAdd(e, ivec3(0), 1));\n"
        "    imageStore(a, ivec2(0), vec4(1.0));\n"
        "    o = vec4(l.r + l.g + l.b == 0.0 ? 0.0 : 1.0, 1.0, 0.0, 1.0);\n"
        "}\n";
    static const unsigned char green[4] = { 0, 255, 0, 255 };
    char log[2048] = "", why[512];
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    for (GLuint u = 1; u <= 5; u++)
        glBindImageTexture(u, 0, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
    mgl_drain_errors();
    CHECK_MSG(mgl_draw_three_ways(prog, green, why, sizeof why) == 0, "unbound images: %s", why);
    glDeleteProgram(prog);
}

// One program, one target, one vertex array: only the image unit changes
// between the draws, from a texture to nothing and back. A stage is compiled
// without its page checks while every unit it uses holds a valid texture, and
// with them once one does not (GL 4.6 §8.26: loads zero, stores ignored), so
// the second draw must switch functions with no other state asking for a new
// pipeline, and the third switch back.
GPU_TEST(image_store, one_program_follows_its_unit_from_bound_to_unbound_and_back)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(rgba8, binding = 1) uniform image2D a;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    imageStore(a, ivec2(0), vec4(1.0, 0.0, 0.0, 1.0));\n"
        "    vec4 l = imageLoad(a, ivec2(0));\n"
        "    o = vec4(l.r == 0.0 ? 0.0 : 1.0, 1.0, 0.0, 1.0);\n"
        "}\n";
    static const unsigned char red[4] = { 255, 0, 0, 255 };
    static const char *what[3] = { "bound", "unbound", "bound again" };
    MGLTestTarget t;
    char log[2048] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log), tex, vao, vbo = 0;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;
    if (!mgl_target_create(&t, 12, 4, GL_RGBA8, 0)) { glDeleteProgram(prog); SKIP("no target"); }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glBindTexture(GL_TEXTURE_2D, 0);

    mgl_target_bind(&t);
    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);

    // a third of the target each, in one pass, read back once at the end:
    // nothing but the unit changes from one draw to the next
    for (int k = 0; k < 3; k++)
    {
        glViewport(k * 4, 0, 4, 4);
        glBindImageTexture(1, k == 1 ? 0 : tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    unsigned char *px = mgl_read_rgba8(&t), c[4];

    for (int k = 0; px && k < 3; k++)
    {
        mgl_pixel_at(px, &t, k * 4 + 2, 2, c);
        // a valid unit loads the red texel just stored (yellow); an empty one
        // ignores the store and loads zero (green)
        CHECK_MSG(c[1] > 200 && (k == 1 ? c[0] < 60 : c[0] > 200),
                  "%s: %d,%d,%d - want %s", what[k], c[0], c[1], c[2], k == 1 ? "green" : "yellow");
    }
    free(px);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// The same, but the unit keeps its texture: the texture's base level moves
// past its only level, which leaves it incomplete, so the unit is invalid
// (GL 4.6 §8.26), and back. A texture parameter raises DIRTY_TEX alone, and
// within one pass nothing else is dirty, so this is what DIRTY_TEX in the
// page-check selector's dirty set (kFnSelectors) is for: without it the
// second draw keeps the unchecked function and loads its own store back.
// Mutable storage: an immutable texture clamps its base level and stays
// complete.
GPU_TEST(image_store, one_program_follows_a_texture_made_incomplete_between_draws)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(rgba8, binding = 1) uniform image2D a;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    imageStore(a, ivec2(0), vec4(1.0, 0.0, 0.0, 1.0));\n"
        "    vec4 l = imageLoad(a, ivec2(0));\n"
        "    o = vec4(l.r == 0.0 ? 0.0 : 1.0, 1.0, 0.0, 1.0);\n"
        "}\n";
    static const unsigned char red[4] = { 255, 0, 0, 255 };
    static const char *what[3] = { "complete", "base level past its only level", "complete again" };
    MGLTestTarget t;
    char log[2048] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log), tex, vao, vbo = 0;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;
    if (!mgl_target_create(&t, 12, 4, GL_RGBA8, 0)) { glDeleteProgram(prog); SKIP("no target"); }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glBindTexture(GL_TEXTURE_2D, 0);

    mgl_target_bind(&t);
    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glBindImageTexture(1, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);

    // a third of the target each, in one pass, read back once at the end:
    // nothing but the texture's base level changes from one draw to the next
    for (int k = 0; k < 3; k++)
    {
        glViewport(k * 4, 0, 4, 4);
        glTextureParameteri(tex, GL_TEXTURE_BASE_LEVEL, k == 1 ? 1 : 0);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    unsigned char *px = mgl_read_rgba8(&t), c[4];

    for (int k = 0; px && k < 3; k++)
    {
        mgl_pixel_at(px, &t, k * 4 + 2, 2, c);
        // a valid unit loads the red texel just stored (yellow); an invalid
        // one ignores the store and loads zero (green)
        CHECK_MSG(c[1] > 200 && (k == 1 ? c[0] < 60 : c[0] > 200),
                  "%s: %d,%d,%d - want %s", what[k], c[0], c[1], c[2], k == 1 ? "green" : "yellow");
    }
    free(px);

    glUseProgram(0);
    glBindImageTexture(1, 0, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// GL 4.6 §8.26: an access is invalid (loads zero, stores do nothing) if the
// unit's level is past the texture's maximum level, or one layer of a layered
// texture is bound and it does not exist. glBindImageTexture takes both (only
// negative values are errors). They were clamped to the last level and layer,
// so the unit read and wrote a texel of the texture. A two-layer, one-level
// 2D array texture: layer 1, then layer 5, then layer 0 of level 2, a third
// of the target each, in one pass.
GPU_TEST(image_store, a_unit_naming_a_level_or_layer_the_texture_lacks_is_invalid)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(rgba8, binding = 1) uniform image2D a;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    imageStore(a, ivec2(0), vec4(1.0, 0.0, 0.0, 1.0));\n"
        "    vec4 l = imageLoad(a, ivec2(0));\n"
        "    o = vec4(l.r == 0.0 ? 0.0 : 1.0, 1.0, 0.0, 1.0);\n"
        "}\n";
    static const struct { GLint level, layer; const char *what; bool valid; } unit[3] = {
        { 0, 1, "layer 1 of 2", true },
        { 0, 5, "layer 5 of 2", false },
        { 2, 0, "level 2 of 1", false },
    };
    MGLTestTarget t;
    char log[2048] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log), tex, vao, vbo = 0;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;
    if (!mgl_target_create(&t, 12, 4, GL_RGBA8, 0)) { glDeleteProgram(prog); SKIP("no target"); }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, 1, 1, 2);
    glBindTexture(GL_TEXTURE_2D_ARRAY, 0);

    mgl_target_bind(&t);
    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);

    for (int k = 0; k < 3; k++)
    {
        glViewport(k * 4, 0, 4, 4);
        glBindImageTexture(1, tex, unit[k].level, GL_FALSE, unit[k].layer, GL_READ_WRITE, GL_RGBA8);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    unsigned char *px = mgl_read_rgba8(&t), c[4];

    for (int k = 0; px && k < 3; k++)
    {
        mgl_pixel_at(px, &t, k * 4 + 2, 2, c);
        // a valid unit loads the red texel just stored (yellow); an invalid
        // one ignores the store and loads zero (green)
        CHECK_MSG(c[1] > 200 && (unit[k].valid ? c[0] > 200 : c[0] < 60),
                  "%s: %d,%d,%d - want %s", unit[k].what, c[0], c[1], c[2], unit[k].valid ? "yellow" : "green");
    }
    free(px);

    // and the invalid units wrote nothing: layer 0 is still zero
    {
        GLubyte texel[8] = { 1, 1, 1, 1, 1, 1, 1, 1 };

        glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
        glGetTextureImage(tex, 0, GL_RGBA, GL_UNSIGNED_BYTE, sizeof texel, texel);
        CHECK_MSG(texel[0] == 0 && texel[3] == 0, "layer 0: %u,%u,%u,%u - want 0,0,0,0 (nothing stored)",
                  texel[0], texel[1], texel[2], texel[3]);
        CHECK_MSG(texel[4] == 255, "layer 1: red %u - want 255 (the valid store)", texel[4]);
    }

    glUseProgram(0);
    glBindImageTexture(1, 0, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// GL 4.6 8.14.3: an immutable-format texture's base level is clamped to its
// last level, so a three-level texture with BASE_LEVEL 10 is complete, and an
// image unit naming level 2 (the clamped base) is valid. It was judged
// incomplete before the clamp was reached, and the unit loaded zero.
GPU_TEST(image_store, an_immutable_base_level_past_the_last_level_is_clamped_for_an_image_unit)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(rgba8, binding = 1) uniform image2D a;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    imageStore(a, ivec2(0), vec4(1.0, 0.0, 0.0, 1.0));\n"
        "    vec4 l = imageLoad(a, ivec2(0));\n"
        "    o = vec4(l.r == 0.0 ? 0.0 : 1.0, 1.0, 0.0, 1.0);\n"
        "}\n";
    MGLTestTarget t;
    char log[2048] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log), tex, vao, vbo = 0;
    unsigned char c[4];

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;
    if (!mgl_target_create(&t, 4, 4, GL_RGBA8, 0)) { glDeleteProgram(prog); SKIP("no target"); }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 3, GL_RGBA8, 4, 4);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 10);
    glBindTexture(GL_TEXTURE_2D, 0);

    mgl_target_bind(&t);
    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glBindImageTexture(1, tex, 2, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    unsigned char *px = mgl_read_rgba8(&t);

    if (px)
    {
        mgl_pixel_at(px, &t, 2, 2, c);
        // valid: loads the red texel just stored (yellow); invalid: zero (green)
        CHECK_MSG(c[0] > 200 && c[1] > 200, "level 2 with BASE_LEVEL 10: %d,%d,%d - want yellow", c[0], c[1], c[2]);
    }
    free(px);

    glUseProgram(0);
    glBindImageTexture(1, 0, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// Which stages take their page-checked function is worked out again only when
// the program, a texture or an image unit changed (the dirty bits). A dispatch
// takes those bits from the next draw, and a draw from the next dispatch, so
// each leaves the other a note. Draws and a kernel of one program pipeline,
// with a unit emptied and bound again between them: each must follow it.
// As a test of the notes this is a guard. Going from draw to dispatch changes
// the current program today, even within one pipeline (each side has a merged
// program of its own), which sets DIRTY_PROGRAM, so it passes without them
// too. It fails if the selection is wrong (MGL_TEST_PAGE_CHECKS_OFF).
GPU_TEST(image_store, draws_and_dispatches_of_one_pipeline_follow_a_unit_emptied_between_them)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "out gl_PerVertex { vec4 gl_Position; };\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(rgba8, binding = 1) uniform image2D a;\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    imageStore(a, ivec2(0), vec4(1.0, 0.0, 0.0, 1.0));\n"
        "    vec4 l = imageLoad(a, ivec2(0));\n"
        "    o = vec4(l.r == 0.0 ? 0.0 : 1.0, 1.0, 0.0, 1.0);\n"
        "}\n";
    // stores 9 through unit 1 and writes what it loads back through unit 2
    static const char *cs =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(rgba8, binding = 1) uniform image2D a;\n"
        "layout(r32ui, binding = 2) uniform uimage2D r;\n"
        "void main() {\n"
        "    imageStore(a, ivec2(0), vec4(1.0, 0.0, 0.0, 1.0));\n"
        "    imageStore(r, ivec2(0), uvec4(imageLoad(a, ivec2(0)).r == 0.0 ? 1u : 2u));\n"
        "}\n";
    static const unsigned char red[4] = { 255, 0, 0, 255 };
    MGLTestTarget t;
    GLuint pv = glCreateShaderProgramv(GL_VERTEX_SHADER, 1, &vs);
    GLuint pf = glCreateShaderProgramv(GL_FRAGMENT_SHADER, 1, &fs);
    GLuint pc = glCreateShaderProgramv(GL_COMPUTE_SHADER, 1, &cs);
    GLuint pipe, tex, res, vao, vbo = 0, got = 0, zero = 0;
    GLint ok[3] = { 0, 0, 0 };

    glGetProgramiv(pv, GL_LINK_STATUS, &ok[0]);
    glGetProgramiv(pf, GL_LINK_STATUS, &ok[1]);
    glGetProgramiv(pc, GL_LINK_STATUS, &ok[2]);
    CHECK_MSG(ok[0] && ok[1] && ok[2], "stages did not link: %d %d %d", ok[0], ok[1], ok[2]);
    if (!ok[0] || !ok[1] || !ok[2] || !mgl_target_create(&t, 12, 4, GL_RGBA8, 0))
    {
        glDeleteProgram(pv); glDeleteProgram(pf); glDeleteProgram(pc);
        return;
    }

    glGenProgramPipelines(1, &pipe);
    glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, pv);
    glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, pf);
    glUseProgramStages(pipe, GL_COMPUTE_SHADER_BIT, pc);
    glUseProgram(0);
    glBindProgramPipeline(pipe);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glGenTextures(1, &res);
    glBindTexture(GL_TEXTURE_2D, res);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 1, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);
    glBindTexture(GL_TEXTURE_2D, 0);
    glBindImageTexture(2, res, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);

    mgl_target_bind(&t);
    vao = mgl_fullscreen_quad(&vbo);

    // bound: a draw, then a dispatch that sees the unit bound too
    glBindImageTexture(1, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
    glViewport(0, 0, 4, 4);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    // emptied, then a dispatch: the draw after it must see the unit empty
    glBindImageTexture(1, 0, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
    glDispatchCompute(1, 1, 1);
    glViewport(4, 0, 4, 4);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    // bound again, then a draw: the dispatch after it must see the unit bound
    glBindImageTexture(1, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
    glViewport(8, 0, 4, 4);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    unsigned char *px = mgl_read_rgba8(&t), c[4];
    static const char *what[3] = { "bound", "emptied before a dispatch", "bound again" };

    for (int k = 0; px && k < 3; k++)
    {
        mgl_pixel_at(px, &t, k * 4 + 2, 2, c);
        CHECK_MSG(c[1] > 200 && (k == 1 ? c[0] < 60 : c[0] > 200),
                  "draw, unit %s: %d,%d,%d - want %s", what[k], c[0], c[1], c[2], k == 1 ? "green" : "yellow");
    }
    free(px);

    glBindTexture(GL_TEXTURE_2D, res);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &got);
    CHECK_MSG(got == 2, "the last dispatch, unit bound again: loaded %s, want the texel it stored",
              got == 1 ? "zero" : "nothing");

    glBindProgramPipeline(0);
    glDeleteProgramPipelines(1, &pipe);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteTextures(1, &res);
    glDeleteProgram(pv); glDeleteProgram(pf); glDeleteProgram(pc);
    mgl_target_destroy(&t);
}

// The same in a later stage, which MooGL runs through other paths: a geometry
// stage and the vertex stage under it (the geometry emulation, whose
// pipelines are keyed by a string), an evaluation stage (drawn by the
// tessellator) and a control stage (a compute kernel). The stage stores 9
// through unit 0, loads it back, and writes what it loaded through unit 1,
// which always holds a texture: 9 while unit 0 holds one, 0 when it is empty.
#define UNIT_SWITCH_OPS \
    "    imageStore(img, ivec2(0), ivec4(9));\n" \
    "    imageStore(res, ivec2(0), ivec4(imageLoad(img, ivec2(0)).x));\n"
#define UNIT_SWITCH_DECL \
    "layout(rgba32i, binding = 0) uniform iimage2D img;\n" \
    "layout(rgba32i, binding = 1) uniform iimage2D res;\n"

static void unitSwitchInStage(const char *what, const char *vs, const char *tcs, const char *tes, const char *gs)
{
    const char *src[4] = { vs, tcs, tes, gs };
    const GLenum type[4] = { GL_VERTEX_SHADER, GL_TESS_CONTROL_SHADER, GL_TESS_EVALUATION_SHADER, GL_GEOMETRY_SHADER };
    GLuint prog = glCreateProgram(), tex[2], vao;
    GLint ok = 0, zero[4] = { 0 }, got[4];
    char log[2048] = "";
    MGLTestTarget target;

    for (int i = 0; i < 4; i++)
    {
        if (!src[i])
            continue;
        GLuint sh = glCreateShader(type[i]);

        glShaderSource(sh, 1, &src[i], NULL);
        glCompileShader(sh);
        glAttachShader(prog, sh);
        glDeleteShader(sh);
    }
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(prog, sizeof log, NULL, log);
    CHECK_MSG(ok, "%s: program did not link: %s", what, log);
    if (!ok || !mgl_target_create(&target, 4, 4, GL_RGBA8, 0))
    {
        glDeleteProgram(prog);
        return;
    }
    mgl_target_bind(&target);

    glGenTextures(2, tex);
    for (int i = 0; i < 2; i++)
    {
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32I, 1, 1);
    }
    glBindImageTexture(1, tex[1], 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA32I);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glEnable(GL_RASTERIZER_DISCARD);
    if (tes)
        glPatchParameteri(GL_PATCH_VERTICES, 1);

    for (int k = 0; k < 3; k++)
    {
        glBindTexture(GL_TEXTURE_2D, tex[0]);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA_INTEGER, GL_INT, zero);
        glBindTexture(GL_TEXTURE_2D, tex[1]);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA_INTEGER, GL_INT, zero);
        glBindImageTexture(0, k == 1 ? 0 : tex[0], 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA32I);

        glDrawArrays(tes ? GL_PATCHES : GL_POINTS, 0, 1);
        glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA_INTEGER, GL_INT, got);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_MSG(got[0] == (k == 1 ? 0 : 9), "%s, unit %s: loaded %d, want %d", what,
                  k == 1 ? "empty" : "bound", got[0], k == 1 ? 0 : 9);
    }

    glDisable(GL_RASTERIZER_DISCARD);
    glPatchParameteri(GL_PATCH_VERTICES, 3);
    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteTextures(2, tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&target);
}

GPU_TEST(image_store, later_stages_follow_their_unit_from_bound_to_unbound_and_back)
{
    static const char *vs_plain = "#version 430 core\nvoid main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    static const char *vs_ops =
        "#version 430 core\n" UNIT_SWITCH_DECL
        "void main() {\n" UNIT_SWITCH_OPS "    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n}\n";
    static const char *gs_plain =
        "#version 430 core\n"
        "layout(points) in;\n"
        "layout(points, max_vertices = 1) out;\n"
        "void main() { gl_Position = gl_in[0].gl_Position; EmitVertex(); }\n";
    static const char *gs_ops =
        "#version 430 core\n" UNIT_SWITCH_DECL
        "layout(points) in;\n"
        "layout(points, max_vertices = 1) out;\n"
        "void main() {\n" UNIT_SWITCH_OPS "    gl_Position = gl_in[0].gl_Position; EmitVertex();\n}\n";
    static const char *tcs_ops =
        "#version 430 core\n" UNIT_SWITCH_DECL
        "layout(vertices = 1) out;\n"
        "void main() {\n" UNIT_SWITCH_OPS
        "    gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0;\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n}\n";
    static const char *tes_plain =
        "#version 430 core\n"
        "layout(isolines, point_mode) in;\n"
        "void main() { gl_Position = gl_in[0].gl_Position; }\n";
    static const char *tes_ops =
        "#version 430 core\n" UNIT_SWITCH_DECL
        "layout(isolines, point_mode) in;\n"
        "void main() {\n" UNIT_SWITCH_OPS "    gl_Position = gl_in[0].gl_Position;\n}\n";
    static const char *tes_tri_ops =
        "#version 430 core\n" UNIT_SWITCH_DECL
        "layout(triangles) in;\n"
        "void main() {\n" UNIT_SWITCH_OPS "    gl_Position = gl_in[0].gl_Position;\n}\n";

    unitSwitchInStage("geometry stage", vs_plain, NULL, NULL, gs_ops);
    unitSwitchInStage("vertex stage under a geometry stage", vs_ops, NULL, NULL, gs_plain);
    unitSwitchInStage("evaluation stage", vs_plain, NULL, tes_ops, NULL);
    unitSwitchInStage("evaluation stage drawing triangles", vs_plain, NULL, tes_tri_ops, NULL);
    unitSwitchInStage("evaluation stage under a geometry stage", vs_plain, NULL, tes_ops, gs_plain);
    unitSwitchInStage("control stage", vs_plain, tcs_ops, tes_plain, NULL);
}

// ---- runs left out because their page-checked form cannot be compiled ----

// An empty unit takes the page checks (GL 4.6 core 8.26: loads read zero,
// stores do nothing); with that form failing, a run is left out rather than
// run plain. The run after a left-out one, with nothing changed between them
// (or only the viewport), ran with the plain pipeline bound before: nothing
// brought it back to the selection and the failed lookup. A draw that ran
// shows in its column of the target (each draw has one), a dispatch in a
// count; the draws' fragment stage writes no buffer, which would raise state
// of its own on every draw and hide the hole. A dispatch asks for its
// function on every run, so the dispatch cases are a guard. Each case has a
// source of its own (a program built from the same source shares the
// variants made before).
enum { LO_DRAWS, LO_VIEWPORT, LO_MULTI, LO_DISPATCHES };

static void leftOutRuns(int fail, int shape, bool warm)
{
    static const char *names[] = { "draws in a row", "a draw, the viewport, a draw", "a multi-draw and a draw",
                                   "dispatches in a row" };
    static const GLint first[2] = { 0, 0 };
    static const GLsizei count[2] = { 6, 6 };
    static const unsigned char g[4] = { 0, 255, 0, 255 };
    char src[1024], log[2048];
    GLuint prog, buf = 0, green, vao = 0, vbo = 0, n0 = 0, n1 = 0;
    MGLTestTarget t;
    bool compute = shape == LO_DISPATCHES;
    // a source of its own for each case
    int tag = fail * 100 + shape * 10 + warm;

    if (compute)
        snprintf(src, sizeof src,
                 "#version 450 core\n"
                 "layout(local_size_x = 1) in;\n"
                 "layout(rgba8, binding = 0) readonly uniform image2D img;\n"
                 "layout(std430, binding = 1) buffer N { uint n; };\n"
                 "void main() { if (imageLoad(img, ivec2(0)).a < %d.0) atomicAdd(n, 1u); }\n",
                 tag + 2);
    else
        snprintf(src, sizeof src,
                 "#version 450 core\n"
                 "layout(rgba8, binding = 0) readonly uniform image2D img;\n"
                 "out vec4 o;\n"
                 "void main() { o = vec4(1.0, imageLoad(img, ivec2(0)).g, %d.0 / 1024.0, 1.0); }\n",
                 tag);
    prog = compute ? mgl_build_compute_program(src, log, sizeof log) : mgl_build_program(QUAD_VS, src, log, sizeof log);
    CHECK_MSG(prog != 0, "%s: program did not build: %s", names[shape], log);
    if (!prog || !mgl_target_create(&t, 12, 4, GL_RGBA8, 0))
        return;

    glGenTextures(1, &green);
    glBindTexture(GL_TEXTURE_2D, green);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, g);
    if (compute)
    {
        glGenBuffers(1, &buf);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(GLuint), (GLuint[]){ 0 }, GL_DYNAMIC_COPY);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buf);
    }
    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    if (!compute)
        vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);

    // warm: a run in the plain form first, the unit bound, so its pipeline
    // is the one bound when the failing state comes
    if (warm)
    {
        glBindImageTexture(0, green, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
        glViewport(0, 0, 4, 4);
        if (compute)
            glDispatchCompute(1, 1, 1);
        else
            glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    if (compute)
    {
        glFinish();
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof n0, &n0);
    }

    MGLset(NULL, MGL_TEST_FAIL_FN_VARIANTS, fail);
    glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
    glViewport(4, 0, 4, 4);
    switch (shape)
    {
        case LO_DRAWS:
            for (int i = 0; i < 4; i++)
                glDrawArrays(GL_TRIANGLES, 0, 6);
            break;
        case LO_VIEWPORT:
            glDrawArrays(GL_TRIANGLES, 0, 6);
            glViewport(8, 0, 4, 4);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            break;
        case LO_MULTI:
            glMultiDrawArrays(GL_TRIANGLES, first, count, 2);
            glViewport(8, 0, 4, 4);
            glMultiDrawArrays(GL_TRIANGLES, first, count, 2);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            break;
        case LO_DISPATCHES:
            for (int i = 0; i < 4; i++)
                glDispatchCompute(1, 1, 1);
            break;
    }
    glFinish();
    MGLset(NULL, MGL_TEST_FAIL_FN_VARIANTS, 0);

    if (compute)
    {
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof n1, &n1);
        CHECK_MSG(!warm || n0 == 1, "%s: the plain dispatch before ran %u times", names[shape], n0);
        CHECK_MSG(n1 == n0, "failure mode %d, %s%s: %u ran, want every one left out", fail, names[shape],
                  warm ? " after a plain one" : "", n1 - n0);
    }
    else
    {
        unsigned char *px = mgl_read_rgba8(&t), c[4];

        for (int col = 0; col < 3 && px; col++)
        {
            bool drawn;

            mgl_pixel_at(px, &t, col * 4 + 2, 2, c);
            drawn = c[0] > 128;
            if (col == 0)
                CHECK_MSG(drawn == warm, "%s: column 0 %d,%d,%d", names[shape], c[0], c[1], c[2]);
            else
                CHECK_MSG(!drawn, "failure mode %d, %s%s: column %d drawn (%d,%d,%d), want it left out", fail,
                          names[shape], warm ? " after a plain draw" : "", col, c[0], c[1], c[2]);
        }
        free(px);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    if (!compute)
    {
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
    }
    glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &green);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

GPU_TEST(image_store, runs_after_one_left_out_for_a_failed_variant_are_left_out_too)
{
    // 1: a compiler error, remembered; 2: an internal one, tried again
    for (int fail = 1; fail <= 2; fail++)
        for (int shape = LO_DRAWS; shape <= LO_DISPATCHES; shape++)
            for (int warm = 0; warm < 2; warm++)
                leftOutRuns(fail, shape, warm);
}

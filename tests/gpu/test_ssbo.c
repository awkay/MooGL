/*
 * test_ssbo.c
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
 * Shader storage buffer objects, end to end. The interesting parts are the
 * ones the driver has historically got wrong: indexing an unsized array with
 * a computed index, asking such an array for its .length(), the std430
 * offsets a buffer block's members land on, and atomic updates through a
 * buffer. Expected values come from the GL 4.6 core specification, section
 * 7.6 (buffer variable layout), not from what the driver does.
 */

#include <stdlib.h>
#include <string.h>

#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

/* ---------- helpers ---------- */

/* Runs a compute program over a list of buffers already bound with
   glBindBufferBase, waits for the result, and leaves the program unbound.
   Returns 0 if the program did not build. */
static int run_compute(GLuint prog, GLuint groups_x, GLuint groups_y, GLuint groups_z)
{
    if (!prog)
        return 0;

    glUseProgram(prog);
    glDispatchCompute(groups_x, groups_y, groups_z);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    glFinish();
    glUseProgram(0);

    return 1;
}

/* ---------- 1. indirect indexing into an unsized array ---------- */

/* values[] has no declared size, so the only way to read it is the size the
   bound buffer actually has. Reading values[i * 2] forces the address to be
   computed from a live value rather than folded into a constant. */
static const char *INDIRECT_CS =
"#version 460 core\n"
"layout(local_size_x = 8) in;\n"
"layout(std430, binding = 0) buffer In  { float values[]; };\n"
"layout(std430, binding = 1) buffer Out { float picked[]; };\n"
"void main() {\n"
"    uint i = gl_GlobalInvocationID.x;\n"
"    picked[i] = values[i * 2u];\n"
"}\n";

GPU_TEST(ssbo, indirect_index_into_unsized_array)
{
    static const GLuint count = 16;
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(INDIRECT_CS, log, sizeof log);
    GLuint bufs[2] = { 0, 0 };
    GLfloat in[16], zero[16] = {0}, got[16] = {0};
    GLuint wrong = 0;

    CHECK_MSG(prog != 0, "indirect SSBO kernel did not build: %s", log);
    if (!prog)
        return;

    for (GLuint i = 0; i < count; i++)
        in[i] = (GLfloat)(i + 1);

    glGenBuffers(2, bufs);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[0]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof in, in, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufs[0]);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[1]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof zero, zero, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, bufs[1]);

    /* 8 invocations, each reading an even index: 0, 2, ... 14 */
    CHECK(run_compute(prog, 1, 1, 1));
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[1]);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 8 * sizeof(GLfloat), got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    /* picked[i] should be values[2i] == 2i + 1 */
    for (GLuint i = 0; i < 8; i++)
        if (got[i] != (GLfloat)(2 * i + 1))
            wrong++;

    CHECK_MSG(wrong == 0, "%u of 8 picked values wrong (got %g %g %g %g, want 1 3 5 7)",
              wrong, got[0], got[1], got[2], got[3]);

    glDeleteBuffers(2, bufs);
    glDeleteProgram(prog);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

/* ---------- 2. .length() on an unsized array ---------- */

/* The length of a run-time sized array is the bound buffer's size divided by
   the array's stride. 64 bytes of float is 16 elements. */
static const char *LENGTH_CS =
"#version 460 core\n"
"layout(local_size_x = 1) in;\n"
"layout(std430, binding = 0) buffer Data { float values[]; };\n"
"layout(std430, binding = 1) buffer Cnt  { uint count; };\n"
"void main() { count = values.length(); }\n";

GPU_TEST(ssbo, length_of_unsized_array)
{
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(LENGTH_CS, log, sizeof log);
    GLuint bufs[2] = { 0, 0 };
    GLfloat in[16];
    GLuint count = 0;

    CHECK_MSG(prog != 0, "SSBO .length() kernel did not build: %s", log);
    if (!prog)
        return;

    for (GLuint i = 0; i < 16; i++)
        in[i] = (GLfloat)(i + 1);

    glGenBuffers(2, bufs);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[0]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof in, in, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufs[0]);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[1]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof count, &count, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, bufs[1]);

    CHECK(run_compute(prog, 1, 1, 1));
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[1]);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof count, &count);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_EQ_UINT(count, 16);

    glDeleteBuffers(2, bufs);
    glDeleteProgram(prog);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

/* ---------- 3. std430 offsets for vec3, mat4 and float ---------- */

/* GL 4.6 section 7.6.2.2: in std430 a vec3 has base alignment 16, so it
   occupies 12 bytes but the following mat4 is aligned to 16 and starts at
   offset 16; the mat4 is 64 bytes (column-major), so the float lands at
   offset 80. The shader reads each member at those offsets and folds them
   into one weighted sum, so a wrong offset shows up as a wrong checksum. */
static const char *LAYOUT_CS =
"#version 460 core\n"
"layout(local_size_x = 1) in;\n"
"layout(std430, binding = 0) buffer B { vec3 v; mat4 m; float f; };\n"
"layout(std430, binding = 1) buffer Sum { float s; };\n"
"void main() {\n"
"    float sum = v.x * 1.0 + v.y * 2.0 + v.z * 3.0;\n"
"    for (int c = 0; c < 4; c++)\n"
"        for (int r = 0; r < 4; r++)\n"
"            sum += m[c][r] * float(4 + c * 4 + r);\n"
"    sum += f * 1000.0;\n"
"    s = sum;\n"
"}\n";

GPU_TEST(ssbo, std430_vec3_mat4_float_offsets)
{
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(LAYOUT_CS, log, sizeof log);
    GLuint bufs[2] = { 0, 0 };
    GLfloat block[32];      /* 128 bytes; the struct needs 84 */
    GLfloat sum = 0.0f;
    GLfloat expected;

    CHECK_MSG(prog != 0, "std430 layout kernel did not build: %s", log);
    if (!prog)
        return;

    memset(block, 0, sizeof block);

    /* Write the members at the offsets the specification requires. The float
       array is indexed in units of one float (4 bytes). */
    block[0] = 1.0f; block[1] = 2.0f; block[2] = 3.0f;              /* v  @ 0  */
    for (int k = 0; k < 16; k++)                                    /* m  @ 16 */
        block[4 + k] = (GLfloat)(k + 1);                            /* 4 floats in */
    block[20] = 100.0f;                                             /* f  @ 80 */

    /* The same weighted sum, read from the specification-defined offsets. */
    expected = block[0] * 1.0f + block[1] * 2.0f + block[2] * 3.0f;
    for (int c = 0; c < 4; c++)
        for (int r = 0; r < 4; r++)
            expected += block[4 + c * 4 + r] * (GLfloat)(4 + c * 4 + r);
    expected += block[20] * 1000.0f;

    glGenBuffers(2, bufs);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[0]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof block, block, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufs[0]);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[1]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof sum, &sum, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, bufs[1]);

    CHECK(run_compute(prog, 1, 1, 1));
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[1]);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof sum, &sum);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_NEAR(sum, expected, 0.5);

    glDeleteBuffers(2, bufs);
    glDeleteProgram(prog);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

/* ---------- 4. atomics on an SSBO ---------- */

/* 64 invocations, one group, each adding one. A count short of 64 means the
   read-modify-write raced. */
static const char *ATOMIC_CS =
"#version 460 core\n"
"layout(local_size_x = 64) in;\n"
"layout(std430, binding = 0) buffer C { uint counter; };\n"
"void main() { atomicAdd(counter, 1u); }\n";

GPU_TEST(ssbo, atomic_add_counts_every_invocation)
{
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(ATOMIC_CS, log, sizeof log);
    GLuint buf = 0;
    GLuint counter = 0;

    CHECK_MSG(prog != 0, "atomic SSBO kernel did not build: %s", log);
    if (!prog)
        return;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof counter, &counter, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);

    CHECK(run_compute(prog, 1, 1, 1));
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof counter, &counter);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_EQ_UINT(counter, 64);

    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// glBindBufferBase reports a start and size of 0, a range has to start on
// the target's alignment, and a shader's name is the wrong kind of object.
GPU_TEST(ssbo, binding_queries_and_errors_follow_the_spec)
{
    GLuint buf, sh;
    GLint64 size = -1;
    GLint align = 0;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 1024, NULL, GL_DYNAMIC_DRAW);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glGetInteger64i_v(GL_SHADER_STORAGE_BUFFER_SIZE, 0, &size);
    CHECK_EQ_INT((GLint)size, 0);

    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &align);
    if (align > 1)
    {
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, buf, align / 2, 16);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    }

    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, buf, align, 16);
    glGetInteger64i_v(GL_SHADER_STORAGE_BUFFER_SIZE, 0, &size);
    CHECK_EQ_INT((GLint)size, 16);

    sh = glCreateShader(GL_VERTEX_SHADER);
    glShaderStorageBlockBinding(sh, 0, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDeleteShader(sh);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
    glDeleteBuffers(1, &buf);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// offset and align need a std140 or std430 block. One with no layout is
// shared, so the shader must not compile; with std430 it does.
GPU_TEST(ssbo, a_shared_block_cannot_place_members)
{
    static const char *shared_cs =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(binding = 0) buffer B { layout(offset = 16) vec4 b; layout(align = 64) vec4 a; } blk;\n"
        "void main() { blk.a = blk.b; }\n";
    static const char *std430_cs =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer B { layout(offset = 16) vec4 b; layout(align = 64) vec4 a; } blk;\n"
        "void main() { blk.a = blk.b; }\n";
    GLuint sh = glCreateShader(GL_COMPUTE_SHADER);
    GLint ok = 1;

    glShaderSource(sh, 1, &shared_cs, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_FALSE);

    glShaderSource(sh, 1, &std430_cs, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_TRUE);

    glDeleteShader(sh);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// The generic binding queries name the buffer last bound to the target. They
// read a value set once at startup and always said 0.
GPU_TEST(ssbo, generic_binding_queries_follow_the_binds)
{
    GLuint b[2];
    GLint v = -1;

    glGenBuffers(2, b);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, b[0]);
    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_BINDING, &v);
    CHECK_EQ_INT(v, (GLint)b[0]);
    glBindBuffer(GL_UNIFORM_BUFFER, b[1]);
    glGetIntegerv(GL_UNIFORM_BUFFER_BINDING, &v);
    CHECK_EQ_INT(v, (GLint)b[1]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    glBindBuffer(GL_UNIFORM_BUFFER, 0);
    glDeleteBuffers(2, b);
}

// Deleting a buffer clears its indexed bindings whole, so START and SIZE read
// 0 again; the range stayed behind. Unbinding still checks the alignment.
GPU_TEST(ssbo, deleting_a_bound_range_clears_it)
{
    GLuint b;
    GLint64 v = -1;
    GLint align = 0;

    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &align);
    glGenBuffers(1, &b);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 1024, NULL, GL_STATIC_DRAW);
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, b, 256, 128);
    glDeleteBuffers(1, &b);

    glGetInteger64i_v(GL_SHADER_STORAGE_BUFFER_START, 0, &v);
    CHECK_EQ_INT((int)v, 0);
    glGetInteger64i_v(GL_SHADER_STORAGE_BUFFER_SIZE, 0, &v);
    CHECK_EQ_INT((int)v, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    if (align > 1)
    {
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, 0, align - 1, 0);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    }
}

// A range may be bound on a buffer that has no storage yet, as BindBufferBase
// allows; it raised INVALID_VALUE and left the generic binding alone.
GPU_TEST(ssbo, a_range_binds_before_storage)
{
    GLuint b;
    GLint v = -1;

    glGenBuffers(1, &b);
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 1, b, 256, 512);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_BINDING, &v);
    CHECK_EQ_INT(v, (GLint)b);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, 0);
    glDeleteBuffers(1, &b);
}

// The shader storage block spellings from the CTS's basic-syntax case: each
// one reads three positions out of a buffer to cover the target
GPU_TEST(ssbo, every_basic_syntax_draws)
{
    static const char *VS[] = {
        "#version 430 core\nlayout(std430) buffer Buffer {\n  vec4 position[3];\n} g_input_buffer;\nvoid main() {\n  gl_Position = g_input_buffer.position[gl_VertexID];\n}\n",
        "#version 430 core\ncoherent buffer Buffer {\n  buffer vec4 position0;\n  coherent vec4 position1;\n  restrict readonly vec4 position2;\n} g_input_buffer;\nvoid main() {\n  if (gl_VertexID == 0) gl_Position = g_input_buffer.position0;\n  if (gl_VertexID == 1) gl_Position = g_input_buffer.position1;\n  if (gl_VertexID == 2) gl_Position = g_input_buffer.position2;\n}\n",
        "#version 430 core\nlayout(std140, binding = 0) readonly buffer Buffer {\n  readonly vec4 position[];\n};\nvoid main() {\n  gl_Position = position[gl_VertexID];\n}\n",
        "#version 430 core\nlayout(std430, column_major, std140, std430, row_major, packed, shared) buffer;\nlayout(std430) buffer;\ncoherent restrict volatile buffer Buffer {\n  restrict coherent vec4 position[];\n} g_buffer;\nvoid main() {\n  gl_Position = g_buffer.position[gl_VertexID];\n}\n",
        "#version 430 core\nbuffer Buffer {\n  vec4 position[3];\n} g_buffer[1];\nvoid main() {\n  gl_Position = g_buffer[0].position[gl_VertexID];\n}\n",
        "#version 430 core\nlayout(shared) coherent buffer Buffer {\n  restrict volatile vec4 position0;\n  buffer readonly vec4 position1;\n  vec4 position2;\n} g_buffer[1];\nvoid main() {\n  if (gl_VertexID == 0) gl_Position = g_buffer[0].position0;\n  else if (gl_VertexID == 1) gl_Position = g_buffer[0].position1;\n  else if (gl_VertexID == 2) gl_Position = g_buffer[0].position2;\n}\n",
        "#version 430 core\nlayout(packed) coherent buffer Buffer {\n  vec4 position01[];\n  vec4 position2;\n} g_buffer;\nvoid main() {\n  if (gl_VertexID == 0) gl_Position = g_buffer.position01[0];\n  else if (gl_VertexID == 1) gl_Position = g_buffer.position01[1];\n  else if (gl_VertexID == 2) gl_Position = g_buffer.position2;\n}\n",
        "#version 430 core\nlayout(std430) coherent buffer Buffer {\n  coherent vec4 position01[];\n  vec4 position2[];\n} g_buffer;\nvoid main() {\n  switch (gl_VertexID) {\n    case 0: gl_Position = g_buffer.position01[0]; break;\n    case 1: gl_Position = g_buffer.position01[1]; break;\n    case 2: gl_Position = g_buffer.position2[gl_VertexID - 2]; break;\n  }\n}\n",
    };
    static const char *FS =
        "#version 430 core\n"
        "layout(location = 0) out vec4 o_color;\n"
        "void main() { o_color = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    static const float data[12] = { -1, -1, 0, 1,  3, -1, 0, 1,  -1, 3, 0, 1 };
    MGLTestTarget t;
    GLuint buf, vao;
    char log[1024];

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) { CHECK(0); return; }

    glGenBuffers(1, &buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof data, data, GL_STATIC_DRAW);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    for (int i = 0; i < (int)(sizeof VS / sizeof VS[0]); i++)
    {
        GLuint p = mgl_build_program(VS[i], FS, log, sizeof log);
        unsigned char *px, c[4] = { 0 };

        CHECK_MSG(p != 0, "variant %d did not build: %s", i, log);
        if (!p) continue;

        glUseProgram(p);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        px = mgl_read_rgba8(&t);
        mgl_pixel_at(px, &t, 4, 4, c);
        free(px);
        CHECK_MSG(c[1] == 255, "variant %d drew %d %d %d", i, c[0], c[1], c[2]);
        glUseProgram(0);
        glDeleteProgram(p);
    }

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &buf);
    mgl_target_destroy(&t);
}

GPU_TEST(ssbo, block_size_limits_read_as_positive_ints)
{
    GLint ubo = 0, ssbo = 0, bindings = 0;
    GLuint buf = 0;

    glGetIntegerv(GL_MAX_UNIFORM_BLOCK_SIZE, &ubo);
    glGetIntegerv(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &ssbo);
    glGetIntegerv(GL_MAX_UNIFORM_BUFFER_BINDINGS, &bindings);
    CHECK_MSG(ubo >= 16384, "GL_MAX_UNIFORM_BLOCK_SIZE %d", ubo);
    CHECK_MSG(ssbo >= 134217728, "GL_MAX_SHADER_STORAGE_BLOCK_SIZE %d", ssbo);
    if (ubo <= 0 || bindings <= 0) return;

    // what CTS multi_bind allocates per binding
    glGenBuffers(1, &buf);
    glBindBuffer(GL_UNIFORM_BUFFER, buf);
    glBufferData(GL_UNIFORM_BUFFER, ubo / bindings, NULL, GL_STATIC_DRAW);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteBuffers(1, &buf);
}

// Matrices in a coherent buffer, as in the CTS advanced-matrix case
static const char *COHERENT_MAT_CS =
"#version 460 core\n"
"layout(local_size_x = 1) in;\n"
"layout(std430, binding = 0) coherent buffer B { mat3x4 t[2]; mat4x3 c; vec4 r; };\n"
"void main() {\n"
"    c[1] = vec3(7.0, 8.0, 9.0);\n"
"    r = vec4(transpose(t[1]) * vec4(1.0, 0.0, 0.0, 0.0), c[1].y);\n"
"}\n";

GPU_TEST(ssbo, coherent_matrices_index_and_transpose)
{
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(COHERENT_MAT_CS, log, sizeof log);
    GLuint buf = 0;
    GLfloat data[44] = { 0 };   /* t @ 0 (24 floats), c @ 24 (16), r @ 40 */

    CHECK_MSG(prog != 0, "coherent matrix kernel did not build: %s", log);
    if (!prog)
        return;

    for (int k = 0; k < 12; k++)
        data[12 + k] = (GLfloat)(k + 1);     /* t[1], three columns of four */

    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof data, data, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);

    CHECK(run_compute(prog, 1, 1, 1));
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof data, data);

    /* the first row of t[1] is element 0 of each column */
    CHECK_NEAR(data[40], 1.0, 0.001);
    CHECK_NEAR(data[41], 5.0, 0.001);
    CHECK_NEAR(data[42], 9.0, 0.001);
    CHECK_NEAR(data[43], 8.0, 0.001);
    CHECK_NEAR(data[28], 7.0, 0.001);

    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// one quad per draw, each read from a different buffer or range
GPU_TEST(ssbo, switching_buffers_between_draws)
{
    static const char *VS =
        "#version 430 core\n"
        "struct V { vec2 p; vec3 c; };\n"
        "layout(binding = 0, std430) buffer In { V v[]; };\n"
        "out vec3 col;\n"
        "void main() { gl_Position = vec4(v[gl_VertexID].p, 0, 1); col = v[gl_VertexID].c; }\n";
    static const char *FS =
        "#version 430 core\n"
        "in vec3 col;\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() { o = vec4(col, 1); }\n";
    static const float off[4][2] = { { -0.5f, -0.5f }, { 0.5f, -0.5f }, { -0.5f, 0.5f }, { 0.5f, 0.5f } };
    static const float col[4][3] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 }, { 1, 1, 0 } };
    MGLTestTarget t;
    GLuint bufs[5], vao;
    char log[1024];

    if (!mgl_target_create(&t, 16, 16, GL_RGBA8, 0)) { CHECK(0); return; }

    GLuint p = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(p != 0, "did not build: %s", log);
    if (!p) { mgl_target_destroy(&t); return; }

    glGenBuffers(5, bufs);
    for (int q = 0; q < 4; q++)
    {
        float d[32] = { 0 };

        for (int k = 0; k < 4; k++)
        {
            d[k * 8 + 0] = off[q][0] + ((k & 1) ? 0.4f : -0.4f);
            d[k * 8 + 1] = off[q][1] + ((k & 2) ? 0.4f : -0.4f);
            memcpy(&d[k * 8 + 4], col[q], sizeof col[q]);
        }

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[q]);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof d, d, GL_STATIC_DRAW);
    }

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[4]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 4 * 32 * sizeof(float), NULL, GL_STATIC_DRAW);
    for (int q = 0; q < 4; q++)
    {
        glBindBuffer(GL_COPY_READ_BUFFER, bufs[q]);
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_SHADER_STORAGE_BUFFER, 0, q * 32 * sizeof(float), 32 * sizeof(float));
    }

    {
        float all[128] = { 0 };

        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof all, all);
        for (int q = 0; q < 4; q++)
            CHECK_MSG(all[q * 32 + 4] == col[q][0] && all[q * 32 + 5] == col[q][1],
                      "copy %d landed as %g %g", q, all[q * 32 + 4], all[q * 32 + 5]);
    }

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(p);

    for (int pass = 0; pass < 2; pass++)
    {
        glClear(GL_COLOR_BUFFER_BIT);

        for (int q = 0; q < 4; q++)
        {
            if (pass == 0)
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufs[q]);
            else
                glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, bufs[4], q * 32 * sizeof(float), 32 * sizeof(float));
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        }

        unsigned char *px = mgl_read_rgba8(&t);

        for (int q = 0; q < 4; q++)
        {
            unsigned char c[4] = { 0 };
            int x = off[q][0] < 0 ? 4 : 12, y = off[q][1] < 0 ? 4 : 12;

            mgl_pixel_at(px, &t, x, y, c);
            CHECK_MSG(c[0] == col[q][0] * 255 && c[1] == col[q][1] * 255 && c[2] == col[q][2] * 255,
                      "pass %d quad %d drew %d %d %d", pass, q, c[0], c[1], c[2]);
        }

        free(px);
    }

    glUseProgram(0);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(5, bufs);
    mgl_target_destroy(&t);
}

// Engines number storage blocks past 32; NVIDIA allows 96.
GPU_TEST(ssbo, high_binding_numbers_reach_the_shader)
{
    static const char *cs =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 2) buffer A { uint a; };\n"
        "layout(std430, binding = 40) buffer B { uint b; };\n"
        "layout(std430, binding = 95) buffer C { uint c; };\n"
        "void main() { c = a + b; }\n";
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(cs, log, sizeof log);
    GLuint bufs[3], vals[3] = { 5, 7, 0 };
    GLint max = 0;

    glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &max);
    CHECK(max >= 96);
    CHECK_MSG(prog != 0, "kernel did not build: %s", log);
    if (!prog)
        return;

    glGenBuffers(3, bufs);
    for (int i = 0; i < 3; i++)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[i]);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(GLuint), &vals[i], GL_DYNAMIC_DRAW);
    }
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, bufs[0]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 40, bufs[1]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 95, bufs[2]);

    CHECK(run_compute(prog, 1, 1, 1));
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[2]);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint), &vals[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_UINT(vals[2], 12);

    glDeleteBuffers(3, bufs);
    glDeleteProgram(prog);
}

/* An ivec3 followed by two ints packs the ivec3 down in Metal, but std430
   still steps the array 32 bytes per element. */
static const char *PACKED_STRUCT_CS =
"#version 460 core\n"
"layout(local_size_x = 1) in;\n"
"struct S { ivec3 v; int a; int b; };\n"
"layout(std430, binding = 0) buffer In  { S s[]; };\n"
"layout(std430, binding = 1) buffer Out { int got[]; };\n"
"void main() {\n"
"    uint i = gl_WorkGroupID.x;\n"
"    got[i] = s[i].v.z + s[i].b;\n"
"}\n";

GPU_TEST(ssbo, struct_array_keeps_std430_stride_after_packing)
{
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(PACKED_STRUCT_CS, log, sizeof log);
    GLuint bufs[2] = { 0, 0 };
    GLint in[4 * 8] = { 0 }, zero[4] = { 0 }, got[4] = { 0 };

    CHECK_MSG(prog != 0, "kernel did not build: %s", log);
    if (!prog)
        return;

    /* element i: v.z at word 2, b at word 4 */
    for (int i = 0; i < 4; i++)
    {
        in[i * 8 + 2] = 10 * (i + 1);
        in[i * 8 + 4] = i + 1;
    }

    glGenBuffers(2, bufs);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[0]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof in, in, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufs[0]);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[1]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof zero, zero, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, bufs[1]);

    CHECK(run_compute(prog, 4, 1, 1));

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[1]);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);
    for (int i = 0; i < 4; i++)
        CHECK_EQ_INT(got[i], 11 * (i + 1));

    glDeleteBuffers(2, bufs);
    glDeleteProgram(prog);
}

/* std140 steps each bool of an array of arrays 16 bytes apart */
static const char *BOOL_AOA_CS =
"#version 460 core\n"
"layout(local_size_x = 1) in;\n"
"layout(std140, binding = 0) buffer B { mat3 a; bool b[1][8]; };\n"
"layout(std430, binding = 1) buffer Out { uint got[8]; };\n"
"void main() {\n"
"    for (int i = 0; i < 8; i++) got[i] = b[0][i] ? 1u : 0u;\n"
"}\n";

GPU_TEST(ssbo, std140_bool_array_of_arrays_reads_each_element)
{
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(BOOL_AOA_CS, log, sizeof log);
    GLuint bufs[2] = { 0, 0 };
    GLuint in[48 + 32] = { 0 }, got[8] = { 0 };

    CHECK_MSG(prog != 0, "kernel did not build: %s", log);
    if (!prog)
        return;

    /* mat3 takes 48 bytes; b[0][i] sits at 48 + 16 i */
    for (int i = 0; i < 8; i++)
        in[12 + 4 * i] = (GLuint)(i & 1);

    glGenBuffers(2, bufs);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[0]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof in, in, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bufs[0]);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[1]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof got, got, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, bufs[1]);

    CHECK(run_compute(prog, 1, 1, 1));

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[1]);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);
    for (int i = 0; i < 8; i++)
        CHECK_EQ_UINT(got[i], (GLuint)(i & 1));

    glDeleteBuffers(2, bufs);
    glDeleteProgram(prog);
}

/* the inner array of "a[1][1]" has one element; only an outermost array can be unsized */
GPU_TEST(ssbo, size_one_inner_array_is_not_unsized)
{
    static const char *CS =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer B { bvec3 a[1][1]; uint d[]; };\n"
        "void main() { a[0][0] = bvec3(true); d[0] = 1u; }\n";
    char log[1024] = "";
    GLuint prog = mgl_build_compute_program(CS, log, sizeof log);
    const GLenum prop = GL_ARRAY_SIZE;
    GLint size = -1;

    CHECK_MSG(prog != 0, "%s", log);
    if (!prog)
        return;

    glGetProgramResourceiv(prog, GL_BUFFER_VARIABLE,
                           glGetProgramResourceIndex(prog, GL_BUFFER_VARIABLE, "a[0][0]"), 1, &prop, 1, NULL, &size);
    CHECK_EQ_INT(size, 1);
    glGetProgramResourceiv(prog, GL_BUFFER_VARIABLE,
                           glGetProgramResourceIndex(prog, GL_BUFFER_VARIABLE, "d[0]"), 1, &prop, 1, NULL, &size);
    CHECK_EQ_INT(size, 0);
    glDeleteProgram(prog);
}

/* ---------- streamed writes beside storage ranges ---------- */

// Storage blocks count as GPU writes, since whether a shader writes one is
// not known: a CPU read of their bytes waits for the work, a read or write
// of the bytes beside them does not.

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

static const char *BUSY_FS_SSBO =
    "#version 460 core\n"
    "layout(std430, binding = 0) readonly buffer B { vec4 colour; };\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = colour; }\n";

static const char *BUSY_CS_WRITE4 =
    "#version 460 core\n"
    "layout(local_size_x = 1) in;\n"
    "layout(std430, binding = 0) buffer B { uint v[4]; };\n"
    "void main() { for (uint i = 0u; i < 4u; i++) v[i] = 0x44332211u + i * 0x01010101u; }\n";

// BUSY_CS_WRITE4 after a long loop. The dispatch is the work that writes the
// bytes, so it is the one that must be slow for a read or write that does not
// wait to see them unwritten; one thread, so it stays far below the time
// after which macOS stops GPU work that blocks the display.
static const char *SLOW_CS_WRITE4 =
    "#version 460 core\n"
    "layout(local_size_x = 1) in;\n"
    "layout(std430, binding = 0) buffer B { uint v[4]; };\n"
    "void main() {\n"
    "    float a = float(v[0] & 255u) * 0.001;\n"
    "    for (int i = 0; i < 65536; i++)\n"
    "        a = fract(sin(a * 1.37 + float(i)) * 43758.5);\n"
    "    uint k = a > 2.0 ? 1u : 0u;\n"
    "    for (uint i = 0u; i < 4u; i++) v[i] = 0x44332211u + i * 0x01010101u + k;\n"
    "}\n";

#define SSBO_IS(c, r, g, b) ((c)[0] / 128 == (r) && (c)[1] / 128 == (g) && (c)[2] / 128 == (b))

// a storage offset that is a multiple of the binding alignment
static GLintptr storageOffset(void)
{
    GLint align = 16;

    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &align);
    if (align < 16)
        align = 16;
    return ((4096 + align - 1) / align) * align;
}

// a 1 MiB storage buffer, a draw target, and a quad to prime the tracking with
typedef struct {
    MGLTestTarget t;
    GLuint vao, vbo, buf, draw;
} BusySetup;

static int busySetup(BusySetup *b, const char *fs)
{
    char log[1024];

    memset(b, 0, sizeof *b);
    if (!mgl_target_create(&b->t, SW, SH, GL_RGBA8, 0))
        return 0;
    b->draw = mgl_build_program(BUSY_VS, fs, log, sizeof log);
    CHECK_MSG(b->draw, "%s", log);
    b->vao = mgl_fullscreen_quad(&b->vbo);
    glGenBuffers(1, &b->buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b->buf);
    glBufferStorage(GL_SHADER_STORAGE_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    mgl_target_bind(&b->t);
    glBindVertexArray(b->vao);
    glUseProgram(b->draw);
    return b->draw != 0;
}

static void busyTeardown(BusySetup *b)
{
    glDeleteProgram(b->draw);
    glDeleteBuffers(1, &b->buf);
    glDeleteVertexArrays(1, &b->vao);
    glDeleteBuffers(1, &b->vbo);
    mgl_target_destroy(&b->t);
}

GPU_TEST(ssbo, a_storage_range_a_draw_still_reads_is_written_after_it)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 0 }, one = 1.0f;
    static const float junk[4] = { 0.25f, 0.5f, 0.75f, 1.0f };
    BusySetup b;
    GLintptr R = storageOffset();
    unsigned char c[4];
    float back[4];

    if (!busySetup(&b, BUSY_FS_SSBO)) SKIP("no target");
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, R, sizeof red, red);
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, b.buf, R, 16);
    primeTracking(GL_SHADER_STORAGE_BUFFER);

    GLuint waits = busyStat(MGL_STAT_GPU_WAITS);

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    BUSY_WRITE(GL_SHADER_STORAGE_BUFFER, R, 16, green, 1, 0);
    BUSY_WRITE(GL_SHADER_STORAGE_BUFFER, R + 16, 16, junk, 0, 1);
    BUSY_WRITE(GL_SHADER_STORAGE_BUFFER, R - 16, 16, junk, 0, 1);
    BUSY_WRITE(GL_SHADER_STORAGE_BUFFER, R + 12, 4, &one, 1, 0);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);

    glViewport(SW / 2, 0, SW / 2, SH);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // the storage range is a pending GPU write; the bytes after it are not
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, R + 16, sizeof back, back);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);
    CHECK(memcmp(back, junk, sizeof back) == 0);

    busyPixel(&b.t, SW / 4, SH / 2, c);
    CHECK_MSG(SSBO_IS(c, 1, 0, 0), "first draw gave %d,%d,%d, want red", c[0], c[1], c[2]);
    busyPixel(&b.t, 3 * SW / 4, SH / 2, c);
    CHECK_MSG(SSBO_IS(c, 0, 1, 0) && c[3] > 250, "second draw gave %d,%d,%d,%d, want green", c[0], c[1], c[2], c[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    busyTeardown(&b);
}

GPU_TEST(ssbo, a_read_of_bytes_a_dispatch_writes_waits_for_it)
{
    unsigned char old[32];
    GLuint got[4], want[4];
    unsigned char after[16];
    char log[2048] = "";
    BusySetup b;
    GLintptr R = storageOffset();
    GLuint cs;

    if (!busySetup(&b, BUSY_FS_SSBO)) SKIP("no target");
    cs = mgl_build_compute_program(SLOW_CS_WRITE4, log, sizeof log);
    CHECK_MSG(cs, "%s", log);
    for (int i = 0; i < 32; i++)
        old[i] = (unsigned char)(0xA0 + i);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, R, sizeof old, old);
    // read by the priming draw, so the buffer has its Metal storage
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, b.buf, R, 16);
    primeTracking(GL_SHADER_STORAGE_BUFFER);

    glUseProgram(cs);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    GLuint waits = busyStat(MGL_STAT_GPU_WAITS);

    // the bytes after the dispatch's range: no wait, the old bytes
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, R + 16, sizeof after, after);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);
    CHECK(memcmp(after, old + 16, sizeof after) == 0);

    // the dispatch's bytes: sends it, waits, and reads what it wrote
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, R, sizeof got, got);
    // a bound: the wait counts only if the GPU is still running the dispatch
    // when the read looks, so the bytes below are what show that it waited:
    // the dispatch is slow, so a read that does not wait sees the old bytes
    CHECK_MSG(busyStat(MGL_STAT_GPU_WAITS) - waits <= 1, "the read waited %u times, want at most 1",
              busyStat(MGL_STAT_GPU_WAITS) - waits);
    for (int i = 0; i < 4; i++)
        want[i] = 0x44332211u + (GLuint)i * 0x01010101u;
    CHECK_MSG(memcmp(got, want, sizeof got) == 0, "read %08x %08x %08x %08x", got[0], got[1], got[2], got[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(cs);
    busyTeardown(&b);
}

GPU_TEST(ssbo, an_unaligned_write_next_to_a_dispatch_write_waits)
{
    static const unsigned char mine[2] = { 0xC1, 0xC2 };
    unsigned char back[4];
    char log[2048] = "";
    BusySetup b;
    GLintptr R = storageOffset();
    GLuint cs;

    if (!busySetup(&b, BUSY_FS_SSBO)) SKIP("no target");
    cs = mgl_build_compute_program(SLOW_CS_WRITE4, log, sizeof log);
    CHECK_MSG(cs, "%s", log);
    // read by the priming draw, so the buffer has its Metal storage
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, b.buf, R, 16);
    primeTracking(GL_SHADER_STORAGE_BUFFER);

    glUseProgram(cs);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    // its word's other bytes are the dispatch's, not yet known to the CPU
    GLuint waits = busyStat(MGL_STAT_GPU_WAITS);

    glBufferSubData(GL_SHADER_STORAGE_BUFFER, R + 1, sizeof mine, mine);
    // a bound: the wait counts only if the GPU is still running the dispatch
    // when the write looks; the word read back below is what shows it waited:
    // the dispatch is slow, so a write that does not wait takes the word's
    // other bytes before the dispatch has written them
    CHECK_MSG(busyStat(MGL_STAT_GPU_WAITS) - waits <= 1, "the write waited %u times, want at most 1",
              busyStat(MGL_STAT_GPU_WAITS) - waits);

    glFinish();
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, R, sizeof back, back);
    CHECK_MSG(back[0] == 0x11 && back[1] == 0xC1 && back[2] == 0xC2 && back[3] == 0x44,
              "word reads %02x %02x %02x %02x, want 11 c1 c2 44", back[0], back[1], back[2], back[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(cs);
    busyTeardown(&b);
}

// GPU writes recorded before the busy ranges began were not recorded, so a
// buffer the GPU may have written counts as written whole until then.
GPU_TEST(ssbo, a_read_of_bytes_written_before_tracking_began_waits)
{
    static const unsigned char junk[16] = { 0 };
    unsigned char old[16];
    GLuint got[4], want[4];
    char log[2048] = "";
    BusySetup b;
    GLintptr R = storageOffset();
    GLuint cs;

    if (!busySetup(&b, BUSY_FS_SSBO)) SKIP("no target");
    cs = mgl_build_compute_program(BUSY_CS_WRITE4, log, sizeof log);
    CHECK_MSG(cs, "%s", log);
    memset(old, 0xEE, sizeof old);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, R, sizeof old, old);
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, b.buf, R, 16);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();

    glUseProgram(cs);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    // starts the busy ranges while the dispatch is pending
    GLuint staged = busyStat(MGL_STAT_STAGED_BUFFER_WRITES);

    glBufferSubData(GL_SHADER_STORAGE_BUFFER, (1 << 20) - 16, sizeof junk, junk);
    CHECK_EQ_UINT(busyStat(MGL_STAT_STAGED_BUFFER_WRITES) - staged, 1);

    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, R, sizeof got, got);
    for (int i = 0; i < 4; i++)
        want[i] = 0x44332211u + (GLuint)i * 0x01010101u;
    CHECK_MSG(memcmp(got, want, sizeof got) == 0, "read %08x %08x %08x %08x", got[0], got[1], got[2], got[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(cs);
    busyTeardown(&b);
}

// Shader writes other than storage ranges are recorded too: a read of the
// bytes a pending dispatch or draw writes through an atomic counter, an
// image unit or transform feedback waits for it and sees what it wrote.
// Each lands well away from the storage range bound at R, so only its own
// record can cover it.
static void dispatchThenRead(BusySetup *b, GLuint cs, GLintptr at, GLuint want, const char *what)
{
    GLuint got = 0, waits;

    glUseProgram(cs);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    waits = busyStat(MGL_STAT_GPU_WAITS);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, at, sizeof got, &got);
    // a bound: the wait counts only if the GPU is still running the dispatch
    // when the read looks, so the value read is what shows that it waited
    CHECK_MSG(busyStat(MGL_STAT_GPU_WAITS) - waits <= 1, "%s: the read waited %u times, want at most 1", what,
              busyStat(MGL_STAT_GPU_WAITS) - waits);
    CHECK_MSG(got == want, "%s: read %08x, want %08x", what, got, want);
    (void)b;
}

GPU_TEST(ssbo, reads_of_bytes_an_atomic_counter_or_image_unit_writes_wait)
{
    static const char *CS_ATOMIC =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(binding = 0, offset = 0) uniform atomic_uint c;\n"
        "void main() { atomicCounterIncrement(c); }\n";
    static const char *CS_IMAGE =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(binding = 0, r32ui) writeonly uniform uimageBuffer img;\n"
        "void main() { imageStore(img, 0, uvec4(0xABCD1234u)); }\n";
    char log[2048] = "";
    BusySetup b;
    GLintptr R = storageOffset(), A = R + 1024, I = R + 4096;
    GLuint ca, ci, tex, five = 5, zero = 0;
    GLint tbo_align = 16;

    if (!busySetup(&b, BUSY_FS_SSBO)) SKIP("no target");
    ca = mgl_build_compute_program(CS_ATOMIC, log, sizeof log);
    CHECK_MSG(ca, "%s", log);
    ci = mgl_build_compute_program(CS_IMAGE, log, sizeof log);
    CHECK_MSG(ci, "%s", log);
    glGetIntegerv(GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT, &tbo_align);
    CHECK(I % tbo_align == 0);

    glBufferSubData(GL_SHADER_STORAGE_BUFFER, A, sizeof five, &five);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, I, sizeof zero, &zero);
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, b.buf, R, 16);
    glBindBufferRange(GL_ATOMIC_COUNTER_BUFFER, 0, b.buf, A, 4);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBufferRange(GL_TEXTURE_BUFFER, GL_R32UI, b.buf, I, 16);
    glBindTexture(GL_TEXTURE_BUFFER, 0);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);
    primeTracking(GL_SHADER_STORAGE_BUFFER);

    dispatchThenRead(&b, ca, A, 6, "atomic counter");
    dispatchThenRead(&b, ci, I, 0xABCD1234u, "image unit");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);
    glDeleteTextures(1, &tex);
    glDeleteProgram(ca);
    glDeleteProgram(ci);
    busyTeardown(&b);
}

GPU_TEST(ssbo, a_read_of_bytes_transform_feedback_writes_waits)
{
    static const char *VS_TF =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "out vec4 rec;\n"
        "void main() { rec = vec4(float(gl_VertexID) + 1.0); gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *const varyings[1] = { "rec" };
    char log[2048] = "";
    BusySetup b;
    GLintptr R = storageOffset(), T = R + 2048;
    GLuint vs, fs, tf, waits;
    GLint ok = 0;
    float got[4];

    if (!busySetup(&b, BUSY_FS_SSBO)) SKIP("no target");
    vs = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vs, 1, &VS_TF, NULL);
    glCompileShader(vs);
    fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fs, 1, &BUSY_FS_SSBO, NULL);
    glCompileShader(fs);
    tf = glCreateProgram();
    glAttachShader(tf, vs);
    glAttachShader(tf, fs);
    glTransformFeedbackVaryings(tf, 1, varyings, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(tf);
    glGetProgramiv(tf, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(tf, sizeof log, NULL, log);
    CHECK_MSG(ok, "%s", log);

    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, b.buf, R, 16);
    primeTracking(GL_SHADER_STORAGE_BUFFER);

    glUseProgram(tf);
    glBindBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b.buf, T, 6 * 16);
    glBeginTransformFeedback(GL_TRIANGLES);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glEndTransformFeedback();

    waits = busyStat(MGL_STAT_GPU_WAITS);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, T + 16, sizeof got, got);
    // a bound: the wait counts only if the GPU is still running the draw when
    // the read looks, so the vertex read below is what shows that it waited
    CHECK_MSG(busyStat(MGL_STAT_GPU_WAITS) - waits <= 1, "the read waited %u times, want at most 1",
              busyStat(MGL_STAT_GPU_WAITS) - waits);
    CHECK_MSG(got[0] == 2.0f && got[3] == 2.0f, "vertex 1 recorded %g %g, want 2 2", got[0], got[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0);
    glDeleteProgram(tf);
    glDeleteShader(vs);
    glDeleteShader(fs);
    busyTeardown(&b);
}

// The command of an indirect dispatch is read when the dispatch runs: a
// write into it before then is ordered after the dispatch.
GPU_TEST(ssbo, a_dispatch_command_is_written_after_the_dispatch_reads_it)
{
    static const char *CS_COUNT =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer B { uint n; };\n"
        "void main() { atomicAdd(n, 1u); }\n";
    static const GLuint one[3] = { 1, 1, 1 }, four[3] = { 4, 1, 1 }, zero[4] = { 0 };
    char log[2048] = "";
    BusySetup b;
    GLintptr R = storageOffset(), D = R + 1024;
    GLuint cs, n = 0;

    if (!busySetup(&b, BUSY_FS_SSBO)) SKIP("no target");
    cs = mgl_build_compute_program(CS_COUNT, log, sizeof log);
    CHECK_MSG(cs, "%s", log);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, R, sizeof zero, zero);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, D, sizeof one, one);
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, b.buf, R, 16);
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, b.buf);
    primeTracking(GL_SHADER_STORAGE_BUFFER);

    glUseProgram(cs);
    glDispatchComputeIndirect(D);
    BUSY_WRITE(GL_DISPATCH_INDIRECT_BUFFER, D, sizeof four, four, 1, 0);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, R, sizeof n, &n);
    CHECK_MSG(n == 1, "the dispatch ran %u groups, want 1", n);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
    glDeleteProgram(cs);
    busyTeardown(&b);
}

// glBufferData(NULL) on a buffer that stays bound as storage gives it a new
// data store, but the dispatches after it still write that store: a read
// after the barrier sees what each one wrote (§7.13.2).
GPU_TEST(ssbo, a_read_after_an_orphan_of_a_bound_buffer_sees_the_dispatch)
{
    static const char *CS_FILL =
        "#version 460 core\n"
        "layout(local_size_x = 64) in;\n"
        "layout(std430, binding = 0) buffer B { uint v[]; };\n"
        "uniform uint frame;\n"
        "void main() { v[gl_GlobalInvocationID.x] = frame * 1000u + gl_GlobalInvocationID.x; }\n";
    enum { N = 256 };
    char log[2048] = "";
    GLuint cs = mgl_build_compute_program(CS_FILL, log, sizeof log), buf = 0;
    GLuint got[N];
    GLint loc;

    CHECK_MSG(cs, "%s", log);
    if (!cs)
        return;
    loc = glGetUniformLocation(cs, "frame");

    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glUseProgram(cs);
    for (GLuint frame = 1; frame <= 4; frame++)
    {
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof got, NULL, GL_DYNAMIC_READ);
        glUniform1ui(loc, frame);
        glDispatchCompute(N / 64, 1, 1);
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        memset(got, 0, sizeof got);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);
        CHECK_MSG(got[0] == frame * 1000u && got[N - 1] == frame * 1000u + N - 1,
                  "frame %u read %u .. %u", frame, got[0], got[N - 1]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(cs);
}

// The block's binding changed between draws in one pass with nothing else
// changed: each draw reads the buffer at the binding point the block has then
// (§7.6.2 / §7.8: the binding is program state used by the next draw). Both
// buffers are drawn from, and their uploads consumed, before the switches, so
// no pending upload can make the binder run: the remap alone must. A
// storage buffer is always bound as a Metal buffer; both sizes are run anyway.
GPU_TEST(ssbo, a_block_binding_change_between_draws_reaches_the_next_draw)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(std430, binding = 0) buffer Colour { vec4 colour; };\n"
        "layout(location = 0) out vec4 o;\n"
        "void main() { o = colour; }\n";
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    static const GLsizeiptr sizes[2] = { 16, 65536 };
    // binding point of each column's draw: green, red, green
    static const GLuint col_binding[3] = { 1, 0, 1 };
    char log[1024];
    MGLTestTarget t;
    GLuint prog, vao, vbo, bufs[2], blk;
    unsigned char *px, c[4];

    if (!mgl_target_create(&t, 24, 16, GL_RGBA8, 0)) { CHECK(0); return; }
    prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    if (!prog) { mgl_target_destroy(&t); return; }
    blk = glGetProgramResourceIndex(prog, GL_SHADER_STORAGE_BLOCK, "Colour");
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(prog);

    // per size: all three draws in one pass, then with a glFlush before the last
    for (int run = 0; run < 4; run++)
    {
        GLsizeiptr size = sizes[run >> 1];
        int flush = run & 1;

        glGenBuffers(2, bufs);
        for (int i = 0; i < 2; i++)
        {
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, bufs[i]);
            glBufferData(GL_SHADER_STORAGE_BUFFER, size, NULL, GL_STATIC_DRAW);
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 16, i ? green : red);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, (GLuint)i, bufs[i]);
        }
        glClearColor(0, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);

        // read both buffers once, so neither has an upload left to send
        glViewport(0, 0, 24, 16);
        glShaderStorageBlockBinding(prog, blk, 0);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glShaderStorageBlockBinding(prog, blk, 1);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glFinish();

        for (int col = 0; col < 3; col++)
        {
            glShaderStorageBlockBinding(prog, blk, col_binding[col]);
            if (flush && col == 2)
                glFlush();
            glViewport(col * 8, 0, 8, 16);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        px = mgl_read_rgba8(&t);
        CHECK(px != NULL);
        for (int col = 0; px && col < 3; col++)
        {
            int want_green = col_binding[col] == 1;

            mgl_pixel_at(px, &t, col * 8 + 4, 8, c);
            CHECK_MSG(want_green ? (c[1] > 250 && c[0] < 5) : (c[0] > 250 && c[1] < 5),
                      "%ld bytes, flush %d: draw %d read %d,%d,%d, want %s (binding %u)",
                      (long)size, flush, col, c[0], c[1], c[2], want_green ? "green" : "red",
                      col_binding[col]);
        }
        free(px);

        for (int i = 0; i < 2; i++)
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, (GLuint)i, 0);
        glDeleteBuffers(2, bufs);
    }

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

/* glBufferSubData and glCopyBufferSubData into a storage buffer after a
   dispatch that wrote it, or a draw, a clear or a fence, with the encoder
   still open: they land after that work and leave the rest of it alone. */
GPU_TEST(ssbo, buffer_writes_after_work_left_open)
{
    int how = mgl_open_work_child("ssbo.buffer_writes_after_work_left_open");
    static const GLuint mark[4] = { 0xAAAAAAAAu, 0xAAAAAAABu, 0xAAAAAAACu, 0xAAAAAAADu };
    static const GLuint from[4] = { 100, 101, 102, 103 };
    MGLTestTarget t;
    GLuint got[16], src;
    GLint ssbo = 0;

    if (how < 0)
        return;

    CHECK(mgl_target_create(&t, 8, 8, GL_RGBA8, 0));
    glGenBuffers(1, &src);
    glBindBuffer(GL_COPY_READ_BUFFER, src);
    glBufferData(GL_COPY_READ_BUFFER, sizeof from, from, GL_STATIC_DRAW);
    mgl_drain_errors();

    mgl_leave_open((MGLOpenWork)how);
    glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, 7, &ssbo);
    CHECK(ssbo != 0);
    glBindBuffer(GL_COPY_WRITE_BUFFER, (GLuint)ssbo);
    glBufferSubData(GL_COPY_WRITE_BUFFER, 16, sizeof mark, mark);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, 0, 32, sizeof from);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    memset(got, 0xEE, sizeof got);
    glGetBufferSubData(GL_COPY_WRITE_BUFFER, 0, sizeof got, got);
    for (GLuint i = 0; i < 16; i++)
    {
        GLuint want = i >= 4 && i < 8 ? mark[i - 4] : i >= 8 && i < 12 ? from[i - 8]
                    : how == MGL_OPEN_COMPUTE ? i + 1 : 0;

        CHECK_MSG(got[i] == want, "after %s, element %u is 0x%x, want 0x%x",
                  mgl_open_work_names[how], i, got[i], want);
    }

    glBindBuffer(GL_COPY_READ_BUFFER, 0);
    glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
    glDeleteBuffers(1, &src);
    mgl_target_destroy(&t);
}

/* ---------- a storage block with nothing (or too little) bound ---------- */

// GL 4.6 §7.8: a storage block whose binding point is empty, or too small,
// gives undefined results (§6.4), not an error, and the draw or dispatch still
// runs. The unsized array of an empty binding has length 0 here.
static const char *UNBOUND_SSBO_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 p;\n"
    "layout(std430, binding = 6) buffer Far { vec4 w[4096]; } far;\n"
    "void main() { gl_Position = vec4(p, 0.0, 1.0) + 0.0 * far.w[gl_VertexID & 4095]; }\n";
static const char *UNBOUND_SSBO_FS =
    "#version 460 core\n"
    "layout(std430, binding = 4) buffer Near { vec4 head; vec4 data[]; } near;\n"
    "out vec4 o;\n"
    "void main() {\n"
    "    if (gl_FragCoord.x < 0.0) near.data[0] = vec4(1.0);\n"
    "    o = vec4(0.0, near.data.length() == 0 ? 1.0 : 0.5, 0.0, 1.0) + 0.0 * near.head;\n"
    "}\n";

GPU_TEST(ssbo, a_draw_whose_storage_blocks_have_nothing_bound_still_draws)
{
    static const unsigned char green[4] = { 0, 255, 0, 255 };
    char log[2048] = "", why[512];
    GLuint prog = mgl_build_program(UNBOUND_SSBO_VS, UNBOUND_SSBO_FS, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, 0);
    CHECK_MSG(mgl_draw_three_ways(prog, green, why, sizeof why) == 0, "unbound blocks: %s", why);
    glDeleteProgram(prog);
}

GPU_TEST(ssbo, a_draw_whose_storage_blocks_have_too_small_buffers_still_draws)
{
    static const unsigned char green[4] = { 0, 255, 0, 255 };
    char log[2048] = "", why[512];
    GLuint prog = mgl_build_program(UNBOUND_SSBO_VS, UNBOUND_SSBO_FS, log, sizeof log);
    GLuint b[2];

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    // the fragment block gets exactly its head and no array; the vertex
    // block (64 KiB) gets 16 bytes at the end of a 128 KiB buffer
    glGenBuffers(2, b);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b[0]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 16, NULL, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b[1]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 128 * 1024, NULL, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, b[0]);
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 6, b[1], 128 * 1024 - 256, 16);
    CHECK_MSG(mgl_draw_three_ways(prog, green, why, sizeof why) == 0, "small buffers: %s", why);
    glDeleteBuffers(2, b);
    glDeleteProgram(prog);
}

// A block whose buffer ends before the block does (GL 4.6 6.4: reads past it
// are undefined, writes past it discarded) is drawn with a stand-in of the
// block's size holding the bytes there are; a write into those bytes still
// reaches the buffer. Run under Metal validation by
// framebuffer.framebuffer_paths_pass_metal_validation.
static const char *SHORT_WRITE_FS =
    "#version 460 core\n"
    "layout(std430, binding = 3) buffer W { uint head; uint pad[3]; uint big[4096]; } w;\n"
    "out vec4 o;\n"
    "void main() {\n"
    "    w.head = 42u;\n"
    "    if (gl_FragCoord.x < 0.0) w.big[4000] = 1u;\n"
    "    o = vec4(0.0, 1.0, 0.0, 1.0) + 0.0 * float(w.big[gl_PrimitiveID & 4095]);\n"
    "}\n";

GPU_TEST(ssbo, a_draw_writing_a_storage_block_too_big_for_its_buffer_lands_the_bytes_there_are)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const GLuint fill[4] = { 9, 9, 9, 9 };
    char log[2048] = "";
    GLuint prog = mgl_build_program(vs, SHORT_WRITE_FS, log, sizeof log);
    GLuint buf, vao, vbo, got[4] = { 0 };
    MGLTestTarget t;
    unsigned char *px, c[4];

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) return;
    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof fill, fill, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, buf);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    px = mgl_read_rgba8(&t);
    mgl_pixel_at(px, &t, 4, 4, c);
    free(px);
    CHECK_MSG(c[1] > 250 && c[0] < 5, "drew %d %d %d", c[0], c[1], c[2]);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);
    CHECK_MSG(got[0] == 42, "the in-range write read back %u, want 42", got[0]);
    CHECK_MSG(got[1] == 9 && got[3] == 9, "the bytes it did not write read %u %u, want 9", got[1], got[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

GPU_TEST(ssbo, a_dispatch_whose_storage_block_is_too_big_for_its_buffer_runs_and_lands_the_bytes_there_are)
{
    static const char *cs =
        "#version 460 core\n"
        "layout(local_size_x = 4) in;\n"
        "layout(std430, binding = 0) buffer Out { uint got[]; };\n"
        "layout(std430, binding = 5) buffer Short { uint head; uint pad[3]; uint big[4096]; } s;\n"
        "void main() {\n"
        "    uint i = gl_GlobalInvocationID.x;\n"
        "    if (i == 0u) s.head = 42u;\n"
        "    if (i == 1000u) s.big[4000] = 1u;\n"
        "    got[i] = 7u + 0u * s.big[i * 1000u];\n"
        "}\n";
    static const GLuint fill[4] = { 9, 9, 9, 9 };
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(cs, log, sizeof log);
    GLuint b[2], zero[4] = { 0 }, got[4] = { 0 }, back[4] = { 0 };

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    glGenBuffers(2, b);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b[0]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof zero, zero, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b[1]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof fill, fill, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, b[0]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, b[1]);
    run_compute(prog, 1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b[0]);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);
    for (int i = 0; i < 4; i++)
        CHECK_MSG(got[i] == 7, "invocation %d wrote %u, want 7", i, got[i]);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b[1]);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof back, back);
    CHECK_MSG(back[0] == 42, "the in-range write read back %u, want 42", back[0]);
    CHECK_MSG(back[1] == 9 && back[3] == 9, "the bytes it did not write read %u %u, want 9", back[1], back[3]);
    glDeleteBuffers(2, b);
    glDeleteProgram(prog);
}

// The bytes a storage block too big for its buffer has are the buffer's,
// read and written in command order (GL 4.6 7.13.2; only accesses past the
// end are undefined, 6.4): dispatches and draws on the short binding see each
// other's writes after a barrier, and a write through a full-size binding of
// the buffer, before, after or in the same dispatch, is neither lost nor
// hidden
GPU_TEST(ssbo, a_storage_block_too_big_for_its_buffer_reads_and_writes_in_command_order)
{
    static const char *cs_short =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer B { uint v[8192]; };\n"
        "void main() { v[0] += 1u; v[1] = 7u; }\n";
    static const char *cs_full =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer B { uint v[2]; };\n"
        "void main() { v[0] += 100u; }\n";
    // the short block and a full-size block of the same buffer in one dispatch
    static const char *cs_both =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer B { uint v[8192]; };\n"
        "layout(std430, binding = 1) buffer F { uint w[4]; };\n"
        "void main() { v[0] += 1u; w[2] = 55u; }\n";
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs_short =
        "#version 460 core\n"
        "layout(std430, binding = 0) buffer B { uint v[8192]; };\n"
        "out vec4 o;\n"
        "void main() { atomicAdd(v[0], 1u); o = vec4(0, 1, 0, 1); }\n";
    static const char *fs_full =
        "#version 460 core\n"
        "layout(std430, binding = 0) buffer B { uint v[2]; };\n"
        "out vec4 o;\n"
        "void main() { atomicAdd(v[0], 100u); o = vec4(0, 1, 0, 1); }\n";
    static const char *what[6] = {
        "three short dispatches", "a short dispatch, then a full one", "a full dispatch, then a short one",
        "three short draws in one pass, then a full one", "a full draw, then a short one, in one pass",
        "a short and a full binding of the buffer in one dispatch",
    };
    static const GLuint want[6] = { 3, 101, 101, 103, 101, 1 };
    char log[1024] = "";
    GLuint cshort = mgl_build_compute_program(cs_short, log, sizeof log);
    GLuint cfull = mgl_build_compute_program(cs_full, log, sizeof log);
    GLuint cboth = mgl_build_compute_program(cs_both, log, sizeof log);
    GLuint dshort = mgl_build_program(vs, fs_short, log, sizeof log);
    GLuint dfull = mgl_build_program(vs, fs_full, log, sizeof log);
    MGLTestTarget t;
    GLuint vao, vbo;

    CHECK_MSG(cshort && cfull && cboth && dshort && dfull, "%s", log);
    if (!cshort || !cfull || !cboth || !dshort || !dfull || !mgl_target_create(&t, 1, 1, GL_RGBA8, 0))
        return;
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glViewport(0, 0, 1, 1);
    glBindVertexArray(vao);

    for (int k = 0; k < 6; k++)
    {
        GLuint buf, zero[4] = { 0 }, got[4] = { 0 };

        glGenBuffers(1, &buf);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof zero, zero, GL_DYNAMIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);

#define DISPATCH(p) do { glUseProgram(p); glDispatchCompute(1, 1, 1); \
                         glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT); } while (0)
#define DRAW(p) do { glUseProgram(p); glDrawArrays(GL_TRIANGLES, 0, 6); \
                     glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT); } while (0)
        switch (k)
        {
            case 0: DISPATCH(cshort); DISPATCH(cshort); DISPATCH(cshort); break;
            case 1: DISPATCH(cshort); DISPATCH(cfull); break;
            case 2: DISPATCH(cfull); DISPATCH(cshort); break;
            case 3: DRAW(dshort); DRAW(dshort); DRAW(dshort); DRAW(dfull); break;
            case 4: DRAW(dfull); DRAW(dshort); break;
            case 5:
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buf);
                DISPATCH(cboth);
                glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, 0);
                break;
        }
#undef DISPATCH
#undef DRAW

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);
        CHECK_MSG(got[0] == want[k], "%s: the first word is %u, want %u", what[k], got[0], want[k]);
        if (k <= 2)
            CHECK_MSG(got[1] == 7, "%s: the second word is %u, want 7", what[k], got[1]);
        if (k == 5)
            CHECK_MSG(got[2] == 55, "%s: the word the full binding wrote is %u, want 55", what[k], got[2]);
        glDeleteBuffers(1, &buf);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(cshort);
    glDeleteProgram(cfull);
    glDeleteProgram(cboth);
    glDeleteProgram(dshort);
    glDeleteProgram(dfull);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(ssbo, a_draw_whose_uniform_block_is_too_big_for_its_buffer_still_draws)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(std140, binding = 7) uniform Far { vec4 head; vec4 w[1000]; } far;\n"
        "out vec4 vc;\n"
        "void main() { vc = far.head + 0.0 * far.w[gl_VertexID % 1000]; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "in vec4 vc;\n"
        "out vec4 o;\n"
        "void main() { o = vc; }\n";
    static const unsigned char green[4] = { 0, 255, 0, 255 };
    static const float head[4] = { 0, 1, 0, 1 };
    char log[2048] = "", why[512];
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);
    GLuint buf;
    GLint align = 256;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &align);
    // the block's head is the last 16 bytes of the buffer
    glGenBuffers(1, &buf);
    glBindBuffer(GL_UNIFORM_BUFFER, buf);
    glBufferData(GL_UNIFORM_BUFFER, 4 * align, NULL, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_UNIFORM_BUFFER, 3 * align, sizeof head, head);
    glBindBufferRange(GL_UNIFORM_BUFFER, 7, buf, 3 * align, 16);
    CHECK_MSG(mgl_draw_three_ways(prog, green, why, sizeof why) == 0, "small uniform buffer: %s", why);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
}

// A uniform block too big for its bound range reads the bytes the range has
// as they are when the draw runs: after a dispatch that wrote them through a
// storage binding, or a GPU copy into them, recorded before it in the same
// command buffer (GL 4.6 7.13.2), for a block sent inline and one too big
// for that. Both blocks are bigger than what the buffer has from the range
// on, so both are short.
GPU_TEST(ssbo, a_uniform_block_too_big_for_its_range_reads_what_earlier_gpu_work_wrote)
{
    static const char *cs =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 6) buffer W { vec4 v[]; };\n"
        "uniform int at;\n"
        "void main() { v[at] = vec4(0, 1, 0, 1); }\n";
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs[2] = {
        "#version 460 core\n"
        "layout(std140, binding = 7) uniform U { vec4 head; vec4 w[100]; } u;\n"
        "out vec4 o;\n"
        "void main() { o = u.head + 0.0 * u.w[int(gl_FragCoord.x) % 100]; }\n",
        "#version 460 core\n"
        "layout(std140, binding = 7) uniform U { vec4 head; vec4 w[1000]; } u;\n"
        "out vec4 o;\n"
        "void main() { o = u.head + 0.0 * u.w[int(gl_FragCoord.x) % 1000]; }\n",
    };
    static const char *how[2] = { "a dispatch wrote the range", "a GPU copy filled the range" };
    static const float red[4] = { 1, 0, 0, 1 };
    const GLsizeiptr size = 16384;
    GLint align = 256, at;
    char log[2048] = "";
    GLuint comp = mgl_build_compute_program(cs, log, sizeof log), vao, vbo;
    MGLTestTarget t;

    CHECK_MSG(comp, "%s", log);
    if (!comp || !mgl_target_create(&t, 1, 1, GL_RGBA8, 0))
        return;
    vao = mgl_fullscreen_quad(&vbo);
    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &align);
    // the range: 16 bytes at the buffer's last aligned offset
    at = (GLint)size - align;

    for (int f = 0; f < 2; f++)
        for (int k = 0; k < 2; k++)
        {
            GLuint prog = mgl_build_program(vs, fs[f], log, sizeof log), buf[2];
            unsigned char *px, c[4] = { 0 };

            CHECK_MSG(prog, "%s", log);
            if (!prog)
                continue;

            // red in the range
            glGenBuffers(2, buf);
            for (int b = 0; b < 2; b++)
            {
                glBindBuffer(GL_UNIFORM_BUFFER, buf[b]);
                glBufferData(GL_UNIFORM_BUFFER, size, NULL, GL_DYNAMIC_DRAW);
                glBufferSubData(GL_UNIFORM_BUFFER, at, sizeof red, red);
            }
            glBindBufferRange(GL_UNIFORM_BUFFER, 7, buf[0], at, 16);

            // green into the range: written there, or into the other buffer
            // and copied
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, buf[k]);
            glUseProgram(comp);
            glUniform1i(glGetUniformLocation(comp, "at"), at / 16);
            glDispatchCompute(1, 1, 1);
            if (k == 1)
            {
                glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
                glBindBuffer(GL_COPY_READ_BUFFER, buf[1]);
                glBindBuffer(GL_COPY_WRITE_BUFFER, buf[0]);
                glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, at, at, 16);
            }
            glMemoryBarrier(GL_UNIFORM_BARRIER_BIT);

            mgl_target_bind(&t);
            glViewport(0, 0, 1, 1);
            glBindVertexArray(vao);
            glUseProgram(prog);
            glDrawArrays(GL_TRIANGLES, 0, 6);

            px = mgl_read_rgba8(&t);
            if (px)
                mgl_pixel_at(px, &t, 0, 0, c);
            free(px);
            CHECK_MSG(c[1] > 250 && c[0] < 5, "%s block, %s: drew %d,%d,%d, want green",
                      f ? "a large" : "a small", how[k], c[0], c[1], c[2]);
            CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, 0);
            glBindBufferBase(GL_UNIFORM_BUFFER, 7, 0);
            glDeleteBuffers(2, buf);
            glDeleteProgram(prog);
        }

    glUseProgram(0);
    glDeleteProgram(comp);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(ssbo, a_dispatch_with_an_unbound_storage_block_still_runs)
{
    static const char *cs =
        "#version 460 core\n"
        "layout(local_size_x = 4) in;\n"
        "layout(std430, binding = 0) buffer Out { uint got[]; };\n"
        "layout(std430, binding = 5) buffer Missing { uint head; uint rest[]; } missing;\n"
        "layout(std140, binding = 9) uniform AlsoMissing { uvec4 u; } also;\n"
        "void main() {\n"
        "    uint i = gl_GlobalInvocationID.x;\n"
        "    if (i == 1000u) missing.rest[0] = 1u;\n"
        "    got[i] = 7u + uint(missing.rest.length()) + 0u * (missing.head + also.u.x);\n"
        "}\n";
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(cs, log, sizeof log);
    GLuint out = 0, zero[4] = { 0 }, got[4] = { 0 };

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    glGenBuffers(1, &out);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, out);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof zero, zero, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, out);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, 0);
    glBindBufferBase(GL_UNIFORM_BUFFER, 9, 0);
    run_compute(prog, 1, 1, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, out);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);
    for (int i = 0; i < 4; i++)
        CHECK_MSG(got[i] == 7, "invocation %d wrote %u, want 7", i, got[i]);
    glDeleteBuffers(1, &out);
    glDeleteProgram(prog);
}

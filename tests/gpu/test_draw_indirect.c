/*
 * test_draw_indirect.c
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
 * What a vertex shader sees of the draw it belongs to: gl_DrawID, and the
 * instance counters, under the indirect and multi-draw commands.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

// gl_InstanceID counts from zero in every draw, gl_BaseInstance carries the
// command's base instance, and gl_DrawID numbers the commands of a multi-draw.
// Metal's instance id starts at the base instance, and gl_DrawID read a
// buffer slot nothing filled.
GPU_TEST(draw_indirect, draw_parameters_under_multi_draw)
{
    static const char *VS =
        "#version 460 core\n"
        "layout(std430, binding = 0) buffer Out { ivec4 rec[4]; };\n"
        "void main() {\n"
        "    rec[gl_DrawID * 2 + gl_InstanceID] = ivec4(gl_DrawID, gl_InstanceID, gl_BaseInstance, 1);\n"
        "    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n"
        "    gl_PointSize = 1.0;\n"
        "}\n";
    static const char *FS =
        "#version 460 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(1); }\n";
    // count, instanceCount, first, baseInstance
    static const GLuint cmds[8] = { 1, 2, 0, 5,   1, 1, 0, 9 };
    GLint rec[16];
    char log[2048] = { 0 };
    MGLTestTarget t;
    GLuint prog, vao, ssbo, ind;

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) return;

    mgl_target_create(&t, 4, 4, GL_RGBA8, 0);
    mgl_target_bind(&t);
    glViewport(0, 0, 4, 4);

    memset(rec, 0, sizeof rec);
    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof rec, rec, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);

    glGenBuffers(1, &ind);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, ind);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof cmds, cmds, GL_STATIC_DRAW);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glEnable(GL_PROGRAM_POINT_SIZE);
    glMultiDrawArraysIndirect(GL_POINTS, 0, 2, 0);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof rec, rec);

    // draw 0, instances 0 and 1, base instance 5; draw 1, instance 0, base 9
    CHECK_MSG(rec[0] == 0 && rec[1] == 0 && rec[2] == 5 && rec[3] == 1,
              "draw 0 instance 0: %d %d %d %d", rec[0], rec[1], rec[2], rec[3]);
    CHECK_MSG(rec[4] == 0 && rec[5] == 1 && rec[6] == 5 && rec[7] == 1,
              "draw 0 instance 1: %d %d %d %d", rec[4], rec[5], rec[6], rec[7]);
    CHECK_MSG(rec[8] == 1 && rec[9] == 0 && rec[10] == 9 && rec[11] == 1,
              "draw 1 instance 0: %d %d %d %d", rec[8], rec[9], rec[10], rec[11]);

    glDisable(GL_PROGRAM_POINT_SIZE);
    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &ssbo);
    glDeleteBuffers(1, &ind);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// The count draws take their number of commands from GL_PARAMETER_BUFFER,
// capped at maxdrawcount. MGL had no such target and refused them.
GPU_TEST(draw_indirect, multi_draw_count_reads_the_parameter_buffer)
{
    static const char *VS =
        "#version 460 core\n"
        "layout(std430, binding = 0) buffer Out { int hits[4]; };\n"
        "void main() {\n"
        "    atomicAdd(hits[gl_DrawID], 1);\n"
        "    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n"
        "    gl_PointSize = 1.0;\n"
        "}\n";
    static const char *FS =
        "#version 460 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(1); }\n";
    // three one-point draws; the parameter buffer says to run two of them
    static const GLuint cmds[12] = { 1, 1, 0, 0,   1, 1, 0, 0,   1, 1, 0, 0 };
    static const GLuint count[2] = { 0, 2 };
    GLint hits[4] = { 0, 0, 0, 0 };
    GLint bound = 0;
    char log[2048] = { 0 };
    MGLTestTarget t;
    GLuint prog, vao, ssbo, ind, param;

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) return;

    mgl_target_create(&t, 4, 4, GL_RGBA8, 0);
    mgl_target_bind(&t);
    glViewport(0, 0, 4, 4);

    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof hits, hits, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);

    glGenBuffers(1, &ind);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, ind);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof cmds, cmds, GL_STATIC_DRAW);

    glGenBuffers(1, &param);
    glBindBuffer(GL_PARAMETER_BUFFER, param);
    glBufferData(GL_PARAMETER_BUFFER, sizeof count, count, GL_STATIC_DRAW);
    glGetIntegerv(GL_PARAMETER_BUFFER_BINDING, &bound);
    CHECK_EQ_INT(bound, (GLint)param);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glEnable(GL_PROGRAM_POINT_SIZE);

    // the count is the second word of the parameter buffer
    glMultiDrawArraysIndirectCount(GL_POINTS, 0, 4, 3, 0);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof hits, hits);
    CHECK_MSG(hits[0] == 1 && hits[1] == 1 && hits[2] == 0,
              "draws ran %d %d %d times, want 1 1 0", hits[0], hits[1], hits[2]);

    // maxdrawcount caps it
    memset(hits, 0, sizeof hits);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof hits, hits);
    glMultiDrawArraysIndirectCount(GL_POINTS, 0, 4, 1, 0);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof hits, hits);
    CHECK_MSG(hits[0] == 1 && hits[1] == 0, "capped draws ran %d %d times, want 1 0", hits[0], hits[1]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(GL_PROGRAM_POINT_SIZE);
    glUseProgram(0);
    glBindBuffer(GL_PARAMETER_BUFFER, 0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &ssbo);
    glDeleteBuffers(1, &ind);
    glDeleteBuffers(1, &param);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// gl_BaseVertex is the draw's base vertex, and zero for glDrawArrays even with
// a non-zero first. Metal reported the first vertex.
GPU_TEST(draw_indirect, base_vertex_is_zero_for_array_draws)
{
    static const char *VS =
        "#version 460 core\n"
        "layout(std430, binding = 0) buffer Out { int seen[2]; };\n"
        "uniform int slot;\n"
        "void main() {\n"
        "    seen[slot] = gl_BaseVertex + 100;\n"
        "    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n"
        "    gl_PointSize = 1.0;\n"
        "}\n";
    static const char *FS =
        "#version 460 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(1); }\n";
    static const GLubyte idx[1] = { 0 };
    GLint seen[2] = { 0, 0 };
    char log[2048] = { 0 };
    MGLTestTarget t;
    GLuint prog, vao, ssbo, ebo;

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) return;

    mgl_target_create(&t, 4, 4, GL_RGBA8, 0);
    mgl_target_bind(&t);
    glViewport(0, 0, 4, 4);

    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof seen, seen, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);

    glUseProgram(prog);
    glEnable(GL_PROGRAM_POINT_SIZE);

    glUniform1i(glGetUniformLocation(prog, "slot"), 0);
    glDrawArrays(GL_POINTS, 2, 1);

    glUniform1i(glGetUniformLocation(prog, "slot"), 1);
    glDrawElementsBaseVertex(GL_POINTS, 1, GL_UNSIGNED_BYTE, NULL, 3);

    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof seen, seen);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_MSG(seen[0] == 100, "glDrawArrays saw gl_BaseVertex %d, want 0", seen[0] - 100);
    CHECK_MSG(seen[1] == 103, "glDrawElementsBaseVertex saw gl_BaseVertex %d, want 3", seen[1] - 100);

    // the driver's own uniform stays out of the application's view
    {
        GLint n = 0;

        glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &n);
        CHECK_EQ_INT(n, 1);
    }

    glDisable(GL_PROGRAM_POINT_SIZE);
    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &ssbo);
    glDeleteBuffers(1, &ebo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// A shader that only enables the ARB extension has gl_BaseVertexARB and not
// gl_BaseVertex, so the rewrite has to keep the name it found.
GPU_TEST(draw_indirect, arb_base_vertex_still_compiles)
{
    static const char *VS =
        "#version 450 core\n"
        "#extension GL_ARB_shader_draw_parameters : require\n"
        "out flat int bv;\n"
        "void main() {\n"
        "    bv = gl_BaseVertexARB;\n"
        "    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);\n"
        "}\n";
    static const char *FS =
        "#version 450 core\n"
        "in flat int bv;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(float(bv)); }\n";
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS, FS, log, sizeof log);

    CHECK_MSG(prog != 0, "link: %s", log);
    glDeleteProgram(prog);
}

// The extension needs only GLSL 1.40, and Blender 3.0 uses it from 3.30.
// glslang declared its built-ins from 4.40 on.
GPU_TEST(draw_indirect, arb_draw_parameters_in_glsl_330)
{
    static const char *VS =
        "#version 330\n"
        "#extension GL_ARB_shader_draw_parameters : enable\n"
        "layout(location = 0) in vec2 pos;\n"
        "flat out int bi;\n"
        "void main() { bi = gl_BaseInstanceARB; gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 330\n"
        "flat in int bi;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(float(bi) / 4.0, 0.0, 0.0, 1.0); }\n";
    MGLTestTarget t;
    char log[2048] = { 0 };
    GLuint prog, vao, vbo = 0;
    unsigned char *px, c[4];

    if (!mgl_target_create(&t, 16, 16, GL_RGBA8, 0)) SKIP("no target");

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) { mgl_target_destroy(&t); return; }

    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glDrawArraysInstancedBaseInstance(GL_TRIANGLES, 0, 6, 1, 3);
    px = mgl_read_rgba8(&t);
    mgl_pixel_at(px, &t, 8, 8, c);
    CHECK_MSG(abs(c[0] - 191) <= 2, "red is %d, want 191 for base instance 3", c[0]);
    free(px);

    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// GL_ARB_shader_draw_parameters needs only GLSL 1.40. Each of its three
// names reads the right value in a 1.40 and a 3.30 shader that enables it,
// and the shader stays at its own version, so words that GLSL 4.00+ reserves
// (sample, patch) are still ordinary identifiers in it.
// Without the #extension line (or with it disabled, or only in a comment or
// #if'd-out code) each name fails to compile at every desktop version -- 4.60
// core has only the unsuffixed names -- though glslang itself only warns, MGL
// compiling with its relaxed errors. #extension lines apply in order, the
// last one naming the extension (or "all", for warn and disable) before the
// first use deciding.
static GLuint drawParamsProgramWith(int version, const char *ext, const char *name, char *log, int log_size)
{
    static const char *FS =
        "#version %d\n"
        "flat in int v;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(float(v) / 8.0, 0.0, 0.0, 1.0); }\n";
    char vs[512], fs[256];

    snprintf(vs, sizeof vs,
             "#version %d\n"
             "%s"
             "in vec2 pos;\n"
             "flat out int v;\n"
             "void main() { v = %s; gl_Position = vec4(pos, 0.0, 1.0); }\n",
             version, ext, name);
    snprintf(fs, sizeof fs, FS, version);

    return mgl_build_program(vs, fs, log, log_size);
}

static GLuint drawParamsProgram(int version, const char *name, char *log, int log_size)
{
    return drawParamsProgramWith(version, "#extension GL_ARB_shader_draw_parameters : enable\n", name, log, log_size);
}

GPU_TEST(draw_indirect, arb_draw_parameters_are_refused_without_the_extension)
{
    static const char *const names[] = { "gl_DrawIDARB", "gl_BaseVertexARB", "gl_BaseInstanceARB" };
    static const char *const without[] = {
        "",
        "#extension GL_ARB_shader_draw_parameters : disable\n",
        "// #extension GL_ARB_shader_draw_parameters : enable\n",
        "#if 0\n#extension GL_ARB_shader_draw_parameters : enable\n#endif\n",
    };
    static const int versions[] = { 140, 330, 430, 440, 450, 460 };
    // more forms, at 4.30: what the directives add up to, and the use
    static const struct { const char *ext, *name; int compiles; } forms[] = {
        { "#extension GL_ARB_shader_draw_parameters : enable\n"
          "#extension GL_ARB_shader_draw_parameters : disable\n", "gl_DrawIDARB", 0 },
        { "#extension GL_ARB_shader_draw_parameters : disable\n"
          "#extension GL_ARB_shader_draw_parameters : enable\n", "gl_DrawIDARB", 1 },
        { "#extension all : warn\n", "gl_DrawIDARB", 1 },
        { "#extension GL_ARB_shader_draw_parameters : enable\n#extension all : disable\n", "gl_BaseVertexARB", 0 },
        { "#extension all : disable\n#extension GL_ARB_shader_draw_parameters : warn\n", "gl_BaseVertexARB", 1 },
        { "#define D gl_DrawIDARB\n", "D", 0 },
        { "#  extension   GL_ARB_shader_draw_parameters   :enable\n", "gl_BaseInstanceARB", 1 },
    };
    char log[2048];

    for (size_t fi = 0; fi < sizeof forms / sizeof forms[0]; fi++)
    {
        GLuint prog = drawParamsProgramWith(430, forms[fi].ext, forms[fi].name, log, sizeof log);

        CHECK_MSG((prog != 0) == forms[fi].compiles, "4.30 form %zu (%s using %s) %s: %s", fi, forms[fi].ext,
                  forms[fi].name, prog ? "compiled" : "failed", log);
        if (prog)
            glDeleteProgram(prog);
    }

    // the directive in the first of two source strings
    {
        static const char *const vs[2] = {
            "#version 430\n#extension GL_ARB_shader_draw_parameters : enable\n",
            "flat out int v;\nvoid main() { v = gl_DrawIDARB; gl_Position = vec4(0.0); }\n",
        };
        GLuint sh = glCreateShader(GL_VERTEX_SHADER);
        GLint ok = 0;

        glShaderSource(sh, 2, vs, NULL);
        glCompileShader(sh);
        glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        CHECK_MSG(ok, "the extension in the first of two strings did not count");
        glDeleteShader(sh);
    }

    // 4.60 core has the unsuffixed names, with no extension
    {
        static const char *const core[] = { "gl_DrawID", "gl_BaseVertex", "gl_BaseInstance" };

        for (size_t ni = 0; ni < 3; ni++)
        {
            GLuint prog = drawParamsProgramWith(460, "", core[ni], log, sizeof log);

            CHECK_MSG(prog != 0, "4.60 %s: %s", core[ni], log);
            if (prog)
                glDeleteProgram(prog);
        }
    }

    for (size_t vi = 0; vi < sizeof versions / sizeof versions[0]; vi++)
        for (size_t ni = 0; ni < sizeof names / sizeof names[0]; ni++)
        {
            for (size_t wi = 0; wi < sizeof without / sizeof without[0]; wi++)
            {
                GLuint prog = drawParamsProgramWith(versions[vi], without[wi], names[ni], log, sizeof log);

                CHECK_MSG(prog == 0, "%d %s compiled with no extension enabled (form %zu)", versions[vi],
                          names[ni], wi);
                if (prog)
                    glDeleteProgram(prog);
            }

            // require works as well as enable
            {
                GLuint prog = drawParamsProgramWith(versions[vi], "#extension GL_ARB_shader_draw_parameters : require\n",
                                                    names[ni], log, sizeof log);

                CHECK_MSG(prog != 0, "%d %s with the extension required: %s", versions[vi], names[ni], log);
                if (prog)
                    glDeleteProgram(prog);
            }
        }
    mgl_drain_errors();
}

GPU_TEST(draw_indirect, arb_draw_parameters_from_glsl_140_need_the_extension_only)
{
    // a full-screen quad twice over, so base vertex 6 picks the second copy
    static const float verts[24] = {
        -1, -1,  1, -1,  1, 1,  -1, -1,  1, 1,  -1, 1,
        -1, -1,  1, -1,  1, 1,  -1, -1,  1, 1,  -1, 1,
    };
    static const GLushort idx[6] = { 0, 1, 2, 3, 4, 5 };
    // count, instanceCount, firstIndex, baseVertex, baseInstance: the second
    // command covers the first, so the screen shows draw 1, base vertex 6,
    // base instance 3
    static const GLuint cmds[10] = { 6, 1, 0, 0, 0,   6, 1, 0, 6, 3 };
    static const struct { const char *name; int want; } names[] = {
        { "gl_DrawIDARB", 1 }, { "gl_BaseVertexARB", 6 }, { "gl_BaseInstanceARB", 3 },
    };
    static const int versions[] = { 140, 330 };
    char log[2048];
    MGLTestTarget t;
    GLuint vao, vbo, ibo, ind, prog;
    unsigned char *px, c[4];

    if (!mgl_target_create(&t, 16, 16, GL_RGBA8, 0)) SKIP("no target");
    mgl_target_bind(&t);
    glViewport(0, 0, 16, 16);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof verts, verts, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
    glGenBuffers(1, &ind);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, ind);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof cmds, cmds, GL_STATIC_DRAW);

    for (size_t vi = 0; vi < sizeof versions / sizeof versions[0]; vi++)
    {
        for (size_t ni = 0; ni < sizeof names / sizeof names[0]; ni++)
        {
            int want = names[ni].want * 255 / 8;

            log[0] = 0;
            prog = drawParamsProgram(versions[vi], names[ni].name, log, sizeof log);
            CHECK_MSG(prog != 0, "%d %s: %s", versions[vi], names[ni].name, log);
            if (!prog)
                continue;

            glUseProgram(prog);
            glClearColor(0, 0, 0, 1);
            glClear(GL_COLOR_BUFFER_BIT);
            glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, NULL, 2, 0);
            px = mgl_read_rgba8(&t);
            mgl_pixel_at(px, &t, 8, 8, c);
            CHECK_MSG(abs(c[0] - want) <= 2, "%d %s: red is %d, want %d",
                      versions[vi], names[ni].name, c[0], want);
            free(px);
            glUseProgram(0);
            glDeleteProgram(prog);
        }
    }

    // the extension does not move the shader to a version that reserves more words
    {
        static const char *VS =
            "#version 330\n"
            "#extension GL_ARB_shader_draw_parameters : enable\n"
            "layout(location = 0) in vec2 pos;\n"
            "flat out int v;\n"
            "void main() {\n"
            "    int sample = gl_BaseInstanceARB;\n"
            "    int patch = gl_BaseVertexARB;\n"
            "    v = sample + patch;\n"
            "    gl_Position = vec4(pos, 0.0, 1.0);\n"
            "}\n";
        static const char *FS =
            "#version 330\n"
            "flat in int v;\n"
            "out vec4 o;\n"
            "void main() { o = vec4(float(v) / 16.0, 0.0, 0.0, 1.0); }\n";

        log[0] = 0;
        prog = mgl_build_program(VS, FS, log, sizeof log);
        CHECK_MSG(prog != 0, "sample and patch as names: %s", log);
        if (prog)
        {
            glUseProgram(prog);
            glClear(GL_COLOR_BUFFER_BIT);
            glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, NULL, 2, 0);
            px = mgl_read_rgba8(&t);
            mgl_pixel_at(px, &t, 8, 8, c);
            CHECK_MSG(abs(c[0] - 9 * 255 / 16) <= 2, "sample + patch: red is %d, want %d",
                      c[0], 9 * 255 / 16);
            free(px);
            glUseProgram(0);
            glDeleteProgram(prog);
        }
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &ind);
    mgl_target_destroy(&t);
}

static GLuint linkWithGeometry(const char *vs, const char *gs, const char *fs)
{
    const char *src[3] = { vs, gs, fs };
    GLenum types[3] = { GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER };
    GLuint prog = glCreateProgram();
    GLint ok = 0;

    for (int i = 0; i < 3; i++)
    {
        GLuint sh = glCreateShader(types[i]);

        glShaderSource(sh, 1, &src[i], NULL);
        glCompileShader(sh);
        glAttachShader(prog, sh);
        glDeleteShader(sh);
    }

    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);

    if (!ok)
    {
        glDeleteProgram(prog);
        return 0;
    }

    return prog;
}

// An indirect draw through a geometry shader runs that shader, from a
// command away from the start of the buffer. Indirect draws went straight to
// Metal, which crashed on a geometry program, and their offset was taken in
// commands rather than bytes.
GPU_TEST(draw_indirect, indirect_draws_run_the_geometry_stage)
{
    static const char *VS =
        "#version 460 core\n"
        "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    static const char *GS =
        "#version 460 core\n"
        "layout(points) in;\n"
        "layout(triangle_strip, max_vertices = 4) out;\n"
        "void main() {\n"
        "    gl_Position = vec4(-1, -1, 0, 1); EmitVertex();\n"
        "    gl_Position = vec4( 1, -1, 0, 1); EmitVertex();\n"
        "    gl_Position = vec4(-1,  1, 0, 1); EmitVertex();\n"
        "    gl_Position = vec4( 1,  1, 0, 1); EmitVertex();\n"
        "}\n";
    static const char *FS =
        "#version 460 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    // a decoy, then the command: count, instanceCount, first, baseInstance
    static const GLuint cmds[8] = { 0, 0, 0, 0,   1, 1, 0, 0 };
    MGLTestTarget t;
    GLuint prog, vao, ind;
    unsigned char *px, c[4] = { 0 };

    prog = linkWithGeometry(VS, GS, FS);
    CHECK(prog != 0);
    if (!prog) return;

    mgl_target_create(&t, 4, 4, GL_RGBA8, 0);
    mgl_target_bind(&t);
    glViewport(0, 0, 4, 4);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &ind);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, ind);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof cmds, cmds, GL_STATIC_DRAW);
    glUseProgram(prog);
    glDrawArraysIndirect(GL_POINTS, (const void *)16);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 2, 2, c);
        free(px);
    }
    CHECK_MSG(c[1] == 255 && c[0] == 0, "the geometry stage drew %u %u %u", c[0], c[1], c[2]);

    glUseProgram(0);
    glDeleteBuffers(1, &ind);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// A multi-draw MGL replays one command at a time -- through a geometry or
// tessellation stage, cull distances, an expanded fan, or transform feedback
// -- still numbers each command's vertices with that command's gl_DrawID.
// The replay set the number on the encoder of the moment, which the stage
// passes then replaced, so every command read draw 0.
GPU_TEST(draw_indirect, every_replayed_multi_draw_numbers_its_commands)
{
    static const char *VS =
        "#version 460 core\n"
        "layout(std430, binding = 0) buffer Seen { uint seen[4]; };\n"
        "out float v;\n"
        "%s"
        "void main() {\n"
        "    atomicOr(seen[gl_DrawID], gl_VertexID < 3 ? 1u : 2u);\n"
        "    v = 1.0;\n"
        "    gl_Position = vec4(gl_VertexID == 1 || gl_VertexID == 4 ? 1.0 : -1.0,\n"
        "                       gl_VertexID == 2 || gl_VertexID == 5 ? 1.0 : -1.0, 0.0, 1.0);\n"
        "%s"
        "}\n";
    static const char *GS =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "void main() { for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); } }\n";
    static const char *TCS =
        "#version 460 core\n"
        "layout(vertices = 3) out;\n"
        "void main() {\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "    gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0; gl_TessLevelOuter[2] = 1.0;\n"
        "    gl_TessLevelInner[0] = 1.0;\n"
        "}\n";
    static const char *TES =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "void main() { gl_Position = gl_TessCoord.x * gl_in[0].gl_Position + gl_TessCoord.y * gl_in[1].gl_Position\n"
        "                          + gl_TessCoord.z * gl_in[2].gl_Position; }\n";
    static const char *FS =
        "#version 460 core\nout vec4 o;\nvoid main() { o = vec4(1.0); }\n";
    static const char *const path[5] = { "geometry stage", "cull distance", "fan", "transform feedback", "tessellation" };
    // count, instanceCount, first, baseInstance; then count, instanceCount,
    // firstIndex, baseVertex, baseInstance
    static const GLuint arrays_cmds[8] = { 3, 1, 0, 0,   3, 1, 3, 0 };
    static const GLuint elements_cmds[10] = { 3, 1, 0, 0, 0,   3, 1, 0, 3, 0 };
    static const GLuint idx[6] = { 0, 1, 2, 3, 4, 5 };
    static const GLuint two[1] = { 2 };
    const char *names[] = { "v" };
    MGLTestTarget t;
    GLuint vao, ssbo, ibo, ind, param, xfb;

    mgl_target_create(&t, 4, 4, GL_RGBA8, 0);
    mgl_target_bind(&t);
    glViewport(0, 0, 4, 4);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 16, NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
    glGenBuffers(1, &ind);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, ind);
    glGenBuffers(1, &param);
    glBindBuffer(GL_PARAMETER_BUFFER, param);
    glBufferData(GL_PARAMETER_BUFFER, sizeof two, two, GL_STATIC_DRAW);
    glGenBuffers(1, &xfb);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, xfb);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 64 * sizeof(GLfloat), NULL, GL_STATIC_READ);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, xfb);

    for (int k = 0; k < 5; k++)
    {
        char vs[2048], log[2048] = "";
        GLint ok = 0;
        GLuint prog = glCreateProgram();
        const char *srcs[4] = { vs, k == 0 ? GS : k == 4 ? TCS : NULL, k == 4 ? TES : NULL, FS };
        const GLenum types[4] = { GL_VERTEX_SHADER, k == 0 ? GL_GEOMETRY_SHADER : GL_TESS_CONTROL_SHADER,
                                  GL_TESS_EVALUATION_SHADER, GL_FRAGMENT_SHADER };
        GLenum mode = k == 2 ? GL_TRIANGLE_FAN : k == 4 ? GL_PATCHES : GL_TRIANGLES;

        snprintf(vs, sizeof vs, VS, k == 1 ? "out float gl_CullDistance[1];\n" : "",
                 k == 1 ? "    gl_CullDistance[0] = 1.0;\n" : "");

        for (int i = 0; i < 4; i++)
        {
            if (srcs[i] == NULL)
                continue;

            GLuint sh = glCreateShader(types[i]);

            glShaderSource(sh, 1, &srcs[i], NULL);
            glCompileShader(sh);
            glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
            if (!ok)
                glGetShaderInfoLog(sh, sizeof log, NULL, log);
            glAttachShader(prog, sh);
            glDeleteShader(sh);
        }

        if (k == 3)
            glTransformFeedbackVaryings(prog, 1, names, GL_INTERLEAVED_ATTRIBS);

        glLinkProgram(prog);
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok && !log[0])
            glGetProgramInfoLog(prog, sizeof log, NULL, log);
        CHECK_MSG(ok, "%s program did not link: %s", path[k], log);
        if (!ok)
        {
            glDeleteProgram(prog);
            continue;
        }

        glUseProgram(prog);
        glPatchParameteri(GL_PATCH_VERTICES, 3);

        for (int call = 0; call < 4; call++)
        {
            static const char *const call_name[4] = { "glMultiDrawArraysIndirect", "glMultiDrawElementsIndirect",
                                                      "glMultiDrawArraysIndirectCount",
                                                      "glMultiDrawElementsIndirectCount" };
            GLuint seen[4] = { 0 };
            int elements = call & 1;

            glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof seen, seen);
            if (elements)
                glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof elements_cmds, elements_cmds, GL_STATIC_DRAW);
            else
                glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof arrays_cmds, arrays_cmds, GL_STATIC_DRAW);

            if (k == 3)
                glBeginTransformFeedback(GL_TRIANGLES);

            switch (call)
            {
                case 0: glMultiDrawArraysIndirect(mode, 0, 2, 0); break;
                case 1: glMultiDrawElementsIndirect(mode, GL_UNSIGNED_INT, 0, 2, 0); break;
                case 2: glMultiDrawArraysIndirectCount(mode, 0, 0, 2, 0); break;
                case 3: glMultiDrawElementsIndirectCount(mode, GL_UNSIGNED_INT, 0, 0, 2, 0); break;
            }

            if (k == 3)
                glEndTransformFeedback();

            glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof seen, seen);
            CHECK_MSG(seen[0] == 1 && seen[1] == 2 && seen[2] == 0,
                      "%s through %s: gl_DrawID 0 saw commands %u, 1 saw %u, 2 saw %u; want 1 2 0",
                      call_name[call], path[k], seen[0], seen[1], seen[2]);
        }

        CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR, "%s raised an error", path[k]);
        glUseProgram(0);
        glDeleteProgram(prog);
    }

    glBindBuffer(GL_PARAMETER_BUFFER, 0);
    glDeleteBuffers(1, &xfb);
    glDeleteBuffers(1, &param);
    glDeleteBuffers(1, &ind);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &ssbo);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

// A fan has no Metal primitive, so a multi-draw of fans read each command and
// drew it the expanded way. It was refused with GL_INVALID_OPERATION.
GPU_TEST(draw_indirect, multi_draw_indirect_draws_fans)
{
    static const char *VS =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 460 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    static const float quad[8] = { -1, -1,  1, -1,  1, 1,  -1, 1 };
    static const GLuint cmds[8] = { 4, 1, 0, 0,   4, 1, 0, 0 };
    char log[1024];
    MGLTestTarget t;
    GLuint prog, vao, vbo, ind;
    unsigned char *px, c[4] = { 0 };

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) return;

    mgl_target_create(&t, 4, 4, GL_RGBA8, 0);
    mgl_target_bind(&t);
    glViewport(0, 0, 4, 4);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glGenBuffers(1, &ind);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, ind);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof cmds, cmds, GL_STATIC_DRAW);
    glUseProgram(prog);
    glMultiDrawArraysIndirect(GL_TRIANGLE_FAN, NULL, 2, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 1, 1, c);
        free(px);
    }
    CHECK_MSG(c[1] == 255, "the fans drew %u %u %u", c[0], c[1], c[2]);

    glUseProgram(0);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ind);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

/* ---------- streamed writes beside commands and instance data ---------- */

// Commands and instanced attributes a pending draw reads are known to the
// byte when the commands are on the CPU: a write into them is done by the
// GPU after the draw, a write beside them goes straight into memory.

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

static const char *BUSY_VS_KEY =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "layout(location = 3) in uint key;\n"
    "flat out uint k;\n"
    "void main() { k = key; gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *BUSY_FS_KEY =
    "#version 460 core\n"
    "flat in uint k;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = k == 1u ? vec4(1, 0, 0, 1) : k == 2u ? vec4(0, 1, 0, 1) : vec4(0, 0, 1, 1); }\n";

static const char *BUSY_FS_GREEN =
    "#version 460 core\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = vec4(0.0, 1.0, 0.0, 1.0); }\n";

// count, instanceCount, first, baseInstance
typedef struct { GLuint count, instanceCount, first, baseInstance; } ArraysCmd;

#define KEY_IS(c, r, g, b) ((c)[0] / 128 == (r) && (c)[1] / 128 == (g) && (c)[2] / 128 == (b))

typedef struct {
    MGLTestTarget t;
    GLuint vao, vbo, buf, prog;
} HalfSetup;

// vertices 0-5 cover the left half, 6-11 the right; a 1 MiB storage buffer
// bound as the indirect buffer and, with keys, as instanced binding 6 at I
static int halfSetup(HalfSetup *b, int keys, GLintptr I)
{
    static const float v[24] = {
        -1, -1,  0, -1,  0, 1,   -1, -1,  0, 1,  -1, 1,
         0, -1,  1, -1,  1, 1,    0, -1,  1, 1,   0, 1,
    };
    char log[1024];

    memset(b, 0, sizeof *b);
    if (!mgl_target_create(&b->t, SW, SH, GL_RGBA8, 0))
        return 0;
    b->prog = mgl_build_program(keys ? BUSY_VS_KEY : BUSY_VS, keys ? BUSY_FS_KEY : BUSY_FS_GREEN, log, sizeof log);
    CHECK_MSG(b->prog, "%s", log);

    glGenVertexArrays(1, &b->vao);
    glBindVertexArray(b->vao);
    glGenBuffers(1, &b->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, b->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);

    glGenBuffers(1, &b->buf);
    glBindBuffer(GL_COPY_WRITE_BUFFER, b->buf);
    glBufferStorage(GL_COPY_WRITE_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, b->buf);

    if (keys)
    {
        glVertexAttribIFormat(3, 1, GL_UNSIGNED_INT, 0);
        glVertexAttribBinding(3, 6);
        glVertexBindingDivisor(6, 1);
        glEnableVertexAttribArray(3);
        glBindVertexBuffer(6, b->buf, I, 4);
    }

    mgl_target_bind(&b->t);
    glUseProgram(b->prog);
    glClearColor(0, 0, 0, 1);
    return b->prog != 0;
}

static void halfTeardown(HalfSetup *b)
{
    glDeleteProgram(b->prog);
    glDeleteBuffers(1, &b->buf);
    glDeleteBuffers(1, &b->vbo);
    glDeleteVertexArrays(1, &b->vao);
    mgl_target_destroy(&b->t);
}

static void halves(const HalfSetup *b, unsigned char left[4], unsigned char right[4])
{
    busyPixel(&b->t, SW / 4, SH / 2, left);
    busyPixel(&b->t, 3 * SW / 4, SH / 2, right);
}

GPU_TEST(draw_indirect, a_command_a_draw_still_reads_is_written_after_it)
{
    static const ArraysCmd first = { 6, 1, 0, 0 }, next = { 6, 1, 6, 0 };
    static const GLuint junk[4] = { 99, 99, 99, 99 };
    const GLintptr C = 1024;
    HalfSetup b;
    unsigned char l[4], r[4];

    if (!halfSetup(&b, 0, 0)) SKIP("no target");
    glBufferSubData(GL_COPY_WRITE_BUFFER, C, sizeof first, &first);
    // an indirect draw gives the buffer its Metal storage
    glDrawArraysIndirect(GL_TRIANGLES, (const void *)C);
    glFinish();
    primeTracking(GL_COPY_WRITE_BUFFER);

    GLuint waits = busyStat(MGL_STAT_GPU_WAITS);

    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArraysIndirect(GL_TRIANGLES, (const void *)C);
    BUSY_WRITE(GL_COPY_WRITE_BUFFER, C, 16, &next, 1, 0);
    BUSY_WRITE(GL_COPY_WRITE_BUFFER, C + 16, 16, junk, 0, 1);
    glDrawArraysIndirect(GL_TRIANGLES, (const void *)C);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);

    halves(&b, l, r);
    CHECK_MSG(KEY_IS(l, 0, 1, 0), "first draw left %d,%d,%d, want green", l[0], l[1], l[2]);
    CHECK_MSG(KEY_IS(r, 0, 1, 0), "second draw right %d,%d,%d, want green", r[0], r[1], r[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    halfTeardown(&b);
}

GPU_TEST(draw_indirect, an_instance_element_a_draw_still_reads_is_written_after_it)
{
    static const GLuint one = 1, two = 2, junk = 7;
    const GLintptr I = 2048;
    HalfSetup b;
    unsigned char l[4], r[4];

    if (!halfSetup(&b, 1, I)) SKIP("no target");
    glBufferSubData(GL_COPY_WRITE_BUFFER, I + 12, 4, &one);
    primeTracking(GL_COPY_WRITE_BUFFER);

    GLuint waits = busyStat(MGL_STAT_GPU_WAITS);

    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArraysInstancedBaseInstance(GL_TRIANGLES, 0, 6, 1, 3);
    BUSY_WRITE(GL_COPY_WRITE_BUFFER, I + 12, 4, &two, 1, 0);
    BUSY_WRITE(GL_COPY_WRITE_BUFFER, I + 8, 4, &junk, 0, 1);
    BUSY_WRITE(GL_COPY_WRITE_BUFFER, I + 16, 4, &junk, 0, 1);
    glDrawArraysInstancedBaseInstance(GL_TRIANGLES, 6, 6, 1, 3);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);

    halves(&b, l, r);
    CHECK_MSG(KEY_IS(l, 1, 0, 0), "first draw %d,%d,%d, want red", l[0], l[1], l[2]);
    CHECK_MSG(KEY_IS(r, 0, 1, 0), "second draw %d,%d,%d, want green", r[0], r[1], r[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    halfTeardown(&b);
}

GPU_TEST(draw_indirect, an_instance_element_named_by_a_command_is_written_after_the_draw)
{
    static const ArraysCmd cmds[2] = { { 6, 1, 0, 5 }, { 6, 0, 0, 0 } };
    static const ArraysCmd right = { 6, 1, 6, 5 };
    static const GLuint one = 1, two = 2, junk = 7;
    const GLintptr C = 1024, I = 2048;
    HalfSetup b;
    unsigned char l[4], r[4];

    if (!halfSetup(&b, 1, I)) SKIP("no target");
    glBufferSubData(GL_COPY_WRITE_BUFFER, C, sizeof cmds, cmds);
    glBufferSubData(GL_COPY_WRITE_BUFFER, I + 20, 4, &one);
    primeTracking(GL_COPY_WRITE_BUFFER);

    GLuint waits = busyStat(MGL_STAT_GPU_WAITS);

    glClear(GL_COLOR_BUFFER_BIT);
    // the command is on the CPU, so its base instance names element 5 alone
    glMultiDrawArraysIndirect(GL_TRIANGLES, (const void *)C, 1, 0);
    BUSY_WRITE(GL_COPY_WRITE_BUFFER, I + 20, 4, &two, 1, 0);
    BUSY_WRITE(GL_COPY_WRITE_BUFFER, I + 24, 4, &junk, 0, 1);

    // a draw of no instances that reads the next command, so writing that
    // command is staged and the CPU does not hold it
    glDrawArraysIndirect(GL_TRIANGLES, (const void *)(C + 16));
    BUSY_WRITE(GL_COPY_WRITE_BUFFER, C + 16, 16, &right, 1, 0);
    glMultiDrawArraysIndirect(GL_TRIANGLES, (const void *)(C + 16), 1, 0);

    // that draw's elements are unknown: the whole tail of binding 6 is busy
    BUSY_WRITE(GL_COPY_WRITE_BUFFER, I + 28, 4, &junk, 1, 0);
    CHECK_EQ_UINT(busyStat(MGL_STAT_GPU_WAITS) - waits, 0);

    halves(&b, l, r);
    CHECK_MSG(KEY_IS(l, 1, 0, 0), "first draw %d,%d,%d, want red", l[0], l[1], l[2]);
    CHECK_MSG(KEY_IS(r, 0, 1, 0), "second draw %d,%d,%d, want green", r[0], r[1], r[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    halfTeardown(&b);
}

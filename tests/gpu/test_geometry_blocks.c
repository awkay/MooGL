/*
 * test_geometry_blocks.c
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
 * Geometry shaders that carry their varyings in a user-defined interface
 * block. The stage becomes a compute shader, where an in/out block is not
 * legal at all, so each member has to travel flattened and the block has to
 * be rebuilt for the fragment stage to link against.
 */

#include <stdlib.h>
#include <string.h>
#include "mgl_test.h"
#include "harness.h"

#define W 64
#define H 64

static GLuint compileOne(GLenum stage, const char *src, char *log, int log_size)
{
    GLuint sh = glCreateShader(stage);
    GLint ok = 0;

    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);

    if (!ok && log && log_size)
        glGetShaderInfoLog(sh, log_size, NULL, log);

    return ok ? sh : 0;
}

static GLuint linkVGF(const char *vs, const char *gs, const char *fs,
                      char *log, int log_size)
{
    GLuint prog = glCreateProgram();
    GLuint v, g, f;
    GLint ok = 0;

    if (log && log_size)
        log[0] = 0;

    v = compileOne(GL_VERTEX_SHADER, vs, log, log_size);
    g = compileOne(GL_GEOMETRY_SHADER, gs, log, log_size);
    f = compileOne(GL_FRAGMENT_SHADER, fs, log, log_size);

    if (!v || !g || !f)
        return 0;

    glAttachShader(prog, v);
    glAttachShader(prog, g);
    glAttachShader(prog, f);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);

    if (!ok && log && log_size)
        glGetProgramInfoLog(prog, log_size, NULL, log);

    return ok ? prog : 0;
}

static GLuint quadVAO(GLuint *vbo_out)
{
    static const GLfloat quad[12] = { -1,-1, 1,-1, -1,1,  1,-1, 1,1, -1,1 };
    GLuint vao = 0, vbo = 0;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(GLfloat), NULL);
    glEnableVertexAttribArray(0);

    *vbo_out = vbo;

    return vao;
}

// draws the program over the whole target and returns the centre pixel
static int drawAndRead(GLuint prog, unsigned char out[4])
{
    MGLTestTarget t;
    GLuint vao, vbo;
    unsigned char *px;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0))
        return 0;

    mgl_target_bind(&t);
    glUseProgram(prog);
    vao = quadVAO(&vbo);
    glViewport(0, 0, W, H);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    px = mgl_read_rgba8(&t);

    if (px)
    {
        mgl_pixel_at(px, &t, W / 2, H / 2, out);
        free(px);
    }

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);

    return px != NULL;
}

/* ---------- a block carried all the way through ---------- */

GPU_TEST(geometry_blocks, a_block_carries_its_members_across_the_stage)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "out Goku { vec4 tint; float gain; } goku;\n"
        "void main() {\n"
        "  goku.tint = vec4(0.0, 1.0, 0.0, 1.0);\n"
        "  goku.gain = 1.0;\n"
        "  gl_Position = vec4(p, 0.0, 1.0);\n"
        "}\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "in Goku { vec4 tint; float gain; } goku[];\n"
        "out Vegeta { vec4 tint; } vegeta;\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) {\n"
        "    vegeta.tint = goku[i].tint * goku[i].gain;\n"
        "    gl_Position = gl_in[i].gl_Position;\n"
        "    EmitVertex();\n"
        "  }\n"
        "  EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 460 core\n"
        "in Vegeta { vec4 tint; } vegeta;\n"
        "out vec4 o;\n"
        "void main() { o = vegeta.tint; }\n";
    GLuint prog;
    char log[4096];
    unsigned char c[4] = { 0 };

    prog = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "block geometry program did not link: %s", log);

    if (!prog) return;

    if (!drawAndRead(prog, c)) { glDeleteProgram(prog); SKIP("no target"); }

    CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);

    glDeleteProgram(prog);
}

/* ---------- a block member that is itself an array ---------- */

GPU_TEST(geometry_blocks, a_block_member_can_be_an_array)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "out Goku { float ch[3]; } goku;\n"
        "void main() {\n"
        "  goku.ch[0] = 0.0; goku.ch[1] = 1.0; goku.ch[2] = 0.0;\n"
        "  gl_Position = vec4(p, 0.0, 1.0);\n"
        "}\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "in Goku { float ch[3]; } goku[];\n"
        "out Vegeta { float ch[3]; } vegeta;\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) {\n"
        "    vegeta.ch[0] = goku[i].ch[0];\n"
        "    vegeta.ch[1] = goku[i].ch[1];\n"
        "    vegeta.ch[2] = goku[i].ch[2];\n"
        "    gl_Position = gl_in[i].gl_Position;\n"
        "    EmitVertex();\n"
        "  }\n"
        "  EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 460 core\n"
        "in Vegeta { float ch[3]; } vegeta;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(vegeta.ch[0], vegeta.ch[1], vegeta.ch[2], 1.0); }\n";
    GLuint prog;
    char log[4096];
    unsigned char c[4] = { 0 };

    prog = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "array-member block did not link: %s", log);

    if (!prog) return;

    if (!drawAndRead(prog, c)) { glDeleteProgram(prog); SKIP("no target"); }

    CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);

    glDeleteProgram(prog);
}

/* ---------- an explicit location has to survive the rewrite ---------- */

GPU_TEST(geometry_blocks, an_explicit_location_survives_the_rewrite)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 7) out vec4 tint;\n"
        "void main() { tint = vec4(0,1,0,1); gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "layout(location = 7) in vec4 tint[];\n"
        "layout(location = 3) out vec4 outTint;\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) {\n"
        "    outTint = tint[i];\n"
        "    gl_Position = gl_in[i].gl_Position;\n"
        "    EmitVertex();\n"
        "  }\n"
        "  EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(location = 3) in vec4 outTint;\n"
        "out vec4 o;\n"
        "void main() { o = outTint; }\n";
    GLuint prog;
    char log[4096];
    unsigned char c[4] = { 0 };

    prog = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "explicit-location geometry program did not link: %s", log);

    if (!prog) return;

    if (!drawAndRead(prog, c)) { glDeleteProgram(prog); SKIP("no target"); }

    CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);

    glDeleteProgram(prog);
}

/* ---------- a location shared through component= ---------- */

// The pass-through rebuilds every output with its location. Two outputs on one
// location without their components overlap, and the generated shader will
// not compile at all.
GPU_TEST(geometry_blocks, a_location_shared_through_component_survives_the_rewrite)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 0, component = 0) out vec3 a;\n"
        "layout(location = 0, component = 3) out float b;\n"
        "void main() { a = vec3(0.0, 0.5, 0.0); b = 2.0; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "layout(location = 0, component = 0) in vec3 a[];\n"
        "layout(location = 0, component = 3) in float b[];\n"
        "layout(location = 0, component = 0) flat out vec3 ga;\n"
        "layout(location = 0, component = 3) flat out float gb;\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) {\n"
        "    ga = a[i]; gb = b[i];\n"
        "    gl_Position = gl_in[i].gl_Position;\n"
        "    EmitVertex();\n"
        "  }\n"
        "  EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(location = 0, component = 0) flat in vec3 ga;\n"
        "layout(location = 0, component = 3) flat in float gb;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(ga.x, ga.y * gb, ga.z, 1.0); }\n";
    GLuint prog;
    char log[4096];
    unsigned char c[4] = { 0 };

    prog = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "component-sharing geometry program did not link: %s", log);

    if (!prog) return;

    if (!drawAndRead(prog, c)) { glDeleteProgram(prog); SKIP("no target"); }

    CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);

    glDeleteProgram(prog);
}

/* ---------- GLSL 4.20's relaxed qualifiers ---------- */

// Qualifiers may come in any order and a declaration may carry several layout
// groups, the later value winning. The rewrite only read a layout group at the
// front of a declaration, so these stayed behind in the compute shader, where
// an "in" is not legal at all.
GPU_TEST(geometry_blocks, qualifiers_in_any_order_and_repeated_layouts)
{
    static const char *vs =
        "#version 420\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 2) out vec4 tint;\n"
        "void main() { tint = vec4(0, 1, 0, 1); gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 420\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 1) layout(max_vertices = 3) out;\n"
        "in layout(location = 5) layout(location = 2) vec4 tint[];\n"
        "out layout(location = 4) flat layout(location = 1) vec4 outTint;\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) {\n"
        "    outTint = tint[i];\n"
        "    gl_Position = gl_in[i].gl_Position;\n"
        "    EmitVertex();\n"
        "  }\n"
        "}\n";
    static const char *fs =
        "#version 420\n"
        "layout(location = 1) flat in vec4 outTint;\n"
        "out vec4 o;\n"
        "void main() { o = outTint; }\n";
    GLuint prog;
    char log[4096];
    unsigned char c[4] = { 0 };

    prog = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "4.20 qualifier program did not link: %s", log);

    if (!prog) return;

    // three vertices only fit if the later max_vertices won
    if (!drawAndRead(prog, c)) { glDeleteProgram(prog); SKIP("no target"); }

    CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);

    glDeleteProgram(prog);
}

/* ---------- arrays of arrays in and out of the stage ---------- */

// A plain array of arrays and a block array of arrays on both sides of the
// geometry stage. The rewrite dropped every size after the first.
GPU_TEST(geometry_blocks, arrays_of_arrays_cross_the_stage)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "out float a[2][2];\n"
        "out Goku { float f; } goku[2][2];\n"
        "void main() {\n"
        "  a[0][0] = 0.0; a[0][1] = 1.0; a[1][0] = 0.0; a[1][1] = 0.0;\n"
        "  goku[0][0].f = 0.0; goku[0][1].f = 0.0; goku[1][0].f = 1.0; goku[1][1].f = 0.0;\n"
        "  gl_Position = vec4(p, 0.0, 1.0);\n"
        "}\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "in float a[][2][2];\n"
        "in Goku { float f; } goku[][2][2];\n"
        "out float b[2][2];\n"
        "out Vegeta { float f; } vegeta[2][2];\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) {\n"
        "    for (int j = 0; j < 2; j++)\n"
        "      for (int k = 0; k < 2; k++) { b[j][k] = a[i][j][k]; vegeta[j][k].f = goku[i][j][k].f; }\n"
        "    gl_Position = gl_in[i].gl_Position;\n"
        "    EmitVertex();\n"
        "  }\n"
        "  EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 460 core\n"
        "in float b[2][2];\n"
        "in Vegeta { float f; } vegeta[2][2];\n"
        "out vec4 o;\n"
        "void main() { o = vec4(b[0][0] + b[1][1], b[0][1], vegeta[1][0].f, 1.0); }\n";
    GLuint prog;
    char log[4096];
    unsigned char c[4] = { 0 };

    prog = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "arrays-of-arrays geometry program did not link: %s", log);

    if (!prog) return;

    if (!drawAndRead(prog, c)) { glDeleteProgram(prog); SKIP("no target"); }

    CHECK_MSG(c[0] < 30 && c[1] > 220 && c[2] > 220, "centre = %d,%d,%d - want 0,255,255", c[0], c[1], c[2]);

    glDeleteProgram(prog);
}

/* ---------- names, structs and unwritten inputs ---------- */

// The capture matched a geometry input to the vertex output by name, but a
// trailing digit was taken for an array size, so it fell back to the first
// output at that location whatever its component.
GPU_TEST(geometry_blocks, names_ending_in_digits_keep_their_components)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 0, component = 0) out float s0;\n"
        "layout(location = 0, component = 1) out vec3 v1;\n"
        "void main() { s0 = 0.25; v1 = vec3(0.5, 0.75, 1.0); gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "layout(location = 0, component = 0) in float s0[];\n"
        "layout(location = 0, component = 1) in vec3 v1[];\n"
        "flat out float ok;\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) {\n"
        "    ok = s0[i] == 0.25 && v1[i] == vec3(0.5, 0.75, 1.0) ? 1.0 : 0.0;\n"
        "    gl_Position = gl_in[i].gl_Position;\n"
        "    EmitVertex();\n"
        "  }\n"
        "}\n";
    static const char *fs =
        "#version 460 core\nflat in float ok;\nout vec4 o;\nvoid main() { o = vec4(0.0, ok, 0.0, 1.0); }\n";
    char log[4096];
    unsigned char c[4] = { 0 };
    GLuint prog = linkVGF(vs, gs, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "did not link: %s", log);
    if (!prog) return;
    if (!drawAndRead(prog, c)) { glDeleteProgram(prog); SKIP("no target"); }
    CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);
    glDeleteProgram(prog);
}

// Struct varyings in and out of the geometry stage: an input struct, an
// output array of one struct holding a struct, written whole.
GPU_TEST(geometry_blocks, struct_varyings_cross_the_stage)
{
    static const char *vs =
        "#version 460 core\n"
        "struct In { float a; vec2 b; };\n"
        "layout(location = 0) in vec2 p;\n"
        "out In vin;\n"
        "void main() { vin.a = 0.25; vin.b = vec2(0.5, 0.75); gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "struct In { float a; vec2 b; };\n"
        "struct Inner { float a; vec2 b; };\n"
        "struct Outer { Inner i; float c; };\n"
        "in In vin[];\n"
        "out Outer g[1];\n"
        "void main() {\n"
        "  for (int k = 0; k < 3; k++) {\n"
        "    Inner t = Inner(vin[k].a, vin[k].b);\n"
        "    g[0].i = t;\n"
        "    g[0].c = 1.0;\n"
        "    gl_Position = gl_in[k].gl_Position;\n"
        "    EmitVertex();\n"
        "  }\n"
        "}\n";
    static const char *fs =
        "#version 460 core\n"
        "struct Inner { float a; vec2 b; };\n"
        "struct Outer { Inner i; float c; };\n"
        "in Outer g[1];\n"
        "out vec4 o;\n"
        "void main() {\n"
        "  bool ok = abs(g[0].i.a - 0.25) < 0.001 && abs(g[0].i.b.y - 0.75) < 0.001 && abs(g[0].c - 1.0) < 0.001;\n"
        "  o = vec4(0.0, ok ? 1.0 : 0.0, 0.0, 1.0);\n"
        "}\n";
    char log[4096];
    unsigned char c[4] = { 0 };
    GLuint prog = linkVGF(vs, gs, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "did not link: %s", log);
    if (!prog) return;
    if (!drawAndRead(prog, c)) { glDeleteProgram(prog); SKIP("no target"); }
    CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);
    glDeleteProgram(prog);
}

// GL leaves an input block the vertex stage never writes undefined; it links.
GPU_TEST(geometry_blocks, an_input_block_nobody_writes_still_links)
{
    static const char *vs =
        "#version 460 core\nlayout(location = 0) in vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "in Goku { vec4 v; } goku[];\n"
        "out vec4 g;\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) {\n"
        "    g = vec4(0.0, 1.0, 0.0, 1.0) + goku[i].v * 0.0;\n"
        "    gl_Position = gl_in[i].gl_Position;\n"
        "    EmitVertex();\n"
        "  }\n"
        "}\n";
    static const char *fs = "#version 460 core\nin vec4 g;\nout vec4 o;\nvoid main() { o = g; }\n";
    char log[4096];
    unsigned char c[4] = { 0 };
    GLuint prog = linkVGF(vs, gs, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "did not link: %s", log);
    if (!prog) return;
    if (!drawAndRead(prog, c)) { glDeleteProgram(prog); SKIP("no target"); }
    CHECK_MSG(c[1] > 200, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);
    glDeleteProgram(prog);
}

// A geometry output block member with its own location keeps it on the way
// to a separate fragment program, which matches by location.
GPU_TEST(geometry_blocks, a_block_member_location_survives_the_rewrite)
{
    static const char *vs =
        "#version 460 core\nlayout(location = 0) in vec2 p;\n"
        "out gl_PerVertex { vec4 gl_Position; };\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "in gl_PerVertex { vec4 gl_Position; } gl_in[];\n"
        "out gl_PerVertex { vec4 gl_Position; };\n"
        "layout(location = 4) out B { vec4 fifth; layout(location = 2) vec4 third; vec4 fourth; } b;\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) {\n"
        "    b.fifth = vec4(5); b.third = vec4(3); b.fourth = vec4(4);\n"
        "    gl_Position = gl_in[i].gl_Position;\n"
        "    EmitVertex();\n"
        "  }\n"
        "}\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(location = 2) in vec4 third;\n"
        "layout(location = 3) in vec4 fourth;\n"
        "layout(location = 4) in vec4 fifth;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0.0, third.x == 3.0 && fourth.x == 4.0 && fifth.x == 5.0 ? 1.0 : 0.0, 0.0, 1.0); }\n";
    GLuint v = glCreateShaderProgramv(GL_VERTEX_SHADER, 1, &vs);
    GLuint g = glCreateShaderProgramv(GL_GEOMETRY_SHADER, 1, &gs);
    GLuint f = glCreateShaderProgramv(GL_FRAGMENT_SHADER, 1, &fs);
    GLuint pipe = 0;
    unsigned char c[4] = { 0 };

    glGenProgramPipelines(1, &pipe);
    glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, v);
    glUseProgramStages(pipe, GL_GEOMETRY_SHADER_BIT, g);
    glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, f);
    glBindProgramPipeline(pipe);
    if (!drawAndRead(0, c)) SKIP("no target");
    CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);
    glBindProgramPipeline(0);
    glDeleteProgramPipelines(1, &pipe);
    glDeleteProgram(v);
    glDeleteProgram(g);
    glDeleteProgram(f);
}

/* ---------- the built-in block, redeclared ---------- */

// Green on the right of the quad, and on the left too unless `clipped`.
static void checkHalves(GLuint prog, int clipped, const char *what)
{
    MGLTestTarget t;
    GLuint vao, vbo;
    unsigned char *px, l[4] = { 0 }, r[4] = { 0 };

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glUseProgram(prog);
    vao = quadVAO(&vbo);
    glViewport(0, 0, W, H);
    glEnable(GL_CLIP_DISTANCE0);
    glEnable(GL_CLIP_DISTANCE1);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_CLIP_DISTANCE0);
    glDisable(GL_CLIP_DISTANCE1);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, W / 4, H / 2, l);
        mgl_pixel_at(px, &t, 3 * W / 4, H / 2, r);
        free(px);
    }

    CHECK_MSG(r[1] > 200 && r[0] < 60, "%s: right %d,%d,%d - want green", what, r[0], r[1], r[2]);
    if (clipped)
        CHECK_MSG(l[0] > 200 && l[1] < 60, "%s: left %d,%d,%d - want it clipped away", what, l[0], l[1], l[2]);
    else
        CHECK_MSG(l[1] > 200 && l[0] < 60, "%s: left %d,%d,%d - want green", what, l[0], l[1], l[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* GLSL 4.60 section 7.1.1: a stage may redeclare gl_PerVertex with only the
   members it uses, on either side of a stage boundary, and size the clip and
   cull arrays there; the stage on the other side need not do the same. */
GPU_TEST(geometry_blocks, a_redeclared_per_vertex_block_links_and_draws)
{
#define VS_HEAD "#version 460 core\nlayout(location = 0) in vec2 p;\n"
#define GS_HEAD "#version 460 core\nlayout(triangles) in;\nlayout(triangle_strip, max_vertices = 3) out;\n"
    static const char *fs =
        "#version 460 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    static const char *vs_plain = VS_HEAD "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *vs_clip =
        VS_HEAD "out float gl_ClipDistance[2];\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); gl_ClipDistance[0] = 1.0; gl_ClipDistance[1] = p.x; }\n";
    static const char *vs_block =
        VS_HEAD "out gl_PerVertex { vec4 gl_Position; };\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *vs_block_clip =
        VS_HEAD "out gl_PerVertex { invariant vec4 gl_Position; float gl_ClipDistance[2]; };\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); gl_ClipDistance[0] = 1.0; gl_ClipDistance[1] = p.x; }\n";
    static const char *gs_plain =
        GS_HEAD "void main() {\n"
        "  for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); }\n"
        "  EndPrimitive();\n}\n";
    static const char *gs_in =
        GS_HEAD "in gl_PerVertex { vec4 gl_Position; } gl_in[];\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); }\n"
        "  EndPrimitive();\n}\n";
    // the size is what lets the shader index the array with a variable
    static const char *gs_in_clip =
        GS_HEAD "in gl_PerVertex { vec4 gl_Position; float gl_ClipDistance[2]; } gl_in[];\n"
        "out float gl_ClipDistance[2];\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) {\n"
        "    gl_Position = gl_in[i].gl_Position;\n"
        "    for (int j = 0; j < gl_in[i].gl_ClipDistance.length(); j++) gl_ClipDistance[j] = gl_in[i].gl_ClipDistance[j];\n"
        "    EmitVertex();\n"
        "  }\n"
        "  EndPrimitive();\n}\n";
    static const char *gs_both =
        GS_HEAD "in gl_PerVertex { vec4 gl_Position; float gl_ClipDistance[2]; } gl_in[];\n"
        "out gl_PerVertex { vec4 gl_Position; float gl_ClipDistance[2]; };\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) {\n"
        "    gl_Position = gl_in[i].gl_Position;\n"
        "    for (int j = 0; j < 2; j++) gl_ClipDistance[j] = gl_in[i].gl_ClipDistance[j];\n"
        "    EmitVertex();\n"
        "  }\n"
        "  EndPrimitive();\n}\n";
    static const char *gs_out =
        GS_HEAD "out gl_PerVertex { vec4 gl_Position; };\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); }\n"
        "  EndPrimitive();\n}\n";
    const struct { const char *what, *vs, *gs; int clipped; } cases[] = {
        { "geometry input redeclared", vs_plain, gs_in, 0 },
        { "geometry input redeclared with sized clip distances", vs_clip, gs_in_clip, 1 },
        { "vertex output redeclared", vs_block, gs_plain, 0 },
        { "vertex output redeclared, no geometry stage", vs_block, NULL, 0 },
        { "both sides redeclared with clip distances", vs_block_clip, gs_both, 1 },
        { "geometry output redeclared", vs_plain, gs_out, 0 },
    };

    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++)
    {
        char log[4096] = "";
        GLuint prog;

        if (cases[c].gs)
            prog = linkVGF(cases[c].vs, cases[c].gs, fs, log, sizeof log);
        else
        {
            GLuint v = compileOne(GL_VERTEX_SHADER, cases[c].vs, log, sizeof log);
            GLuint f = compileOne(GL_FRAGMENT_SHADER, fs, log, sizeof log);
            GLint ok = 0;

            prog = glCreateProgram();
            if (v && f)
            {
                glAttachShader(prog, v);
                glAttachShader(prog, f);
                glLinkProgram(prog);
                glGetProgramiv(prog, GL_LINK_STATUS, &ok);
                if (!ok)
                    glGetProgramInfoLog(prog, sizeof log, NULL, log);
            }
            if (!ok)
            {
                glDeleteProgram(prog);
                prog = 0;
            }
        }

        CHECK_MSG(prog != 0, "%s: did not link: %s", cases[c].what, log);
        if (!prog)
            continue;

        checkHalves(prog, cases[c].clipped, cases[c].what);
        glDeleteProgram(prog);
    }
#undef VS_HEAD
#undef GS_HEAD
}

/* A program that does not link says why, naming what does not match. */
GPU_TEST(geometry_blocks, a_failed_link_says_why)
{
    static const char *vs_block =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "out Goku { vec4 tint; } goku;\n"
        "void main() { goku.tint = vec4(1.0); gl_Position = vec4(p, 0.0, 1.0); }\n";
    // the same block, with a member of another name
    static const char *gs_block =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "in Goku { vec4 shade; } goku[];\n"
        "out vec4 c;\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) { c = goku[i].shade; gl_Position = gl_in[i].gl_Position; EmitVertex(); }\n"
        "  EndPrimitive();\n}\n";
    static const char *fs_block =
        "#version 460 core\n"
        "in vec4 c;\n"
        "out vec4 o;\n"
        "void main() { o = c; }\n";
    static const char *vs_clip =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "out float gl_ClipDistance[2];\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); gl_ClipDistance[0] = 1.0; gl_ClipDistance[1] = 1.0; }\n";
    // three where the vertex stage wrote two
    static const char *gs_clip =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "in gl_PerVertex { vec4 gl_Position; float gl_ClipDistance[3]; } gl_in[];\n"
        "out vec4 c;\n"
        "void main() {\n"
        "  for (int i = 0; i < 3; i++) {\n"
        "    c = vec4(gl_in[i].gl_ClipDistance[2]); gl_Position = gl_in[i].gl_Position; EmitVertex();\n"
        "  }\n"
        "  EndPrimitive();\n}\n";
    const struct { const char *vs, *gs, *names; } cases[] = {
        { vs_block, gs_block, "Goku" },
        { vs_clip, gs_clip, "gl_ClipDistance" },
    };

    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++)
    {
        char log[4096] = "";
        GLuint prog = linkVGF(cases[c].vs, cases[c].gs, fs_block, log, sizeof log);

        CHECK_MSG(prog == 0, "%s: stages that do not match linked", cases[c].names);
        if (prog)
        {
            glDeleteProgram(prog);
            continue;
        }

        CHECK_MSG(strstr(log, cases[c].names) != NULL, "%s: the info log does not name it: [%s]",
                  cases[c].names, log);
    }

    mgl_drain_errors();
}

// The info log counts lines as the application wrote them, whatever MGL does
// to a gl_PerVertex redeclaration that spans several: dropped, shortened to
// the members it sizes, or filled out.
GPU_TEST(geometry_blocks, a_redeclared_per_vertex_block_keeps_the_log_lines)
{
    static const char *const blocks[3] = {
        "out gl_PerVertex\n{\n    vec4 gl_Position;\n};\n",
        "out gl_PerVertex\n{\n    vec4 gl_Position;\n    float gl_ClipDistance[2];\n};\n",
        "out gl_PerVertex\n{\n    vec4 gl_Position;\n    layout(xfb_offset = 0) float gl_PointSize;\n};\n",
    };
    static const char *const what[3] = { "dropped", "shortened", "filled out" };

    for (int k = 0; k < 3; k++)
    {
        char src[1024], log[2048] = "", want[64];
        int lines = 2;

        for (const char *c = blocks[k]; *c; c++)
            lines += *c == '\n';

        // the error sits on the line after a blank one after the block
        snprintf(src, sizeof src,
                 "#version 460 core\n"
                 "layout(location = 0) in vec2 p;\n"
                 "%s"
                 "\n"
                 "void main() { gl_Position = vec4(p, 0.0, 1.0) + undefined_here; }\n", blocks[k]);
        snprintf(want, sizeof want, "0:%d:", lines + 2);

        GLuint sh = glCreateShader(GL_VERTEX_SHADER);
        const char *s = src;
        GLint ok = GL_TRUE;

        glShaderSource(sh, 1, &s, NULL);
        glCompileShader(sh);
        glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        glGetShaderInfoLog(sh, sizeof log, NULL, log);
        CHECK_MSG(ok == GL_FALSE, "%s: the shader compiled", what[k]);
        CHECK_MSG(strstr(log, want) != NULL, "%s: the log does not put the error at %s:\n%s", what[k], want, log);
        glDeleteShader(sh);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

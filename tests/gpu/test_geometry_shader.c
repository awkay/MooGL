/*
 * test_geometry_shader.c
 * Copyright (C) The MooGL Project
 *
 * Geometry shaders. Metal has no geometry stage, so MGL rewrites the shader
 * into a compute kernel with a generated vertex shader in front of the
 * rasteriser -- which means the tests here have to check that vertices come
 * out, not that the program linked.
 */

#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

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

static GLuint pointsVAO(const GLfloat *pts, size_t bytes, GLuint *vbo_out)
{
    GLuint vao, vbo;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)bytes, pts, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);

    if (vbo_out)
        *vbo_out = vbo;

    return vao;
}

static int countWhere(const MGLTestTarget *t, int r_min, int r_max, int g_min, int g_max)
{
    unsigned char *px = mgl_read_rgba8(t);
    int n = 0;

    if (px == NULL)
        return -1;

    for (int i = 0; i < t->width * t->height; i++)
        if (px[i * 4] >= r_min && px[i * 4] <= r_max &&
            px[i * 4 + 1] >= g_min && px[i * 4 + 1] <= g_max)
            n++;

    free(px);

    return n;
}

/* ---------- one point in, one quad out ---------- */

// Nothing but a geometry stage turns two vertices into two filled squares,
// so the pixel count is the whole test.
GPU_TEST(geometry_shader, point_becomes_a_quad)
{
    static const GLfloat pts[4] = { 0.0f, 0.0f, 0.5f, 0.5f };
    static const char *vs =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 0) out vec4 vcol;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); vcol = vec4(0,1,0,1); }\n";
    static const char *gs =
        "#version 410\n"
        "layout(points) in;\n"
        "layout(triangle_strip, max_vertices = 4) out;\n"
        "layout(location = 0) in vec4 vcol[];\n"
        "layout(location = 0) out vec4 gcol;\n"
        "void main() {\n"
        "    vec4 c = gl_in[0].gl_Position;\n"
        "    for (int i = 0; i < 4; i++) {\n"
        "        gl_Position = c + vec4(float(i & 1) * 0.5 - 0.25,\n"
        "                               float(i >> 1) * 0.5 - 0.25, 0.0, 0.0);\n"
        "        gcol = vcol[0];\n"
        "        EmitVertex();\n"
        "    }\n"
        "    EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 410\n"
        "layout(location = 0) in vec4 gcol;\n"
        "out vec4 o;\n"
        "void main() { o = gcol; }\n";
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    char log[2048];
    int green;
    unsigned char *px, c[4];

    prog = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "geometry program did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
    {
        CHECK(0);
        return;
    }

    mgl_target_bind(&t);
    glUseProgram(prog);
    vao = pointsVAO(pts, sizeof pts, &vbo);
    glViewport(0, 0, 64, 64);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_POINTS, 0, 2);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // each quad is a quarter of the target's width and height
    green = countWhere(&t, 0, 60, 200, 255);
    CHECK_MSG(green > 400 && green < 700,
              "two quads should be about 512 pixels, counted %d", green);

    px = mgl_read_rgba8(&t);

    if (px)
    {
        mgl_pixel_at(px, &t, 32, 32, c);
        CHECK_MSG(c[1] > 200, "the first quad is missing from the centre");
        mgl_pixel_at(px, &t, 48, 48, c);
        CHECK_MSG(c[1] > 200, "the second quad is missing");
        mgl_pixel_at(px, &t, 2, 60, c);
        CHECK_MSG(c[0] > 200 && c[1] < 60, "the corner should still be the clear colour");
        free(px);
    }

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- a geometry shader that passes triangles straight through ---------- */

GPU_TEST(geometry_shader, triangle_passthrough_covers_the_target)
{
    static const GLfloat quad[12] = { -1,-1, 1,-1, -1,1,  1,-1, 1,1, -1,1 };
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "void main() {\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        gl_Position = gl_in[i].gl_Position;\n"
        "        EmitVertex();\n"
        "    }\n"
        "    EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 460 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0,1,0,1); }\n";
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    char log[2048];
    int green;

    prog = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "passthrough geometry program did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
    {
        CHECK(0);
        return;
    }

    mgl_target_bind(&t);
    glUseProgram(prog);
    vao = pointsVAO(quad, sizeof quad, &vbo);
    glViewport(0, 0, 64, 64);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    green = countWhere(&t, 0, 60, 200, 255);
    CHECK_MSG(green == 64 * 64, "passthrough covered %d of 4096 pixels", green);

    // with the raster off nothing reaches the target
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_RASTERIZER_DISCARD);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_RASTERIZER_DISCARD);
    green = countWhere(&t, 0, 60, 200, 255);
    CHECK_MSG(green == 0, "with the raster off %d pixels were drawn", green);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- a shader that emits nothing draws nothing ---------- */

GPU_TEST(geometry_shader, emitting_nothing_leaves_the_target_alone)
{
    static const GLfloat quad[12] = { -1,-1, 1,-1, -1,1,  1,-1, 1,1, -1,1 };
    static const char *vs =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 410\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "void main() { }\n";
    static const char *fs =
        "#version 410\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0,1,0,1); }\n";
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    char log[2048];
    int green;

    prog = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "empty geometry program did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
    {
        CHECK(0);
        return;
    }

    mgl_target_bind(&t);
    glUseProgram(prog);
    vao = pointsVAO(quad, sizeof quad, &vbo);
    glViewport(0, 0, 64, 64);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // the slots the shader never wrote must not become stray primitives
    green = countWhere(&t, 0, 60, 200, 255);
    CHECK_MSG(green == 0, "a shader that emits nothing drew %d pixels", green);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- the limits a geometry shader is written against ---------- */

GPU_TEST(geometry_shader, limits_meet_the_floor)
{
    static const struct { const char *name; GLenum e; GLint floor_value; } req[] = {
        { "GL_MAX_GEOMETRY_OUTPUT_VERTICES",         0x8DE0, 256 },
        { "GL_MAX_GEOMETRY_TOTAL_OUTPUT_COMPONENTS", 0x8DE1, 1024 },
        { "GL_MAX_GEOMETRY_INPUT_COMPONENTS",        0x9123, 64 },
        { "GL_MAX_GEOMETRY_OUTPUT_COMPONENTS",       0x9124, 128 },
        { "GL_MAX_GEOMETRY_SHADER_INVOCATIONS",      0x8E5A, 32 },
        { "GL_MAX_GEOMETRY_TEXTURE_IMAGE_UNITS",     0x8C29, 16 },
        { "GL_MAX_GEOMETRY_IMAGE_UNIFORMS",          0x90CD, 8 },
        { "GL_MAX_GEOMETRY_UNIFORM_COMPONENTS",      0x8DDF, 1024 },
        { "GL_MAX_VERTEX_STREAMS",                   0x8E71, 1 },
        { "GL_MAX_VARYING_COMPONENTS",               0x8B4B, 60 },
        { "GL_MAX_COMBINED_GEOMETRY_UNIFORM_COMPONENTS", 0x8A32, 1024 },
        { "GL_MAX_COMBINED_VERTEX_UNIFORM_COMPONENTS",   0x8A31, 1024 },
        { "GL_MAX_COMBINED_FRAGMENT_UNIFORM_COMPONENTS", 0x8A33, 1024 },
    };

    for (unsigned i = 0; i < sizeof req / sizeof *req; i++)
    {
        GLint v = -1;

        mgl_drain_errors();
        glGetIntegerv(req[i].e, &v);

        CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR, "%s was not answered", req[i].name);
        CHECK_MSG(v >= req[i].floor_value, "%s reports %d, floor is %d",
                  req[i].name, v, req[i].floor_value);
    }
}

// Records what each gl_in[] slot holds, one point per slot, so a test can
// read back exactly which vertices the geometry stage was handed.
static GLuint linkRecorder(const char *layout_in, int n_in)
{
    static const char *vs =
        "#version 430 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 430 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(1.0); }\n";
    char gs[512], log[2048] = "";
    const char *names[] = { "got" };
    GLint ok = 0;

    snprintf(gs, sizeof gs,
             "#version 430 core\n"
             "layout(%s) in;\n"
             "layout(points, max_vertices = %d) out;\n"
             "out float got;\n"
             "void main() {\n"
             "    for (int i = 0; i < %d; i++) { got = gl_in[i].gl_Position.x; EmitVertex(); }\n"
             "}\n", layout_in, n_in, n_in);

    GLuint prog = glCreateProgram();
    GLuint v = compileOne(GL_VERTEX_SHADER, vs, log, sizeof log);
    GLuint g = compileOne(GL_GEOMETRY_SHADER, gs, log, sizeof log);
    GLuint f = compileOne(GL_FRAGMENT_SHADER, fs, log, sizeof log);

    CHECK_MSG(v && g && f, "did not compile: %s", log);
    if (!v || !g || !f)
        return 0;

    glAttachShader(prog, v);
    glAttachShader(prog, g);
    glAttachShader(prog, f);
    glTransformFeedbackVaryings(prog, 1, names, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok)
        glGetProgramInfoLog(prog, sizeof log, NULL, log);
    CHECK_MSG(ok, "did not link: %s", log);

    return ok ? prog : 0;
}

// Vertex n sits at x = n, so what was recorded names the vertices directly.
static void recordDrawN(GLuint prog, GLenum mode, int n_verts, const void *indices, GLenum itype,
                        int n_draw, GLint base, GLsizei instances, GLfloat *out, int n_out)
{
    GLfloat pts[32][2];
    GLuint vao, vbo, ebo = 0, xfb;

    for (int k = 0; k < n_verts; k++)
    {
        pts[k][0] = (GLfloat)k;
        pts[k][1] = 0.0f;
    }

    vao = pointsVAO(&pts[0][0], sizeof(GLfloat) * 2 * (size_t)n_verts, &vbo);

    if (indices)
    {
        glGenBuffers(1, &ebo);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, n_draw * (itype == GL_UNSIGNED_SHORT ? 2 : 4), indices, GL_STATIC_DRAW);
    }

    glGenBuffers(1, &xfb);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, xfb);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, sizeof(GLfloat) * (size_t)n_out, NULL, GL_STATIC_READ);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, xfb);

    glUseProgram(prog);
    glEnable(GL_RASTERIZER_DISCARD);
    glBeginTransformFeedback(GL_POINTS);

    if (indices)
        glDrawElementsInstancedBaseVertex(mode, n_draw, itype, NULL, instances, base);
    else
        glDrawArraysInstanced(mode, 0, n_draw, instances);

    glEndTransformFeedback();
    glDisable(GL_RASTERIZER_DISCARD);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof(GLfloat) * (size_t)n_out, out);

    glUseProgram(0);
    glDeleteBuffers(1, &xfb);
    if (ebo)
        glDeleteBuffers(1, &ebo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
}

static void recordDraw(GLuint prog, GLenum mode, int n_verts, const void *indices, GLenum itype,
                       int n_draw, GLint base, GLfloat *out, int n_out)
{
    recordDrawN(prog, mode, n_verts, indices, itype, n_draw, base, 1, out, n_out);
}

// Indices may name any vertex, not just the first `count`, and the base vertex
// moves all of them.
GPU_TEST(geometry_shader, indexed_adjacency_reads_the_named_vertices)
{
    GLuint prog = linkRecorder("lines_adjacency", 4);

    if (!prog)
        return;

    static const GLuint idx32[8] = { 9, 3, 7, 1, 11, 0, 2, 5 };
    static const GLushort idx16[8] = { 9, 3, 7, 1, 11, 0, 2, 5 };
    GLfloat got[8];

    for (int wide = 0; wide < 2; wide++)
    {
        memset(got, 0, sizeof got);
        recordDraw(prog, GL_LINES_ADJACENCY, 13, wide ? (const void *)idx32 : (const void *)idx16,
                   wide ? GL_UNSIGNED_INT : GL_UNSIGNED_SHORT, 8, 1, got, 8);

        for (int k = 0; k < 8; k++)
            CHECK_MSG(got[k] == (GLfloat)(idx32[k] + 1), "%s index %d recorded vertex %g, want %u",
                      wide ? "32 bit" : "16 bit", k, got[k], idx32[k] + 1);
    }

    glDeleteProgram(prog);
}

// GL 4.6 table 10.1: a strip with adjacency hands each triangle its six
// vertices in an order that depends on its place in the strip.
GPU_TEST(geometry_shader, triangle_strip_adjacency_follows_the_table)
{
    GLuint prog = linkRecorder("triangles_adjacency", 6);

    if (!prog)
        return;

    // first, odd middle, even middle, odd last
    static const int want[24] = { 0, 1, 2, 6, 4, 3,    4, 0, 2, 5, 6, 8,
                                  4, 2, 6, 10, 8, 7,   8, 4, 6, 9, 10, 11 };
    GLfloat got[24];

    memset(got, 0, sizeof got);
    recordDraw(prog, GL_TRIANGLE_STRIP_ADJACENCY, 12, NULL, 0, 12, 0, got, 24);

    for (int k = 0; k < 24; k++)
        CHECK_MSG(got[k] == (GLfloat)want[k], "triangle %d slot %d recorded vertex %g, want %d",
                  k / 6, k % 6, got[k], want[k]);

    glDeleteProgram(prog);
}

// Every instance runs the vertex stage again, and the geometry stage sees
// that instance's vertices, not the first instance's.
GPU_TEST(geometry_shader, instances_each_reach_the_geometry_stage)
{
    static const char *vs =
        "#version 430 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p.x + float(gl_InstanceID) * 100.0, 0.0, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 430 core\n"
        "layout(lines) in;\n"
        "layout(points, max_vertices = 2) out;\n"
        "out float got;\n"
        "void main() {\n"
        "    got = gl_in[0].gl_Position.x; EmitVertex();\n"
        "    got = gl_in[1].gl_Position.x; EmitVertex();\n"
        "}\n";
    static const char *fs =
        "#version 430 core\nout vec4 o;\nvoid main() { o = vec4(1.0); }\n";
    const char *names[] = { "got" };
    char log[2048] = "";
    GLint ok = 0;
    GLuint prog = glCreateProgram();
    GLuint v = compileOne(GL_VERTEX_SHADER, vs, log, sizeof log);
    GLuint g = compileOne(GL_GEOMETRY_SHADER, gs, log, sizeof log);
    GLuint f = compileOne(GL_FRAGMENT_SHADER, fs, log, sizeof log);

    CHECK_MSG(v && g && f, "did not compile: %s", log);
    if (!v || !g || !f)
        return;

    glAttachShader(prog, v);
    glAttachShader(prog, g);
    glAttachShader(prog, f);
    glTransformFeedbackVaryings(prog, 1, names, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);
    if (!ok)
        return;

    static const GLuint idx[4] = { 3, 1, 2, 0 };
    GLfloat got[12];

    // arrays: 3 instances of two lines over vertices 0..3
    memset(got, 0, sizeof got);
    recordDrawN(prog, GL_LINES, 4, NULL, 0, 4, 0, 3, got, 12);

    for (int k = 0; k < 12; k++)
        CHECK_MSG(got[k] == (GLfloat)((k / 4) * 100 + k % 4), "arrays: output %d is %g", k, got[k]);

    // elements: the same, through an index list
    memset(got, 0, 8 * sizeof(GLfloat));
    recordDrawN(prog, GL_LINES, 4, idx, GL_UNSIGNED_INT, 4, 0, 2, got, 8);

    for (int k = 0; k < 8; k++)
        CHECK_MSG(got[k] == (GLfloat)((k / 4) * 100 + (int)idx[k % 4]), "elements: output %d is %g", k, got[k]);

    glDeleteProgram(prog);
}

// An instanced draw's base instance reaches the vertex stage the geometry
// stage reads from: gl_BaseInstance says it, gl_InstanceID still counts from
// zero, and an attribute with a divisor starts at the base instance's element.
GPU_TEST(geometry_shader, the_base_instance_reaches_the_vertex_stage)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in float per;\n"
        "void main() { gl_Position = vec4(float(gl_BaseInstance) * 100.0 + per, float(gl_InstanceID), p.x, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(points) in;\n"
        "layout(points, max_vertices = 1) out;\n"
        "out vec2 got;\n"
        "void main() { got = gl_in[0].gl_Position.xy; EmitVertex(); }\n";
    static const char *fs =
        "#version 460 core\nout vec4 o;\nvoid main() { o = vec4(1.0); }\n";
    static const GLfloat pt[2] = { 0, 0 };
    static const GLfloat per[6] = { 0, 1, 2, 3, 4, 5 };
    static const GLuint idx[1] = { 0 };
    const char *names[] = { "got" };
    char log[2048] = "";
    GLint ok = 0;
    GLuint prog = glCreateProgram();
    GLuint v = compileOne(GL_VERTEX_SHADER, vs, log, sizeof log);
    GLuint g = compileOne(GL_GEOMETRY_SHADER, gs, log, sizeof log);
    GLuint f = compileOne(GL_FRAGMENT_SHADER, fs, log, sizeof log);

    CHECK_MSG(v && g && f, "did not compile: %s", log);
    if (!v || !g || !f)
        return;

    glAttachShader(prog, v);
    glAttachShader(prog, g);
    glAttachShader(prog, f);
    glTransformFeedbackVaryings(prog, 1, names, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);
    if (!ok)
        return;

    GLuint vbo, ibuf, ebo, xfb;
    GLuint vao = pointsVAO(pt, sizeof pt, &vbo);

    glGenBuffers(1, &ibuf);
    glBindBuffer(GL_ARRAY_BUFFER, ibuf);
    glBufferData(GL_ARRAY_BUFFER, sizeof per, per, GL_STATIC_DRAW);
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(1);
    glVertexAttribDivisor(1, 1);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
    glGenBuffers(1, &xfb);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, xfb);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 4 * sizeof(GLfloat), NULL, GL_STATIC_READ);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, xfb);
    glUseProgram(prog);
    glEnable(GL_RASTERIZER_DISCARD);

    for (int call = 0; call < 2; call++)
    {
        GLfloat got[4] = { 0 };

        glBeginTransformFeedback(GL_POINTS);
        if (call == 0)
            glDrawArraysInstancedBaseInstance(GL_POINTS, 0, 1, 2, 3);
        else
            glDrawElementsInstancedBaseVertexBaseInstance(GL_POINTS, 1, GL_UNSIGNED_INT, 0, 2, 0, 3);
        glEndTransformFeedback();
        glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof got, got);

        for (int i = 0; i < 2; i++)
        {
            CHECK_MSG(got[i * 2] == 300.0f + per[3 + i], "%s instance %d: base instance and attribute gave %g, want %g",
                      call ? "elements" : "arrays", i, got[i * 2], 300.0f + per[3 + i]);
            CHECK_MSG(got[i * 2 + 1] == (GLfloat)i, "%s instance %d: gl_InstanceID %g", call ? "elements" : "arrays",
                      i, got[i * 2 + 1]);
        }
    }

    glDisable(GL_RASTERIZER_DISCARD);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUseProgram(0);
    glDeleteBuffers(1, &xfb);
    glDeleteBuffers(1, &ebo);
    glDeleteBuffers(1, &ibuf);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
}

// The vertex stage runs once for each vertex an index list names, in each
// instance, and never for a vertex it does not name: the capture ran every
// vertex from 0 to the highest index, and sized its buffer by that, so
// indices far from zero drew nothing at all.
GPU_TEST(geometry_shader, the_vertex_stage_runs_once_for_each_vertex_the_indices_name)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(std430, binding = 0) buffer Runs { uint total; uint runs[16]; };\n"
        "uniform uint far;\n"
        "void main() {\n"
        "    uint v = uint(gl_VertexID) - far;\n"
        "    atomicAdd(total, 1u);\n"
        "    if (v < 16u) atomicAdd(runs[v], 1u);\n"
        "    gl_Position = vec4(v == 1u ? 3.0 : -1.0, v == 2u ? 3.0 : -1.0, 0.0, 1.0);\n"
        "}\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "void main() { for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); } }\n";
    static const char *fs =
        "#version 460 core\nout vec4 o;\nvoid main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    char log[2048] = "";
    GLuint prog = linkVGF(vs, gs, fs, log, sizeof log);
    MGLTestTarget t;
    GLuint vao, ssbo, ebo;

    CHECK_MSG(prog != 0, "did not link: %s", log);
    if (!prog || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 17 * sizeof(GLuint), NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glUseProgram(prog);
    glClearColor(0, 0, 0, 1);

    // the first list names 0, 1, 2 and 9, 9 three times; the second names a
    // triangle twenty million vertices on, each corner twice
    for (int k = 0; k < 2; k++)
    {
        const GLuint far = k == 0 ? 0u : 20000000u;
        const GLuint idx[2][6] = { { 9, 0, 9, 1, 9, 2 }, { far, far + 1, far + 2, far + 2, far + 1, far } };
        GLuint got[17] = { 0 };
        int green;

        glUniform1ui(glGetUniformLocation(prog, "far"), far);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx[k], idx[k], GL_STATIC_DRAW);
        glClear(GL_COLOR_BUFFER_BIT);

        glDrawElementsInstanced(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0, 2);

        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);
        green = countWhere(&t, 0, 60, 200, 255);

        if (k == 0)
        {
            // named: 0, 1, 2 and 9, in each of two instances
            CHECK_MSG(got[0] == 8, "first list: the vertex stage ran %u times, want 8", got[0]);
            for (int v = 0; v < 16; v++)
            {
                GLuint want = v <= 2 || v == 9 ? 2u : 0u;

                CHECK_MSG(got[1 + v] == want, "first list: vertex %d ran %u times, want %u", v, got[1 + v], want);
            }
        }
        else
        {
            CHECK_MSG(got[0] == 6, "far indices: the vertex stage ran %u times, want 6", got[0]);
            CHECK_MSG(green > 0, "far indices drew nothing");
        }
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUseProgram(0);
    glDeleteBuffers(1, &ebo);
    glDeleteBuffers(1, &ssbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// A loop closes back to its first vertex, a fan turns about its first, and a
// strip swaps the first two vertices of every other triangle.
GPU_TEST(geometry_shader, loops_fans_and_strips_hand_over_their_vertices_in_order)
{
    GLuint lines = linkRecorder("lines", 2);
    GLuint tris = linkRecorder("triangles", 3);
    GLfloat got[12];

    if (!lines || !tris)
        return;

    static const int loop[8] = { 0, 1,  1, 2,  2, 3,  3, 0 };
    memset(got, 0, sizeof got);
    recordDraw(lines, GL_LINE_LOOP, 4, NULL, 0, 4, 0, got, 8);
    for (int k = 0; k < 8; k++)
        CHECK_MSG(got[k] == (GLfloat)loop[k], "loop output %d is %g, want %d", k, got[k], loop[k]);

    static const int fan[9] = { 0, 1, 2,  0, 2, 3,  0, 3, 4 };
    memset(got, 0, sizeof got);
    recordDraw(tris, GL_TRIANGLE_FAN, 5, NULL, 0, 5, 0, got, 9);
    for (int k = 0; k < 9; k++)
        CHECK_MSG(got[k] == (GLfloat)fan[k], "fan output %d is %g, want %d", k, got[k], fan[k]);

    static const int strip[9] = { 0, 1, 2,  2, 1, 3,  2, 3, 4 };
    memset(got, 0, sizeof got);
    recordDraw(tris, GL_TRIANGLE_STRIP, 5, NULL, 0, 5, 0, got, 9);
    for (int k = 0; k < 9; k++)
        CHECK_MSG(got[k] == (GLfloat)strip[k], "strip output %d is %g, want %d", k, got[k], strip[k]);

    glDeleteProgram(lines);
    glDeleteProgram(tris);
}

// A restart index ends one strip, fan, loop or list and starts the next: the
// geometry stage sees each piece's primitives as a draw of that piece alone
// would hand them over, and never a primitive reaching across the restart.
GPU_TEST(geometry_shader, a_restart_index_starts_a_new_primitive)
{
    static const struct {
        const char *layout;
        int n_in;
        GLenum mode;
        int n_idx;
        GLuint idx[16];         // R stands for the restart index
        int n_want;
        int want[24];
    } cases[] = {
#define R 0xFFFFFFFFu
        { "triangles", 3, GL_TRIANGLE_STRIP, 9, { 0, 1, 2, 3, R, 4, 5, 6, 7 }, 12,
          { 0, 1, 2,  2, 1, 3,  4, 5, 6,  6, 5, 7 } },
        { "triangles", 3, GL_TRIANGLE_FAN, 9, { 0, 1, 2, 3, R, 4, 5, 6, 7 }, 12,
          { 0, 1, 2,  0, 2, 3,  4, 5, 6,  4, 6, 7 } },
        { "triangles", 3, GL_TRIANGLES, 8, { 0, 1, R, 2, 3, 4, R, 5 }, 3, { 2, 3, 4 } },
        { "lines", 2, GL_LINE_STRIP, 7, { 0, 1, 2, R, 3, 4, 5 }, 8, { 0, 1,  1, 2,  3, 4,  4, 5 } },
        { "lines", 2, GL_LINE_LOOP, 6, { 0, 1, 2, R, 3, 4 }, 10, { 0, 1,  1, 2,  2, 0,  3, 4,  4, 3 } },
        { "points", 1, GL_POINTS, 4, { 0, R, 1, 2 }, 3, { 0, 1, 2 } },
        { "lines_adjacency", 4, GL_LINE_STRIP_ADJACENCY, 10, { 0, 1, 2, 3, 4, R, 5, 6, 7, 8 }, 12,
          { 0, 1, 2, 3,  1, 2, 3, 4,  5, 6, 7, 8 } },
        { "triangles_adjacency", 6, GL_TRIANGLE_STRIP_ADJACENCY, 15,
          { 0, 1, 2, 3, 4, 5, 6, 7, R, 8, 9, 10, 11, 12, 13 }, 18,
          { 0, 1, 2, 6, 4, 3,  4, 0, 2, 5, 6, 7,  8, 9, 10, 13, 12, 11 } },
#undef R
    };

    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);

    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++)
    {
        GLuint prog = linkRecorder(cases[c].layout, cases[c].n_in);

        if (!prog)
            continue;

        for (int wide = 0; wide < 2; wide++)
        {
            GLushort idx16[16];
            GLfloat got[24];

            for (int k = 0; k < cases[c].n_idx; k++)
                idx16[k] = cases[c].idx[k] == 0xFFFFFFFFu ? 0xFFFF : (GLushort)cases[c].idx[k];

            for (int k = 0; k < 24; k++)
                got[k] = -1.0f;

            recordDraw(prog, cases[c].mode, 14, wide ? (const void *)cases[c].idx : (const void *)idx16,
                       wide ? GL_UNSIGNED_INT : GL_UNSIGNED_SHORT, cases[c].n_idx, 0, got, cases[c].n_want);

            for (int k = 0; k < cases[c].n_want; k++)
                CHECK_MSG(got[k] == (GLfloat)cases[c].want[k], "mode 0x%x %s: output %d recorded vertex %g, want %d",
                          cases[c].mode, wide ? "32 bit" : "16 bit", k, got[k], cases[c].want[k]);
        }

        glDeleteProgram(prog);
    }

    glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
}

// A linked geometry stage's layout reads back through glGetProgramiv, and a
// program without one refuses those queries. They read 0 either way.
GPU_TEST(geometry_shader, program_reports_its_layout)
{
    static const char *VS =
        "#version 460 core\n"
        "void main() { gl_Position = vec4(0.0); }\n";
    static const char *GS =
        "#version 460 core\n"
        "layout(lines, invocations = 3) in;\n"
        "layout(triangle_strip, max_vertices = 7) out;\n"
        "void main() { gl_Position = gl_in[0].gl_Position; EmitVertex(); }\n";
    static const char *FS =
        "#version 460 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(1.0); }\n";
    GLuint prog, plain, sep, s[3];
    GLint v = -1, ok = 0;
    char log[2048] = { 0 };

    prog = glCreateProgram();
    s[0] = glCreateShader(GL_VERTEX_SHADER);
    s[1] = glCreateShader(GL_GEOMETRY_SHADER);
    s[2] = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(s[0], 1, &VS, NULL);
    glShaderSource(s[1], 1, &GS, NULL);
    glShaderSource(s[2], 1, &FS, NULL);
    for (int i = 0; i < 3; i++)
    {
        glCompileShader(s[i]);
        glAttachShader(prog, s[i]);
    }
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(prog, sizeof log, NULL, log);
    CHECK_MSG(ok, "link: %s", log);

    glGetProgramiv(prog, GL_GEOMETRY_VERTICES_OUT, &v);
    CHECK_EQ_INT(v, 7);
    glGetProgramiv(prog, GL_GEOMETRY_INPUT_TYPE, &v);
    CHECK_EQ_INT(v, GL_LINES);
    glGetProgramiv(prog, GL_GEOMETRY_OUTPUT_TYPE, &v);
    CHECK_EQ_INT(v, GL_TRIANGLE_STRIP);
    glGetProgramiv(prog, GL_GEOMETRY_SHADER_INVOCATIONS, &v);
    CHECK_EQ_INT(v, 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    plain = mgl_build_program(VS, FS, log, sizeof log);
    glGetProgramiv(plain, GL_GEOMETRY_VERTICES_OUT, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // the layout outlives the shader once it is detached, and a
    // single-stage separable program has one too
    glDetachShader(prog, s[1]);
    glGetProgramiv(prog, GL_GEOMETRY_VERTICES_OUT, &v);
    CHECK_EQ_INT(v, 7);
    sep = glCreateShaderProgramv(GL_GEOMETRY_SHADER, 1, &GS);
    v = -1;
    glGetProgramiv(sep, GL_GEOMETRY_VERTICES_OUT, &v);
    CHECK_EQ_INT(v, 7);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    for (int i = 0; i < 3; i++)
        glDeleteShader(s[i]);
    glDeleteProgram(prog);
    glDeleteProgram(plain);
    glDeleteProgram(sep);
}

// A program pipeline with a geometry stage and no vertex stage is an error to
// draw with. The draw was quietly skipped.
GPU_TEST(geometry_shader, pipeline_without_a_vertex_stage_is_an_error)
{
    static const char *GS =
        "#version 460 core\n"
        "layout(points) in;\n"
        "layout(points, max_vertices = 1) out;\n"
        "void main() { gl_Position = vec4(0.0); EmitVertex(); }\n";
    static const char *FS =
        "#version 460 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(1.0); }\n";
    GLuint gs, fs, pipe, vao;

    gs = glCreateShaderProgramv(GL_GEOMETRY_SHADER, 1, &GS);
    fs = glCreateShaderProgramv(GL_FRAGMENT_SHADER, 1, &FS);
    glGenProgramPipelines(1, &pipe);
    glUseProgramStages(pipe, GL_GEOMETRY_SHADER_BIT, gs);
    glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, fs);
    glBindProgramPipeline(pipe);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDrawArrays(GL_POINTS, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glBindProgramPipeline(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgramPipelines(1, &pipe);
    glDeleteProgram(gs);
    glDeleteProgram(fs);
}

// A geometry stage may use every one of the GL_MAX_UNIFORM_LOCATIONS
// locations. The link counted one too many and refused it.
GPU_TEST(geometry_shader, uniforms_fill_every_location)
{
    static const char *VS =
        "#version 440\nvoid main() { gl_Position = vec4(gl_VertexID, 0, 0, 1); }\n";
    static const char *GS =
        "#version 440\nlayout(points) in;\nlayout(points, max_vertices = 1) out;\n"
        "uniform ivec4 uni_array[1024];\nflat out uint s;\n"
        "void main() { s = 0u; for (uint i = 0u; i < 1024u; i++) s += uint(uni_array[i].x);\n"
        "  gl_Position = gl_in[0].gl_Position; EmitVertex(); }\n";
    static const char *FS =
        "#version 440\nflat in uint s;\nout vec4 o;\nvoid main() { o = vec4(float(s)); }\n";
    const char *src[3] = { VS, GS, FS };
    GLenum kinds[3] = { GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER };
    GLuint prog = glCreateProgram(), s[3];
    GLint ok = 0;
    char log[2048] = { 0 };

    for (int i = 0; i < 3; i++)
    {
        s[i] = glCreateShader(kinds[i]);
        glShaderSource(s[i], 1, &src[i], NULL);
        glCompileShader(s[i]);
        glAttachShader(prog, s[i]);
    }
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(prog, sizeof log, NULL, log);
    CHECK_MSG(ok, "link: %s", log);
    CHECK_EQ_INT(glGetUniformLocation(prog, "uni_array[1023]"), glGetUniformLocation(prog, "uni_array") + 1023);

    for (int i = 0; i < 3; i++)
        glDeleteShader(s[i]);
    glDeleteProgram(prog);
}

// an input the vertex shader never writes is undefined, not a link error
GPU_TEST(geometry_shader, an_unwritten_input_still_links)
{
    static const char *vs =
        "#version 440\n"
        "void main() { gl_Position = vec4(0, 0, 0, 1); }\n";
    static const char *gs =
        "#version 440\n"
        "layout(points) in;\n"
        "layout(points, max_vertices = 1) out;\n"
        "in vec4 v1[];\n"
        "void main() { gl_Position = vec4(0, 0, 0, 1); EmitVertex(); }\n";
    static const char *fs =
        "#version 440\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0, 1, 0, 1); }\n";
    const char *srcs[3] = { vs, gs, fs };
    const GLenum stages[3] = { GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER };
    GLuint prog = glCreateProgram(), vao;
    MGLTestTarget t;
    unsigned char *px;
    char log[2048] = "";
    GLint ok = 0;

    for (int i = 0; i < 3; i++)
    {
        GLuint sh = glCreateShader(stages[i]);

        glShaderSource(sh, 1, &srcs[i], NULL);
        glCompileShader(sh);
        glAttachShader(prog, sh);
        glDeleteShader(sh);
    }

    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok)
        glGetProgramInfoLog(prog, sizeof log, NULL, log);
    CHECK_MSG(ok, "program did not link: %s", log);
    if (!ok || !mgl_target_create(&t, 1, 1, GL_RGBA8, 0))
    {
        glDeleteProgram(prog);
        return;
    }

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_POINTS, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    px = mgl_read_rgba8(&t);
    CHECK_MSG(px[1] == 255, "point read %d %d %d", px[0], px[1], px[2]);
    free(px);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// the fragment stage reads the gl_PrimitiveID the geometry shader wrote, not
// Metal's count of the triangles drawn
GPU_TEST(geometry_shader, fragment_reads_the_written_primitive_id)
{
    static const char *vs =
        "#version 440\n"
        "void main() { gl_Position = vec4(gl_VertexID, 0, 0, 1); }\n";
    static const char *gs =
        "#version 440\n"
        "layout(points) in;\n"
        "layout(triangle_strip, max_vertices = 4) out;\n"
        "void main() {\n"
        "    float x0 = gl_in[0].gl_Position.x - 1.0;\n"
        "    for (int i = 0; i < 4; i++) {\n"
        "        gl_PrimitiveID = gl_PrimitiveIDIn + 10;\n"
        "        gl_Position = vec4(x0 + float(i & 1), float(i >> 1) * 2.0 - 1.0, 0, 1);\n"
        "        EmitVertex();\n"
        "    }\n"
        "}\n";
    static const char *fs =
        "#version 440\n"
        "out vec4 o;\n"
        "void main() { o = vec4(float(gl_PrimitiveID) / 255.0, 0, 0, 1); }\n";
    const char *srcs[3] = { vs, gs, fs };
    const GLenum stages[3] = { GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER };
    GLuint prog = glCreateProgram(), vao;
    MGLTestTarget t;
    unsigned char *px;
    char log[2048] = "";
    GLint ok = 0;

    for (int i = 0; i < 3; i++)
    {
        GLuint sh = glCreateShader(stages[i]);

        glShaderSource(sh, 1, &srcs[i], NULL);
        glCompileShader(sh);
        glAttachShader(prog, sh);
        glDeleteShader(sh);
    }

    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok)
        glGetProgramInfoLog(prog, sizeof log, NULL, log);
    CHECK_MSG(ok, "program did not link: %s", log);
    if (!ok || !mgl_target_create(&t, 4, 2, GL_RGBA8, 0))
    {
        glDeleteProgram(prog);
        return;
    }

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_POINTS, 0, 2);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // the left half came from point 0, the right from point 1
    px = mgl_read_rgba8(&t);
    for (int x = 0; x < 4; x++)
        for (int y = 0; y < 2; y++)
        {
            int want = x < 2 ? 10 : 11, got = px[(y * 4 + x) * 4];

            CHECK_MSG(got == want, "pixel (%d, %d) read %d, want %d", x, y, got, want);
        }
    free(px);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// Iris shaderpacks declare several varyings in one statement
GPU_TEST(geometry_shader, varyings_declared_in_one_statement)
{
    static const GLfloat pts[2] = { 0.0f, 0.0f };
    static const char *vs =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "flat out vec3 aV, bV;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); aV = vec3(0.2, 0.0, 0.0); bV = vec3(0.0, 0.8, 0.0); }\n";
    static const char *gs =
        "#version 410\n"
        "layout(points) in;\n"
        "layout(triangle_strip, max_vertices = 4) out;\n"
        "flat in vec3 aV[1], bV[1];\n"
        "flat out vec3 a, b;\n"
        "void main() {\n"
        "    for (int i = 0; i < 4; i++) {\n"
        "        gl_Position = vec4(float(i & 1) * 2.0 - 1.0, float(i >> 1) * 2.0 - 1.0, 0.0, 1.0);\n"
        "        a = aV[0]; b = bV[0];\n"
        "        EmitVertex();\n"
        "    }\n"
        "    EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 410\n"
        "flat in vec3 a, b;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(a + b, 1.0); }\n";
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    char log[2048];
    unsigned char *px, c[4];

    prog = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "geometry program did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glUseProgram(prog);
    vao = pointsVAO(pts, sizeof pts, &vbo);
    glViewport(0, 0, 8, 8);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_POINTS, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 4, 4, c);
        CHECK_MSG(c[0] > 45 && c[0] < 58 && c[1] > 198 && c[1] < 210 && c[2] == 0,
                  "read %d %d %d", c[0], c[1], c[2]);
        free(px);
    }

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// a parameter named like an output is the parameter inside its function
GPU_TEST(geometry_shader, a_parameter_hides_an_output_of_the_same_name)
{
    static const GLfloat pts[2] = { 0.0f, 0.0f };
    static const char *vs =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 410\n"
        "layout(points) in;\n"
        "layout(triangle_strip, max_vertices = 4) out;\n"
        "flat out int mat;\n"
        "int twice(int mat) { return mat * 2; }\n"
        "void main() {\n"
        "    for (int i = 0; i < 4; i++) {\n"
        "        gl_Position = vec4(float(i & 1) * 2.0 - 1.0, float(i >> 1) * 2.0 - 1.0, 0.0, 1.0);\n"
        "        mat = twice(50);\n"
        "        EmitVertex();\n"
        "    }\n"
        "    EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 410\n"
        "flat in int mat;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(float(mat) / 255.0, 0.0, 0.0, 1.0); }\n";
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    char log[2048];
    unsigned char *px, c[4];

    prog = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "geometry program did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glUseProgram(prog);
    vao = pointsVAO(pts, sizeof pts, &vbo);
    glViewport(0, 0, 8, 8);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_POINTS, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 4, 4, c);
        CHECK_MSG(c[0] == 100, "read %d, want 100", c[0]);
        free(px);
    }

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Sodium draws with a large base vertex; the capture was sized from vertex 0
GPU_TEST(geometry_shader, a_large_first_vertex_draws)
{
    static const char *vs =
        "#version 410\n"
        "void main() { gl_Position = vec4(float(gl_VertexID - 1000000000), 0.0, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 410\n"
        "layout(points) in;\n"
        "layout(triangle_strip, max_vertices = 4) out;\n"
        "void main() {\n"
        "    for (int i = 0; i < 4; i++) {\n"
        "        gl_Position = gl_in[0].gl_Position + vec4(float(i & 1) * 2.0 - 1.0, float(i >> 1) * 2.0 - 1.0, 0.0, 0.0);\n"
        "        EmitVertex();\n"
        "    }\n"
        "    EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 410\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    MGLTestTarget t;
    GLuint prog, vao;
    char log[2048];
    int green;

    prog = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "geometry program did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glUseProgram(prog);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glViewport(0, 0, 8, 8);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_POINTS, 1000000000, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    green = countWhere(&t, 0, 60, 200, 255);
    CHECK_MSG(green == 64, "%d of 64 pixels drawn", green);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

static const char *QUAD_VS =
    "#version 410\n"
    "layout(location = 0) in vec2 p;\n"
    "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";

static const char *QUAD_GS =
    "#version 410\n"
    "layout(points) in;\n"
    "layout(triangle_strip, max_vertices = 4) out;\n"
    "void main() {\n"
    "    for (int i = 0; i < 4; i++) {\n"
    "        gl_Position = gl_in[0].gl_Position + vec4(float(i & 1) * 0.5 - 0.25,\n"
    "                                                  float(i >> 1) * 0.5 - 0.25, 0.0, 0.0);\n"
    "        EmitVertex();\n"
    "    }\n"
    "}\n";

static const char *GREEN_FS =
    "#version 410\n"
    "out vec4 o;\n"
    "void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";

static GLuint statValue(GLenum which)
{
    GLuint v = 0;

    MGLget(NULL, which, &v);
    return v;
}

// one quad per quadrant
static void checkQuadrants(const MGLTestTarget *t)
{
    static const int at[4][2] = { { 16, 16 }, { 48, 16 }, { 16, 48 }, { 48, 48 } };
    unsigned char *px = mgl_read_rgba8(t), c[4];

    CHECK(px != NULL);

    for (int i = 0; px && i < 4; i++)
    {
        mgl_pixel_at(px, t, at[i][0], at[i][1], c);
        CHECK_MSG(c[1] > 200 && c[0] < 60, "quad %d drew %d,%d,%d", i, c[0], c[1], c[2]);
    }

    free(px);
}

// Each draw used to clear its output with a blit, which ended the render pass
GPU_TEST(geometry_shader, separate_draws_break_the_pass_once_each)
{
    static const GLfloat pts[8] = { -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f };
    MGLTestTarget t;
    GLuint prog, vao, vbo, passes;
    char log[2048];

    prog = linkVGF(QUAD_VS, QUAD_GS, GREEN_FS, log, sizeof log);
    CHECK_MSG(prog != 0, "geometry program did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glUseProgram(prog);
    vao = pointsVAO(pts, sizeof pts, &vbo);
    glViewport(0, 0, 64, 64);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_POINTS, 0, 1);

    passes = statValue(MGL_STAT_RENDER_PASSES);
    for (int i = 0; i < 4; i++)
        glDrawArrays(GL_POINTS, i, 1);
    passes = statValue(MGL_STAT_RENDER_PASSES) - passes;

    CHECK_MSG(passes <= 4, "4 geometry draws started %u render passes", passes);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    checkQuadrants(&t);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A geometry draw sets pipelines of its own on the encoder; a plain draw
// after it, with the program drawn before it, sets its pipeline again.
GPU_TEST(geometry_shader, a_geometry_draw_between_two_draws_keeps_the_pipeline)
{
    static const GLfloat pts[8] = { -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f };
    static const char *fs_colour =
        "#version 410\n"
        "uniform vec4 c;\n"
        "out vec4 o;\n"
        "void main() { o = c; }\n";
    MGLTestTarget t;
    GLuint prog, plain, vao, vbo, quad, qvbo;
    GLint loc;
    char log[2048];
    unsigned char *px, c[4];

    prog = linkVGF(QUAD_VS, QUAD_GS, GREEN_FS, log, sizeof log);
    CHECK_MSG(prog != 0, "geometry program did not link: %s", log);
    plain = mgl_build_program(QUAD_VS, fs_colour, log, sizeof log);
    CHECK_MSG(plain != 0, "plain program did not link: %s", log);

    if (!prog || !plain || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    vao = pointsVAO(pts, sizeof pts, &vbo);
    quad = mgl_fullscreen_quad(&qvbo);
    loc = glGetUniformLocation(plain, "c");
    glViewport(0, 0, 64, 64);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    // blue everywhere
    glUseProgram(plain);
    glBindVertexArray(quad);
    glUniform4f(loc, 0, 0, 1, 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // a green quad in each quadrant
    glUseProgram(prog);
    glBindVertexArray(vao);
    glDrawArrays(GL_POINTS, 0, 4);

    // white over the left half
    glUseProgram(plain);
    glBindVertexArray(quad);
    glUniform4f(loc, 1, 1, 1, 1);
    glViewport(0, 0, 32, 64);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glViewport(0, 0, 64, 64);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    CHECK(px != NULL);
    if (px)
    {
        static const struct { int x, y; unsigned char r, g, b; } want[] = {
            { 16, 16, 255, 255, 255 }, { 16, 48, 255, 255, 255 }, { 2, 32, 255, 255, 255 },
            { 48, 16, 0, 255, 0 }, { 48, 48, 0, 255, 0 }, { 62, 32, 0, 0, 255 },
        };

        for (int i = 0; i < 6; i++)
        {
            mgl_pixel_at(px, &t, want[i].x, want[i].y, c);
            CHECK_MSG(abs(c[0] - want[i].r) < 40 && abs(c[1] - want[i].g) < 40 && abs(c[2] - want[i].b) < 40,
                      "(%d,%d) is %d,%d,%d, want %d,%d,%d", want[i].x, want[i].y, c[0], c[1], c[2],
                      want[i].r, want[i].g, want[i].b);
        }
        free(px);
    }

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteProgram(plain);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &quad);
    glDeleteBuffers(1, &qvbo);
    mgl_target_destroy(&t);
}

// Sodium draws each region's chunks with one multi-draw
GPU_TEST(geometry_shader, a_multi_draw_runs_its_geometry_together)
{
    static const GLfloat pts[8] = { -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, 0.5f, 0.5f, 0.5f };
    static const GLuint index = 0;
    static const GLsizei counts[8] = { 1, 1, 1, 1, 1, 1, 1, 1 };
    static const GLint bases[8] = { 0, 1, 2, 3, 0, 1, 2, 3 };
    const void *offsets[8] = { 0 };
    MGLTestTarget t;
    GLuint prog, vao, vbo, ebo, passes, lookups;
    char log[2048];

    prog = linkVGF(QUAD_VS, QUAD_GS, GREEN_FS, log, sizeof log);
    CHECK_MSG(prog != 0, "geometry program did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glUseProgram(prog);
    vao = pointsVAO(pts, sizeof pts, &vbo);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof index, &index, GL_STATIC_DRAW);
    glViewport(0, 0, 64, 64);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElementsBaseVertex(GL_POINTS, 1, GL_UNSIGNED_INT, 0, 0);

    passes = statValue(MGL_STAT_RENDER_PASSES);
    lookups = statValue(MGL_STAT_PIPELINE_LOOKUPS);
    glMultiDrawElementsBaseVertex(GL_POINTS, counts, GL_UNSIGNED_INT, offsets, 8, bases);
    passes = statValue(MGL_STAT_RENDER_PASSES) - passes;
    lookups = statValue(MGL_STAT_PIPELINE_LOOKUPS) - lookups;

    CHECK_MSG(passes <= 1, "8 geometry draws in one multi-draw started %u render passes", passes);
    CHECK_MSG(lookups <= 1, "8 geometry draws in one multi-draw looked up %u pipelines", lookups);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    checkQuadrants(&t);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ebo);
    mgl_target_destroy(&t);
}

/* ---------- a geometry draw between two draws of a plain program ---------- */

// The geometry path binds its own buffers into the vertex and fragment slots.
// A plain program drawn again after it, with nothing of its own changed,
// must still read its own uniform, not the geometry program's.
GPU_TEST(geometry_shader, a_plain_program_after_a_geometry_draw_reads_its_own_uniform)
{
    static const GLfloat quad[12] = { -1,-1, 1,-1, -1,1,  1,-1, 1,1, -1,1 };
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "void main() {\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        gl_Position = gl_in[i].gl_Position;\n"
        "        EmitVertex();\n"
        "    }\n"
        "    EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 460 core\n"
        "uniform vec4 colour;\n"
        "out vec4 o;\n"
        "void main() { o = colour; }\n";
    MGLTestTarget t;
    GLuint plain, geo, vao, vbo;
    char log[2048];
    unsigned char *px, c[4];

    plain = mgl_build_program(vs, fs, log, sizeof log);
    geo = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(plain && geo, "programs did not link: %s", log);
    if (!plain || !geo || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
        return;

    glUseProgram(geo);
    glUniform4f(glGetUniformLocation(geo, "colour"), 1, 0, 0, 1);
    glUseProgram(plain);
    glUniform4f(glGetUniformLocation(plain, "colour"), 0, 1, 0, 1);

    mgl_target_bind(&t);
    vao = pointsVAO(quad, sizeof quad, &vbo);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    // plain on the left, geometry over the middle, plain again on the right
    glViewport(0, 0, 32, 64);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glUseProgram(geo);
    glViewport(16, 0, 32, 64);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glUseProgram(plain);
    glViewport(48, 0, 16, 64);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glViewport(0, 0, 64, 64);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 8, 32, c);
        CHECK_MSG(c[1] > 200 && c[0] < 60, "left %d,%d,%d, want the plain program's green", c[0], c[1], c[2]);
        mgl_pixel_at(px, &t, 32, 32, c);
        CHECK_MSG(c[0] > 200 && c[1] < 60, "middle %d,%d,%d, want the geometry program's red", c[0], c[1], c[2]);
        mgl_pixel_at(px, &t, 56, 32, c);
        CHECK_MSG(c[1] > 200 && c[0] < 60, "right %d,%d,%d, want the plain program's green", c[0], c[1], c[2]);
        free(px);
    }

    glUseProgram(0);
    glDeleteProgram(plain);
    glDeleteProgram(geo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A geometry program drawn through two vertex arrays in turn, its uniform
// changed between them: every stage's map has to follow.
GPU_TEST(geometry_shader, a_vao_switch_under_a_geometry_program_keeps_its_uniform)
{
    static const GLfloat left[12] = { -1,-1, 0,-1, -1,1,  0,-1, 0,1, -1,1 };
    static const GLfloat right[12] = { 0,-1, 1,-1, 0,1,  1,-1, 1,1, 0,1 };
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "uniform vec2 nudge;\n"
        "void main() {\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        gl_Position = gl_in[i].gl_Position + vec4(nudge, 0.0, 0.0);\n"
        "        EmitVertex();\n"
        "    }\n"
        "    EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 460 core\n"
        "uniform vec4 colour;\n"
        "out vec4 o;\n"
        "void main() { o = colour; }\n";
    MGLTestTarget t;
    GLuint geo, a, b, va, vb;
    char log[2048];
    unsigned char *px, c[4];

    geo = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(geo, "program did not link: %s", log);
    if (!geo || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    a = pointsVAO(left, sizeof left, &va);
    b = pointsVAO(right, sizeof right, &vb);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(geo);
    glUniform2f(glGetUniformLocation(geo, "nudge"), 0, 0);

    glUniform4f(glGetUniformLocation(geo, "colour"), 1, 0, 0, 1);
    glBindVertexArray(a);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glUniform4f(glGetUniformLocation(geo, "colour"), 0, 1, 0, 1);
    glBindVertexArray(b);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 16, 32, c);
        CHECK_MSG(c[0] > 200 && c[1] < 60, "left %d,%d,%d, want red", c[0], c[1], c[2]);
        mgl_pixel_at(px, &t, 48, 32, c);
        CHECK_MSG(c[1] > 200 && c[0] < 60, "right %d,%d,%d, want green", c[0], c[1], c[2]);
        free(px);
    }

    glUseProgram(0);
    glDeleteProgram(geo);
    glDeleteVertexArrays(1, &a);
    glDeleteVertexArrays(1, &b);
    glDeleteBuffers(1, &va);
    glDeleteBuffers(1, &vb);
    mgl_target_destroy(&t);
}


/* ---------- a texture only the geometry stage samples ---------- */

// The geometry stage is a compute pass opened late in the draw. A texture
// only it samples is made real before that, or an upload pending on it would
// end the pass it is being bound into. Two draws in one pass, an upload
// between them: each sees the texels it was drawn with.
GPU_TEST(geometry_shader, an_upload_to_a_texture_only_the_geometry_stage_samples_reaches_the_next_draw)
{
    static const GLfloat quad[12] = { -1,-1, 1,-1, -1,1,  1,-1, 1,1, -1,1 };
    static const unsigned char red[4] = { 255, 0, 0, 255 }, green[4] = { 0, 255, 0, 255 };
    static const unsigned char blue[16] = { 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255 };
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "uniform sampler2D tex;\n"
        "out vec4 g_col;\n"
        "void main() {\n"
        "    vec4 c = texelFetch(tex, ivec2(0), 0);\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        g_col = c;\n"
        "        gl_Position = gl_in[i].gl_Position;\n"
        "        EmitVertex();\n"
        "    }\n"
        "    EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 460 core\n"
        "in vec4 g_col;\n"
        "out vec4 o;\n"
        "void main() { o = g_col; }\n";
    MGLTestTarget t;
    GLuint prog, vao, vbo, tex;
    char log[2048];
    unsigned char *px, l[4] = { 0 }, m[4] = { 0 }, r[4] = { 0 };

    prog = linkVGF(vs, gs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "geometry sampling program did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
    {
        CHECK(0);
        return;
    }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    mgl_target_bind(&t);
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "tex"), 0);
    vao = pointsVAO(quad, sizeof quad, &vbo);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    // an update in place, then new storage that is only made real when the
    // next draw binds it
    glViewport(0, 0, 21, 64);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, green);
    glViewport(21, 0, 21, 64);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, blue);
    glViewport(42, 0, 22, 64);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 10, 32, l);
        mgl_pixel_at(px, &t, 31, 32, m);
        mgl_pixel_at(px, &t, 53, 32, r);
    }
    free(px);
    CHECK_MSG(l[0] > 200 && l[1] < 50 && l[2] < 50, "first draw gave %d,%d,%d, want the old red", l[0], l[1], l[2]);
    CHECK_MSG(m[1] > 200 && m[0] < 50 && m[2] < 50, "second draw gave %d,%d,%d, want the uploaded green", m[0], m[1], m[2]);
    CHECK_MSG(r[2] > 200 && r[0] < 50 && r[1] < 50, "third draw gave %d,%d,%d, want the respecified blue", r[0], r[1], r[2]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- indices the GPU has not written yet ---------- */

// The geometry emulation reads a draw's indices on the CPU. A
// glBufferSubData into an element buffer a pending draw reads is a GPU copy,
// so the CPU copy holds the old indices until it runs: the draw must wait
// for it, and only when the pending write overlaps its indices.

static const char *TRI_GS =
    "#version 410\n"
    "layout(triangles) in;\n"
    "layout(triangle_strip, max_vertices = 3) out;\n"
    "void main() {\n"
    "    for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); }\n"
    "}\n";

static const char *RED_FS =
    "#version 410\n"
    "out vec4 o;\n"
    "void main() { o = vec4(1.0, 0.0, 0.0, 1.0); }\n";

// A slow draw that reads the same indices, queued ahead of the write: Metal
// starts the copy that rewrites them only once the stage reading them is
// done, so a CPU read that does not wait sees the old ones. Indices are read
// by the vertex stage, so that is the stage that must be slow: the same six
// indices in many instances, each running a long vertex shader, all outside
// the target. A draw slow only in its fragment stage holds the copy back for
// no longer than its few vertices take.
static const char *SLOW_VS =
    "#version 410\n"
    "layout(location = 0) in vec2 p;\n"
    "void main() {\n"
    "    float a = p.x + float(gl_InstanceID) * 0.0001;\n"
    "    for (int i = 0; i < 1024; i++)\n"
    "        a = fract(sin(a * 1.37 + float(i)) * 43758.5);\n"
    "    gl_Position = vec4(3.0 + a, 3.0, 0.0, 1.0);\n"
    "}\n";

GPU_TEST(geometry_shader, staged_index_write_reaches_a_geometry_draw)
{
    static const GLfloat quads[] = {
        -0.9f, -0.8f,  -0.1f, -0.8f,  -0.1f, 0.8f,  -0.9f, 0.8f,   /* 0..3 left  */
         0.1f, -0.8f,   0.9f, -0.8f,   0.9f, 0.8f,   0.1f, 0.8f,   /* 4..7 right */
    };
    static const GLushort left[6] = { 0, 1, 2, 0, 2, 3 }, right[6] = { 4, 5, 6, 4, 6, 7 };
    const GLintptr far = 512 * 1024;
    MGLTestTarget t;
    GLuint plain, geo, vao, vbo, ebo;
    char log[2048];
    unsigned char *px, c[4];

    plain = mgl_build_program(QUAD_VS, RED_FS, log, sizeof log);
    geo = linkVGF(QUAD_VS, TRI_GS, GREEN_FS, log, sizeof log);
    CHECK_MSG(plain && geo, "link: %s", log);
    if (!plain || !geo)
        return;
    if (!mgl_target_create(&t, 64, 32, GL_RGBA8, 0))
        SKIP("no target");

    GLushort *init = calloc(1, 1 << 20);
    memcpy(init, left, sizeof left);
    memcpy((char *)init + far, left, sizeof left);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quads, quads, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, 1 << 20, init, GL_DYNAMIC_DRAW);
    free(init);

    MGLTestTarget big;
    GLuint slow = mgl_build_program(SLOW_VS, RED_FS, log, sizeof log);

    CHECK_MSG(slow, "slow program: %s", log);
    if (!slow || !mgl_target_create(&big, 2048, 2048, GL_RGBA8, 0))
        SKIP("no slow target");

    // both programs drawn once and finished, so what their first draw sets
    // up is not what gives the GPU time to catch up
    mgl_target_bind(&t);
    glUseProgram(plain);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
    glUseProgram(geo);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
    glFinish();

    // the slow draw reads [0, 12) too, in every instance, so the copy below
    // waits for its vertex stage
    mgl_target_bind(&big);
    glUseProgram(slow);
    glDrawElementsInstanced(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0, 16384);

    mgl_target_bind(&t);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    // a pending plain draw reads [0, 12): rewriting them is a GPU copy
    glUseProgram(plain);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
    GLuint s0 = statValue(MGL_STAT_STAGED_BUFFER_WRITES), w0 = statValue(MGL_STAT_GPU_WAITS);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, sizeof right, right);
    CHECK_EQ_UINT(statValue(MGL_STAT_STAGED_BUFFER_WRITES) - s0, 1);

    glUseProgram(geo);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
    // a bound: the wait counts only if the buffer it commits is still running
    // when checked. The pixels below show the draw read the new indices:
    // with the slow vertex stage ahead, a read that does not wait sees the
    // old ones.
    CHECK_MSG(statValue(MGL_STAT_GPU_WAITS) - w0 <= 1, "the geometry draw waited %u times, want at most 1",
              statValue(MGL_STAT_GPU_WAITS) - w0);

    px = mgl_read_rgba8(&t);
    CHECK(px != NULL);
    if (px)
    {
        mgl_pixel_at(px, &t, 48, 16, c);
        CHECK_MSG(c[1] > 200 && c[0] < 60, "right half %d,%d,%d, want green", c[0], c[1], c[2]);
        mgl_pixel_at(px, &t, 16, 16, c);
        CHECK_MSG(c[0] > 200 && c[1] < 60, "left half %d,%d,%d, want red", c[0], c[1], c[2]);
        free(px);
    }

    // a pending write elsewhere in the buffer does not make the draw wait
    glFinish();
    glUseProgram(plain);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (const void *)far);
    s0 = statValue(MGL_STAT_STAGED_BUFFER_WRITES);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, far, sizeof right, right);
    CHECK_EQ_UINT(statValue(MGL_STAT_STAGED_BUFFER_WRITES) - s0, 1);

    w0 = statValue(MGL_STAT_GPU_WAITS);
    glUseProgram(geo);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
    CHECK_EQ_UINT(statValue(MGL_STAT_GPU_WAITS) - w0, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(plain);
    glDeleteProgram(geo);
    glDeleteBuffers(1, &ebo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
    glDeleteProgram(slow);
    mgl_target_destroy(&big);
}

static GLuint gsStat(GLenum which)
{
    GLuint v = 0;

    MGLget(NULL, which, &v);
    return v;
}

// A geometry draw reads its indices on the CPU to run the vertex stage once
// for each vertex they name. Indices the CPU has not changed since are not
// read again: drawing the same list keeps running each named vertex once a
// draw, and a list written again, drawn from elsewhere in the buffer, or cut
// at a restart is read again and drawn as it now is.
GPU_TEST(geometry_shader, an_unchanged_index_list_is_read_once)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(std430, binding = 0) buffer Runs { uint total; uint runs[16]; };\n"
        "void main() {\n"
        "    uint v = uint(gl_VertexID);\n"
        "    atomicAdd(total, 1u);\n"
        "    if (v < 16u) atomicAdd(runs[v], 1u);\n"
        "    gl_Position = vec4(v % 3u == 1u ? 3.0 : -1.0, v % 3u == 2u ? 3.0 : -1.0, 0.0, 1.0);\n"
        "}\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "void main() { for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); } }\n";
    static const char *fs =
        "#version 460 core\nout vec4 o;\nvoid main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    // 0, 1, 2 twice over; 3, 4, 5 twice over; 3, 4, 5, a restart, 5, 4, 3
    static const GLuint first[19] = { 0, 1, 2, 2, 1, 0,  3, 4, 5, 5, 4, 3,  3, 4, 5, 0xFFFFFFFFu, 5, 4, 3 };
    static const GLuint again[6] = { 6, 7, 8, 8, 7, 6 };
    static const struct {
        const char *what;
        GLsizei count;
        size_t at;          // in indices
        bool restart, rewrite;
        int built;          // index lists built by this step's draws
        GLuint runs[16];    // each vertex's runs per draw
    } steps[] = {
        { "the first draw", 6, 0, false, false, 1, { 1, 1, 1 } },
        { "the same list again", 6, 0, false, false, 0, { 1, 1, 1 } },
        { "a list from further on", 6, 6, false, false, 1, { 0, 0, 0, 1, 1, 1 } },
        { "a list cut at a restart", 7, 12, true, false, 1, { 0, 0, 0, 1, 1, 1 } },
        { "and again", 7, 12, true, false, 0, { 0, 0, 0, 1, 1, 1 } },
        { "the first list written again", 6, 0, false, true, 1, { 0, 0, 0, 0, 0, 0, 1, 1, 1 } },
        { "and again", 6, 0, false, false, 0, { 0, 0, 0, 0, 0, 0, 1, 1, 1 } },
        { "the list from further on, after that write", 6, 6, false, false, 1, { 0, 0, 0, 1, 1, 1 } },
    };
    char log[2048] = "";
    GLuint prog = linkVGF(vs, gs, fs, log, sizeof log);
    MGLTestTarget t;
    GLuint vao, ssbo, ebo;

    CHECK_MSG(prog != 0, "did not link: %s", log);
    if (!prog || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 17 * sizeof(GLuint), NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof first, first, GL_STATIC_DRAW);
    glUseProgram(prog);
    glClearColor(0, 0, 0, 1);

    for (size_t k = 0; k < sizeof steps / sizeof steps[0]; k++)
    {
        GLuint built = gsStat(MGL_STAT_GS_INDEX_LISTS);

        if (steps[k].rewrite)
            glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, sizeof again, again);
        (steps[k].restart ? glEnable : glDisable)(GL_PRIMITIVE_RESTART_FIXED_INDEX);

        for (int d = 0; d < 3; d++)
        {
            GLuint got[17] = { 0 }, want = 0;

            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);
            glClear(GL_COLOR_BUFFER_BIT);
            glDrawElements(GL_TRIANGLES, steps[k].count, GL_UNSIGNED_INT,
                           (const void *)(steps[k].at * sizeof(GLuint)));
            glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);

            for (int v = 0; v < 16; v++)
            {
                want += steps[k].runs[v];
                CHECK_MSG(got[1 + v] == steps[k].runs[v], "%s, draw %d: vertex %d ran %u times, want %u",
                          steps[k].what, d, v, got[1 + v], steps[k].runs[v]);
            }
            CHECK_MSG(got[0] == want, "%s, draw %d: the vertex stage ran %u times, want %u", steps[k].what, d,
                      got[0], want);
            CHECK_MSG(countWhere(&t, 0, 60, 200, 255) > 0, "%s, draw %d: nothing drawn", steps[k].what, d);
        }

        CHECK_MSG(gsStat(MGL_STAT_GS_INDEX_LISTS) - built == (GLuint)steps[k].built,
                  "%s: %u index lists built in three draws, want %d", steps[k].what,
                  gsStat(MGL_STAT_GS_INDEX_LISTS) - built, steps[k].built);
    }

    glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUseProgram(0);
    glDeleteBuffers(1, &ebo);
    glDeleteBuffers(1, &ssbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// The vertex shader MGL generates to draw what the geometry stage wrote names
// nothing an application's output could also be called: an output called v
// once collided with its own local and the program drew nothing.
GPU_TEST(geometry_shader, an_output_called_v_is_drawn)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "out float a;\n"
        "void main() { a = 1.0; gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "in float a[];\n"
        "out float v;\n"
        "void main() { for (int i = 0; i < 3; i++) { v = a[i]; gl_Position = gl_in[i].gl_Position; EmitVertex(); } }\n";
    static const char *fs =
        "#version 460 core\nin float v;\nout vec4 o;\nvoid main() { o = vec4(0.0, v, 0.0, 1.0); }\n";
    char log[2048] = "";
    GLuint prog = linkVGF(vs, gs, fs, log, sizeof log);
    MGLTestTarget t;
    GLuint vao, vbo;

    CHECK_MSG(prog != 0, "did not link: %s", log);
    if (!prog || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    CHECK_MSG(countWhere(&t, 0, 60, 200, 255) == 64, "%d of 64 pixels green", countWhere(&t, 0, 60, 200, 255));
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// A vertex stage can be more than one shader object (GL 4.6 7.3): main in one,
// what it calls in another. The vertex stage MGL rebuilds to feed the geometry
// stage is linked from all of them.
GPU_TEST(geometry_shader, a_vertex_stage_of_two_shader_objects_feeds_the_geometry_stage)
{
    static const GLfloat quad[12] = { -1,-1, 1,-1, -1,1,  1,-1, 1,1, -1,1 };
    static const char *vs_main =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "vec4 place(vec2 at);\n"
        "void main() { gl_Position = place(p); }\n";
    static const char *vs_place =
        "#version 460 core\n"
        "vec4 place(vec2 at) { return vec4(at, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "void main() {\n"
        "    for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); }\n"
        "    EndPrimitive();\n"
        "}\n";
    static const char *fs =
        "#version 460 core\nout vec4 o;\nvoid main() { o = vec4(0,1,0,1); }\n";
    const char *src[4] = { vs_main, vs_place, gs, fs };
    const GLenum type[4] = { GL_VERTEX_SHADER, GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER };
    MGLTestTarget t;
    GLuint prog = glCreateProgram(), vao, vbo;
    GLint ok = 0;
    char log[2048] = "";

    for (int i = 0; i < 4; i++)
    {
        GLuint sh = compileOne(type[i], src[i], log, sizeof log);

        CHECK_MSG(sh != 0, "shader %d: %s", i, log);
        glAttachShader(prog, sh);
        glDeleteShader(sh);
    }
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(prog, sizeof log, NULL, log);
    CHECK_MSG(ok, "did not link: %s", log);

    if (!ok || !mgl_target_create(&t, 32, 32, GL_RGBA8, 0))
    {
        glDeleteProgram(prog);
        return;
    }

    mgl_target_bind(&t);
    glUseProgram(prog);
    vao = pointsVAO(quad, sizeof quad, &vbo);
    glViewport(0, 0, 32, 32);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(countWhere(&t, 0, 60, 200, 255), 32 * 32);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

/*
 * test_tessellation.c
 * Copyright (C) The MooGL Project
 *
 * Tessellation: what links, what the program reports about the domain, and
 * what the tessellator actually produces.
 *
 * The subdivision check is the one that matters. A driver that links the
 * program and then draws the patch as a single triangle answers every query
 * correctly and still is not tessellating, so the gate is that raising the
 * tessellation level changes the picture.
 */

#include "mgl_test.h"
#include "harness.h"
#include <stdlib.h>
#include <string.h>

#ifndef GL_PATCHES
#define GL_PATCHES 0x000E
#endif

static const char *VS =
    "#version 410\n"
    "layout(location = 0) in vec2 p;\n"
    "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";

static const char *TCS =
    "#version 410\n"
    "layout(vertices = 3) out;\n"
    "uniform float lvl;\n"
    "void main() {\n"
    "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
    "    gl_TessLevelOuter[0] = lvl;\n"
    "    gl_TessLevelOuter[1] = lvl;\n"
    "    gl_TessLevelOuter[2] = lvl;\n"
    "    gl_TessLevelInner[0] = lvl;\n"
    "}\n";

// A warp that is not linear in the tessellation coordinate, so one triangle
// and sixteen do not cover the same pixels.
static const char *TES =
    "#version 410\n"
    "layout(triangles, equal_spacing, ccw) in;\n"
    "void main() {\n"
    "    vec4 q = gl_TessCoord.x * gl_in[0].gl_Position\n"
    "           + gl_TessCoord.y * gl_in[1].gl_Position\n"
    "           + gl_TessCoord.z * gl_in[2].gl_Position;\n"
    "    float s = 0.30 * sin(9.4248 * gl_TessCoord.x) * sin(9.4248 * gl_TessCoord.y);\n"
    "    gl_Position = vec4(q.xy * 0.7 + vec2(s, s), 0.0, 1.0);\n"
    "}\n";

static const char *FS =
    "#version 410\n"
    "out vec4 o;\n"
    "void main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";

static GLuint compileOne(GLenum stage, const char *src)
{
    GLuint sh = glCreateShader(stage);
    GLint ok = 0;

    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);

    return ok ? sh : 0;
}

// Links whichever of the four stages are given; 0 means the link failed.
static GLuint linkStages(const char *vs, const char *tcs, const char *tes, const char *fs,
                         char *log, int log_size)
{
    struct { GLenum stage; const char *src; } all[] = {
        { GL_VERTEX_SHADER, vs },
        { GL_TESS_CONTROL_SHADER, tcs },
        { GL_TESS_EVALUATION_SHADER, tes },
        { GL_FRAGMENT_SHADER, fs },
    };
    GLuint prog = glCreateProgram();
    GLint ok = 0;

    if (log && log_size)
        log[0] = 0;

    for (unsigned i = 0; i < sizeof all / sizeof *all; i++)
    {
        GLuint sh;

        if (all[i].src == NULL)
            continue;

        sh = compileOne(all[i].stage, all[i].src);

        if (sh == 0)
        {
            if (log && log_size)
                snprintf(log, log_size, "stage 0x%x did not compile", all[i].stage);

            return 0;
        }

        glAttachShader(prog, sh);
    }

    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);

    if (!ok && log && log_size)
        glGetProgramInfoLog(prog, log_size, NULL, log);

    return ok ? prog : 0;
}

static int greenPixels(const MGLTestTarget *t)
{
    unsigned char *px = mgl_read_rgba8(t);
    int n = 0;

    if (px == NULL)
        return -1;

    for (int i = 0; i < t->width * t->height; i++)
        if (px[i * 4 + 1] > 200 && px[i * 4] < 60)
            n++;

    free(px);

    return n;
}

/* ---------- the tessellator really subdivides ---------- */

GPU_TEST(tessellation, level_changes_the_geometry)
{
    static const GLfloat tri[6] = { -1,-1, 1,-1, -1,1 };
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    GLint lvl;
    int flat, fine;
    char log[1024];

    prog = linkStages(VS, TCS, TES, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "tessellation program did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
    {
        CHECK(0);
        return;
    }

    mgl_target_bind(&t);
    glUseProgram(prog);
    lvl = glGetUniformLocation(prog, "lvl");
    CHECK_MSG(lvl >= 0, "the control shader's uniform has no location");

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);

    glViewport(0, 0, 64, 64);
    glPatchParameteri(GL_PATCH_VERTICES, 3);
    glClearColor(1, 0, 0, 1);

    glUniform1f(lvl, 4.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_PATCHES, 0, 3);
    flat = greenPixels(&t);

    glUniform1f(lvl, 16.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_PATCHES, 0, 3);
    fine = greenPixels(&t);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(flat > 0, "level 4 drew nothing");
    CHECK_MSG(fine > 0, "level 16 drew nothing");
    CHECK_MSG(flat != fine, "level 4 covered %d and level 16 covered %d", flat, fine);

    glUseProgram(0);
    mgl_target_destroy(&t);
}

/* ---------- what the program says about the domain ---------- */

GPU_TEST(tessellation, program_reports_its_domain)
{
    GLuint prog;
    GLint v = -1;
    char log[1024];

    prog = linkStages(VS, TCS, TES, FS, log, sizeof log);

    if (!prog)
    {
        CHECK_MSG(0, "tessellation program did not link: %s", log);
        return;
    }

    glGetProgramiv(prog, GL_TESS_CONTROL_OUTPUT_VERTICES, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(v, 3);

    glGetProgramiv(prog, GL_TESS_GEN_MODE, &v);
    CHECK_EQ_INT(v, GL_TRIANGLES);

    glGetProgramiv(prog, GL_TESS_GEN_SPACING, &v);
    CHECK_EQ_INT(v, GL_EQUAL);

    glGetProgramiv(prog, GL_TESS_GEN_VERTEX_ORDER, &v);
    CHECK_EQ_INT(v, GL_CCW);

    glGetProgramiv(prog, GL_TESS_GEN_POINT_MODE, &v);
    CHECK_EQ_INT(v, GL_FALSE);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteProgram(prog);
}

/* ---------- the linking rules ---------- */

GPU_TEST(tessellation, control_without_evaluation_does_not_link)
{
    char log[1024];
    GLuint prog = linkStages(VS, TCS, NULL, FS, log, sizeof log);

    // GL 4.6 section 7.3 names this one specifically
    CHECK_MSG(prog == 0, "a control shader with no evaluation shader linked anyway");
    CHECK_MSG(log[0] != 0, "the failed link left no info log");
}

// An evaluation shader on its own is legal; the control stage is then fixed
// function and the levels come from glPatchParameterfv.
GPU_TEST(tessellation, evaluation_without_control_links_and_draws)
{
    static const GLfloat tri[6] = { -1,-1, 1,-1, -1,1 };
    static const GLfloat inner[2] = { 1.0f, 1.0f };
    static const GLfloat outer[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    static const char *tes_passthrough =
        "#version 410\n"
        "layout(triangles, equal_spacing, ccw) in;\n"
        "void main() {\n"
        "    gl_Position = gl_TessCoord.x * gl_in[0].gl_Position\n"
        "                + gl_TessCoord.y * gl_in[1].gl_Position\n"
        "                + gl_TessCoord.z * gl_in[2].gl_Position;\n"
        "}\n";
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    char log[1024];
    int drawn;

    glPatchParameteri(GL_PATCH_VERTICES, 3);
    prog = linkStages(VS, NULL, tes_passthrough, FS, log, sizeof log);

    CHECK_MSG(prog != 0, "evaluation shader alone did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
    {
        CHECK(0);
        return;
    }

    mgl_target_bind(&t);
    glUseProgram(prog);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);

    glViewport(0, 0, 64, 64);
    glPatchParameterfv(GL_PATCH_DEFAULT_INNER_LEVEL, inner);
    glPatchParameterfv(GL_PATCH_DEFAULT_OUTER_LEVEL, outer);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_PATCHES, 0, 3);

    drawn = greenPixels(&t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(drawn > 1000, "the fixed function control stage drew %d pixels", drawn);

    glUseProgram(0);
    mgl_target_destroy(&t);
}

// Metal has no isoline tessellator. MGL runs isolines as quads and hands the
// segments to a generated geometry stage, so they draw as lines.
GPU_TEST(tessellation, isolines_draw_as_lines)
{
    static const char *tcs_iso =
        "#version 410\n"
        "layout(vertices = 4) out;\n"
        "void main() {\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "    gl_TessLevelOuter[0] = 4.0; gl_TessLevelOuter[1] = 8.0;\n"
        "}\n";
    static const char *tes_iso =
        "#version 410\n"
        "layout(isolines) in;\n"
        "void main() {\n"
        "    vec2 p = mix(vec2(-0.9), vec2(0.9), gl_TessCoord.xy);\n"
        "    gl_Position = vec4(p, 0.0, 1.0);\n"
        "}\n";
    static const GLfloat quad[8] = { -1,-1, 1,-1, 1,1, -1,1 };
    MGLTestTarget t;
    GLuint vao, vbo;
    char log[1024];
    GLuint prog = linkStages(VS, tcs_iso, tes_iso, FS, log, sizeof log);

    CHECK_MSG(prog != 0, "isolines did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glUseProgram(prog);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);

    glViewport(0, 0, 64, 64);
    glPatchParameteri(GL_PATCH_VERTICES, 4);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_PATCHES, 0, 4);

    int green = greenPixels(&t);

    // four one-pixel lines across most of the target, not a filled quad
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(green > 4 * 40 && green < 64 * 64 / 4, "isolines covered %d pixels", green);

    glUseProgram(0);
    mgl_target_destroy(&t);
}

/* ---------- the patch state queries ---------- */

GPU_TEST(tessellation, patch_parameters_read_back)
{
    static const GLfloat inner[2] = { 2.5f, 3.5f };
    static const GLfloat outer[4] = { 1.5f, 2.5f, 3.5f, 4.5f };
    GLint v = -1;
    GLfloat got_inner[2] = { 0 }, got_outer[4] = { 0 };

    glPatchParameteri(GL_PATCH_VERTICES, 4);
    glGetIntegerv(GL_PATCH_VERTICES, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(v, 4);

    glPatchParameterfv(GL_PATCH_DEFAULT_INNER_LEVEL, inner);
    glPatchParameterfv(GL_PATCH_DEFAULT_OUTER_LEVEL, outer);
    glGetFloatv(GL_PATCH_DEFAULT_INNER_LEVEL, got_inner);
    glGetFloatv(GL_PATCH_DEFAULT_OUTER_LEVEL, got_outer);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    for (int i = 0; i < 2; i++)
        CHECK_MSG(got_inner[i] == inner[i], "inner level %d reads %f, set %f",
                  i, got_inner[i], inner[i]);

    for (int i = 0; i < 4; i++)
        CHECK_MSG(got_outer[i] == outer[i], "outer level %d reads %f, set %f",
                  i, got_outer[i], outer[i]);

    glPatchParameteri(GL_PATCH_VERTICES, 3);
}

/* ---------- the buffer between the control and evaluation stages ---------- */

// Metal lays that buffer out from each stage's own declarations. A point size
// the control stage writes and the evaluation stage never reads used to shift
// every vertex after the first patch.
GPU_TEST(tessellation, ignored_control_output_keeps_the_layout)
{
    static const char *vs =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "out vec4 color;\n"
        "void main() { gl_PointSize = 0.1; color = vec4(0, 1, 0, 1); gl_Position = vec4(p, 0, 1); }\n";
    static const char *tcs =
        "#version 410\n"
        "layout(vertices = 3) out;\n"
        "in vec4 color[];\n"
        "out vec4 tcColor[];\n"
        "void main() {\n"
        "    tcColor[gl_InvocationID] = color[gl_InvocationID];\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "    gl_out[gl_InvocationID].gl_PointSize = gl_in[gl_InvocationID].gl_PointSize;\n"
        "    gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0; gl_TessLevelOuter[2] = 1.0;\n"
        "    gl_TessLevelInner[0] = 1.0;\n"
        "}\n";
    static const char *tes =
        "#version 410\n"
        "layout(triangles) in;\n"
        "in vec4 tcColor[];\n"
        "out vec4 c;\n"
        "void main() {\n"
        "    gl_Position = gl_TessCoord.x * gl_in[0].gl_Position + gl_TessCoord.y * gl_in[1].gl_Position\n"
        "                + gl_TessCoord.z * gl_in[2].gl_Position;\n"
        "    c = tcColor[0];\n"
        "}\n";
    static const char *fs = "#version 410\nin vec4 c;\nout vec4 o;\nvoid main() { o = c; }\n";
    static const GLfloat two[12] = { -1,-1, 1,-1, -1,1,  1,1, -1,1, 1,-1 };
    MGLTestTarget t;
    GLuint vao, vbo;
    char log[1024];
    GLuint prog = linkStages(vs, tcs, tes, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 32, 32, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glUseProgram(prog);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof two, two, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glViewport(0, 0, 32, 32);
    glPatchParameteri(GL_PATCH_VERTICES, 3);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_PATCHES, 0, 6);

    // both triangles, so the whole target
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(greenPixels(&t), 32 * 32);

    glUseProgram(0);
    mgl_target_destroy(&t);
}

/* ---------- built-ins in the tessellation stages ---------- */

// Point mode that reads the control stage's point size but never sets its own
// used to lose every point. Two draws in a row also used to hang.
GPU_TEST(tessellation, point_mode_keeps_points_that_read_point_size)
{
    static const char *vs = "#version 440\nvoid main() { gl_Position = vec4(0, 0, 0, 1); }\n";
    static const char *tcs =
        "#version 440\n"
        "layout(vertices = 3) out;\n"
        "out gl_PerVertex { vec4 gl_Position; float gl_PointSize; } gl_out[];\n"
        "void main() {\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "    gl_out[gl_InvocationID].gl_PointSize = 2.0 + float(gl_InvocationID);\n"
        "    gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0;\n"
        "    gl_TessLevelOuter[2] = 1.0; gl_TessLevelInner[0] = 1.0;\n"
        "}\n";
    static const char *tes =
        "#version 440\n"
        "layout(triangles) in;\n"
        "in gl_PerVertex { vec4 gl_Position; float gl_PointSize; } gl_in[];\n"
        "out gl_PerVertex { vec4 gl_Position; float gl_PointSize; };\n"
        "out float te_size;\n"
        "void main() {\n"
        "    gl_Position = vec4(gl_TessCoord, 1.0);\n"
        "    te_size = gl_in[0].gl_PointSize + gl_in[2].gl_PointSize;\n"
        "}\n";
    static const char *fs = "#version 440\nvoid main() {}\n";
    static const char *names[1] = { "te_size" };
    GLuint prog = glCreateProgram();
    GLuint vao, buf;
    GLint ok = 0;

    glAttachShader(prog, compileOne(GL_VERTEX_SHADER, vs));
    glAttachShader(prog, compileOne(GL_TESS_CONTROL_SHADER, tcs));
    glAttachShader(prog, compileOne(GL_TESS_EVALUATION_SHADER, tes));
    glAttachShader(prog, compileOne(GL_FRAGMENT_SHADER, fs));
    glTransformFeedbackVaryings(prog, 1, names, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_MSG(ok, "did not link");

    if (!ok)
        return;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glPatchParameteri(GL_PATCH_VERTICES, 3);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, buf);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 1024, NULL, GL_STATIC_DRAW);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buf);

    // a triangle at level one is its three corners; two draws record six
    glEnable(GL_RASTERIZER_DISCARD);
    glBeginTransformFeedback(GL_TRIANGLES);
    glDrawArrays(GL_PATCHES, 0, 3);
    glDrawArrays(GL_PATCHES, 0, 3);
    glEndTransformFeedback();
    glDisable(GL_RASTERIZER_DISCARD);

    const GLfloat *d = (const GLfloat *)glMapBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 1024, GL_MAP_READ_BIT);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(d != NULL);

    if (d)
    {
        for (int i = 0; i < 6; i++)
            CHECK_MSG(d[i] == 6.0f, "point %d captured %g, not 6", i, d[i]);

        glUnmapBuffer(GL_TRANSFORM_FEEDBACK_BUFFER);
    }

    glUseProgram(0);
    glDeleteProgram(prog);
}

GPU_TEST(tessellation, ids_read_back_through_feedback)
{
    static const char *vs = "#version 440\nvoid main() { gl_Position = vec4(0, 0, 0, 1); }\n";
    static const char *tcs =
        "#version 440\n"
        "layout(vertices = 4) out;\n"
        "out int tc_invocation[];\n"
        "out int tc_prim[];\n"
        "void main() {\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "    tc_invocation[gl_InvocationID] = gl_InvocationID;\n"
        "    tc_prim[gl_InvocationID] = gl_PrimitiveID;\n"
        "    gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0;\n"
        "    gl_TessLevelOuter[2] = 1.0; gl_TessLevelOuter[3] = 1.0;\n"
        "    gl_TessLevelInner[0] = 1.0; gl_TessLevelInner[1] = 1.0;\n"
        "}\n";
    static const char *tes =
        "#version 440\n"
        "layout(triangles, point_mode) in;\n"
        "in int tc_invocation[];\n"
        "in int tc_prim[];\n"
        "flat out int last_invocation;\n"
        "flat out int patch_vertices;\n"
        "flat out int prim_tc;\n"
        "flat out int prim_te;\n"
        "void main() {\n"
        "    gl_Position = vec4(0, 0, 0, 1);\n"
        "    last_invocation = tc_invocation[gl_PatchVerticesIn - 1];\n"
        "    patch_vertices = gl_PatchVerticesIn;\n"
        "    prim_tc = tc_prim[0];\n"
        "    prim_te = gl_PrimitiveID;\n"
        "}\n";
    static const char *fs = "#version 440\nvoid main() {}\n";
    static const char *names[4] = { "last_invocation", "patch_vertices", "prim_tc", "prim_te" };
    GLuint prog = glCreateProgram();
    GLuint vao, buf;
    GLint ok = 0;

    glAttachShader(prog, compileOne(GL_VERTEX_SHADER, vs));
    glAttachShader(prog, compileOne(GL_TESS_CONTROL_SHADER, tcs));
    glAttachShader(prog, compileOne(GL_TESS_EVALUATION_SHADER, tes));
    glAttachShader(prog, compileOne(GL_FRAGMENT_SHADER, fs));
    glTransformFeedbackVaryings(prog, 4, names, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_MSG(ok, "did not link");

    if (!ok)
        return;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glPatchParameteri(GL_PATCH_VERTICES, 4);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, buf);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 4096, NULL, GL_STATIC_DRAW);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buf);

    // two patches, drawn twice over: four patches. A triangle at level one
    // in point mode is its three corners, so twelve points.
    GLuint q = 0;
    GLint written = 0;

    glGenQueries(1, &q);
    glEnable(GL_RASTERIZER_DISCARD);
    glBeginQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, q);
    glBeginTransformFeedback(GL_POINTS);
    glDrawArraysInstanced(GL_PATCHES, 0, 8, 2);
    glEndTransformFeedback();
    glEndQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
    glDisable(GL_RASTERIZER_DISCARD);
    glGetQueryObjectiv(q, GL_QUERY_RESULT, &written);
    glDeleteQueries(1, &q);
    CHECK_EQ_INT(written, 12);

    const GLint *d = (const GLint *)glMapBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 4096, GL_MAP_READ_BIT);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK(d != NULL);

    if (d)
    {
        // the last vertex of the last patch of the second instance
        const GLint *v = d + (written > 0 ? written - 1 : 0) * 4;

        CHECK_EQ_INT(d[0], 3);      // gl_InvocationID of the last control invocation
        CHECK_EQ_INT(d[1], 4);      // gl_PatchVerticesIn
        CHECK_EQ_INT(d[2], 0);      // gl_PrimitiveID in the control stage
        CHECK_EQ_INT(d[3], 0);      // and in the evaluation stage
        CHECK_EQ_INT(v[2], 1);      // starts over for the second instance
        CHECK_EQ_INT(v[3], 1);
        glUnmapBuffer(GL_TRANSFORM_FEEDBACK_BUFFER);
    }

    glUseProgram(0);
    glDeleteProgram(prog);
}

/* ---------- two varyings sharing one location through component= ---------- */

// SPIRV-Cross refused component= on any tessellation interface. The buffers
// between these stages are read as plain structs, so each variable can be its
// own member -- but only if every stage lays them out the same way. Half of
// the green comes from each variable, so a slot read from the wrong place
// shows as black rather than passing.
GPU_TEST(tessellation, a_location_shared_through_component_survives_every_stage)
{
    static const GLfloat tri[6] = { -1,-1, 3,-1, -1,3 };
    static const char *vs =
        "#version 450\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 0, component = 0) out vec3 a;\n"
        "layout(location = 0, component = 3) out float b;\n"
        "void main() { a = vec3(0.0, 0.5, 0.0); b = 2.0; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *tcs =
        "#version 450\n"
        "layout(vertices = 3) out;\n"
        "layout(location = 0, component = 0) in vec3 a[];\n"
        "layout(location = 0, component = 3) in float b[];\n"
        "layout(location = 0, component = 0) out vec3 ta[];\n"
        "layout(location = 0, component = 3) out float tb[];\n"
        "void main() {\n"
        "    ta[gl_InvocationID] = a[gl_InvocationID];\n"
        "    tb[gl_InvocationID] = b[gl_InvocationID];\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "    gl_TessLevelOuter[0] = 2.0; gl_TessLevelOuter[1] = 2.0; gl_TessLevelOuter[2] = 2.0;\n"
        "    gl_TessLevelInner[0] = 2.0;\n"
        "}\n";
    static const char *tes =
        "#version 450\n"
        "layout(triangles, equal_spacing, ccw) in;\n"
        "layout(location = 0, component = 0) in vec3 ta[];\n"
        "layout(location = 0, component = 3) in float tb[];\n"
        "layout(location = 0, component = 0) flat out vec3 ea;\n"
        "layout(location = 0, component = 3) flat out float eb;\n"
        "void main() {\n"
        "    ea = ta[0]; eb = tb[1];\n"
        "    gl_Position = gl_TessCoord.x * gl_in[0].gl_Position\n"
        "                + gl_TessCoord.y * gl_in[1].gl_Position\n"
        "                + gl_TessCoord.z * gl_in[2].gl_Position;\n"
        "}\n";
    static const char *fs =
        "#version 450\n"
        "layout(location = 0, component = 0) flat in vec3 ea;\n"
        "layout(location = 0, component = 3) flat in float eb;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(ea.x, ea.y * eb, ea.z, 1.0); }\n";
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    int green;
    char log[2048];

    prog = linkStages(vs, tcs, tes, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "component-packed tessellation program did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
    {
        CHECK(0);
        return;
    }

    mgl_target_bind(&t);
    glUseProgram(prog);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);

    glViewport(0, 0, 64, 64);
    glPatchParameteri(GL_PATCH_VERTICES, 3);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_PATCHES, 0, 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // the patch covers the whole target, so every pixel should be full green
    green = greenPixels(&t);
    CHECK_MSG(green == 64 * 64, "%d of 4096 pixels green - a shared location lost a component", green);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// The evaluation stage stores to an image when Metal's own tessellator runs
// it, with no geometry stage after it. The stores never landed there, though
// they did behind a geometry stage.
GPU_TEST(tessellation, evaluation_stage_stores_to_an_image)
{
    static const char *TCS1 =
        "#version 420\n"
        "layout(vertices = 1) out;\n"
        "void main() {\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "    gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0;\n"
        "    gl_TessLevelOuter[2] = 1.0; gl_TessLevelInner[0] = 1.0;\n"
        "}\n";
    static const char *TES1 =
        "#version 420\n"
        "layout(triangles) in;\n"
        "layout(r32i, binding = 0) uniform iimage2D img;\n"
        "void main() {\n"
        "    imageStore(img, ivec2(0, 0), ivec4(7));\n"
        "    gl_Position = gl_in[0].gl_Position;\n"
        "}\n";
    static const char *FS1 =
        "#version 420\n"
        "out vec4 o;\n"
        "void main() { o = vec4(1.0); }\n";
    static const GLint zero = 0;
    static const GLfloat pt[2] = { 0, 0 };
    GLuint prog, tex, vao, vbo;
    GLint got = 0;
    char log[2048];
    MGLTestTarget t;

    prog = linkStages(VS, TCS1, TES1, FS1, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog || !mgl_target_create(&t, 4, 4, GL_RGBA8, 0))
        return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32I, 1, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RED_INTEGER, GL_INT, &zero);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32I);

    mgl_target_bind(&t);
    glViewport(0, 0, 4, 4);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof pt, pt, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);

    glUseProgram(prog);
    glPatchParameteri(GL_PATCH_VERTICES, 1);
    glDrawArrays(GL_PATCHES, 0, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);

    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_INT, &got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(got, 7);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// A pipeline with a control stage and no evaluation stage cannot link as one
// program, so drawing with it is an error. The draw was quietly skipped.
GPU_TEST(tessellation, a_control_stage_alone_cannot_draw)
{
    static const char *VS = "#version 460\nvoid main() { gl_Position = vec4(0); }\n";
    static const char *TCS =
        "#version 460\nlayout(vertices = 1) out;\n"
        "void main() { gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0; }\n";
    static const char *FS = "#version 460\nout vec4 o;\nvoid main() { o = vec4(1); }\n";
    GLuint vs = glCreateShaderProgramv(GL_VERTEX_SHADER, 1, &VS);
    GLuint tcs = glCreateShaderProgramv(GL_TESS_CONTROL_SHADER, 1, &TCS);
    GLuint fs = glCreateShaderProgramv(GL_FRAGMENT_SHADER, 1, &FS);
    GLuint pipe, vao;

    glGenProgramPipelines(1, &pipe);
    glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, vs);
    glUseProgramStages(pipe, GL_TESS_CONTROL_SHADER_BIT, tcs);
    glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, fs);
    glUseProgram(0);
    glBindProgramPipeline(pipe);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glPatchParameteri(GL_PATCH_VERTICES, 1);
    mgl_drain_errors();

    glDrawArrays(GL_PATCHES, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glBindProgramPipeline(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgramPipelines(1, &pipe);
    glDeleteProgram(vs);
    glDeleteProgram(tcs);
    glDeleteProgram(fs);
}

// A per-patch array has the same size on both sides of the tessellator
GPU_TEST(tessellation, a_patch_array_links)
{
    static const char *VS = "#version 440\nvoid main() { }\n";
    static const char *TCS =
        "#version 440\n"
        "layout (vertices = 16) out;\n"
        "patch out int r[16];\n"
        "void main() { r[gl_InvocationID] = gl_InvocationID; gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0; }\n";
    static const char *TES =
        "#version 440\n"
        "layout(isolines, point_mode) in;\n"
        "patch in int r[16];\n"
        "flat out ivec4 o;\n"
        "void main() { o = ivec4(r[0], r[1], r[2], r[15]); }\n";
    static const char *FS = "#version 440\nvoid main() { }\n";
    const char *src[4] = { VS, TCS, TES, FS };
    GLenum types[4] = { GL_VERTEX_SHADER, GL_TESS_CONTROL_SHADER, GL_TESS_EVALUATION_SHADER, GL_FRAGMENT_SHADER };
    GLuint p = glCreateProgram();
    GLint ok = -1;
    char log[512] = "";

    for (int i = 0; i < 4; i++)
    {
        GLuint sh = glCreateShader(types[i]);
        glShaderSource(sh, 1, &src[i], NULL);
        glCompileShader(sh);
        glAttachShader(p, sh);
        glDeleteShader(sh);
    }

    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(p, sizeof log, NULL, log);
    CHECK_MSG(ok == GL_TRUE, "did not link: %s", log);
    glDeleteProgram(p);
    mgl_drain_errors();
}

// array sizes written with a gl_Max constant
GPU_TEST(tessellation, outputs_sized_by_limit_constants_link)
{
    static const char *VS =
        "#version 440\n"
        "out Vertex { vec4 value[(gl_MaxTessControlInputComponents - 4) / 4]; } o;\n"
        "void main() { gl_Position = vec4(0); o.value[0] = vec4(1); }\n";
    static const char *TCS =
        "#version 440\n"
        "layout(vertices = 2) out;\n"
        "in Vertex { vec4 value[(gl_MaxTessControlInputComponents - 4) / 4]; } i[];\n"
        "out Vertex { vec4 value[(gl_MaxTessControlOutputComponents - 4) / 4]; } o[];\n"
        "void main() {\n"
        "    gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0;\n"
        "    o[gl_InvocationID].value[1] = i[gl_InvocationID].value[0];\n"
        "}\n";
    static const char *TES =
        "#version 440\n"
        "layout(isolines, point_mode) in;\n"
        "in Vertex { vec4 value[(gl_MaxTessEvaluationInputComponents - 4) / 4]; } i[];\n"
        "out Vertex { vec4 value[(gl_MaxTessEvaluationOutputComponents - 4) / 4]; } o;\n"
        "void main() { gl_Position = gl_in[0].gl_Position; o.value[2] = i[0].value[1]; }\n";
    static const char *FS = "#version 440\nvoid main() { }\n";
    const char *src[4] = { VS, TCS, TES, FS };
    GLenum types[4] = { GL_VERTEX_SHADER, GL_TESS_CONTROL_SHADER, GL_TESS_EVALUATION_SHADER, GL_FRAGMENT_SHADER };
    GLuint p = glCreateProgram();
    GLint ok = -1;
    char log[512] = "";

    for (int i = 0; i < 4; i++)
    {
        GLuint sh = glCreateShader(types[i]);
        glShaderSource(sh, 1, &src[i], NULL);
        glCompileShader(sh);
        glAttachShader(p, sh);
        glDeleteShader(sh);
    }

    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(p, sizeof log, NULL, log);
    CHECK_MSG(ok == GL_TRUE, "did not link: %s", log);
    glDeleteProgram(p);
    mgl_drain_errors();
}

// every element of a full-size patch array reaches the evaluation stage
GPU_TEST(tessellation, a_full_patch_array_reaches_evaluation)
{
    static const char *src[3] = {
        "#version 440\n"
        "void main() { gl_Position = vec4(0, 0, 0, 1); }\n",
        "#version 440\n"
        "layout(vertices = 2) out;\n"
        "patch out vec4 value[gl_MaxTessPatchComponents / 4];\n"
        "void main() {\n"
        "    gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0;\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "    for (int j = 0; j < gl_MaxTessPatchComponents / 4; j++)\n"
        "        value[j] = vec4(4 * j, 4 * j + 1, 4 * j + 2, 4 * j + 3);\n"
        "}\n",
        "#version 440\n"
        "layout(isolines, point_mode) in;\n"
        "patch in vec4 value[gl_MaxTessPatchComponents / 4];\n"
        "out vec4 r;\n"
        "void main() {\n"
        "    gl_Position = gl_in[0].gl_Position;\n"
        "    r = vec4(0.0);\n"
        "    for (int i = 0; i < gl_MaxTessPatchComponents / 4; i++) r += value[i];\n"
        "}\n" };
    static const GLenum stages[3] = { GL_VERTEX_SHADER, GL_TESS_CONTROL_SHADER, GL_TESS_EVALUATION_SHADER };
    const char *names[] = { "r" };
    GLfloat got[4 * 8] = { 0 };
    GLuint prog = glCreateProgram(), vao, buf;
    char log[2048] = "";
    GLint ok = 0, comps = 0;

    glGetIntegerv(GL_MAX_TESS_PATCH_COMPONENTS, &comps);

    for (int i = 0; i < 3; i++)
    {
        GLuint sh = glCreateShader(stages[i]);

        glShaderSource(sh, 1, &src[i], NULL);
        glCompileShader(sh);
        glAttachShader(prog, sh);
        glDeleteShader(sh);
    }

    glTransformFeedbackVaryings(prog, 1, names, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok)
        glGetProgramInfoLog(prog, sizeof log, NULL, log);
    CHECK_MSG(ok, "program did not link: %s", log);
    if (!ok)
    {
        glDeleteProgram(prog);
        return;
    }

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, buf);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, sizeof got, got, GL_DYNAMIC_READ);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buf);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glPatchParameteri(GL_PATCH_VERTICES, 1);
    glEnable(GL_RASTERIZER_DISCARD);
    glBeginTransformFeedback(GL_POINTS);
    glDrawArrays(GL_PATCHES, 0, 1);
    glEndTransformFeedback();
    glDisable(GL_RASTERIZER_DISCARD);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof got, got);

    int n = comps / 4;
    float want = 4.0f * n * (n - 1) / 2;

    CHECK_MSG(got[0] == want && got[1] == want + n && got[2] == want + 2 * n && got[3] == want + 3 * n,
              "read %g %g %g %g, want %g %g %g %g", got[0], got[1], got[2], got[3],
              want, want + n, want + 2 * n, want + 3 * n);

    glPatchParameteri(GL_PATCH_VERTICES, 3);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteBuffers(1, &buf);
    glDeleteVertexArrays(1, &vao);
}

// the evaluation stage reads back the levels the control stage wrote, not
// 16-bit roundings of them
GPU_TEST(tessellation, evaluation_reads_exact_levels)
{
    static const char *src[3] = {
        "#version 440\n"
        "void main() { gl_Position = vec4(0, 0, 0, 1); }\n",
        "#version 440\n"
        "layout(vertices = 1) out;\n"
        "void main() {\n"
        "    gl_TessLevelOuter[0] = 2.7; gl_TessLevelOuter[1] = 3.1;\n"
        "    gl_TessLevelOuter[2] = 1.0; gl_TessLevelOuter[3] = 1.0;\n"
        "    gl_TessLevelInner[0] = 1.3; gl_TessLevelInner[1] = 1.0;\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[0].gl_Position;\n"
        "}\n",
        "#version 440\n"
        "layout(quads, equal_spacing, point_mode) in;\n"
        "out vec4 r;\n"
        "void main() {\n"
        "    r = vec4(gl_TessLevelOuter[0], gl_TessLevelOuter[1], gl_TessLevelInner[0], 0);\n"
        "    gl_Position = vec4(gl_TessCoord.xy, 0, 1);\n"
        "}\n" };
    static const GLenum stages[3] = { GL_VERTEX_SHADER, GL_TESS_CONTROL_SHADER, GL_TESS_EVALUATION_SHADER };
    const char *names[] = { "r" };
    GLfloat got[4 * 64] = { 0 };
    GLuint prog = glCreateProgram(), vao, buf;
    char log[2048] = "";
    GLint ok = 0;

    for (int i = 0; i < 3; i++)
    {
        GLuint sh = glCreateShader(stages[i]);

        glShaderSource(sh, 1, &src[i], NULL);
        glCompileShader(sh);
        glAttachShader(prog, sh);
        glDeleteShader(sh);
    }

    glTransformFeedbackVaryings(prog, 1, names, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok)
        glGetProgramInfoLog(prog, sizeof log, NULL, log);
    CHECK_MSG(ok, "program did not link: %s", log);
    if (!ok)
    {
        glDeleteProgram(prog);
        return;
    }

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, buf);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, sizeof got, got, GL_DYNAMIC_READ);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buf);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glPatchParameteri(GL_PATCH_VERTICES, 1);
    glEnable(GL_RASTERIZER_DISCARD);
    glBeginTransformFeedback(GL_POINTS);
    glDrawArrays(GL_PATCHES, 0, 1);
    glEndTransformFeedback();
    glDisable(GL_RASTERIZER_DISCARD);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof got, got);
    CHECK_MSG(got[0] == 2.7f && got[1] == 3.1f && got[2] == 1.3f,
              "read %.6f %.6f %.6f, want 2.7 3.1 1.3", got[0], got[1], got[2]);

    glPatchParameteri(GL_PATCH_VERTICES, 3);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteBuffers(1, &buf);
    glDeleteVertexArrays(1, &vao);
}

// GL reads instanced element baseinstance + instance / divisor. The vertex
// stage that runs ahead of tessellation divided the base instance too.
GPU_TEST(tessellation, base_instance_is_not_divided)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in float inst;\n"
        "layout(std430, binding = 0) buffer Out { float got[]; };\n"
        "void main() { got[gl_InstanceID] = inst; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *tcs =
        "#version 460 core\n"
        "layout(vertices = 1) out;\n"
        "void main() { gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0; }\n";
    static const char *tes =
        "#version 460 core\n"
        "layout(isolines, point_mode) in;\n"
        "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    static const GLfloat verts[2] = { 0.0f, 0.0f };
    static const GLfloat insts[6] = { 10, 11, 12, 13, 14, 15 };
    GLfloat got[4] = { -1, -1, -1, -1 };
    MGLTestTarget t;
    GLuint vao, vbo[2], ssbo;
    char log[1024];
    GLuint prog = linkStages(vs, tcs, tes, FS, log, sizeof log);

    CHECK_MSG(prog != 0, "did not link: %s", log);
    if (!prog)
        return;

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) { glDeleteProgram(prog); SKIP("no target"); }

    mgl_target_bind(&t);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(2, vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof verts, verts, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof insts, insts, GL_STATIC_DRAW);
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 0, NULL);
    glVertexAttribDivisor(1, 2);
    glEnableVertexAttribArray(1);

    glGenBuffers(1, &ssbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof got, got, GL_DYNAMIC_COPY);

    glUseProgram(prog);
    glPatchParameteri(GL_PATCH_VERTICES, 1);
    glDrawArraysInstancedBaseInstance(GL_PATCHES, 0, 1, 4, 2);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);

    CHECK_MSG(got[0] == 12 && got[1] == 12 && got[2] == 13 && got[3] == 13,
              "instances read %g %g %g %g, want 12 12 13 13", got[0], got[1], got[2], got[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteBuffers(2, vbo);
    glDeleteBuffers(1, &ssbo);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

// Point mode draws through a geometry stage MGL writes. It copied a struct
// output whole without the struct's definition.
GPU_TEST(tessellation, a_struct_output_passes_through_point_mode)
{
    static const char *vs =
        "#version 460 core\nlayout(location = 0) in vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *tcs =
        "#version 460 core\n"
        "layout(vertices = 1) out;\n"
        "void main() { gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0; }\n";
    static const char *tes =
        "#version 460 core\n"
        "layout(isolines, point_mode) in;\n"
        "struct Inner { float a; vec2 b; };\n"
        "struct Outer { Inner i; float c; };\n"
        "flat out Outer s;\n"
        "void main() { s.i = Inner(0.25, vec2(0.5, 0.75)); s.c = 1.0; gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "struct Inner { float a; vec2 b; };\n"
        "struct Outer { Inner i; float c; };\n"
        "flat in Outer s;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0.0, s.i.a == 0.25 && s.i.b.y == 0.75 && s.c == 1.0 ? 1.0 : 0.0, 0.0, 1.0); }\n";
    static const GLfloat verts[2] = { 0.0f, 0.0f };
    MGLTestTarget t;
    GLuint vao, vbo;
    unsigned char *px, c[4] = { 0 };
    char log[1024];
    GLuint prog = linkStages(vs, tcs, tes, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "did not link: %s", log);
    if (!prog)
        return;

    if (!mgl_target_create(&t, 9, 9, GL_RGBA8, 0)) { glDeleteProgram(prog); SKIP("no target"); }

    mgl_target_bind(&t);
    glViewport(0, 0, 9, 9);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof verts, verts, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glUseProgram(prog);
    glPatchParameteri(GL_PATCH_VERTICES, 1);
    glDrawArrays(GL_PATCHES, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);

    if (px)
    {
        mgl_pixel_at(px, &t, 4, 4, c);
        CHECK_MSG(c[1] > 200 && c[0] < 60, "centre = %d,%d,%d - want green", c[0], c[1], c[2]);
        free(px);
    }

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

// Two vertex inputs in one location through component= share the attribute.
// The second was moved to a spare attribute as if it aliased the first, which
// the vertex stage feeding tessellation never filled.
GPU_TEST(tessellation, component_inputs_share_one_attribute)
{
    static const GLfloat attr[] = { -1,-1, 0.25f,0.5f,0.75f,1,  3,-1, 0.25f,0.5f,0.75f,1,  -1,3, 0.25f,0.5f,0.75f,1 };
    static const char *vs =
        "#version 450\n"
        "layout(location = 15) in vec2 p;\n"
        "layout(location = 0, component = 0) in vec2 lo;\n"
        "layout(location = 0, component = 2) in vec2 hi;\n"
        "layout(location = 0) flat out float ok;\n"
        "void main() { ok = float(lo == vec2(0.25, 0.5) && hi == vec2(0.75, 1.0)); gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *tcs =
        "#version 450\n"
        "layout(vertices = 3) out;\n"
        "layout(location = 0) in float ok[];\n"
        "layout(location = 0) out float tok[];\n"
        "void main() {\n"
        "    tok[gl_InvocationID] = ok[gl_InvocationID];\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "    gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0; gl_TessLevelOuter[2] = 1.0;\n"
        "    gl_TessLevelInner[0] = 1.0;\n"
        "}\n";
    static const char *tes =
        "#version 450\n"
        "layout(triangles, equal_spacing, ccw) in;\n"
        "layout(location = 0) in float tok[];\n"
        "layout(location = 0) flat out float eok;\n"
        "void main() {\n"
        "    eok = tok[0] * tok[1] * tok[2];\n"
        "    gl_Position = gl_TessCoord.x * gl_in[0].gl_Position\n"
        "                + gl_TessCoord.y * gl_in[1].gl_Position\n"
        "                + gl_TessCoord.z * gl_in[2].gl_Position;\n"
        "}\n";
    static const char *gs =
        "#version 450\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "layout(location = 0) flat in float eok[];\n"
        "layout(location = 0) flat out float gok;\n"
        "void main() {\n"
        "    for (int i = 0; i < 3; i++) { gok = eok[i]; gl_Position = gl_in[i].gl_Position; EmitVertex(); }\n"
        "}\n";
    static const char *fs =
        "#version 450\n"
        "layout(location = 0) flat in float gok;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0.0, gok, 0.0, 1.0); }\n";
    const char *src[5] = { vs, tcs, tes, gs, fs };
    static const GLenum stages[5] = { GL_VERTEX_SHADER, GL_TESS_CONTROL_SHADER, GL_TESS_EVALUATION_SHADER,
                                      GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER };
    MGLTestTarget t;
    GLuint prog = glCreateProgram(), vao, vbo;
    GLint ok = 0;
    int green;

    for (int i = 0; i < 5; i++)
    {
        GLuint sh = compileOne(stages[i], src[i]);

        CHECK_MSG(sh != 0, "stage 0x%x did not compile", stages[i]);
        glAttachShader(prog, sh);
        glDeleteShader(sh);
    }

    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);

    if (!ok)
        prog = 0;

    if (!prog || !mgl_target_create(&t, 64, 64, GL_RGBA8, 0))
    {
        CHECK(0);
        return;
    }

    mgl_target_bind(&t);
    glUseProgram(prog);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof attr, attr, GL_STATIC_DRAW);
    glVertexAttribPointer(15, 2, GL_FLOAT, GL_FALSE, 6 * sizeof(GLfloat), 0);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 6 * sizeof(GLfloat), (void *)(2 * sizeof(GLfloat)));
    glEnableVertexAttribArray(15);
    glEnableVertexAttribArray(0);

    glViewport(0, 0, 64, 64);
    glPatchParameteri(GL_PATCH_VERTICES, 3);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_PATCHES, 0, 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    green = greenPixels(&t);
    CHECK_MSG(green == 64 * 64, "%d of 4096 pixels green - an input read from the wrong attribute", green);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}


/* ---------- a texture only the evaluation stage samples ---------- */

// The evaluation stage is bound as the vertex function after the pass for
// the draw is open. A texture only it samples is made real before then, or
// an upload pending on it would end that pass under the draw. Two draws in
// one pass, an upload between them: each sees the texels it was drawn with.
GPU_TEST(tessellation, an_upload_to_a_texture_only_the_evaluation_stage_samples_reaches_the_next_draw)
{
    static const GLfloat quad[12] = { -1,-1, 1,-1, -1,1,  1,-1, 1,1, -1,1 };
    static const GLfloat inner[2] = { 1.0f, 1.0f };
    static const GLfloat outer[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    static const unsigned char red[4] = { 255, 0, 0, 255 }, green[4] = { 0, 255, 0, 255 };
    static const unsigned char blue[16] = { 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255 };
    static const char *tes =
        "#version 410\n"
        "layout(triangles, equal_spacing, ccw) in;\n"
        "uniform sampler2D tex;\n"
        "out vec4 e_col;\n"
        "void main() {\n"
        "    e_col = texelFetch(tex, ivec2(0), 0);\n"
        "    gl_Position = gl_TessCoord.x * gl_in[0].gl_Position\n"
        "                + gl_TessCoord.y * gl_in[1].gl_Position\n"
        "                + gl_TessCoord.z * gl_in[2].gl_Position;\n"
        "}\n";
    static const char *fs =
        "#version 410\n"
        "in vec4 e_col;\n"
        "out vec4 o;\n"
        "void main() { o = e_col; }\n";
    MGLTestTarget t;
    GLuint prog, vao, vbo, tex;
    char log[1024];
    unsigned char *px, l[4] = { 0 }, m[4] = { 0 }, r[4] = { 0 };

    glPatchParameteri(GL_PATCH_VERTICES, 3);
    prog = linkStages(VS, NULL, tes, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "evaluation sampling program did not link: %s", log);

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
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glPatchParameterfv(GL_PATCH_DEFAULT_INNER_LEVEL, inner);
    glPatchParameterfv(GL_PATCH_DEFAULT_OUTER_LEVEL, outer);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    // an update in place, then new storage that is only made real when the
    // next draw binds it
    glViewport(0, 0, 21, 64);
    glDrawArrays(GL_PATCHES, 0, 6);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, green);
    glViewport(21, 0, 21, 64);
    glDrawArrays(GL_PATCHES, 0, 6);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, blue);
    glViewport(42, 0, 22, 64);
    glDrawArrays(GL_PATCHES, 0, 6);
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

// A tessellated draw sends the evaluation stage's buffers on the vertex
// stage's slots (the evaluation stage's binding 1 lands where the vertex
// stage's binding 0 does). A plain draw after it in the same pass sends its
// own again, even though it sent the same ones before the tessellated draw.
// Today a tessellation program also turns the buffer shadow off, which covers
// this on its own; the test holds if that changes. So it is a guard, not a
// regression test for dbb4930: it passes with that change reverted, and
// failed without it only when tessellation programs were made shadowable.
static int colourEverywhere(const MGLTestTarget *t, int r, int g, int b)
{
    unsigned char *px = mgl_read_rgba8(t);
    int n = 0;

    if (px == NULL)
        return -1;
    for (int i = 0; i < t->width * t->height; i++)
        if ((px[i * 4] > 128) == r && (px[i * 4 + 1] > 128) == g && (px[i * 4 + 2] > 128) == b)
            n++;
    free(px);
    return n;
}

static void tessThenPlain(int blocks)
{
    static const char *PLAIN_VS_BLOCK =
        "#version 420\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(std140, binding = 0) uniform C { vec4 c; };\n"
        "out vec4 col;\n"
        "void main() { col = c; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *PLAIN_VS_UNIFORM =
        "#version 420\n"
        "layout(location = 0) in vec2 p;\n"
        "uniform vec4 c;\n"
        "out vec4 col;\n"
        "void main() { col = c; gl_Position = vec4(p, 0.0, 1.0); }\n";
    // the tessellated program's own vertex stage sends binding 0 on the slot
    // its evaluation stage then takes for binding 1
    static const char *PASS_VS_BLOCK =
        "#version 420\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(std140, binding = 0) uniform V { vec4 v; };\n"
        "void main() { gl_Position = vec4(p, v.w - 1.0, 1.0); }\n";
    static const char *PASS_VS =
        "#version 420\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *TCS1 =
        "#version 420\n"
        "layout(vertices = 3) out;\n"
        "void main() {\n"
        "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "    gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0;\n"
        "    gl_TessLevelOuter[2] = 1.0; gl_TessLevelInner[0] = 1.0;\n"
        "}\n";
    static const char *TES_BLOCK =
        "#version 420\n"
        "layout(triangles) in;\n"
        "layout(std140, binding = 1) uniform C { vec4 c; };\n"
        "out vec4 col;\n"
        "void main() {\n"
        "    col = c;\n"
        "    gl_Position = gl_TessCoord.x * gl_in[0].gl_Position + gl_TessCoord.y * gl_in[1].gl_Position\n"
        "                + gl_TessCoord.z * gl_in[2].gl_Position;\n"
        "}\n";
    static const char *TES_UNIFORM =
        "#version 420\n"
        "layout(triangles) in;\n"
        "uniform vec4 c;\n"
        "out vec4 col;\n"
        "void main() {\n"
        "    col = c;\n"
        "    gl_Position = gl_TessCoord.x * gl_in[0].gl_Position + gl_TessCoord.y * gl_in[1].gl_Position\n"
        "                + gl_TessCoord.z * gl_in[2].gl_Position;\n"
        "}\n";
    static const char *FS1 =
        "#version 420\n"
        "in vec4 col;\n"
        "out vec4 o;\n"
        "void main() { o = col; }\n";
    static const GLfloat tri[6] = { -1, -1, 3, -1, -1, 3 };
    static const GLfloat green[4] = { 0, 1, 0, 1 }, red[4] = { 1, 0, 0, 1 };
    GLuint plain, tess, vao, vbo, ubo[2];
    char log[2048];
    MGLTestTarget t;

    plain = linkStages(blocks ? PLAIN_VS_BLOCK : PLAIN_VS_UNIFORM, NULL, NULL, FS1, log, sizeof log);
    CHECK_MSG(plain != 0, "plain link: %s", log);
    tess = linkStages(blocks ? PASS_VS_BLOCK : PASS_VS, TCS1, blocks ? TES_BLOCK : TES_UNIFORM, FS1, log, sizeof log);
    CHECK_MSG(tess != 0, "tess link: %s", log);
    if (!plain || !tess || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        return;

    glGenBuffers(2, ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo[0]);
    glBufferData(GL_UNIFORM_BUFFER, sizeof green, green, GL_STATIC_DRAW);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo[1]);
    glBufferData(GL_UNIFORM_BUFFER, sizeof red, red, GL_STATIC_DRAW);
    glUseProgram(plain);
    glUniform4fv(glGetUniformLocation(plain, "c"), 1, green);
    glUseProgram(tess);
    glUniform4fv(glGetUniformLocation(tess, "c"), 1, red);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glPatchParameteri(GL_PATCH_VERTICES, 3);

    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo[0]);
    glBindBufferBase(GL_UNIFORM_BUFFER, 1, ubo[1]);
    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(plain);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glUseProgram(tess);
    glDrawArrays(GL_PATCHES, 0, 3);
    CHECK_EQ_INT(colourEverywhere(&t, 1, 0, 0), 64);

    mgl_target_bind(&t);
    glUseProgram(plain);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glUseProgram(tess);
    glDrawArrays(GL_PATCHES, 0, 3);
    glUseProgram(plain);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(colourEverywhere(&t, 0, 1, 0) == 64, "the plain draw after the tessellated one took its %s",
              blocks ? "uniform block" : "uniforms");

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(2, ubo);
    glDeleteProgram(plain);
    glDeleteProgram(tess);
    mgl_target_destroy(&t);
}

GPU_TEST(tessellation, a_plain_draw_after_a_tessellated_one_sends_its_own_uniform_block)
{
    tessThenPlain(1);
}

GPU_TEST(tessellation, a_plain_draw_after_a_tessellated_one_sends_its_own_uniforms)
{
    tessThenPlain(0);
}

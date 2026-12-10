/*
 * test_cull_distance.c
 * Copyright (C) The MooGL Project
 *
 * gl_CullDistance throws a primitive away only when every one of its vertices
 * says to. Metal has no such thing, so MGL records the distances in a pass of
 * its own and picks the survivors in compute. The difference that matters is
 * the triangle with one negative corner: clipping would cut it, culling keeps
 * all of it.
 */

#include "mgl_test.h"
#include "harness.h"
#include <stdlib.h>
#include <string.h>

static const char *VS =
    "#version 450\n"
    "layout(location = 0) in vec2 p;\n"
    "layout(location = 1) in float d;\n"
    "out float gl_CullDistance[1];\n"
    "void main()\n"
    "{\n"
    "    gl_Position = vec4(p, 0.0, 1.0);\n"
    "    gl_CullDistance[0] = d;\n"
    "}\n";

static const char *FS =
    "#version 450\n"
    "out vec4 o;\n"
    "void main() { o = vec4(0, 1, 0, 1); }\n";

/* A triangle that covers the whole target, with a cull distance per corner. */
static GLuint triangleWithDistances(GLuint *vbo, float d0, float d1, float d2)
{
    GLfloat v[] = {
        -1.0f, -1.0f, d0,
         3.0f, -1.0f, d1,
        -1.0f,  3.0f, d2,
    };
    GLuint vao = 0;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, vbo);
    glBindBuffer(GL_ARRAY_BUFFER, *vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 12, (void *)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 12, (void *)8);
    glEnableVertexAttribArray(1);

    return vao;
}

static int greenPixels(const MGLTestTarget *t)
{
    unsigned char *px = mgl_read_rgba8(t);
    int n = 0;

    if (px == NULL)
        return -1;

    for (int y = 0; y < t->height; y++)
        for (int x = 0; x < t->width; x++)
        {
            unsigned char c[4];

            mgl_pixel_at(px, t, x, y, c);

            if (c[1] > 200 && c[0] < 60)
                n++;
        }

    free(px);

    return n;
}

static int drawWithDistances(GLuint prog, float d0, float d1, float d2)
{
    MGLTestTarget t;
    GLuint vao, vbo = 0;
    int green;

    if (!mgl_target_create(&t, 32, 32, GL_RGBA8, 0))
        return -1;

    mgl_target_bind(&t);
    glUseProgram(prog);
    vao = triangleWithDistances(&vbo, d0, d1, d2);
    glViewport(0, 0, 32, 32);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    green = greenPixels(&t);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);

    return green;
}

GPU_TEST(cull_distance, every_corner_negative_drops_the_triangle)
{
    char log[2048];
    GLuint prog = mgl_build_program(VS, FS, log, sizeof log);

    CHECK_MSG(prog != 0, "cull distance program did not link: %s", log);

    if (!prog)
        return;

    CHECK_EQ_INT(drawWithDistances(prog, -1.0f, -1.0f, -1.0f), 0);

    glDeleteProgram(prog);
}

// Every draw call culls, not only the plain ones: an instanced draw of one
// instance (with a base instance too), the indirect draws and the multi-draw
// indirect ones, with 32- and 16-bit indices, a base vertex, and indices past
// the index count. Each draws the all-negative
// triangle, which must go, and then the one-negative one, which must stay.
enum {
    CULL_ARRAYS_INSTANCED, CULL_ELEMENTS_INSTANCED, CULL_ELEMENTS_BASE_INSTANCE,
    CULL_ARRAYS_INDIRECT, CULL_ELEMENTS_INDIRECT, CULL_MULTI_ARRAYS_INDIRECT, CULL_MULTI_ELEMENTS_INDIRECT,
    CULL_ELEMENTS_SHORT, CULL_ELEMENTS_BASE_VERTEX, CULL_ELEMENTS_PAST_COUNT, CULL_CALLS
};
static const char *const CULL_CALL_NAME[CULL_CALLS] = {
    "glDrawArraysInstanced", "glDrawElementsInstanced", "glDrawElementsInstancedBaseVertexBaseInstance",
    "glDrawArraysIndirect", "glDrawElementsIndirect", "glMultiDrawArraysIndirect",
    "glMultiDrawElementsIndirect", "glDrawElements with 16-bit indices",
    "glDrawElementsBaseVertex with base vertex 3", "glDrawElements naming vertices 3 to 5",
};

static int drawCallWithDistances(GLuint prog, int call, float d0, float d1, float d2)
{
    static const GLuint idx[3] = { 0, 1, 2 }, high[3] = { 3, 4, 5 };
    static const GLushort sidx[3] = { 0, 1, 2 };
    // count, instances, first (index), base vertex (elements only), base instance
    static const GLuint arrays_cmd[2][4] = { { 3, 1, 0, 0 }, { 3, 1, 0, 0 } };
    static const GLuint elements_cmd[2][5] = { { 3, 1, 0, 0, 0 }, { 3, 1, 0, 0, 0 } };
    MGLTestTarget t;
    GLuint vao, vbo = 0, ibo = 0, ind = 0;
    int green;

    if (!mgl_target_create(&t, 32, 32, GL_RGBA8, 0))
        return -1;

    mgl_target_bind(&t);
    glUseProgram(prog);
    vao = triangleWithDistances(&vbo, d0, d1, d2);
    if (call == CULL_ELEMENTS_BASE_VERTEX || call == CULL_ELEMENTS_PAST_COUNT)
    {
        // a kept triangle first, then the one under test as vertices 3 to 5
        GLfloat v[18] = {
            -1.0f, -1.0f, 1.0f,   3.0f, -1.0f, 1.0f,   -1.0f, 3.0f, 1.0f,
            -1.0f, -1.0f, d0,     3.0f, -1.0f, d1,     -1.0f, 3.0f, d2,
        };

        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    }
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    if (call == CULL_ELEMENTS_PAST_COUNT)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof high, high, GL_STATIC_DRAW);
    else if (call == CULL_ELEMENTS_SHORT)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof sidx, sidx, GL_STATIC_DRAW);
    else
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
    glGenBuffers(1, &ind);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, ind);
    if (call == CULL_ARRAYS_INDIRECT || call == CULL_MULTI_ARRAYS_INDIRECT)
        glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof arrays_cmd, arrays_cmd, GL_STATIC_DRAW);
    else
        glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof elements_cmd, elements_cmd, GL_STATIC_DRAW);

    glViewport(0, 0, 32, 32);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    switch (call)
    {
        case CULL_ARRAYS_INSTANCED:       glDrawArraysInstanced(GL_TRIANGLES, 0, 3, 1); break;
        case CULL_ELEMENTS_INSTANCED:     glDrawElementsInstanced(GL_TRIANGLES, 3, GL_UNSIGNED_INT, 0, 1); break;
        case CULL_ELEMENTS_BASE_INSTANCE:
            glDrawElementsInstancedBaseVertexBaseInstance(GL_TRIANGLES, 3, GL_UNSIGNED_INT, 0, 1, 0, 2);
            break;
        case CULL_ARRAYS_INDIRECT:        glDrawArraysIndirect(GL_TRIANGLES, 0); break;
        case CULL_ELEMENTS_INDIRECT:      glDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT, 0); break;
        case CULL_MULTI_ARRAYS_INDIRECT:  glMultiDrawArraysIndirect(GL_TRIANGLES, 0, 2, 0); break;
        case CULL_MULTI_ELEMENTS_INDIRECT: glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT, 0, 2, 0); break;
        case CULL_ELEMENTS_SHORT:         glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_SHORT, 0); break;
        case CULL_ELEMENTS_BASE_VERTEX:   glDrawElementsBaseVertex(GL_TRIANGLES, 3, GL_UNSIGNED_INT, 0, 3); break;
        case CULL_ELEMENTS_PAST_COUNT:    glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_INT, 0); break;
    }

    green = greenPixels(&t);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &ind);
    mgl_target_destroy(&t);

    return green;
}

GPU_TEST(cull_distance, every_draw_call_culls)
{
    char log[2048];
    GLuint prog = mgl_build_program(VS, FS, log, sizeof log);

    CHECK_MSG(prog != 0, "cull distance program did not link: %s", log);
    if (!prog)
        return;

    for (int call = 0; call < CULL_CALLS; call++)
    {
        int gone = drawCallWithDistances(prog, call, -1.0f, -1.0f, -1.0f);
        int kept = drawCallWithDistances(prog, call, -1.0f, 1.0f, 1.0f);

        CHECK_MSG(gone == 0, "%s: every corner negative left %d green pixels", CULL_CALL_NAME[call], gone);
        CHECK_MSG(kept == 32 * 32, "%s: one negative corner left %d of %d green pixels", CULL_CALL_NAME[call],
                  kept, 32 * 32);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(prog);
}

GPU_TEST(cull_distance, one_negative_corner_keeps_the_whole_triangle)
{
    char log[2048];
    GLuint prog = mgl_build_program(VS, FS, log, sizeof log);
    int all_positive, one_negative;

    CHECK_MSG(prog != 0, "cull distance program did not link: %s", log);

    if (!prog)
        return;

    all_positive = drawWithDistances(prog, 1.0f, 1.0f, 1.0f);
    one_negative = drawWithDistances(prog, -1.0f, 1.0f, 1.0f);

    CHECK_MSG(all_positive > 400, "a triangle with no negative distance drew %d pixels", all_positive);
    CHECK_MSG(one_negative == all_positive,
              "one negative corner cut the triangle down to %d of %d pixels -- that is clipping, not culling",
              one_negative, all_positive);

    glDeleteProgram(prog);
}

GPU_TEST(cull_distance, the_limits_are_answered)
{
    GLint v = -1;

    glGetIntegerv(GL_MAX_CULL_DISTANCES, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(v >= 8, "GL_MAX_CULL_DISTANCES is %d, the 4.6 floor is 8", v);

    v = -1;
    glGetIntegerv(GL_MAX_COMBINED_CLIP_AND_CULL_DISTANCES, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(v >= 8, "GL_MAX_COMBINED_CLIP_AND_CULL_DISTANCES is %d, the 4.6 floor is 8", v);
}

/* ---------------------------------------------------------------------------
 * Through a geometry stage.
 *
 * The geometry shader is rewritten into a compute pass, so gl_CullDistance has
 * to travel through the generated structs rather than through GL's own
 * plumbing, and the primitive is dropped inside the emitter.
 */

static GLuint compileStage(GLenum stage, const char *src, char *log, int log_size)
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

    v = compileStage(GL_VERTEX_SHADER, vs, log, log_size);
    g = compileStage(GL_GEOMETRY_SHADER, gs, log, log_size);
    f = compileStage(GL_FRAGMENT_SHADER, fs, log, log_size);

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

/* passes the vertex stage's cull distance straight through */
static const char *GS_PASS_CULL =
    "#version 450\n"
    "layout(triangles) in;\n"
    "layout(triangle_strip, max_vertices = 3) out;\n"
    "out float gl_CullDistance[1];\n"
    "void main()\n"
    "{\n"
    "    for (int i = 0; i < 3; i++)\n"
    "    {\n"
    "        gl_Position = gl_in[i].gl_Position;\n"
    "        gl_CullDistance[0] = gl_in[i].gl_CullDistance[0];\n"
    "        EmitVertex();\n"
    "    }\n"
    "    EndPrimitive();\n"
    "}\n";

/* ignores what came in and culls on its own terms */
static const char *GS_OWN_CULL =
    "#version 450\n"
    "layout(triangles) in;\n"
    "layout(triangle_strip, max_vertices = 3) out;\n"
    "out float gl_CullDistance[1];\n"
    "uniform float bias;\n"
    "void main()\n"
    "{\n"
    "    for (int i = 0; i < 3; i++)\n"
    "    {\n"
    "        gl_Position = gl_in[i].gl_Position;\n"
    "        gl_CullDistance[0] = bias;\n"
    "        EmitVertex();\n"
    "    }\n"
    "    EndPrimitive();\n"
    "}\n";

GPU_TEST(cull_distance, a_geometry_stage_passes_the_distance_through)
{
    char log[2048];
    GLuint prog = linkVGF(VS, GS_PASS_CULL, FS, log, sizeof log);
    int all_positive, one_negative, all_negative;

    CHECK_MSG(prog != 0, "the geometry cull program did not build: %s", log);

    if (!prog)
        return;

    all_positive = drawWithDistances(prog, 1.0f, 1.0f, 1.0f);
    one_negative = drawWithDistances(prog, -1.0f, 1.0f, 1.0f);
    all_negative = drawWithDistances(prog, -1.0f, -1.0f, -1.0f);

    CHECK_MSG(all_positive > 400, "the geometry stage drew %d pixels with nothing culled", all_positive);
    CHECK_MSG(one_negative == all_positive,
              "one negative corner cut the triangle to %d of %d pixels -- that is clipping, not culling",
              one_negative, all_positive);
    CHECK_EQ_INT(all_negative, 0);

    glDeleteProgram(prog);
}

GPU_TEST(cull_distance, a_geometry_stage_can_cull_on_its_own)
{
    char log[2048];
    GLuint prog = linkVGF(VS, GS_OWN_CULL, FS, log, sizeof log);
    GLint bias;

    CHECK_MSG(prog != 0, "the geometry cull program did not build: %s", log);

    if (!prog)
        return;

    glUseProgram(prog);
    bias = glGetUniformLocation(prog, "bias");
    CHECK_MSG(bias >= 0, "the geometry shader's own uniform has no location");

    /* the vertex stage says keep, the geometry stage says drop */
    glUniform1f(bias, -1.0f);
    glUseProgram(0);
    CHECK_EQ_INT(drawWithDistances(prog, 1.0f, 1.0f, 1.0f), 0);

    glUseProgram(prog);
    glUniform1f(bias, 1.0f);
    glUseProgram(0);
    CHECK_MSG(drawWithDistances(prog, -1.0f, -1.0f, -1.0f) > 400,
              "the geometry stage kept the primitive and it still did not draw");

    glDeleteProgram(prog);
}

/* ---------- cull distance written by a tessellation stage ---------- */

// A tessellation evaluation stage that writes a cull distance is drawn through
// a geometry stage MGL generates. That stage passed gl_CullDistance on under
// the rewrite's internal name, as an ordinary varying nothing wrote, so the
// program never linked.
static GLuint linkTess(const char *vs, const char *tcs, const char *tes, const char *fs,
                       char *log, int log_size)
{
    GLuint p = glCreateProgram();
    GLuint s[4];
    GLint ok = 0;

    s[0] = compileStage(GL_VERTEX_SHADER, vs, log, log_size);
    s[1] = compileStage(GL_TESS_CONTROL_SHADER, tcs, log, log_size);
    s[2] = compileStage(GL_TESS_EVALUATION_SHADER, tes, log, log_size);
    s[3] = compileStage(GL_FRAGMENT_SHADER, fs, log, log_size);

    for (int i = 0; i < 4; i++)
    {
        if (!s[i])
            return 0;

        glAttachShader(p, s[i]);
    }

    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);

    if (!ok && log && log_size)
        glGetProgramInfoLog(p, log_size, NULL, log);

    return ok ? p : 0;
}

GPU_TEST(cull_distance, a_tessellation_stage_can_cull_a_whole_patch)
{
    static const char *vs =
        "#version 450\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *tcs =
        "#version 450\n"
        "layout(vertices = 3) out;\n"
        "void main() {\n"
        "  gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "  gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0; gl_TessLevelOuter[2] = 1.0;\n"
        "  gl_TessLevelInner[0] = 1.0;\n"
        "}\n";
    static const char *tes =
        "#version 450\n"
        "layout(triangles) in;\n"
        "uniform float dist;\n"
        "uniform float slope;\n"
        "out float gl_CullDistance[1];\n"
        "void main() {\n"
        "  gl_Position = gl_TessCoord.x * gl_in[0].gl_Position + gl_TessCoord.y * gl_in[1].gl_Position\n"
        "              + gl_TessCoord.z * gl_in[2].gl_Position;\n"
        "  gl_CullDistance[0] = dist + slope * gl_TessCoord.x;\n"
        "}\n";
    static const GLfloat tri[6] = { -1,-1, 3,-1, -1,3 };
    MGLTestTarget t;
    GLuint prog, vao = 0, vbo = 0;
    int kept, culled, mixed;
    char log[2048];

    prog = linkTess(vs, tcs, tes, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "tessellation cull program did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 32, 32, GL_RGBA8, 0))
        return;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);

    mgl_target_bind(&t);
    glViewport(0, 0, 32, 32);
    glUseProgram(prog);
    glPatchParameteri(GL_PATCH_VERTICES, 3);

    glUniform1f(glGetUniformLocation(prog, "dist"), 1.0f);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_PATCHES, 0, 3);
    kept = greenPixels(&t);

    glUniform1f(glGetUniformLocation(prog, "dist"), -1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_PATCHES, 0, 3);
    culled = greenPixels(&t);

    // one corner in front and two behind: culling keeps the whole triangle,
    // where clipping would have cut it
    glUniform1f(glGetUniformLocation(prog, "dist"), -0.5f);
    glUniform1f(glGetUniformLocation(prog, "slope"), 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_PATCHES, 0, 3);
    mixed = greenPixels(&t);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(kept == 32 * 32, "a positive distance drew %d of 1024 pixels", kept);
    CHECK_MSG(culled == 0, "a negative distance still drew %d pixels", culled);
    CHECK_MSG(mixed == 32 * 32, "a triangle with one corner in front drew %d of 1024 pixels", mixed);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// The last stage before the rasteriser need not declare gl_CullDistance or
// gl_ClipDistance: written with constant indices, each is sized by them. The
// geometry stage MGL puts behind tessellation passed on only the ones it saw
// declared, so an evaluation stage's undeclared distances did nothing.
GPU_TEST(cull_distance, a_tessellation_stage_culls_and_clips_with_undeclared_distances)
{
    static const char *vs =
        "#version 450\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *tcs =
        "#version 450\n"
        "layout(vertices = %d) out;\n"
        "void main() {\n"
        "  gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "  gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0; gl_TessLevelOuter[2] = 1.0;\n"
        "  gl_TessLevelOuter[3] = 1.0; gl_TessLevelInner[0] = 1.0; gl_TessLevelInner[1] = 1.0;\n"
        "}\n";
    // triangles, quads, and isolines drawn as one horizontal line per patch
    static const char *tes[3] = {
        "#version 450\n"
        "layout(triangles) in;\n"
        "uniform float d;\n"
        "void main() {\n"
        "  gl_Position = gl_TessCoord.x * gl_in[0].gl_Position + gl_TessCoord.y * gl_in[1].gl_Position\n"
        "              + gl_TessCoord.z * gl_in[2].gl_Position;\n"
        "  %s[%d] = d;\n"
        "}\n",
        "#version 450\n"
        "layout(quads) in;\n"
        "uniform float d;\n"
        "void main() {\n"
        "  vec4 a = mix(gl_in[0].gl_Position, gl_in[1].gl_Position, gl_TessCoord.x);\n"
        "  vec4 b = mix(gl_in[3].gl_Position, gl_in[2].gl_Position, gl_TessCoord.x);\n"
        "  gl_Position = mix(a, b, gl_TessCoord.y);\n"
        "  %s[%d] = d;\n"
        "}\n",
        "#version 450\n"
        "layout(isolines) in;\n"
        "uniform float d;\n"
        "void main() {\n"
        "  gl_Position = vec4(mix(-1.0, 1.0, gl_TessCoord.x), 0.0, 0.0, 1.0);\n"
        "  %s[%d] = d;\n"
        "}\n",
    };
    static const char *const domain[3] = { "triangles", "quads", "isolines" };
    static const GLfloat quad[8] = { -1, -1, 1, -1, 1, 1, -1, 1 };
    static const int patch[3] = { 3, 4, 2 };
    MGLTestTarget t;
    GLuint vao = 0, vbo = 0;

    if (!mgl_target_create(&t, 32, 32, GL_RGBA8, 0))
        return;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    mgl_target_bind(&t);
    glViewport(0, 0, 32, 32);
    glClearColor(0, 0, 0, 1);

    for (int k = 0; k < 3; k++)
        for (int clip = 0; clip < 2; clip++)
        {
            char tcs_src[1024], tes_src[1024], log[2048] = "";
            // the second element, so the size comes from the index
            const char *name = clip ? "gl_ClipDistance" : "gl_CullDistance";
            int at = 1;
            GLuint prog;
            int kept, gone;

            snprintf(tcs_src, sizeof tcs_src, tcs, patch[k]);
            snprintf(tes_src, sizeof tes_src, tes[k], name, at);
            prog = linkTess(vs, tcs_src, tes_src, FS, log, sizeof log);
            CHECK_MSG(prog != 0, "%s with %s did not link: %s", domain[k], name, log);
            if (!prog)
                continue;

            glUseProgram(prog);
            glPatchParameteri(GL_PATCH_VERTICES, patch[k]);
            if (clip)
                glEnable(GL_CLIP_DISTANCE1);

            glUniform1f(glGetUniformLocation(prog, "d"), 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            glDrawArrays(GL_PATCHES, 0, patch[k]);
            kept = greenPixels(&t);

            glUniform1f(glGetUniformLocation(prog, "d"), -1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            glDrawArrays(GL_PATCHES, 0, patch[k]);
            gone = greenPixels(&t);

            CHECK_MSG(kept > 0, "%s with %s: a positive distance drew nothing", domain[k], name);
            CHECK_MSG(gone == 0, "%s with %s: a negative distance still drew %d pixels", domain[k], name, gone);
            CHECK_MSG(mgl_drain_errors() == GL_NO_ERROR, "%s with %s raised an error", domain[k], name);

            glDisable(GL_CLIP_DISTANCE1);
            glUseProgram(0);
            glDeleteProgram(prog);
        }

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A fragment shader may read gl_CullDistance back. Metal has no such output,
// so MGL keeps the builtin in a local in the vertex stage; each element now
// also goes out as a plain varying for the fragment side to read.
GPU_TEST(cull_distance, a_fragment_shader_reads_the_distances_back)
{
    static const char *vs =
        "#version 450\n"
        "layout(location = 0) in vec2 p;\n"
        "out float gl_CullDistance[2];\n"
        "void main() { gl_CullDistance[0] = 0.25; gl_CullDistance[1] = 0.75; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 450\n"
        "in float gl_CullDistance[2];\n"
        "out vec4 o;\n"
        "void main() { o = vec4(gl_CullDistance[0], gl_CullDistance[1], 0.0, 1.0); }\n";
    static const float tri[] = { -1, -1,  3, -1,  -1, 3 };
    GLuint prog, vao, vbo;
    MGLTestTarget t;
    unsigned char c[4] = { 0 };
    unsigned char *px;
    char log[2048];

    prog = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "program did not build: %s", log);

    if (!prog || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        return;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);

    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);

    if (px)
    {
        mgl_pixel_at(px, &t, 4, 4, c);
        CHECK_MSG(abs(c[0] - 64) <= 2 && abs(c[1] - 191) <= 2, "read back %d,%d, want 64,191", c[0], c[1]);
        free(px);
    }

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Clip and cull distances written by the vertex stage travel through the
// control and evaluation stages, which pass them on the way any output goes.
GPU_TEST(cull_distance, distances_pass_through_tessellation)
{
    static const char *vs =
        "#version 450\n"
        "layout(location = 0) in vec2 p;\n"
        "uniform float clip;\n"
        "uniform float cull;\n"
        "out float gl_ClipDistance[1];\n"
        "out float gl_CullDistance[1];\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); gl_ClipDistance[0] = clip; gl_CullDistance[0] = cull; }\n";
    static const char *tcs =
        "#version 450\n"
        "layout(vertices = 3) out;\n"
        "void main() {\n"
        "  gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
        "  gl_out[gl_InvocationID].gl_ClipDistance[0] = gl_in[gl_InvocationID].gl_ClipDistance[0];\n"
        "  gl_out[gl_InvocationID].gl_CullDistance[0] = gl_in[gl_InvocationID].gl_CullDistance[0];\n"
        "  gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0; gl_TessLevelOuter[2] = 1.0;\n"
        "  gl_TessLevelInner[0] = 1.0;\n"
        "}\n";
    static const char *tes =
        "#version 450\n"
        "layout(triangles) in;\n"
        "out float gl_ClipDistance[1];\n"
        "out float gl_CullDistance[1];\n"
        "void main() {\n"
        "  gl_Position = vec4(mat3(gl_in[0].gl_Position.xyz, gl_in[1].gl_Position.xyz, gl_in[2].gl_Position.xyz) * gl_TessCoord, 1.0);\n"
        "  gl_ClipDistance[0] = dot(vec3(gl_in[0].gl_ClipDistance[0], gl_in[1].gl_ClipDistance[0], gl_in[2].gl_ClipDistance[0]), gl_TessCoord);\n"
        "  gl_CullDistance[0] = dot(vec3(gl_in[0].gl_CullDistance[0], gl_in[1].gl_CullDistance[0], gl_in[2].gl_CullDistance[0]), gl_TessCoord);\n"
        "}\n";
    static const GLfloat tri[6] = { -1,-1, 3,-1, -1,3 };
    const float cases[4][2] = { { 1, 1 }, { -1, 1 }, { 1, -1 }, { -1, -1 } };
    MGLTestTarget t;
    GLuint prog, vao = 0, vbo = 0;
    char log[2048];

    prog = linkTess(vs, tcs, tes, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not link: %s", log);

    if (!prog || !mgl_target_create(&t, 32, 32, GL_RGBA8, 0))
        return;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);

    mgl_target_bind(&t);
    glViewport(0, 0, 32, 32);
    glUseProgram(prog);
    glPatchParameteri(GL_PATCH_VERTICES, 3);
    glEnable(GL_CLIP_DISTANCE0);
    glClearColor(0, 0, 0, 1);

    for (int c = 0; c < 4; c++)
    {
        glUniform1f(glGetUniformLocation(prog, "clip"), cases[c][0]);
        glUniform1f(glGetUniformLocation(prog, "cull"), cases[c][1]);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_PATCHES, 0, 3);

        int want = cases[c][0] > 0 && cases[c][1] > 0 ? 32 * 32 : 0;
        int got = greenPixels(&t);

        CHECK_MSG(got == want, "clip %g cull %g drew %d pixels, want %d", cases[c][0], cases[c][1], got, want);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDisable(GL_CLIP_DISTANCE0);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Culled draws of a multi-draw each see their own gl_DrawID and the vertex
// stage's uniforms: two quads side by side, the left from draw 0 and the
// right from draw 1, coloured by the ID; a third quad's corners all cull.
GPU_TEST(cull_distance, each_draw_of_a_culled_multi_draw_sees_its_draw_id)
{
    static const char *VS_ID =
        "#version 460\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in float d;\n"
        "uniform float shift;\n"
        "out float gl_CullDistance[1];\n"
        "flat out int id;\n"
        "void main()\n"
        "{\n"
        "    gl_Position = vec4(p.x + shift, p.y, 0.0, 1.0);\n"
        "    gl_CullDistance[0] = d;\n"
        "    id = gl_DrawID;\n"
        "}\n";
    static const char *FS_ID =
        "#version 460\n"
        "flat in int id;\n"
        "out vec4 o;\n"
        "void main() { o = id == 0 ? vec4(1, 0, 0, 1) : id == 1 ? vec4(0, 1, 0, 1) : vec4(0, 0, 1, 1); }\n";
    // left half, right half, and the whole target culled, all moved right by
    // the uniform
    static const GLfloat v[] = {
        -1.5f, -1, 1,  -0.5f, -1, 1,  -1.5f, 1, 1,  -0.5f, -1, 1,  -0.5f, 1, 1,  -1.5f, 1, 1,
        -0.5f, -1, 1,   0.5f, -1, 1,  -0.5f, 1, 1,   0.5f, -1, 1,   0.5f, 1, 1,  -0.5f, 1, 1,
        -1.5f, -1, -1,  0.5f, -1, -1, -1.5f, 1, -1,  0.5f, -1, -1,  0.5f, 1, -1, -1.5f, 1, -1,
    };
    static const GLint firsts[3] = { 0, 6, 12 };
    static const GLsizei counts[3] = { 6, 6, 6 };
    MGLTestTarget t;
    GLuint prog, vao, vbo;
    unsigned char *px, l[4] = { 0 }, r[4] = { 0 };
    char log[2048];

    prog = mgl_build_program(VS_ID, FS_ID, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&t, 8, 4, GL_RGBA8, 0)) return;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 12, (void *)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 12, (void *)8);
    glEnableVertexAttribArray(1);

    mgl_target_bind(&t);
    glViewport(0, 0, 8, 4);
    glUseProgram(prog);
    glUniform1f(glGetUniformLocation(prog, "shift"), 0.5f);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glMultiDrawArrays(GL_TRIANGLES, firsts, counts, 3);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 1, 2, l);
        mgl_pixel_at(px, &t, 6, 2, r);
    }
    free(px);
    CHECK_MSG(l[0] > 200 && l[1] < 60 && l[2] < 60, "draw 0 drew %d %d %d, want red", l[0], l[1], l[2]);
    CHECK_MSG(r[1] > 200 && r[0] < 60 && r[2] < 60, "draw 1 drew %d %d %d, want green", r[0], r[1], r[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- culled draws through the geometry path ---------- */

// A vertex stage that culls everything, or nothing, as the uniform says;
// "cull" 0 makes the same program without the distance.
static GLuint linkKeep(int cull)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "uniform float d;\n"
        "%s"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); gl_PointSize = 3.0; %s }\n";
    char src[1024], log[2048] = "";

    snprintf(src, sizeof src, vs, cull ? "out float gl_CullDistance[1];\n" : "",
             cull ? "gl_CullDistance[0] = d;" : "");

    return mgl_build_program(src, FS, log, sizeof log);
}

// What one indexed draw covers, in pixels.
static int drawnBy(GLuint prog, float d, GLenum mode, const void *idx, GLenum type, int n)
{
    // two small corner triangles' worth of vertices, then a middle row
    static const GLfloat v[24] = {
        -1.0f, -1.0f,  -0.5f, -1.0f,  -1.0f, -0.5f,  -0.5f, -0.5f,
         1.0f,  1.0f,   0.5f,  1.0f,   1.0f,  0.5f,   0.5f,  0.5f,
        -0.9f,  0.1f,  -0.2f,  0.1f,   0.2f, -0.1f,   0.9f, -0.1f,
    };
    MGLTestTarget t;
    GLuint vao, vbo, ibo;
    int green;

    if (!mgl_target_create(&t, 32, 32, GL_RGBA8, 0))
        return -1;

    mgl_target_bind(&t);
    glViewport(0, 0, 32, 32);
    glUseProgram(prog);
    glUniform1f(glGetUniformLocation(prog, "d"), d);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, n * (type == GL_UNSIGNED_SHORT ? 2 : 4), idx, GL_STATIC_DRAW);
    glEnable(GL_PROGRAM_POINT_SIZE);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawElements(mode, n, type, 0);
    green = greenPixels(&t);

    glDisable(GL_PROGRAM_POINT_SIZE);
    glUseProgram(0);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);

    return green;
}

// A restart index ends the strip, fan, loop or list it is in, for a culled
// draw as for any other: what is kept covers what the program without
// distances covers, and what is culled covers nothing. The culled draw read
// the restart as vertex 0. Modes with adjacency cull their primitives too,
// where they went unculled.
GPU_TEST(cull_distance, a_culled_draw_follows_restarts_and_adjacency)
{
#define R 0xFFFFFFFFu
    static const struct { GLenum mode; int n; GLuint idx[12]; } cases[] = {
        { GL_TRIANGLE_STRIP, 9, { 0, 1, 2, 3, R, 4, 5, 6, 7 } },
        { GL_TRIANGLE_FAN, 9, { 0, 1, 3, 2, R, 4, 5, 7, 6 } },
        { GL_TRIANGLES, 8, { 0, 1, 2, R, 4, 5, 6, 7 } },
        { GL_LINE_STRIP, 7, { 8, 9, 0, R, 10, 11, 4 } },
        { GL_LINE_LOOP, 7, { 8, 9, 0, R, 10, 11, 4 } },
        { GL_LINES, 7, { 8, 9, 10, R, 11, 4, 5 } },
        { GL_POINTS, 5, { 8, 9, R, 10, 11 } },
        { GL_LINES_ADJACENCY, 4, { 8, 9, 10, 11 } },
        { GL_LINE_STRIP_ADJACENCY, 5, { 8, 9, 10, 11, 4 } },
        { GL_TRIANGLES_ADJACENCY, 6, { 0, 8, 1, 9, 2, 10 } },
        { GL_TRIANGLE_STRIP_ADJACENCY, 8, { 0, 8, 1, 9, 2, 10, 3, 11 } },
    };
#undef R
    GLuint culls = linkKeep(1), plain = linkKeep(0);

    CHECK_MSG(culls && plain, "the programs did not build");
    if (!culls || !plain)
        return;

    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);

    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++)
        for (int wide = 0; wide < 2; wide++)
        {
            GLushort s[12];
            const void *idx = cases[c].idx;
            GLenum type = GL_UNSIGNED_INT;

            if (!wide)
            {
                for (int k = 0; k < cases[c].n; k++)
                    s[k] = cases[c].idx[k] == 0xFFFFFFFFu ? 0xFFFF : (GLushort)cases[c].idx[k];
                idx = s;
                type = GL_UNSIGNED_SHORT;
            }

            int want = drawnBy(plain, 1.0f, cases[c].mode, idx, type, cases[c].n);
            int kept = drawnBy(culls, 1.0f, cases[c].mode, idx, type, cases[c].n);
            int gone = drawnBy(culls, -1.0f, cases[c].mode, idx, type, cases[c].n);

            CHECK_MSG(want > 0, "mode 0x%x drew nothing without distances", cases[c].mode);
            CHECK_MSG(kept == want, "mode 0x%x %d bit: kept primitives drew %d pixels, the plain draw %d",
                      cases[c].mode, wide ? 32 : 16, kept, want);
            CHECK_MSG(gone == 0, "mode 0x%x %d bit: culled primitives drew %d pixels", cases[c].mode,
                      wide ? 32 : 16, gone);
        }

    glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteProgram(culls);
    glDeleteProgram(plain);
}

// Instances cull one by one, each seeing its own gl_InstanceID counted from
// zero, the draw's gl_BaseInstance, and its own element of an attribute with
// a divisor, from the base instance on. Instance i covers column i of four.
// More than one instance drew unculled, and the one-instance capture saw
// gl_InstanceID count from the base instance.
GPU_TEST(cull_distance, instances_cull_one_by_one)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 1) in float per;\n"
        "uniform int mode;\n"
        "out float gl_CullDistance[1];\n"
        "void main()\n"
        "{\n"
        "    int c = gl_VertexID % 6;\n"
        "    float x = (c == 1 || c == 2 || c == 4) ? 0.5 : 0.0;\n"
        "    float y = (c == 2 || c == 4 || c == 5) ? 1.0 : -1.0;\n"
        "    gl_Position = vec4(-1.0 + 0.5 * float(gl_InstanceID) + x, y, 0.0, 1.0);\n"
        "    bool keep = mode == 0 ? (gl_InstanceID == 1 || gl_InstanceID == 2)\n"
        "              : mode == 1 ? per > 0.0\n"
        "              : mode == 2 ? (gl_BaseInstance == 5 && gl_InstanceID == 3)\n"
        "              : gl_InstanceID == 0;\n"
        "    gl_CullDistance[0] = keep ? 1.0 : -1.0;\n"
        "}\n";
    static const GLfloat per[3] = { 1, -1, 1 };
    static const GLuint idx[6] = { 0, 1, 2, 3, 4, 5 };
    static const struct { int mode; int call; int want; const char *what; } cases[] = {
        { 0, 0, 0x6, "four instances, the middle two kept" },
        { 1, 0, 0x3, "a divisor of two, from element 0" },
        { 1, 1, 0xC, "a divisor of two, from base instance 1" },
        { 2, 2, 0x8, "gl_BaseInstance 5 and gl_InstanceID 3 of four" },
        { 3, 3, 0x1, "one instance from base instance 2 is gl_InstanceID 0" },
    };
    char log[2048] = "";
    GLuint prog = mgl_build_program(vs, FS, log, sizeof log);
    MGLTestTarget t;
    GLuint vao, vbo, ibo;

    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&t, 8, 2, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glViewport(0, 0, 8, 2);
    glUseProgram(prog);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof per, per, GL_STATIC_DRAW);
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(1);
    glVertexAttribDivisor(1, 2);
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
    glClearColor(0, 0, 0, 1);

    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++)
    {
        unsigned char *px;
        int got = 0;

        glUniform1i(glGetUniformLocation(prog, "mode"), cases[c].mode);
        glClear(GL_COLOR_BUFFER_BIT);

        switch (cases[c].call)
        {
            case 0: glDrawArraysInstanced(GL_TRIANGLES, 0, 6, 4); break;
            case 1: glDrawArraysInstancedBaseInstance(GL_TRIANGLES, 0, 6, 4, 1); break;
            case 2: glDrawElementsInstancedBaseVertexBaseInstance(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0, 4, 0, 5); break;
            case 3: glDrawElementsInstancedBaseVertexBaseInstance(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0, 1, 0, 2); break;
        }

        px = mgl_read_rgba8(&t);
        for (int i = 0; px && i < 4; i++)
        {
            unsigned char p[4];

            mgl_pixel_at(px, &t, 2 * i + 1, 1, p);
            if (p[1] > 200 && p[0] < 60)
                got |= 1 << i;
        }
        free(px);

        CHECK_MSG(got == cases[c].want, "%s: instances 0x%x drew, want 0x%x", cases[c].what, got, cases[c].want);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUseProgram(0);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// The vertex stage of a culled draw runs once for each vertex the draw names,
// in each instance, and for no other: it ran once to record the distances and
// again to draw, and the recording ran every vertex up to the highest index.
// Indices and a base vertex far from zero still cull, where the recording
// needed a buffer as large as they are and the draw went unculled.
GPU_TEST(cull_distance, a_culled_draw_runs_each_named_vertex_once)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(std430, binding = 0) buffer Runs { uint total; uint runs[8]; };\n"
        "uniform int far;\n"
        "uniform float d;\n"
        "out float gl_CullDistance[1];\n"
        "void main()\n"
        "{\n"
        "    int v = gl_VertexID - far;\n"
        "    atomicAdd(total, 1u);\n"
        "    if (v >= 0 && v < 8) atomicAdd(runs[v], 1u);\n"
        "    gl_Position = vec4(v % 2 == 1 ? 3.0 : -1.0, v % 4 == 2 ? 3.0 : -1.0, 0.0, 1.0);\n"
        "    gl_CullDistance[0] = d;\n"
        "}\n";
    static const GLuint idx[3] = { 0, 1, 2 }, far_idx[3] = { 20000000, 20000001, 20000002 };
    static const GLuint spread[3] = { 0, 3, 6 };
    char log[2048] = "";
    GLuint prog = mgl_build_program(vs, FS, log, sizeof log);
    MGLTestTarget t;
    GLuint vao, ssbo, ibo;

    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glUseProgram(prog);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 9 * sizeof(GLuint), NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glClearColor(0, 0, 0, 1);

    for (int k = 0; k < 5; k++)
    {
        static const char *const what[5] = {
            "glDrawArrays", "glDrawElements naming 0, 3 and 6", "two instances", "indices twenty million on",
            "base vertex 2^30",
        };
        static const GLuint want_total[5] = { 3, 3, 6, 3, 3 };
        GLuint got[9] = { 0 };
        GLint far = k == 3 ? 20000000 : k == 4 ? (1 << 30) : 0;

        glUniform1i(glGetUniformLocation(prog, "far"), far);

        for (int pass = 0; pass < 2; pass++)
        {
            float d = pass ? 1.0f : -1.0f;
            int green;

            glUniform1f(glGetUniformLocation(prog, "d"), d);
            memset(got, 0, sizeof got);
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, k == 1 ? spread : k == 3 ? far_idx : idx,
                         GL_STATIC_DRAW);
            glClear(GL_COLOR_BUFFER_BIT);

            switch (k)
            {
                case 0: glDrawArrays(GL_TRIANGLES, 0, 3); break;
                case 1: glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_INT, 0); break;
                case 2: glDrawArraysInstanced(GL_TRIANGLES, 0, 3, 2); break;
                case 3: glDrawElements(GL_TRIANGLES, 3, GL_UNSIGNED_INT, 0); break;
                case 4: glDrawElementsBaseVertex(GL_TRIANGLES, 3, GL_UNSIGNED_INT, 0, 1 << 30); break;
            }

            glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
            glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);
            green = greenPixels(&t);

            CHECK_MSG(got[0] == want_total[k], "%s, distance %g: the vertex stage ran %u times, want %u", what[k], d,
                      got[0], want_total[k]);
            if (k == 1)
                CHECK_MSG(got[2] == 0 && got[3] == 0 && got[5] == 0 && got[6] == 0,
                          "%s: vertices 1, 2, 4 and 5 ran %u %u %u %u times, want none", what[k], got[2], got[3],
                          got[5], got[6]);
            CHECK_MSG(pass ? green > 0 : green == 0, "%s, distance %g: %d pixels drawn", what[k], d, green);
        }
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUseProgram(0);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &ssbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// Transform feedback records primitives before they are clipped or culled
// (GL 4.6 section 13.2), so a culled one is recorded and not drawn. Through
// the geometry path a culled primitive was dropped before it was recorded,
// and a vertex stage's own outputs were never recorded at all, as named by
// glTransformFeedbackVaryings or by its xfb qualifiers.
GPU_TEST(cull_distance, transform_feedback_records_culled_primitives)
{
    static const char *vs_api =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "uniform float d;\n"
        "out float gl_CullDistance[1];\n"
        "out float rec;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); gl_CullDistance[0] = d; rec = 7.0; }\n";
    static const char *vs_qualified =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "uniform float d;\n"
        "out float gl_CullDistance[1];\n"
        "layout(xfb_buffer = 0, xfb_offset = 0) out float rec;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); gl_CullDistance[0] = d; rec = 7.0; }\n";
    static const char *vs_plain =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *gs =
        "#version 460 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "uniform float d;\n"
        "out float gl_CullDistance[1];\n"
        "out float rec;\n"
        "void main() {\n"
        "    for (int i = 0; i < 3; i++)\n"
        "    { gl_Position = gl_in[i].gl_Position; gl_CullDistance[0] = d; rec = 7.0; EmitVertex(); }\n"
        "}\n";
    static const char *const what[3] = { "a vertex stage, varyings named by the API",
                                         "a vertex stage, xfb qualifiers", "a geometry stage" };
    static const GLfloat tri[6] = { -1, -1, 3, -1, -1, 3 };
    const char *names[] = { "rec" };
    MGLTestTarget t;
    GLuint vao, vbo, xfb, q;

    if (!mgl_target_create(&t, 16, 16, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glViewport(0, 0, 16, 16);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof tri, tri, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glGenBuffers(1, &xfb);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, xfb);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 16 * sizeof(GLfloat), NULL, GL_STATIC_READ);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, xfb);
    glGenQueries(1, &q);
    glClearColor(0, 0, 0, 1);

    for (int k = 0; k < 3; k++)
    {
        char log[2048] = "";
        GLuint prog = glCreateProgram();
        const char *src[3] = { k == 0 ? vs_api : k == 1 ? vs_qualified : vs_plain, k == 2 ? gs : NULL, FS };
        const GLenum type[3] = { GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER };
        GLint ok = 0;

        for (int i = 0; i < 3; i++)
        {
            if (src[i] == NULL)
                continue;

            GLuint sh = compileStage(type[i], src[i], log, sizeof log);

            glAttachShader(prog, sh);
            glDeleteShader(sh);
        }

        if (k != 1)
            glTransformFeedbackVaryings(prog, 1, names, GL_INTERLEAVED_ATTRIBS);

        glLinkProgram(prog);
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok)
            glGetProgramInfoLog(prog, sizeof log, NULL, log);
        CHECK_MSG(ok, "%s did not link: %s", what[k], log);
        if (!ok)
        {
            glDeleteProgram(prog);
            continue;
        }

        glUseProgram(prog);

        for (int pass = 0; pass < 2; pass++)
        {
            float d = pass ? -1.0f : 1.0f;
            GLfloat got[4] = { 0, 0, 0, 0 };
            GLuint written = 0;

            glBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof got, got);
            glUniform1f(glGetUniformLocation(prog, "d"), d);
            glClear(GL_COLOR_BUFFER_BIT);
            glBeginQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, q);
            glBeginTransformFeedback(GL_TRIANGLES);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            glEndTransformFeedback();
            glEndQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
            glGetQueryObjectuiv(q, GL_QUERY_RESULT, &written);
            glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof got, got);

            CHECK_MSG(written == 1, "%s, distance %g: %u primitives recorded, want 1", what[k], d, written);
            CHECK_MSG(got[0] == 7.0f && got[1] == 7.0f && got[2] == 7.0f,
                      "%s, distance %g: recorded %g %g %g, want 7 7 7", what[k], d, got[0], got[1], got[2]);
            CHECK_MSG(greenPixels(&t) == (pass ? 0 : 256), "%s, distance %g: %d pixels drawn", what[k], d,
                      greenPixels(&t));
        }

        glUseProgram(0);
        glDeleteProgram(prog);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteQueries(1, &q);
    glDeleteBuffers(1, &xfb);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

// A flat value comes from the same vertex of each triangle of a strip whether
// the program culls or not, with and without a restart in the strip, and the
// odd triangles keep their winding.
GPU_TEST(cull_distance, a_culled_strip_takes_flat_values_from_the_same_vertex)
{
    static const char *vs_cull =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "flat out int id;\n"
        "out float gl_CullDistance[1];\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); id = gl_VertexID; gl_CullDistance[0] = 1.0; }\n";
    static const char *vs_plain =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "flat out int id;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); id = gl_VertexID; }\n";
    static const char *fs =
        "#version 460 core\n"
        "flat in int id;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(float(id) / 8.0, 0.0, 0.0, 1.0); }\n";
    // two columns of a strip side by side, the second one's vertices 6 on
    static const GLfloat v[24] = { -1, -1, -1, 1, -0.5f, -1, -0.5f, 1, 0, -1, 0, 1,
                                   0, -1, 0, 1, 0.5f, -1, 0.5f, 1, 1, -1, 1, 1 };
    static const GLushort whole[6] = { 0, 1, 2, 3, 4, 5 };
    static const GLushort restarted[13] = { 0, 1, 2, 3, 4, 5, 0xFFFF, 6, 7, 8, 9, 10, 11 };
    char log[2048] = "";
    GLuint cull = mgl_build_program(vs_cull, fs, log, sizeof log);
    GLuint plain = mgl_build_program(vs_plain, fs, log, sizeof log);
    MGLTestTarget t;
    GLuint vao, vbo, ibo;

    CHECK_MSG(cull && plain, "link: %s", log);
    if (!cull || !plain || !mgl_target_create(&t, 32, 16, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glViewport(0, 0, 32, 16);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glGenBuffers(1, &ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
    glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    // the strip winds clockwise: only a triangle turned round is culled
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glFrontFace(GL_CW);
    glClearColor(0, 0, 1, 1);

    for (int c = 0; c < 3; c++)
    {
        static const char *const what[3] = { "a strip", "an indexed strip", "a strip with a restart" };
        unsigned char *px[2];

        for (int k = 0; k < 2; k++)
        {
            glUseProgram(k ? cull : plain);
            glClear(GL_COLOR_BUFFER_BIT);
            if (c == 0)
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 6);
            else if (c == 1)
            {
                glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof whole, whole, GL_STATIC_DRAW);
                glDrawElements(GL_TRIANGLE_STRIP, 6, GL_UNSIGNED_SHORT, NULL);
            }
            else
            {
                glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof restarted, restarted, GL_STATIC_DRAW);
                // the plain draw is the two halves on their own
                if (k == 0)
                {
                    glDrawElements(GL_TRIANGLE_STRIP, 6, GL_UNSIGNED_SHORT, NULL);
                    glDrawElements(GL_TRIANGLE_STRIP, 6, GL_UNSIGNED_SHORT, (const void *)(7 * sizeof(GLushort)));
                }
                else
                    glDrawElements(GL_TRIANGLE_STRIP, 13, GL_UNSIGNED_SHORT, NULL);
            }
            px[k] = mgl_read_rgba8(&t);
        }

        if (px[0] && px[1])
        {
            int differ = 0, x0 = -1, y0 = -1;

            for (int y = 0; y < 16; y++)
                for (int x = 0; x < 32; x++)
                {
                    unsigned char a[4], b[4];

                    mgl_pixel_at(px[0], &t, x, y, a);
                    mgl_pixel_at(px[1], &t, x, y, b);
                    if (abs(a[0] - b[0]) > 2 || abs(a[2] - b[2]) > 2)
                    {
                        if (differ++ == 0)
                            x0 = x, y0 = y;
                    }
                }

            unsigned char corner[4];

            mgl_pixel_at(px[0], &t, 1, 8, corner);
            CHECK_MSG(corner[2] < 60, "%s: the plain draw left the strip's first triangle blank", what[c]);
            CHECK_MSG(differ == 0, "%s: %d pixels differ from the plain draw, the first at %d,%d",
                      what[c], differ, x0, y0);
        }

        free(px[0]);
        free(px[1]);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glFrontFace(GL_CCW);
    glDisable(GL_CULL_FACE);
    glDisable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    glUseProgram(0);
    glDeleteProgram(cull);
    glDeleteProgram(plain);
    glDeleteBuffers(1, &ibo);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
}

// GL 4.6 section 7.3: only CreateProgram makes a program name. The program
// MGL draws a culling program's draws with is its own: no name of the share
// group's finds it, a name the application let go of stays free, and deleting
// that stale name again is the INVALID_VALUE it always was, not the end of
// the program the next draw runs.
GPU_TEST(cull_distance, a_culled_draw_takes_no_name)
{
    char log[2048] = "";
    GLuint prog = mgl_build_program(VS, FS, log, sizeof log);
    GLuint stale = glCreateProgram();
    MGLTestTarget t;
    GLuint vao, vbo = 0;
    int extra = 0, extra_shaders = 0;
    GLboolean was_program[256], was_shader[256];

    CHECK_MSG(prog, "link: %s", log);
    glDeleteProgram(stale);
    if (!prog || !mgl_target_create(&t, 32, 32, GL_RGBA8, 0))
        return;

    mgl_target_bind(&t);
    glViewport(0, 0, 32, 32);
    vao = triangleWithDistances(&vbo, -1.0f, 1.0f, 1.0f);
    glUseProgram(prog);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    // what other tests left behind is theirs
    for (GLuint n = 1; n < 256; n++)
    {
        was_program[n] = glIsProgram(n);
        was_shader[n] = glIsShader(n);
    }

    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_MSG(greenPixels(&t) == 32 * 32, "the culled draw drew %d of %d", greenPixels(&t), 32 * 32);

    for (GLuint n = 1; n < 256; n++)
    {
        extra += glIsProgram(n) && !was_program[n];
        extra_shaders += glIsShader(n) && !was_shader[n];
    }

    CHECK_MSG(extra == 0, "%d program names the application never made are programs", extra);
    CHECK_MSG(extra_shaders == 0, "%d shader names the application does not hold are shaders", extra_shaders);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(stale);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_VALUE);

    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_MSG(greenPixels(&t) == 32 * 32, "after the stale name was deleted again the draw drew %d of %d",
              greenPixels(&t), 32 * 32);

    // names handed out from here on are the application's alone: making and
    // deleting a few leaves the culled draw as it was
    for (int k = 0; k < 4; k++)
    {
        GLuint again = glCreateProgram(), sh = glCreateShader(GL_VERTEX_SHADER);

        glDeleteShader(sh);
        glDeleteProgram(again);
        CHECK_MSG(!glIsProgram(again) && !glIsShader(sh), "names %u and %u outlived their delete", again, sh);
    }

    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_MSG(greenPixels(&t) == 32 * 32, "after names were made and deleted the draw drew %d of %d",
              greenPixels(&t), 32 * 32);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

static GLuint shaderFrom(GLenum type, const char *src)
{
    GLuint sh = glCreateShader(type);

    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    return sh;
}

// The program a culled draw runs is made from what the application's program
// was linked from, and holds none of its shader objects (GL 4.6 sections 7.3
// and 7.1): a shader recompiled after the link changes nothing until the next
// one, and a shader deleted and detached is gone.
GPU_TEST(cull_distance, a_culled_draw_holds_no_shader_of_the_application)
{
    static const char *vs_green =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in float d;\n"
        "out vec4 c;\n"
        "out float gl_CullDistance[1];\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); c = vec4(0, 1, 0, 1); gl_CullDistance[0] = d; }\n";
    static const char *vs_red =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in float d;\n"
        "out vec4 c;\n"
        "out float gl_CullDistance[1];\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); c = vec4(1, 0, 0, 1); gl_CullDistance[0] = d; }\n";
    static const char *fs =
        "#version 460 core\n"
        "in vec4 c;\n"
        "out vec4 o;\n"
        "void main() { o = c; }\n";
    GLuint vs = shaderFrom(GL_VERTEX_SHADER, vs_green);
    GLuint f = shaderFrom(GL_FRAGMENT_SHADER, fs), prog = glCreateProgram();
    GLint ok = GL_FALSE;
    int green;

    glAttachShader(prog, vs);
    glAttachShader(prog, f);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok == GL_TRUE);
    if (!ok)
        return;

    // the vertex stage's main recompiled red, and not linked again
    glShaderSource(vs, 1, &vs_red, NULL);
    glCompileShader(vs);

    green = drawWithDistances(prog, -1.0f, 1.0f, 1.0f);
    CHECK_MSG(green == 32 * 32, "one corner culled drew %d green of %d: not the linked stage", green, 32 * 32);
    green = drawWithDistances(prog, -1.0f, -1.0f, -1.0f);
    CHECK_MSG(green == 0, "every corner culled drew %d", green);

    glDeleteShader(vs);
    glDetachShader(prog, vs);
    CHECK_MSG(!glIsShader(vs), "deleted and detached, glIsShader says %d", glIsShader(vs));

    green = drawWithDistances(prog, -1.0f, 1.0f, 1.0f);
    CHECK_MSG(green == 32 * 32, "with its shaders gone the program drew %d green of %d", green, 32 * 32);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteShader(f);
    glDeleteProgram(prog);
}

// What a culled draw runs is what the link made (GL 4.6 section 7.3): varyings
// named for recording after the link wait for the next one, and so does a
// source given to a shader and not compiled before the link.
GPU_TEST(cull_distance, a_culled_draw_runs_what_was_linked)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in float d;\n"
        "out float gl_CullDistance[1];\n"
        "out float rec;\n"
        "out float other;\n"
        "out vec4 c;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); gl_CullDistance[0] = d; rec = 7.0; other = 9.0;\n"
        "              c = vec4(0, 1, 0, 1); }\n";
    static const char *vs_red =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in float d;\n"
        "out float gl_CullDistance[1];\n"
        "out float rec;\n"
        "out float other;\n"
        "out vec4 c;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); gl_CullDistance[0] = d; rec = 7.0; other = 9.0;\n"
        "              c = vec4(1, 0, 0, 1); }\n";
    static const char *fs =
        "#version 460 core\n"
        "in vec4 c;\n"
        "out vec4 o;\n"
        "void main() { o = c; }\n";
    const char *linked[] = { "rec" }, *later[] = { "other" };
    GLuint v = shaderFrom(GL_VERTEX_SHADER, vs), f = shaderFrom(GL_FRAGMENT_SHADER, fs);
    GLuint prog = glCreateProgram(), xfb, q, written = 0;
    GLfloat got[3] = { 0, 0, 0 };
    GLint ok = GL_FALSE;
    int green;

    glAttachShader(prog, v);
    glAttachShader(prog, f);
    glTransformFeedbackVaryings(prog, 1, linked, GL_INTERLEAVED_ATTRIBS);
    // given, never compiled: the link takes the stage compiled green
    glShaderSource(v, 1, &vs_red, NULL);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok == GL_TRUE);
    if (!ok)
        return;
    glTransformFeedbackVaryings(prog, 1, later, GL_INTERLEAVED_ATTRIBS);

    green = drawWithDistances(prog, -1.0f, 1.0f, 1.0f);
    CHECK_MSG(green == 32 * 32, "one corner culled drew %d green of %d: not the stage compiled", green, 32 * 32);

    MGLTestTarget t;
    GLuint vao, vbo = 0;

    if (!mgl_target_create(&t, 16, 16, GL_RGBA8, 0))
        return;
    mgl_target_bind(&t);
    glViewport(0, 0, 16, 16);
    vao = triangleWithDistances(&vbo, -1.0f, 1.0f, 1.0f);
    glGenBuffers(1, &xfb);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, xfb);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, sizeof got, got, GL_STATIC_READ);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, xfb);
    glGenQueries(1, &q);
    glUseProgram(prog);
    glBeginQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, q);
    glBeginTransformFeedback(GL_TRIANGLES);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glEndTransformFeedback();
    glEndQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
    glGetQueryObjectuiv(q, GL_QUERY_RESULT, &written);
    glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof got, got);

    CHECK_MSG(written == 1, "%u primitives recorded, want 1", written);
    CHECK_MSG(got[0] == 7.0f && got[1] == 7.0f && got[2] == 7.0f,
              "recorded %g %g %g, want the linked varying's 7 7 7", got[0], got[1], got[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteQueries(1, &q);
    glDeleteBuffers(1, &xfb);
    glDeleteBuffers(1, &vbo);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);
    glDeleteShader(v);
    glDeleteShader(f);
    glDeleteProgram(prog);
}

// A culled draw keeps the interface the link made (GLSL 4.60 section 4.4.1):
// varyings that meet by location under different names, at a component of
// their own, and outputs the preprocessor chose or spelt through a macro.
GPU_TEST(cull_distance, a_culled_draw_keeps_the_linked_interface)
{
    static const char *vs_located =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in float d;\n"
        "layout(location = 3) out vec4 vcol;\n"
        "layout(location = 5, component = 1) out float vg;\n"
        "out float gl_CullDistance[1];\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); vcol = vec4(0, 0.5, 0, 1); vg = 0.5;\n"
        "              gl_CullDistance[0] = d; }\n";
    static const char *fs_located =
        "#version 460 core\n"
        "layout(location = 3) in vec4 fcol;\n"
        "layout(location = 5, component = 1) in float fg;\n"
        "out vec4 o;\n"
        "void main() { o = fcol + vec4(0, fg, 0, 0); }\n";
    static const char *vs_chosen =
        "#version 460 core\n"
        "#define USE_A 1\n"
        "#define VARYING out\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in float d;\n"
        "#if USE_A\n"
        "out vec4 a;\n"
        "#else\n"
        "out vec3 b;\n"
        "#endif\n"
        "VARYING vec4 c;\n"
        "out float gl_CullDistance[1];\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); a = vec4(0, 1, 0, 1); c = vec4(0, 0, 0, 0);\n"
        "              gl_CullDistance[0] = d; }\n";
    static const char *fs_chosen =
        "#version 460 core\n"
        "in vec4 a;\n"
        "in vec4 c;\n"
        "out vec4 o;\n"
        "void main() { o = a + c; }\n";
    static const char *const what[2] = { "varyings matched by location", "outputs the preprocessor chose" };
    const char *vs[2] = { vs_located, vs_chosen }, *fs[2] = { fs_located, fs_chosen };

    for (int k = 0; k < 2; k++)
    {
        char log[2048] = "";
        GLuint prog = mgl_build_program(vs[k], fs[k], log, sizeof log);

        CHECK_MSG(prog, "%s: %s", what[k], log);
        if (!prog)
            continue;

        int kept = drawWithDistances(prog, -1.0f, 1.0f, 1.0f);
        int culled = drawWithDistances(prog, -1.0f, -1.0f, -1.0f);

        CHECK_MSG(kept == 32 * 32, "%s, one corner culled: %d green of %d", what[k], kept, 32 * 32);
        CHECK_MSG(culled == 0, "%s, every corner culled: %d green", what[k], culled);
        glDeleteProgram(prog);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// The shapes of the Khronos functional tests (KHR-GL46.cull_distance.
// functional_test_item_*): the distances are written through function-like
// macros, so only the preprocessed text says which elements are written and
// how large the implicitly sized arrays are; and a macro for clip distances
// may be defined and never used. The geometry stage a culling program draws
// through has to carry every element the link saw: read from the text before
// the preprocessor, the arrays came out one element long, so only element 0
// of each was passed on, and an unused clip macro made it pass on a clip
// distance the vertex stage never wrote, which then held whatever an earlier
// culled draw left in the capture. Here only a later element decides: clip
// distance 1 keeps the right half, cull distance 2 (or 7) culls. The second
// case follows a culled draw whose seven clip distances are all negative, the
// order the Khronos run failed in; what the stale slot holds depends on how
// the capture memory is reused, so that case does not fail reliably on the
// old code, while the first one does.
GPU_TEST(cull_distance, distances_written_through_macros_cull_and_clip_as_linked)
{
    static const struct { const char *what, *vs; int clips, kept; } cases[] = {
        { "implicit sizes, written through macros",
          "#version 450\n"
          "layout(location = 0) in vec2 p;\n"
          "layout(location = 1) in float d;\n"
          "#define ASSIGN_CLIP_DISTANCE(IDX) gl_ClipDistance[IDX] = ((IDX) == 1 ? p.x : 1.0)\n"
          "#define ASSIGN_CULL_DISTANCE(IDX) gl_CullDistance[IDX] = ((IDX) == 2 ? d : 1.0)\n"
          "void main()\n"
          "{\n"
          "    ASSIGN_CLIP_DISTANCE(0);\n"
          "    ASSIGN_CLIP_DISTANCE(1);\n"
          "    ASSIGN_CLIP_DISTANCE(2);\n"
          "    ASSIGN_CULL_DISTANCE(0);\n"
          "    ASSIGN_CULL_DISTANCE(1);\n"
          "    ASSIGN_CULL_DISTANCE(2);\n"
          "    gl_Position = vec4(p, 0.0, 1.0);\n"
          "}\n", 3, 16 * 32 },
        { "every distance a cull distance, the clip macro unused",
          "#version 450\n"
          "layout(location = 0) in vec2 p;\n"
          "layout(location = 1) in float d;\n"
          "out float gl_CullDistance[8];\n"
          "#define ASSIGN_CLIP_DISTANCE(IDX) gl_ClipDistance[IDX] = 1.0\n"
          "#define ASSIGN_CULL_DISTANCE(IDX) gl_CullDistance[IDX] = ((IDX) == 7 ? d : 1.0)\n"
          "void main()\n"
          "{\n"
          "    ASSIGN_CULL_DISTANCE(0); ASSIGN_CULL_DISTANCE(1); ASSIGN_CULL_DISTANCE(2); ASSIGN_CULL_DISTANCE(3);\n"
          "    ASSIGN_CULL_DISTANCE(4); ASSIGN_CULL_DISTANCE(5); ASSIGN_CULL_DISTANCE(6); ASSIGN_CULL_DISTANCE(7);\n"
          "    gl_Position = vec4(p, 0.0, 1.0);\n"
          "}\n", 0, 32 * 32 },
    };

    static const char *every_clip_negative =
        "#version 450\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in float d;\n"
        "out float gl_ClipDistance[7];\n"
        "out float gl_CullDistance[1];\n"
        "void main()\n"
        "{\n"
        "    for (int i = 0; i < 7; i++) gl_ClipDistance[i] = d;\n"
        "    gl_CullDistance[0] = 1.0;\n"
        "    gl_Position = vec4(p, 0.0, 1.0);\n"
        "}\n";

    for (size_t k = 0; k < sizeof cases / sizeof cases[0]; k++)
    {
        char log[2048] = "";
        GLuint prog = mgl_build_program(cases[k].vs, FS, log, sizeof log);

        CHECK_MSG(prog != 0, "%s: did not link: %s", cases[k].what, log);
        if (!prog)
            continue;

        if (k == 1)
        {
            GLuint before = mgl_build_program(every_clip_negative, FS, log, sizeof log);

            CHECK_MSG(before != 0, "the draw before did not link: %s", log);
            for (int c = 0; c < 7; c++)
                glEnable(GL_CLIP_DISTANCE0 + c);
            CHECK_EQ_INT(drawWithDistances(before, -1.0f, -1.0f, -1.0f), 0);
            for (int c = 0; c < 7; c++)
                glDisable(GL_CLIP_DISTANCE0 + c);
            glDeleteProgram(before);
        }

        for (int c = 0; c < cases[k].clips; c++)
            glEnable(GL_CLIP_DISTANCE0 + c);

        int kept = drawWithDistances(prog, 1.0f, 1.0f, 1.0f);
        int one = drawWithDistances(prog, -1.0f, 1.0f, 1.0f);
        int none = drawWithDistances(prog, -1.0f, -1.0f, -1.0f);

        for (int c = 0; c < cases[k].clips; c++)
            glDisable(GL_CLIP_DISTANCE0 + c);

        CHECK_MSG(kept == cases[k].kept, "%s: no negative cull distance drew %d pixels, want %d", cases[k].what,
                  kept, cases[k].kept);
        CHECK_MSG(one == kept, "%s: one negative corner drew %d pixels, want %d", cases[k].what, one, kept);
        CHECK_MSG(none == 0, "%s: every corner negative drew %d pixels, want none", cases[k].what, none);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glDeleteProgram(prog);
    }
}

// The same for a vertex stage that writes cull distances and is made of two
// shader objects: the copy MGL draws it through links both.
GPU_TEST(cull_distance, a_vertex_stage_of_two_shader_objects_culls)
{
    static const char *vs_main =
        "#version 450\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in float d;\n"
        "out float gl_CullDistance[1];\n"
        "float distanceOf(float v);\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); gl_CullDistance[0] = distanceOf(d); }\n";
    static const char *vs_distance =
        "#version 450\n"
        "float distanceOf(float v) { return v; }\n";
    GLuint prog = glCreateProgram();
    GLuint sh[3] = { shaderFrom(GL_VERTEX_SHADER, vs_main), shaderFrom(GL_VERTEX_SHADER, vs_distance),
                     shaderFrom(GL_FRAGMENT_SHADER, FS) };
    GLint ok = 0;
    char log[2048] = "";

    for (int i = 0; i < 3; i++)
    {
        glAttachShader(prog, sh[i]);
        glDeleteShader(sh[i]);
    }
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(prog, sizeof log, NULL, log);
    CHECK_MSG(ok, "did not link: %s", log);

    if (ok)
    {
        CHECK_EQ_INT(drawWithDistances(prog, 1.0f, 1.0f, 1.0f), 32 * 32);
        CHECK_EQ_INT(drawWithDistances(prog, -1.0f, -1.0f, -1.0f), 0);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    }
    glDeleteProgram(prog);
}

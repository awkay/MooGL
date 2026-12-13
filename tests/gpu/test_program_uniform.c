/*
 * test_program_uniform.c
 * MGL
 *
 * glProgramUniform* DSA uniform entry points: all 47 forms.
 */

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

/* A uniform of every size the setters fit: float, int, uint and double
   scalars and vectors, and float and double matrices. MGL gives each uniform
   its own Metal buffer and a stage has 31, so the doubles live in the
   fragment shader. All are read, or they would have no location. */
static const char *VS_UNI =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "layout(location = 0) uniform vec4  u_f4;\n"
    "layout(location = 1) uniform ivec4 u_i4;\n"
    "layout(location = 2) uniform uvec4 u_ui4;\n"
    "layout(location = 3) uniform mat4  u_m4;\n"
    "layout(location = 4) uniform mat3  u_m3;\n"
    "layout(location = 5) uniform mat2  u_m2;\n"
    "layout(location = 6) uniform mat2x3 u_m23;\n"
    "layout(location = 7) uniform mat3x2 u_m32;\n"
    "layout(location = 8) uniform mat2x4 u_m24;\n"
    "layout(location = 9) uniform mat4x2 u_m42;\n"
    "layout(location =10) uniform mat3x4 u_m34;\n"
    "layout(location =11) uniform mat4x3 u_m43;\n"
    "layout(location =12) uniform float u_f1;\n"
    "layout(location =13) uniform vec2  u_f2;\n"
    "layout(location =14) uniform vec3  u_f3;\n"
    "layout(location =15) uniform int   u_i1;\n"
    "layout(location =16) uniform ivec2 u_i2;\n"
    "layout(location =17) uniform ivec3 u_i3;\n"
    "layout(location =18) uniform uint  u_ui1;\n"
    "layout(location =19) uniform uvec2 u_ui2;\n"
    "layout(location =20) uniform uvec3 u_ui3;\n"
    "void main() {\n"
    "    gl_Position = vec4(pos, 0.0, 1.0)\n"
    "      + u_f4 + vec4(u_i4) + vec4(u_ui4)\n"
    "      + u_m4[0] + vec4(u_m3[0], 0) + vec4(u_m2[0], 0, 0)\n"
    "      + vec4(u_m23[0], 0) + vec4(u_m32[0], 0, 0) + u_m24[0]\n"
    "      + vec4(u_m42[0], 0, 0) + u_m34[0] + vec4(u_m43[0], 0)\n"
    "      + vec4(u_f1) + vec4(u_f2, 0, 0) + vec4(u_f3, 0)\n"
    "      + vec4(u_i1) + vec4(u_i2, 0, 0) + vec4(u_i3, 0)\n"
    "      + vec4(u_ui1) + vec4(u_ui2, 0, 0) + vec4(u_ui3, 0);\n"
    "}\n";

static const char *FS_DOUBLES =
    "#version 460 core\n"
    "layout(location =21) uniform double u_d1;\n"
    "layout(location =22) uniform dvec2  u_d2;\n"
    "layout(location =23) uniform dvec3  u_d3;\n"
    "layout(location =24) uniform dvec4  u_d4;\n"
    "layout(location =25) uniform dmat4  u_dm4;\n"
    "layout(location =26) uniform dmat3  u_dm3;\n"
    "layout(location =27) uniform dmat2  u_dm2;\n"
    "layout(location =28) uniform dmat2x3 u_dm23;\n"
    "layout(location =29) uniform dmat3x2 u_dm32;\n"
    "layout(location =30) uniform dmat2x4 u_dm24;\n"
    "layout(location =31) uniform dmat4x2 u_dm42;\n"
    "layout(location =32) uniform dmat3x4 u_dm34;\n"
    "layout(location =33) uniform dmat4x3 u_dm43;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() {\n"
    "    frag = vec4(float(u_d1)) + vec4(vec2(u_d2), 0, 0) + vec4(vec3(u_d3), 0) + vec4(u_d4)\n"
    "      + vec4(u_dm4[0]) + vec4(vec3(u_dm3[0]), 0) + vec4(vec2(u_dm2[0]), 0, 0)\n"
    "      + vec4(vec3(u_dm23[0]), 0) + vec4(vec2(u_dm32[0]), 0, 0) + vec4(u_dm24[0])\n"
    "      + vec4(vec2(u_dm42[0]), 0, 0) + vec4(u_dm34[0]) + vec4(vec3(u_dm43[0]), 0);\n"
    "}\n";

/* ---------- float scalar / vector forms (1f, 2f, 3f, 4f, 1fv, 2fv, 3fv, 4fv) ---------- */

GPU_TEST(program_uniform, float_vector_roundtrip)
{
    char err[1024] = {0};
    GLuint p = mgl_build_program(VS_UNI, FS_DOUBLES, err, sizeof err);
    GLint loc[4];
    GLfloat got[4] = {0};

    CHECK_MSG(p != 0, "link: %s", err);
    if (!p) return;

    // the 1-, 2-, 3- and 4-wide uniforms, so every setter has one it fits
    loc[0] = glGetUniformLocation(p, "u_f1");
    loc[1] = glGetUniformLocation(p, "u_f2");
    loc[2] = glGetUniformLocation(p, "u_f3");
    loc[3] = glGetUniformLocation(p, "u_f4");
    CHECK(loc[0] >= 0 && loc[1] >= 0 && loc[2] >= 0 && loc[3] >= 0);
    if (loc[0] < 0 || loc[1] < 0 || loc[2] < 0 || loc[3] < 0) { glDeleteProgram(p); return; }

    /* 1f */
    glProgramUniform1f(p, loc[0], 1.25f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformfv(p, loc[0], got);
    CHECK_NEAR(got[0], 1.25f, 1e-5f);

    /* 2f */
    glProgramUniform2f(p, loc[1], 2.0f, 3.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformfv(p, loc[1], got);
    CHECK_NEAR(got[0], 2.0f, 1e-5f);
    CHECK_NEAR(got[1], 3.0f, 1e-5f);

    /* 3f */
    glProgramUniform3f(p, loc[2], 4.0f, 5.0f, 6.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformfv(p, loc[2], got);
    CHECK_NEAR(got[0], 4.0f, 1e-5f);
    CHECK_NEAR(got[1], 5.0f, 1e-5f);
    CHECK_NEAR(got[2], 6.0f, 1e-5f);

    /* 4f */
    glProgramUniform4f(p, loc[3], 7.0f, 8.0f, 9.0f, 10.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformfv(p, loc[3], got);
    CHECK_NEAR(got[0], 7.0f, 1e-5f);
    CHECK_NEAR(got[1], 8.0f, 1e-5f);
    CHECK_NEAR(got[2], 9.0f, 1e-5f);
    CHECK_NEAR(got[3], 10.0f, 1e-5f);

    /* 1fv */
    glProgramUniform1fv(p, loc[0], 1, (const GLfloat[]){ 11.0f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformfv(p, loc[0], got);
    CHECK_NEAR(got[0], 11.0f, 1e-5f);

    /* 2fv */
    glProgramUniform2fv(p, loc[1], 1, (const GLfloat[]){ 12.0f, 13.0f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformfv(p, loc[1], got);
    CHECK_NEAR(got[0], 12.0f, 1e-5f);
    CHECK_NEAR(got[1], 13.0f, 1e-5f);

    /* 3fv */
    glProgramUniform3fv(p, loc[2], 1, (const GLfloat[]){ 14.0f, 15.0f, 16.0f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformfv(p, loc[2], got);
    CHECK_NEAR(got[0], 14.0f, 1e-5f);
    CHECK_NEAR(got[1], 15.0f, 1e-5f);
    CHECK_NEAR(got[2], 16.0f, 1e-5f);

    /* 4fv */
    glProgramUniform4fv(p, loc[3], 1, (const GLfloat[]){ 17.0f, 18.0f, 19.0f, 20.0f });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformfv(p, loc[3], got);
    CHECK_NEAR(got[0], 17.0f, 1e-5f);
    CHECK_NEAR(got[1], 18.0f, 1e-5f);
    CHECK_NEAR(got[2], 19.0f, 1e-5f);
    CHECK_NEAR(got[3], 20.0f, 1e-5f);

    glDeleteProgram(p);
}

/* ---------- integer scalar / vector forms (1i, 2i, 3i, 4i, 1iv, 2iv, 3iv, 4iv) ---------- */

GPU_TEST(program_uniform, int_vector_roundtrip)
{
    char err[1024] = {0};
    GLuint p = mgl_build_program(VS_UNI, FS_DOUBLES, err, sizeof err);
    GLint loc[4];
    GLint got[4] = {0};

    CHECK_MSG(p != 0, "link: %s", err);
    if (!p) return;

    loc[0] = glGetUniformLocation(p, "u_i1");
    loc[1] = glGetUniformLocation(p, "u_i2");
    loc[2] = glGetUniformLocation(p, "u_i3");
    loc[3] = glGetUniformLocation(p, "u_i4");
    CHECK(loc[0] >= 0 && loc[1] >= 0 && loc[2] >= 0 && loc[3] >= 0);
    if (loc[0] < 0 || loc[1] < 0 || loc[2] < 0 || loc[3] < 0) { glDeleteProgram(p); return; }

    /* 1i */
    glProgramUniform1i(p, loc[0], 10);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformiv(p, loc[0], got);
    CHECK_EQ_INT(got[0], 10);

    /* 2i */
    glProgramUniform2i(p, loc[1], 20, 30);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformiv(p, loc[1], got);
    CHECK_EQ_INT(got[0], 20);
    CHECK_EQ_INT(got[1], 30);

    /* 3i */
    glProgramUniform3i(p, loc[2], 40, 50, 60);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformiv(p, loc[2], got);
    CHECK_EQ_INT(got[0], 40);
    CHECK_EQ_INT(got[1], 50);
    CHECK_EQ_INT(got[2], 60);

    /* 4i */
    glProgramUniform4i(p, loc[3], 70, 80, 90, 100);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformiv(p, loc[3], got);
    CHECK_EQ_INT(got[0], 70);
    CHECK_EQ_INT(got[1], 80);
    CHECK_EQ_INT(got[2], 90);
    CHECK_EQ_INT(got[3], 100);

    /* 1iv */
    glProgramUniform1iv(p, loc[0], 1, (const GLint[]){ 110 });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformiv(p, loc[0], got);
    CHECK_EQ_INT(got[0], 110);

    /* 2iv */
    glProgramUniform2iv(p, loc[1], 1, (const GLint[]){ 120, 130 });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformiv(p, loc[1], got);
    CHECK_EQ_INT(got[0], 120);
    CHECK_EQ_INT(got[1], 130);

    /* 3iv */
    glProgramUniform3iv(p, loc[2], 1, (const GLint[]){ 140, 150, 160 });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformiv(p, loc[2], got);
    CHECK_EQ_INT(got[0], 140);
    CHECK_EQ_INT(got[1], 150);
    CHECK_EQ_INT(got[2], 160);

    /* 4iv */
    glProgramUniform4iv(p, loc[3], 1, (const GLint[]){ 170, 180, 190, 200 });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformiv(p, loc[3], got);
    CHECK_EQ_INT(got[0], 170);
    CHECK_EQ_INT(got[1], 180);
    CHECK_EQ_INT(got[2], 190);
    CHECK_EQ_INT(got[3], 200);

    glDeleteProgram(p);
}

/* ---------- unsigned integer forms (1ui, 2ui, 3ui, 4ui, 1uiv, 2uiv, 3uiv, 4uiv) ---------- */

GPU_TEST(program_uniform, uint_vector_roundtrip)
{
    char err[1024] = {0};
    GLuint p = mgl_build_program(VS_UNI, FS_DOUBLES, err, sizeof err);
    GLint loc[4];
    GLuint got[4] = {0};

    CHECK_MSG(p != 0, "link: %s", err);
    if (!p) return;

    loc[0] = glGetUniformLocation(p, "u_ui1");
    loc[1] = glGetUniformLocation(p, "u_ui2");
    loc[2] = glGetUniformLocation(p, "u_ui3");
    loc[3] = glGetUniformLocation(p, "u_ui4");
    CHECK(loc[0] >= 0 && loc[1] >= 0 && loc[2] >= 0 && loc[3] >= 0);
    if (loc[0] < 0 || loc[1] < 0 || loc[2] < 0 || loc[3] < 0) { glDeleteProgram(p); return; }

    /* 1ui */
    glProgramUniform1ui(p, loc[0], 100u);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformuiv(p, loc[0], got);
    CHECK_EQ_UINT(got[0], 100u);

    /* 2ui */
    glProgramUniform2ui(p, loc[1], 200u, 300u);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformuiv(p, loc[1], got);
    CHECK_EQ_UINT(got[0], 200u);
    CHECK_EQ_UINT(got[1], 300u);

    /* 3ui */
    glProgramUniform3ui(p, loc[2], 400u, 500u, 600u);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformuiv(p, loc[2], got);
    CHECK_EQ_UINT(got[0], 400u);
    CHECK_EQ_UINT(got[1], 500u);
    CHECK_EQ_UINT(got[2], 600u);

    /* 4ui */
    glProgramUniform4ui(p, loc[3], 700u, 800u, 900u, 1000u);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformuiv(p, loc[3], got);
    CHECK_EQ_UINT(got[0], 700u);
    CHECK_EQ_UINT(got[1], 800u);
    CHECK_EQ_UINT(got[2], 900u);
    CHECK_EQ_UINT(got[3], 1000u);

    /* 1uiv */
    glProgramUniform1uiv(p, loc[0], 1, (const GLuint[]){ 1100u });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformuiv(p, loc[0], got);
    CHECK_EQ_UINT(got[0], 1100u);

    /* 2uiv */
    glProgramUniform2uiv(p, loc[1], 1, (const GLuint[]){ 1200u, 1300u });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformuiv(p, loc[1], got);
    CHECK_EQ_UINT(got[0], 1200u);
    CHECK_EQ_UINT(got[1], 1300u);

    /* 3uiv */
    glProgramUniform3uiv(p, loc[2], 1, (const GLuint[]){ 1400u, 1500u, 1600u });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformuiv(p, loc[2], got);
    CHECK_EQ_UINT(got[0], 1400u);
    CHECK_EQ_UINT(got[1], 1500u);
    CHECK_EQ_UINT(got[2], 1600u);

    /* 4uiv */
    glProgramUniform4uiv(p, loc[3], 1, (const GLuint[]){ 1700u, 1800u, 1900u, 2000u });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformuiv(p, loc[3], got);
    CHECK_EQ_UINT(got[0], 1700u);
    CHECK_EQ_UINT(got[1], 1800u);
    CHECK_EQ_UINT(got[2], 1900u);
    CHECK_EQ_UINT(got[3], 2000u);

    glDeleteProgram(p);
}

/* ---------- double forms (1d, 2d, 3d, 4d, 1dv, 2dv, 3dv, 4dv) ---------- */

GPU_TEST(program_uniform, double_vector_roundtrip)
{
    char err[1024] = {0};
    GLuint p = mgl_build_program(VS_UNI, FS_DOUBLES, err, sizeof err);
    GLint loc[4];
    GLdouble got[4] = {0};

    CHECK_MSG(p != 0, "link: %s", err);
    if (!p) return;

    loc[0] = glGetUniformLocation(p, "u_d1");
    loc[1] = glGetUniformLocation(p, "u_d2");
    loc[2] = glGetUniformLocation(p, "u_d3");
    loc[3] = glGetUniformLocation(p, "u_d4");
    CHECK(loc[0] >= 0 && loc[1] >= 0 && loc[2] >= 0 && loc[3] >= 0);
    if (loc[0] < 0 || loc[1] < 0 || loc[2] < 0 || loc[3] < 0) { glDeleteProgram(p); return; }

    /* 1d */
    glProgramUniform1d(p, loc[0], 1.5);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformdv(p, loc[0], got);
    CHECK_NEAR(got[0], 1.5, 1e-5);

    /* 2d */
    glProgramUniform2d(p, loc[1], 2.5, 3.5);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformdv(p, loc[1], got);
    CHECK_NEAR(got[0], 2.5, 1e-5);
    CHECK_NEAR(got[1], 3.5, 1e-5);

    /* 3d */
    glProgramUniform3d(p, loc[2], 4.5, 5.5, 6.5);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformdv(p, loc[2], got);
    CHECK_NEAR(got[0], 4.5, 1e-5);
    CHECK_NEAR(got[1], 5.5, 1e-5);
    CHECK_NEAR(got[2], 6.5, 1e-5);

    /* 4d */
    glProgramUniform4d(p, loc[3], 7.5, 8.5, 9.5, 10.5);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformdv(p, loc[3], got);
    CHECK_NEAR(got[0], 7.5, 1e-5);
    CHECK_NEAR(got[1], 8.5, 1e-5);
    CHECK_NEAR(got[2], 9.5, 1e-5);
    CHECK_NEAR(got[3], 10.5, 1e-5);

    /* 1dv */
    glProgramUniform1dv(p, loc[0], 1, (const GLdouble[]){ 11.5 });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformdv(p, loc[0], got);
    CHECK_NEAR(got[0], 11.5, 1e-5);

    /* 2dv */
    glProgramUniform2dv(p, loc[1], 1, (const GLdouble[]){ 12.5, 13.5 });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformdv(p, loc[1], got);
    CHECK_NEAR(got[0], 12.5, 1e-5);
    CHECK_NEAR(got[1], 13.5, 1e-5);

    /* 3dv */
    glProgramUniform3dv(p, loc[2], 1, (const GLdouble[]){ 14.5, 15.5, 16.5 });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformdv(p, loc[2], got);
    CHECK_NEAR(got[0], 14.5, 1e-5);
    CHECK_NEAR(got[1], 15.5, 1e-5);
    CHECK_NEAR(got[2], 16.5, 1e-5);

    /* 4dv */
    glProgramUniform4dv(p, loc[3], 1, (const GLdouble[]){ 17.5, 18.5, 19.5, 20.5 });
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformdv(p, loc[3], got);
    CHECK_NEAR(got[0], 17.5, 1e-5);
    CHECK_NEAR(got[1], 18.5, 1e-5);
    CHECK_NEAR(got[2], 19.5, 1e-5);
    CHECK_NEAR(got[3], 20.5, 1e-5);

    glDeleteProgram(p);
}

/* ---------- matrix float forms (all 9) ---------- */

GPU_TEST(program_uniform, matrix_float_roundtrip)
{
    char err[1024] = {0};
    GLuint p = mgl_build_program(VS_UNI, FS_DOUBLES, err, sizeof err);
    GLint loc;
    GLfloat got[16] = {0};
    const GLfloat vals[16] = {
        1.0f, 2.0f, 3.0f, 4.0f,
        5.0f, 6.0f, 7.0f, 8.0f,
        9.0f, 10.0f, 11.0f, 12.0f,
        13.0f, 14.0f, 15.0f, 16.0f
    };

    CHECK_MSG(p != 0, "link: %s", err);
    if (!p) return;

    /* mat2 (2x2 = 4 floats) */
    loc = glGetUniformLocation(p, "u_m2");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix2fv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformfv(p, loc, got);
        CHECK_NEAR(got[0], 1.0f, 1e-5f);
        CHECK_NEAR(got[1], 2.0f, 1e-5f);
        CHECK_NEAR(got[2], 3.0f, 1e-5f);
        CHECK_NEAR(got[3], 4.0f, 1e-5f);
    }

    /* mat3 (3x3 = 9 floats) */
    loc = glGetUniformLocation(p, "u_m3");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix3fv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformfv(p, loc, got);
        CHECK_NEAR(got[0], 1.0f, 1e-5f);
        CHECK_NEAR(got[8], 9.0f, 1e-5f);
    }

    /* mat4 (4x4 = 16 floats) */
    loc = glGetUniformLocation(p, "u_m4");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix4fv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformfv(p, loc, got);
        CHECK_NEAR(got[0], 1.0f, 1e-5f);
        CHECK_NEAR(got[3], 4.0f, 1e-5f);
        CHECK_NEAR(got[15], 16.0f, 1e-5f);
    }

    /* mat2x3 (2 cols, 3 rows = 6 floats) */
    loc = glGetUniformLocation(p, "u_m23");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix2x3fv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformfv(p, loc, got);
        CHECK_NEAR(got[0], 1.0f, 1e-5f);
        CHECK_NEAR(got[5], 6.0f, 1e-5f);
    }

    /* mat3x2 (3 cols, 2 rows = 6 floats) */
    loc = glGetUniformLocation(p, "u_m32");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix3x2fv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformfv(p, loc, got);
        CHECK_NEAR(got[0], 1.0f, 1e-5f);
        CHECK_NEAR(got[5], 6.0f, 1e-5f);
    }

    /* mat2x4 (2 cols, 4 rows = 8 floats) */
    loc = glGetUniformLocation(p, "u_m24");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix2x4fv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformfv(p, loc, got);
        CHECK_NEAR(got[0], 1.0f, 1e-5f);
        CHECK_NEAR(got[7], 8.0f, 1e-5f);
    }

    /* mat4x2 (4 cols, 2 rows = 8 floats) */
    loc = glGetUniformLocation(p, "u_m42");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix4x2fv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformfv(p, loc, got);
        CHECK_NEAR(got[0], 1.0f, 1e-5f);
        CHECK_NEAR(got[7], 8.0f, 1e-5f);
    }

    /* mat3x4 (3 cols, 4 rows = 12 floats) */
    loc = glGetUniformLocation(p, "u_m34");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix3x4fv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformfv(p, loc, got);
        CHECK_NEAR(got[0], 1.0f, 1e-5f);
        CHECK_NEAR(got[11], 12.0f, 1e-5f);
    }

    /* mat4x3 (4 cols, 3 rows = 12 floats) */
    loc = glGetUniformLocation(p, "u_m43");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix4x3fv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformfv(p, loc, got);
        CHECK_NEAR(got[0], 1.0f, 1e-5f);
        CHECK_NEAR(got[11], 12.0f, 1e-5f);
    }

    glDeleteProgram(p);
}

/* ---------- matrix double forms (all 9) ---------- */

GPU_TEST(program_uniform, matrix_double_roundtrip)
{
    char err[1024] = {0};
    GLuint p = mgl_build_program(VS_UNI, FS_DOUBLES, err, sizeof err);
    GLint loc;
    GLdouble got[16] = {0};
    const GLdouble vals[16] = {
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0,
        9.0, 10.0, 11.0, 12.0,
        13.0, 14.0, 15.0, 16.0
    };

    CHECK_MSG(p != 0, "link: %s", err);
    if (!p) return;

    /* dmat2 */
    loc = glGetUniformLocation(p, "u_dm2");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix2dv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformdv(p, loc, got);
        CHECK_NEAR(got[0], 1.0, 1e-5);
        CHECK_NEAR(got[3], 4.0, 1e-5);
    }

    /* dmat3 */
    loc = glGetUniformLocation(p, "u_dm3");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix3dv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformdv(p, loc, got);
        CHECK_NEAR(got[0], 1.0, 1e-5);
        CHECK_NEAR(got[8], 9.0, 1e-5);
    }

    /* dmat4 */
    loc = glGetUniformLocation(p, "u_dm4");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix4dv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformdv(p, loc, got);
        CHECK_NEAR(got[0], 1.0, 1e-5);
        CHECK_NEAR(got[15], 16.0, 1e-5);
    }

    /* dmat2x3 */
    loc = glGetUniformLocation(p, "u_dm23");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix2x3dv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformdv(p, loc, got);
        CHECK_NEAR(got[0], 1.0, 1e-5);
        CHECK_NEAR(got[5], 6.0, 1e-5);
    }

    /* dmat3x2 */
    loc = glGetUniformLocation(p, "u_dm32");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix3x2dv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformdv(p, loc, got);
        CHECK_NEAR(got[0], 1.0, 1e-5);
        CHECK_NEAR(got[5], 6.0, 1e-5);
    }

    /* dmat2x4 */
    loc = glGetUniformLocation(p, "u_dm24");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix2x4dv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformdv(p, loc, got);
        CHECK_NEAR(got[0], 1.0, 1e-5);
        CHECK_NEAR(got[7], 8.0, 1e-5);
    }

    /* dmat4x2 */
    loc = glGetUniformLocation(p, "u_dm42");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix4x2dv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformdv(p, loc, got);
        CHECK_NEAR(got[0], 1.0, 1e-5);
        CHECK_NEAR(got[7], 8.0, 1e-5);
    }

    /* dmat3x4 */
    loc = glGetUniformLocation(p, "u_dm34");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix3x4dv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformdv(p, loc, got);
        CHECK_NEAR(got[0], 1.0, 1e-5);
        CHECK_NEAR(got[11], 12.0, 1e-5);
    }

    /* dmat4x3 */
    loc = glGetUniformLocation(p, "u_dm43");
    CHECK(loc >= 0);
    if (loc >= 0)
    {
        glProgramUniformMatrix4x3dv(p, loc, 1, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetUniformdv(p, loc, got);
        CHECK_NEAR(got[0], 1.0, 1e-5);
        CHECK_NEAR(got[11], 12.0, 1e-5);
    }

    glDeleteProgram(p);
}

/* ---------- matrix transpose ---------- */

GPU_TEST(program_uniform, matrix_transpose)
{
    char err[1024] = {0};
    GLuint p = mgl_build_program(VS_UNI, FS_DOUBLES, err, sizeof err);
    GLint loc;
    GLfloat got[16] = {0};

    /* mat2x3 is 2 columns of 3 rows, so row-major input is
       [ 1  2 ]
       [ 3  4 ]
       [ 5  6 ]
       stored as [1,2,3,4,5,6] */
    const GLfloat row_major[6] = { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f };
    CHECK_MSG(p != 0, "link: %s", err);
    if (!p) return;

    loc = glGetUniformLocation(p, "u_m23");
    if (loc < 0) { glDeleteProgram(p); return; }

    /* transpose=GL_TRUE means input is row-major. MGL transposes it to
       column-major for storage, then reads back column-major. */
    glProgramUniformMatrix2x3fv(p, loc, 1, GL_TRUE, row_major);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetUniformfv(p, loc, got);
    /* After transposition: col0=[1,3,5], col1=[2,4,6] */
    CHECK_NEAR(got[0], 1.0f, 1e-5f);
    CHECK_NEAR(got[1], 3.0f, 1e-5f);
    CHECK_NEAR(got[2], 5.0f, 1e-5f);
    CHECK_NEAR(got[3], 2.0f, 1e-5f);
    CHECK_NEAR(got[4], 4.0f, 1e-5f);
    CHECK_NEAR(got[5], 6.0f, 1e-5f);

    /* Same with 4x4 and GL_TRUE. */
    {
        const GLfloat rm4[16] = {
            1.0f,  2.0f,  3.0f,  4.0f,
            5.0f,  6.0f,  7.0f,  8.0f,
            9.0f,  10.0f, 11.0f, 12.0f,
            13.0f, 14.0f, 15.0f, 16.0f
        };
        loc = glGetUniformLocation(p, "u_m4");
        if (loc >= 0)
        {
            glProgramUniformMatrix4fv(p, loc, 1, GL_TRUE, rm4);
            CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
            glGetUniformfv(p, loc, got);
            /* Transpose of rm4: column-major = [1,5,9,13, 2,6,10,14, ...] */
            CHECK_NEAR(got[0], 1.0f, 1e-5f);
            CHECK_NEAR(got[1], 5.0f, 1e-5f);
            CHECK_NEAR(got[4], 2.0f, 1e-5f);
            CHECK_NEAR(got[15], 16.0f, 1e-5f);
        }
    }

    glDeleteProgram(p);
}

/* ---------- error conditions ---------- */

GPU_TEST(program_uniform, rejects_bad_program)
{
    /* GL 4.6 section 2.3.1: a name that is neither a program nor a shader
       is GL_INVALID_VALUE, which is also what the CTS checks */
    glProgramUniform1f(999999, 0, 1.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniform1i(999999, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniform1ui(999999, 0, 1u);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniform1d(999999, 0, 1.0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniformMatrix4fv(999999, 0, 1, GL_FALSE, (const GLfloat[]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniformMatrix4dv(999999, 0, 1, GL_FALSE, (const GLdouble[]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
}

GPU_TEST(program_uniform, rejects_negative_count)
{
    char err[1024] = {0};
    GLuint p = mgl_build_program(VS_UNI, FS_DOUBLES, err, sizeof err);

    CHECK_MSG(p != 0, "link: %s", err);
    if (!p) return;

    /* The spec says count < 0 generates GL_INVALID_VALUE. Each setter goes
       to a uniform it fits, so the count is the only thing wrong. */
    glProgramUniform1fv(p, glGetUniformLocation(p, "u_f1"), -1, (const GLfloat[]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniform2fv(p, glGetUniformLocation(p, "u_f2"), -1, (const GLfloat[]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniform1iv(p, glGetUniformLocation(p, "u_i1"), -1, (const GLint[]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniform1uiv(p, glGetUniformLocation(p, "u_ui1"), -1, (const GLuint[]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniform1dv(p, glGetUniformLocation(p, "u_d1"), -1, (const GLdouble[]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniformMatrix4fv(p, glGetUniformLocation(p, "u_m4"), -1, GL_FALSE, (const GLfloat[]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniformMatrix4dv(p, glGetUniformLocation(p, "u_dm4"), -1, GL_FALSE, (const GLdouble[]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteProgram(p);
}

GPU_TEST(program_uniform, rejects_null_value)
{
    char err[1024] = {0};
    GLuint p = mgl_build_program(VS_UNI, FS_DOUBLES, err, sizeof err);

    CHECK_MSG(p != 0, "link: %s", err);
    if (!p) return;

    /* The v-forms check value != NULL and generate GL_INVALID_VALUE. */
    glProgramUniform1fv(p, glGetUniformLocation(p, "u_f1"), 1, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniform1iv(p, glGetUniformLocation(p, "u_i1"), 1, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniform1uiv(p, glGetUniformLocation(p, "u_ui1"), 1, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniform1dv(p, glGetUniformLocation(p, "u_d1"), 1, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniformMatrix4fv(p, glGetUniformLocation(p, "u_m4"), 1, GL_FALSE, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glProgramUniformMatrix4dv(p, glGetUniformLocation(p, "u_dm4"), 1, GL_FALSE, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteProgram(p);
}

GPU_TEST(program_uniform, rejects_unlinked_program)
{
    GLuint p = glCreateProgram();

    CHECK(p != 0);

    /* An unlinked program generates GL_INVALID_OPERATION because
       programForUniform checks pptr->linked_glsl_program. */
    glProgramUniform1f(p, 0, 1.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glProgramUniformMatrix4fv(p, 0, 1, GL_FALSE, (const GLfloat[]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glDeleteProgram(p);
}

GPU_TEST(program_uniform, location_minus_one_is_silent)
{
    char err[1024] = {0};
    GLuint p = mgl_build_program(VS_UNI, FS_DOUBLES, err, sizeof err);

    CHECK_MSG(p != 0, "link: %s", err);
    if (!p) return;

    /* The spec says location == -1 is silently ignored. */
    glProgramUniform1f(p, -1, 1.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glProgramUniform4f(p, -1, 1.0f, 2.0f, 3.0f, 4.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glProgramUniform1i(p, -1, 42);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glProgramUniform1ui(p, -1, 42u);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glProgramUniform1d(p, -1, 1.0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glProgramUniform1fv(p, -1, 1, (const GLfloat[]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glProgramUniformMatrix4fv(p, -1, 1, GL_FALSE, (const GLfloat[]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glProgramUniformMatrix4dv(p, -1, 1, GL_FALSE, (const GLdouble[]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
}

// A sampler's starting unit is its layout(binding), however the number is
// written: hex, octal, or through a #define. The #define form read as 0.
GPU_TEST(program_uniform, sampler_binding_as_hex_octal_and_macro)
{
    static const char *VS =
        "#version 460 core\n"
        "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 460 core\n"
        "#define UNIT 5\n"
        "layout(binding = 0x3) uniform sampler2D hex;\n"
        "layout(binding = 07) uniform sampler2D oct;\n"
        "layout(binding = UNIT) uniform sampler2D mac;\n"
        "out vec4 o;\n"
        "void main() { o = texture(hex, vec2(0)) + texture(oct, vec2(0)) + texture(mac, vec2(0)); }\n";
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS, FS, log, sizeof log);
    GLint unit = -1;

    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) return;

    glGetUniformiv(prog, glGetUniformLocation(prog, "hex"), &unit);
    CHECK_EQ_INT(unit, 3);
    glGetUniformiv(prog, glGetUniformLocation(prog, "oct"), &unit);
    CHECK_EQ_INT(unit, 7);
    glGetUniformiv(prog, glGetUniformLocation(prog, "mac"), &unit);
    CHECK_EQ_INT(unit, 5);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(prog);
}

static int compilesFS(const char *fmt, int n)
{
    char src[512];
    const char *p = src;
    GLuint s = glCreateShader(GL_FRAGMENT_SHADER);
    GLint ok = 0;

    snprintf(src, sizeof src, fmt, n);
    glShaderSource(s, 1, &p, NULL);
    glCompileShader(s);
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    glDeleteShader(s);

    return ok;
}

// A block or image binding past the last binding point does not compile,
// counting every element of an array. Only sampler and counter bindings
// were checked.
GPU_TEST(program_uniform, bindings_past_the_limit_do_not_compile)
{
    static const char *UBO =
        "#version 440\nout vec4 o;\n"
        "layout(binding = %d, std140) uniform B { float x; } b;\n"
        "void main() { o = vec4(b.x); }\n";
    static const char *SSBO =
        "#version 440\nout vec4 o;\n"
        "layout(binding = %d, std430) buffer S { float x; } s[2];\n"
        "void main() { o = vec4(s[0].x + s[1].x); }\n";
    static const char *IMG =
        "#version 440\nout vec4 o;\n"
        "layout(binding = %d, rgba8) readonly uniform image2D img;\n"
        "void main() { o = imageLoad(img, ivec2(0)); }\n";
    GLint ubos = 0, ssbos = 0, images = 0;

    glGetIntegerv(GL_MAX_UNIFORM_BUFFER_BINDINGS, &ubos);
    glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &ssbos);
    glGetIntegerv(GL_MAX_IMAGE_UNITS, &images);

    CHECK(compilesFS(UBO, ubos - 1));
    CHECK(!compilesFS(UBO, ubos));
    CHECK(compilesFS(SSBO, ssbos - 2));
    CHECK(!compilesFS(SSBO, ssbos - 1));
    CHECK(compilesFS(IMG, images - 1));
    CHECK(!compilesFS(IMG, images));
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// A uniform the shader never reads is not active and has no location, even
// with an explicit one; both location queries agree. glGetUniformLocation
// used to hand back the explicit location anyway.
GPU_TEST(program_uniform, an_unused_uniform_has_no_location)
{
    static const char *VS =
        "#version 430 core\n"
        "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 430 core\n"
        "layout(location = 2) uniform vec3 unused;\n"
        "layout(location = 5) uniform float used;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(used); }\n";
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS, FS, log, sizeof log);

    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) return;

    CHECK_EQ_INT(glGetUniformLocation(prog, "used"), 5);
    CHECK_EQ_INT(glGetProgramResourceLocation(prog, GL_UNIFORM, "used"), 5);
    CHECK_EQ_INT(glGetUniformLocation(prog, "unused"), -1);
    CHECK_EQ_INT(glGetProgramResourceLocation(prog, GL_UNIFORM, "unused"), -1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(prog);
}

// Every location taken explicitly leaves none for an implicit uniform, and the
// link fails. It linked, with the implicit one numbered off the end.
GPU_TEST(program_uniform, running_out_of_locations_fails_the_link)
{
    static const char *VS =
        "#version 430 core\n"
        "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    char fs[512], log[2048] = { 0 };
    GLint max = 0;
    GLuint prog;

    glGetIntegerv(GL_MAX_UNIFORM_LOCATIONS, &max);
    CHECK_MSG(max >= 1024, "GL_MAX_UNIFORM_LOCATIONS is %d, below GL 4.6's 1024", max);
    snprintf(fs, sizeof fs,
             "#version 430 core\n"
             "layout(location = 0) uniform float all_of_them[%d];\n"
             "uniform float one_more;\n"
             "out vec4 o;\n"
             "void main() { o = vec4(all_of_them[%d] + one_more); }\n", max, max - 1);

    prog = mgl_build_program(VS, fs, log, sizeof log);
    CHECK_MSG(prog == 0, "linked although no location was left");
    if (prog)
        glDeleteProgram(prog);
    mgl_drain_errors();
}

// The members of a struct with layout(location) take the locations after it,
// one per element. They were numbered as if the struct had none.
GPU_TEST(program_uniform, struct_members_follow_the_structs_location)
{
    static const char *VS =
        "#version 430 core\n"
        "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 430 core\n"
        "struct S { vec4 m0; float m1[2]; mat2 m2; };\n"
        "layout(location = 1) uniform S u0[3];\n"
        "out vec4 o;\n"
        "void main() {\n"
        "    vec4 sum = vec4(0.0);\n"
        "    for (int i = 0; i < 3; i++) sum += u0[i].m0 + vec4(u0[i].m1[0] + u0[i].m1[1]) + vec4(u0[i].m2[0], u0[i].m2[1]);\n"
        "    o = sum;\n"
        "}\n";
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS, FS, log, sizeof log);

    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) return;

    CHECK_EQ_INT(glGetUniformLocation(prog, "u0[0].m0"), 1);
    CHECK_EQ_INT(glGetUniformLocation(prog, "u0[0].m1[0]"), 2);
    CHECK_EQ_INT(glGetUniformLocation(prog, "u0[0].m1[1]"), 3);
    CHECK_EQ_INT(glGetUniformLocation(prog, "u0[0].m2"), 4);
    CHECK_EQ_INT(glGetUniformLocation(prog, "u0[1].m0"), 5);
    CHECK_EQ_INT(glGetUniformLocation(prog, "u0[2].m2"), 12);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(prog);
}

// A shader's info log comes back terminated, cut to the buffer, and empty
// when there is none. Nothing was written in those cases, so callers read
// whatever their buffer already held.
GPU_TEST(program_uniform, shader_info_log_is_always_a_string)
{
    static const char *bad = "#version 430 core\nvoid main() { this is not glsl }\n";
    static const char *good = "#version 430 core\nvoid main() { }\n";
    GLuint s = glCreateShader(GL_VERTEX_SHADER);
    char buf[8];
    GLsizei len = -1;

    glShaderSource(s, 1, &good, NULL);
    glCompileShader(s);
    memset(buf, 'x', sizeof buf);
    glGetShaderInfoLog(s, sizeof buf, &len, buf);
    CHECK_EQ_INT(buf[0], 0);
    CHECK_EQ_INT(len, 0);

    glShaderSource(s, 1, &bad, NULL);
    glCompileShader(s);
    memset(buf, 'x', sizeof buf);
    glGetShaderInfoLog(s, sizeof buf, &len, buf);
    CHECK_EQ_INT(len, (GLsizei)sizeof buf - 1);
    CHECK_EQ_INT(buf[sizeof buf - 1], 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteShader(s);
}

// A fragment stage may read as many samplers as GL_MAX_TEXTURE_IMAGE_UNITS
// says, and a program that does links. The limit said 128, past the 16
// samplers Metal binds to one stage, so such a program failed in Metal. Past
// 16 they go through an argument buffer, so the limit is 32.
GPU_TEST(program_uniform, fragment_samplers_up_to_the_limit_link)
{
    static const char *VS =
        "#version 430 core\n"
        "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    char fs[512];
    char log[2048] = { 0 };
    GLint max = 0;
    GLuint prog;

    glGetIntegerv(GL_MAX_TEXTURE_IMAGE_UNITS, &max);
    CHECK_EQ_INT(max, 32);

    snprintf(fs, sizeof fs,
             "#version 430 core\n"
             "uniform sampler2D s[%d];\n"
             "out vec4 o;\n"
             "void main() { vec4 c = vec4(0); for (int i = 0; i < %d; i++) c += texture(s[i], vec2(0.5)); o = c; }\n",
             max, max);

    prog = mgl_build_program(VS, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);
    if (prog)
        glDeleteProgram(prog);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// Past 16 samplers a fragment stage reads its textures through one argument
// buffer, a slot per sampler it reads, in the order main first reads them. A
// sampler only a function main never calls reads has no slot, but it took
// the first one (its binding, 0, as the table's index): binding its unit put
// that unit's texture over the first sampler's. Viewpoint's far shell declares eleven such samplers and
// reads its atlas pages through uAtlases[0..7], so page 0 drew from another
// texture. Every sampler GL lets the application set is still settable.
GPU_TEST(program_uniform, a_sampler_no_called_function_reads_takes_no_texture_table_slot)
{
    static const char *VS =
        "#version 330\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 330\n"
        "uniform sampler2D pages[8];\n"
        "uniform sampler2D s0, s1, s2, s3, s4, s5, s6, s7, s8;\n"
        "uniform sampler2D unread;\n"
        "uniform int slot;\n"
        "out vec4 o;\n"
        "vec4 never() { return texture(unread, vec2(0.5)); }\n"
        "void main() {\n"
        "  vec4 c = slot == 0 ? texture(pages[0], vec2(0.5)) : texture(pages[7], vec2(0.5));\n"
        "  vec4 k = texture(s0, vec2(0.5)) + texture(s1, vec2(0.5)) + texture(s2, vec2(0.5)) +\n"
        "           texture(s3, vec2(0.5)) + texture(s4, vec2(0.5)) + texture(s5, vec2(0.5)) +\n"
        "           texture(s6, vec2(0.5)) + texture(s7, vec2(0.5)) + texture(s8, vec2(0.5));\n"
        "  o = c + k * 0.0;\n"
        "}\n";
    static const unsigned char colours[3][4] = { { 255, 0, 0, 255 }, { 0, 255, 0, 255 }, { 0, 0, 255, 255 } };
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS, FS, log, sizeof log);
    GLuint tex[3], vbo = 0, vao;
    MGLTestTarget t;
    unsigned char *px, got[4] = { 0 };

    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog || !mgl_target_create(&t, 4, 4, GL_RGBA8, 0))
        return;

    // pages[0] and pages[7] red, every other sampler black, unread green
    glGenTextures(3, tex);
    for (int i = 0; i < 3; i++)
    {
        static const unsigned char black[4] = { 0, 0, 0, 255 };

        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, i == 2 ? black : colours[i]);
    }
    glUseProgram(prog);
    glUniform1i(glGetUniformLocation(prog, "pages[0]"), 3);
    glUniform1i(glGetUniformLocation(prog, "pages[7]"), 3);
    glUniform1i(glGetUniformLocation(prog, "unread"), 5);
    for (int i = 0; i < 9; i++)
    {
        char name[8];

        snprintf(name, sizeof name, "s%d", i);
        glUniform1i(glGetUniformLocation(prog, name), 6);
    }
    glActiveTexture(GL_TEXTURE3);
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glActiveTexture(GL_TEXTURE5);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glActiveTexture(GL_TEXTURE6);
    glBindTexture(GL_TEXTURE_2D, tex[2]);
    glActiveTexture(GL_TEXTURE0);

    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    for (int slot = 0; slot < 2; slot++)
    {
        glUniform1i(glGetUniformLocation(prog, "slot"), slot);
        glClearColor(0, 0, 0, 0);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        px = mgl_read_rgba8(&t);
        if (px)
            mgl_pixel_at(px, &t, 1, 1, got);
        free(px);
        CHECK_MSG(got[0] == 255 && got[1] == 0 && got[2] == 0,
                  "pages[%d] read %u %u %u, want its own red", slot ? 7 : 0, got[0], got[1], got[2]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    for (int u = 3; u <= 6; u++)
    {
        glActiveTexture(GL_TEXTURE0 + u);
        glBindTexture(GL_TEXTURE_2D, 0);
    }
    glActiveTexture(GL_TEXTURE0);
    glUseProgram(0);
    glDeleteTextures(3, tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

/* ---------- alpha-cut atlas sprites (Viewpoint's far scenery) ---------- */

// An 8x8 atlas of 2x2 blocks: opaque red, and fully transparent texels whose
// colour is green, as the space between sprites of a real atlas holds other
// sprites' bleed. A draw that keeps a transparent texel shows green.
static GLuint cutoutAtlas(void)
{
    unsigned char texels[8 * 8 * 4];
    GLuint tex;

    for (int y = 0; y < 8; y++)
        for (int x = 0; x < 8; x++)
        {
            unsigned char *q = texels + 4 * (y * 8 + x);
            int opaque = ((x / 2 + y / 2) & 1) == 0;

            q[0] = opaque ? 255 : 0;
            q[1] = opaque ? 0 : 255;
            q[2] = 0;
            q[3] = opaque ? 255 : 0;
        }

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

// A 1x1 texture of one colour
static GLuint solidTexture(unsigned char r, unsigned char g, unsigned char b, unsigned char a)
{
    unsigned char c[4] = { r, g, b, a };
    GLuint tex;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, c);
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

static const char *ATLAS_VS =
    "#version 330\n"
    "layout(location = 0) in vec2 p;\n"
    "out vec2 uv;\n"
    "void main() { uv = p * 0.5 + 0.5; gl_Position = vec4(p, 0.0, 1.0); }\n";

// One draw of `prog` over an 8x8 blue clear, single-sampled or through a 4x
// target resolved into one, one pixel a texel. Counts the pixels of opaque
// texels that are red, those of transparent texels still blue, and any green
// (a transparent texel drawn). want_cut: transparent texels must be cut.
static void atlasDraw(GLuint prog, GLsizei samples, bool want_cut, int *red, int *kept, int *green)
{
    MGLTestTarget target;
    GLuint fbo = 0, rb = 0, vbo = 0, vao;
    unsigned char *px;

    *red = *kept = *green = -1;
    if (!mgl_target_create(&target, 8, 8, GL_RGBA8, 0))
        return;

    vao = mgl_fullscreen_quad(&vbo);
    if (samples > 1)
    {
        glGenRenderbuffers(1, &rb);
        glBindRenderbuffer(GL_RENDERBUFFER, rb);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_RGBA8, 8, 8);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    }
    else
        mgl_target_bind(&target);
    glViewport(0, 0, 8, 8);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    if (samples > 1)
    {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, target.fbo);
        glBlitFramebuffer(0, 0, 8, 8, 0, 0, 8, 8, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    }

    px = mgl_read_rgba8(&target);
    if (px)
    {
        *red = *kept = *green = 0;
        for (int y = 0; y < 8; y++)
            for (int x = 0; x < 8; x++)
            {
                unsigned char c[4];
                int opaque = ((x / 2 + y / 2) & 1) == 0;

                mgl_pixel_at(px, &target, x, y, c);
                if (opaque && c[0] == 255 && c[1] == 0 && c[2] == 0)
                    (*red)++;
                if (!opaque && want_cut && c[0] == 0 && c[1] == 0 && c[2] == 255)
                    (*kept)++;
                if (c[1] > 128)
                    (*green)++;
            }
        free(px);
    }

    glUseProgram(0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteRenderbuffers(1, &rb);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&target);
}

// Viewpoint draws its far scenery (trees and buildings past the loaded
// world) as alpha-cut sprites from the game's atlas pages: its far shell
// shader picks a page from uAtlases[8] with a switch and discards below an
// alpha range in its own GLSL (sampleSprite, lib/sample_sprite_body.glsl).
// It reads over 16 textures, so MooGL reads them through one argument
// buffer, and it declares samplers that only functions main never calls read
// (uFloorSurfaces, uNoiseTex and nine more in the "far shell" program), which
// the game binds to units of their own (uNoiseTex on 84). This is that shape:
// every transparent texel keeps the blue clear and every opaque one draws,
// page 0 and page 3, at 1x and 4x. Page 0 drew as a solid rectangle of the
// unread sampler's texture (here opaque green): the unread sampler took the
// argument buffer's first slot, page 0's
// (program_uniform.a_sampler_no_called_function_reads_takes_no_texture_table_slot).
GPU_TEST(program_uniform, a_far_sprite_cut_from_its_atlas_page_keeps_the_clear_beside_an_unread_sampler)
{
    static const char *FS =
        "#version 330\n"
        "in vec2 uv;\n"
        "uniform sampler2D uAtlases[8];\n"
        "uniform sampler2D uA, uB, uC, uD, uE, uF, uG, uH, uI;\n"
        "uniform sampler2D uNoiseTex;\n"
        "uniform int uSlot;\n"
        "uniform vec2 uAlphaRange = vec2(0.3, 2.0);\n"
        "out vec4 fragColor;\n"
        "vec4 noise() { return texture(uNoiseTex, uv); }\n"
        "vec4 sampleSprite(sampler2D tex, vec2 at) {\n"
        "  vec4 c = texture(tex, at);\n"
        "  if (c.a < uAlphaRange.x || c.a >= uAlphaRange.y) discard;\n"
        "  return c;\n"
        "}\n"
        "vec4 atlasSprite(int slot, vec2 at) {\n"
        "  switch (slot) {\n"
        "    case 0: return sampleSprite(uAtlases[0], at);\n"
        "    case 1: return sampleSprite(uAtlases[1], at);\n"
        "    case 2: return sampleSprite(uAtlases[2], at);\n"
        "    case 3: return sampleSprite(uAtlases[3], at);\n"
        "    case 4: return sampleSprite(uAtlases[4], at);\n"
        "    case 5: return sampleSprite(uAtlases[5], at);\n"
        "    case 6: return sampleSprite(uAtlases[6], at);\n"
        "    default: return sampleSprite(uAtlases[7], at);\n"
        "  }\n"
        "}\n"
        "void main() {\n"
        "  vec4 light = texture(uA, uv) + texture(uB, uv) + texture(uC, uv) + texture(uD, uv) + texture(uE, uv) +\n"
        "               texture(uF, uv) + texture(uG, uv) + texture(uH, uv) + texture(uI, uv);\n"
        "  vec4 c = atlasSprite(uSlot, uv);\n"
        "  fragColor = vec4(c.rgb + light.rgb * 0.0, 1.0);\n"
        "}\n";
    static const char *names[9] = { "uA", "uB", "uC", "uD", "uE", "uF", "uG", "uH", "uI" };
    char log[4096] = "", name[32];
    GLuint prog = mgl_build_program(ATLAS_VS, FS, log, sizeof log);
    GLuint atlas, black, garbage;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    atlas = cutoutAtlas();
    black = solidTexture(0, 0, 0, 255);
    garbage = solidTexture(0, 255, 0, 255);

    // the game's units: pages on 64 to 71, the frame's textures above
    glUseProgram(prog);
    for (int i = 0; i < 8; i++)
    {
        snprintf(name, sizeof name, "uAtlases[%d]", i);
        glUniform1i(glGetUniformLocation(prog, name), 64 + i);
    }
    for (int i = 0; i < 9; i++)
        glUniform1i(glGetUniformLocation(prog, names[i]), 72 + i);
    glUniform1i(glGetUniformLocation(prog, "uNoiseTex"), 84);
    for (int i = 0; i < 9; i++)
    {
        glActiveTexture(GL_TEXTURE0 + 72 + i);
        glBindTexture(GL_TEXTURE_2D, black);
    }
    glActiveTexture(GL_TEXTURE0 + 84);
    glBindTexture(GL_TEXTURE_2D, garbage);

    for (int slot = 0; slot < 8; slot += 3)
    {
        for (int i = 0; i < 8; i++)
        {
            glActiveTexture(GL_TEXTURE0 + 64 + i);
            glBindTexture(GL_TEXTURE_2D, i == slot ? atlas : black);
        }
        glActiveTexture(GL_TEXTURE0);
        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog, "uSlot"), slot);

        for (GLsizei samples = 1; samples <= 4; samples += 3)
        {
            int red, kept, green;

            atlasDraw(prog, samples, true, &red, &kept, &green);
            CHECK_MSG(red == 32 && kept == 32 && green == 0,
                      "page %d, %dx: %d of 32 opaque texels red, %d of 32 transparent ones left the clear, %d green",
                      slot, (int)samples, red, kept, green);
        }
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    for (int u = 64; u <= 84; u++)
    {
        glActiveTexture(GL_TEXTURE0 + u);
        glBindTexture(GL_TEXTURE_2D, 0);
    }
    glActiveTexture(GL_TEXTURE0);
    glDeleteTextures(1, &atlas);
    glDeleteTextures(1, &black);
    glDeleteTextures(1, &garbage);
    glDeleteProgram(prog);
}

// Two uniform block arrays may start at the same binding and then read the
// same buffers. SPIRV-Cross refused to translate that.
GPU_TEST(program_uniform, block_arrays_may_share_a_binding)
{
    static const char *CS =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(binding = 0, std140) uniform A { float a; } ua[2];\n"
        "layout(binding = 0, std140) uniform B { float b; } ub[2];\n"
        "layout(std430, binding = 0) buffer Out { vec4 got; };\n"
        "void main() { got = vec4(ua[0].a, ua[1].a, ub[0].b, ub[1].b); }\n";
    static const GLfloat one[4] = { 1, 0, 0, 0 }, two[4] = { 2, 0, 0, 0 };
    GLfloat got[4] = { 0 };
    GLuint prog, ubo[2], out;
    char log[2048] = { 0 };

    prog = mgl_build_compute_program(CS, log, sizeof log);
    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) return;

    glGenBuffers(2, ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo[0]);
    glBufferData(GL_UNIFORM_BUFFER, sizeof one, one, GL_STATIC_DRAW);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo[1]);
    glBufferData(GL_UNIFORM_BUFFER, sizeof two, two, GL_STATIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo[0]);
    glBindBufferBase(GL_UNIFORM_BUFFER, 1, ubo[1]);

    glGenBuffers(1, &out);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, out);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof got, got, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, out);

    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(got[0] == 1 && got[1] == 2 && got[2] == 1 && got[3] == 2,
              "read %g %g %g %g, want 1 2 1 2", got[0], got[1], got[2], got[3]);

    glUseProgram(0);
    glDeleteBuffers(2, ubo);
    glDeleteBuffers(1, &out);
    glDeleteProgram(prog);
}

// Every element of an array of arrays has a location, the last subscript
// changing fastest. Only the innermost size was counted, and a name with
// two subscripts was not found at all.
GPU_TEST(program_uniform, array_of_arrays_elements_have_locations)
{
    static const char *VS =
        "#version 430 core\n"
        "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 430 core\n"
        "layout(location = 2) uniform vec4 u0[2][3];\n"
        "out vec4 o;\n"
        "void main() { vec4 s = vec4(0); for (int i = 0; i < 2; i++) for (int j = 0; j < 3; j++) s += u0[i][j]; o = s; }\n";
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS, FS, log, sizeof log);
    GLfloat got[4] = { 0 };

    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) return;

    CHECK_EQ_INT(glGetUniformLocation(prog, "u0[0][0]"), 2);
    CHECK_EQ_INT(glGetUniformLocation(prog, "u0[0][2]"), 4);
    CHECK_EQ_INT(glGetUniformLocation(prog, "u0[1][0]"), 5);
    CHECK_EQ_INT(glGetUniformLocation(prog, "u0[1][2]"), 7);

    glUseProgram(prog);
    glUniform4f(7, 1, 2, 3, 4);
    glGetUniformfv(prog, 7, got);
    CHECK_MSG(got[0] == 1 && got[3] == 4, "u0[1][2] read %g .. %g", got[0], got[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
}

// A glProgramUniform call that fails on its program name must not leave its
// setter type behind for the driver's own uniform writes at the next draw.
GPU_TEST(program_uniform, a_failed_call_does_not_break_the_next_draw)
{
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); gl_PointSize = 1.0; }\n";
    static const char *FS =
        "#version 410\n"
        "out vec4 o;\n"
        "void main() { o = vec4(float(gl_NumSamples)); }\n";
    char log[1024];
    GLuint prog = mgl_build_program(VS, FS, log, sizeof log), vao;
    MGLTestTarget t;

    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&t, 4, 4, GL_RGBA8, 0)) return;

    glProgramUniformMatrix4dv(999999, 0, 1, GL_FALSE, (const GLdouble[16]){0});
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glDrawArrays(GL_POINTS, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// Bools are stored as one-byte Metal bools; reading them back gives 1 or 0
// in whatever type is asked for, however they were set
GPU_TEST(program_uniform, bool_vectors_read_back)
{
    static const char *vs =
        "#version 460 core\n"
        "uniform bool b1;\nuniform bvec2 b2;\nuniform bvec3 b3;\n"
        "void main() { gl_Position = vec4(b1 && b2.y && b3.z ? 1.0 : 0.0); }\n";
    static const char *fs = "#version 460 core\nout vec4 o;\nvoid main() { o = vec4(1); }\n";
    char err[1024] = "";
    GLuint p = mgl_build_program(vs, fs, err, sizeof err);
    GLfloat f[3] = { -1, -1, -1 };
    GLint i[3] = { -1, -1, -1 };

    CHECK_MSG(p != 0, "did not build: %s", err);
    if (!p)
        return;

    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "b1"), 7);
    glUniform2f(glGetUniformLocation(p, "b2"), 0.0f, 1.0f);
    glUniform3i(glGetUniformLocation(p, "b3"), 0, 5, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetUniformfv(p, glGetUniformLocation(p, "b1"), f);
    CHECK_MSG(f[0] == 1.0f, "b1 read %g", f[0]);
    glGetUniformfv(p, glGetUniformLocation(p, "b2"), f);
    CHECK_MSG(f[0] == 0.0f && f[1] == 1.0f, "b2 read %g %g", f[0], f[1]);
    glGetUniformiv(p, glGetUniformLocation(p, "b3"), i);
    CHECK_MSG(i[0] == 0 && i[1] == 1 && i[2] == 1, "b3 read %d %d %d", i[0], i[1], i[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(p);
}

// A transposed non-square matrix: rows in, columns stored
GPU_TEST(program_uniform, non_square_transpose_is_row_major_in)
{
    static const char *vs =
        "#version 460 core\nuniform mat2x3 m;\nuniform mat3x2 k;\n"
        "void main() { gl_Position = vec4(m[1][2] + k[2][1]); }\n";
    static const char *fs = "#version 460 core\nout vec4 o;\nvoid main() { o = vec4(1); }\n";
    static const GLfloat rows[6] = { 1, 2, 3, 4, 5, 6 };
    char err[1024] = "";
    GLuint p = mgl_build_program(vs, fs, err, sizeof err);
    GLfloat a[6] = { 0 };

    CHECK_MSG(p != 0, "did not build: %s", err);
    if (!p)
        return;

    glUseProgram(p);
    /* mat2x3: 3 rows of 2 in, columns 1 3 5 and 2 4 6 out */
    glUniformMatrix2x3fv(glGetUniformLocation(p, "m"), 1, GL_TRUE, rows);
    glGetUniformfv(p, glGetUniformLocation(p, "m"), a);
    CHECK_MSG(a[0] == 1 && a[1] == 3 && a[2] == 5 && a[3] == 2 && a[4] == 4 && a[5] == 6,
              "mat2x3 %g %g %g %g %g %g", a[0], a[1], a[2], a[3], a[4], a[5]);
    /* mat3x2: 2 rows of 3 in, columns 1 4, 2 5, 3 6 out */
    glProgramUniformMatrix3x2fv(p, glGetUniformLocation(p, "k"), 1, GL_TRUE, rows);
    glGetUniformfv(p, glGetUniformLocation(p, "k"), a);
    CHECK_MSG(a[0] == 1 && a[1] == 4 && a[2] == 2 && a[3] == 5 && a[4] == 3 && a[5] == 6,
              "mat3x2 %g %g %g %g %g %g", a[0], a[1], a[2], a[3], a[4], a[5]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(p);
}

// glProgramUniform's double forms store doubles, as glUniform's do, and a
// transposed matrix comes out the same either way
GPU_TEST(program_uniform, program_double_forms_keep_doubles)
{
    static const char *vs =
        "#version 460 core\n"
        "uniform dvec3 v;\nuniform dmat2x3 m;\nuniform dmat2x3 n;\n"
        "void main() { gl_Position = vec4(float(v.x + m[1][2] + n[1][2])); }\n";
    static const char *fs = "#version 460 core\nout vec4 o;\nvoid main() { o = vec4(1); }\n";
    static const GLdouble rows[6] = { 1, 2, 3, 4, 5, 6 };   /* 3 rows of 2, to transpose */
    char err[1024] = "";
    GLuint p = mgl_build_program(vs, fs, err, sizeof err);
    GLdouble a[6] = { 0 }, b[6] = { 0 };

    CHECK_MSG(p != 0, "did not build: %s", err);
    if (!p)
        return;

    glProgramUniform3d(p, glGetUniformLocation(p, "v"), 1.0 / 3.0, 2.0, 1e-10);
    glGetUniformdv(p, glGetUniformLocation(p, "v"), a);
    CHECK_MSG(a[0] == 1.0 / 3.0 && a[1] == 2.0 && a[2] == 1e-10, "v read %.17g %g %g", a[0], a[1], a[2]);

    glProgramUniformMatrix2x3dv(p, glGetUniformLocation(p, "m"), 1, GL_TRUE, rows);
    glUseProgram(p);
    glUniformMatrix2x3dv(glGetUniformLocation(p, "n"), 1, GL_TRUE, rows);
    glUseProgram(0);
    glGetUniformdv(p, glGetUniformLocation(p, "m"), a);
    glGetUniformdv(p, glGetUniformLocation(p, "n"), b);
    CHECK_MSG(!memcmp(a, b, sizeof a), "m %g %g %g %g %g %g, n %g %g %g %g %g %g",
              a[0], a[1], a[2], a[3], a[4], a[5], b[0], b[1], b[2], b[3], b[4], b[5]);
    /* 2 columns of 3 rows: column major 1 3 5, 2 4 6 */
    CHECK_MSG(a[0] == 1 && a[1] == 3 && a[2] == 5 && a[3] == 2 && a[4] == 4 && a[5] == 6,
              "m %g %g %g %g %g %g, want 1 3 5 2 4 6", a[0], a[1], a[2], a[3], a[4], a[5]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
}

// Only the struct members a shader reads are active uniforms, and the two
// ways of counting active uniforms agree
GPU_TEST(program_uniform, unused_struct_members_are_inactive)
{
    static const char *vs =
        "#version 460 core\n"
        "struct S { vec4 used; vec4 unused; float arr[2]; };\n"
        "uniform S s;\nuniform S t[2];\nuniform vec4 plain;\n"
        "void main() { gl_Position = plain + s.used + vec4(t[1].arr[1]); }\n";
    static const char *fs = "#version 460 core\nout vec4 o;\nvoid main() { o = vec4(1); }\n";
    char err[1024] = "";
    GLuint p = mgl_build_program(vs, fs, err, sizeof err);
    GLint active = -1, resources = -2;

    CHECK_MSG(p != 0, "did not build: %s", err);
    if (!p)
        return;

    glGetProgramiv(p, GL_ACTIVE_UNIFORMS, &active);
    glGetProgramInterfaceiv(p, GL_UNIFORM, GL_ACTIVE_RESOURCES, &resources);
    CHECK_EQ_INT(active, resources);
    CHECK_EQ_INT(active, 3);   /* plain, s.used, t[1].arr */
    CHECK(glGetUniformLocation(p, "s.used") >= 0);
    CHECK_EQ_INT(glGetUniformLocation(p, "s.unused"), -1);
    CHECK(glGetUniformLocation(p, "t[1].arr[1]") >= 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
}

// Plain struct uniforms reach a compute shader, member by member
GPU_TEST(program_uniform, struct_uniforms_reach_compute)
{
    static const char *cs =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 1) buffer R { vec4 r[3]; };\n"
        "struct S { vec4 m0; float m1[2]; mat2 m2; };\n"
        "layout(location = 1) uniform S u0[2];\n"
        "void main() {\n"
        "    r[0] = u0[0].m0;\n"
        "    r[1] = vec4(u0[0].m1[0], u0[0].m1[1], u0[1].m1[1], u0[1].m2[1][0]);\n"
        "    r[2] = u0[1].m0;\n"
        "}\n";
    char log[1024] = "";
    GLuint p = mgl_build_compute_program(cs, log, sizeof log), buf;
    GLfloat r[12] = { 0 };
    static const GLfloat m0a[4] = { 1, 2, 3, 4 }, m0b[4] = { 11, 12, 13, 14 }, m2[4] = { 17, 18, 19, 20 };

    CHECK_MSG(p != 0, "did not build: %s", log);
    if (!p)
        return;

    glUseProgram(p);
    glUniform4fv(1, 1, m0a);
    glUniform1f(2, 5.0f);
    glUniform1f(3, 6.0f);
    glUniform4fv(5, 1, m0b);
    glUniform1f(7, 16.0f);
    glUniformMatrix2fv(8, 1, GL_FALSE, m2);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof r, r, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buf);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof r, r);

    CHECK_MSG(r[0] == 1 && r[1] == 2 && r[2] == 3 && r[3] == 4, "u0[0].m0 %g %g %g %g", r[0], r[1], r[2], r[3]);
    CHECK_MSG(r[4] == 5 && r[5] == 6 && r[6] == 16 && r[7] == 19, "members %g %g %g %g", r[4], r[5], r[6], r[7]);
    CHECK_MSG(r[8] == 11 && r[11] == 14, "u0[1].m0 %g %g %g %g", r[8], r[9], r[10], r[11]);

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(p);
}

// More plain uniforms than Metal has buffer slots, all read by one stage
GPU_TEST(program_uniform, more_plain_uniforms_than_buffer_slots)
{
    enum { N = 40 };
    static const char *vs =
        "#version 460 core\n"
        "void main() {\n"
        "    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;\n"
        "    gl_Position = vec4(p, 0.0, 1.0);\n"
        "}\n";
    char fs[8192], log[2048] = "";
    size_t at = 0;
    MGLTestTarget t;
    GLuint p, vao;
    unsigned char c[4] = { 0 };

    at += (size_t)snprintf(fs + at, sizeof fs - at, "#version 460 core\nout vec4 o;\n");
    for (int i = 0; i < N; i++)
        at += (size_t)snprintf(fs + at, sizeof fs - at, "uniform float u%d;\n", i);
    at += (size_t)snprintf(fs + at, sizeof fs - at, "uniform dvec2 d;\nuniform bool b;\nuniform mat3 m;\n");
    at += (size_t)snprintf(fs + at, sizeof fs - at, "void main() {\n    float s = 0.0;\n");
    for (int i = 0; i < N; i++)
        at += (size_t)snprintf(fs + at, sizeof fs - at, "    s += u%d;\n", i);
    at += (size_t)snprintf(fs + at, sizeof fs - at,
                           "    bool ok = s == %d.0 && d == dvec2(1.0lf / 3.0lf, 2.0lf) && b && m[2][1] == 8.0;\n"
                           "    o = ok ? vec4(0, 1, 0, 1) : vec4(1, 0, 0, 1);\n}\n", N * (N + 1) / 2);

    p = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(p != 0, "did not build: %s", log);
    if (!p || !mgl_target_create(&t, 4, 4, GL_RGBA8, 0))
        return;

    glUseProgram(p);
    for (int i = 0; i < N; i++)
    {
        char name[16];

        snprintf(name, sizeof name, "u%d", i);
        glUniform1f(glGetUniformLocation(p, name), (GLfloat)(i + 1));
    }
    glUniform2d(glGetUniformLocation(p, "d"), 1.0 / 3.0, 2.0);
    glUniform1i(glGetUniformLocation(p, "b"), 1);
    {
        const GLfloat m[9] = { 0, 1, 2, 3, 4, 5, 6, 8, 7 };

        glUniformMatrix3fv(glGetUniformLocation(p, "m"), 1, GL_FALSE, m);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    unsigned char *px = mgl_read_rgba8(&t);

    if (px)
    {
        mgl_pixel_at(px, &t, 1, 1, c);
        free(px);
    }
    CHECK_MSG(c[1] == 255 && c[0] == 0, "drew %d %d %d, want green", c[0], c[1], c[2]);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    mgl_target_destroy(&t);
}

// Plain-table uniforms both stages read: the vertex stage copying a changed
// one must not hide the change from the fragment stage's table.
GPU_TEST(program_uniform, a_table_uniform_both_stages_read_updates_both)
{
    enum { N = 17 };
    char vs[4096], fs[4096], log[2048] = "";
    size_t a = 0, b = 0;
    MGLTestTarget t;
    GLuint p, vao;
    GLint loc[N];

    a += (size_t)snprintf(vs + a, sizeof vs - a, "#version 460 core\nout float v;\n");
    b += (size_t)snprintf(fs + b, sizeof fs - b, "#version 460 core\nin float v;\nout vec4 o;\n");
    for (int i = 0; i < N; i++)
    {
        a += (size_t)snprintf(vs + a, sizeof vs - a, "uniform float u%d;\n", i);
        b += (size_t)snprintf(fs + b, sizeof fs - b, "uniform float u%d;\n", i);
    }
    a += (size_t)snprintf(vs + a, sizeof vs - a,
                          "void main() {\n    float s = 0.0;\n");
    b += (size_t)snprintf(fs + b, sizeof fs - b, "void main() {\n    float s = 0.0;\n");
    for (int i = 0; i < N; i++)
    {
        a += (size_t)snprintf(vs + a, sizeof vs - a, "    s += u%d;\n", i);
        b += (size_t)snprintf(fs + b, sizeof fs - b, "    s += u%d;\n", i);
    }
    a += (size_t)snprintf(vs + a, sizeof vs - a,
                          "    v = s;\n"
                          "    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;\n"
                          "    gl_Position = vec4(p, 0.0, 1.0);\n}\n");
    b += (size_t)snprintf(fs + b, sizeof fs - b, "    o = vec4(v / 8.0, s / 8.0, 0.0, 1.0);\n}\n");

    p = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(p != 0, "did not build: %s", log);
    if (!p || !mgl_target_create(&t, 16, 8, GL_RGBA8, 0))
        return;

    glUseProgram(p);
    for (int i = 0; i < N; i++)
    {
        char name[16];

        snprintf(name, sizeof name, "u%d", i);
        loc[i] = glGetUniformLocation(p, name);
        glUniform1f(loc[i], 0.0f);
    }
    glUniform1f(loc[3], 2.0f);

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glEnable(GL_SCISSOR_TEST);

    glScissor(0, 0, 8, 8);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glUniform1f(loc[3], 6.0f);
    glScissor(8, 0, 8, 8);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDisable(GL_SCISSOR_TEST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    unsigned char *px = mgl_read_rgba8(&t);

    if (px)
    {
        unsigned char c[4];

        mgl_pixel_at(px, &t, 4, 4, c);
        CHECK_MSG(abs((int)c[0] - 64) <= 2 && abs((int)c[1] - 64) <= 2, "left: %d %d, want 64 64", c[0], c[1]);
        mgl_pixel_at(px, &t, 12, 4, c);
        CHECK_MSG(abs((int)c[0] - 191) <= 2 && abs((int)c[1] - 191) <= 2, "right: %d %d, want 191 191", c[0], c[1]);
        free(px);
    }

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteProgram(p);
    mgl_target_destroy(&t);
}

// Plain-table uniforms changed one at a time between draws in one pass, then
// after a flush, then after a vertex array switch: each draw sees the values
// as they were when it was made.
GPU_TEST(program_uniform, a_table_uniform_changed_between_draws_is_seen_by_each_draw)
{
    enum { N = 40, AREAS = 6, AW = 8, AH = 8 };
    static const char *vs =
        "#version 460 core\n"
        "void main() {\n"
        "    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;\n"
        "    gl_Position = vec4(p, 0.0, 1.0);\n"
        "}\n";
    char fs[8192], log[2048] = "";
    size_t at = 0;
    MGLTestTarget t;
    GLuint p, vao[2];
    GLint loc[N];

    at += (size_t)snprintf(fs + at, sizeof fs - at, "#version 460 core\nout vec4 o;\n");
    for (int i = 0; i < N; i++)
        at += (size_t)snprintf(fs + at, sizeof fs - at, "uniform float u%d;\n", i);
    at += (size_t)snprintf(fs + at, sizeof fs - at, "void main() {\n    float s = 0.0;\n");
    for (int i = 0; i < N; i++)
        at += (size_t)snprintf(fs + at, sizeof fs - at, "    s += u%d;\n", i);
    at += (size_t)snprintf(fs + at, sizeof fs - at, "    o = vec4(s / 8.0, 0.0, 0.0, 1.0);\n}\n");

    p = mgl_build_program(vs, fs, log, sizeof log);
    CHECK_MSG(p != 0, "did not build: %s", log);
    if (!p || !mgl_target_create(&t, AW * AREAS, AH, GL_RGBA8, 0))
        return;

    glUseProgram(p);
    for (int i = 0; i < N; i++)
    {
        char name[16];

        snprintf(name, sizeof name, "u%d", i);
        loc[i] = glGetUniformLocation(p, name);
        glUniform1f(loc[i], 0.0f);
    }

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glGenVertexArrays(2, vao);
    glBindVertexArray(vao[0]);
    glEnable(GL_SCISSOR_TEST);

    // area k: one more uniform, spread over the table, set to 1
    for (int k = 0; k < AREAS; k++)
    {
        if (k == 4)
            glFlush();
        if (k == 5)
            glBindVertexArray(vao[1]);

        glUniform1f(loc[(k * 7 + 3) % N], 1.0f);
        glScissor(k * AW, 0, AW, AH);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glDisable(GL_SCISSOR_TEST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    unsigned char *px = mgl_read_rgba8(&t);

    if (px)
    {
        for (int k = 0; k < AREAS; k++)
        {
            unsigned char c[4];
            int want = (int)((k + 1) / 8.0f * 255.0f + 0.5f);

            mgl_pixel_at(px, &t, k * AW + AW / 2, AH / 2, c);
            CHECK_MSG(abs((int)c[0] - want) <= 2, "area %d: red %d, want %d", k, c[0], want);
        }
        free(px);
    }

    glUseProgram(0);
    glDeleteVertexArrays(2, vao);
    glDeleteProgram(p);
    mgl_target_destroy(&t);
}

// A count above 1 is only for an array (GL 4.6 7.6.1); past an array's end
// the extra values are ignored
GPU_TEST(program_uniform, count_above_one_needs_an_array)
{
    static const char *vs =
        "#version 460 core\n"
        "uniform dvec2 d;\nuniform float f;\nuniform float a[2];\n"
        "void main() { gl_Position = vec4(float(d.x) + f + a[1]); }\n";
    static const char *fs = "#version 460 core\nout vec4 o;\nvoid main() { o = vec4(1); }\n";
    static const GLdouble dv[4] = { 1, 2, 3, 4 };
    static const GLfloat fv[3] = { 1, 2, 3 };
    char err[1024] = "";
    GLuint p = mgl_build_program(vs, fs, err, sizeof err);

    CHECK_MSG(p != 0, "did not build: %s", err);
    if (!p)
        return;

    glUseProgram(p);
    glUniform2dv(glGetUniformLocation(p, "d"), 2, dv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glUniform1fv(glGetUniformLocation(p, "f"), 2, fv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glUniform1fv(glGetUniformLocation(p, "a"), 3, fv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUniform2dv(glGetUniformLocation(p, "d"), 1, dv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(p);
}

// Reading a uniform as another type converts its value: floats and doubles
// round to the nearest integer, a negative one reads as 0 unsigned, and a
// struct member is read from its struct
GPU_TEST(program_uniform, readback_converts_by_declared_type)
{
    static const char *vs =
        "#version 460 core\n"
        "uniform double d;\nuniform double n;\nuniform int i;\n"
        "uniform struct S { float a; double b; } s;\n"
        "void main() { gl_Position = vec4(float(d + n) + float(i) + s.a + float(s.b)); }\n";
    static const char *fs = "#version 460 core\nout vec4 o;\nvoid main() { o = vec4(1); }\n";
    char err[1024] = "";
    GLuint p = mgl_build_program(vs, fs, err, sizeof err);
    GLint iv = 0;
    GLuint uv = 9;
    GLfloat fv = 0;
    GLdouble dv = 0;

    CHECK_MSG(p != 0, "did not build: %s", err);
    if (!p)
        return;

    glUseProgram(p);
    glUniform1d(glGetUniformLocation(p, "d"), 11.75);
    glUniform1d(glGetUniformLocation(p, "n"), -4.25);
    glUniform1i(glGetUniformLocation(p, "i"), -7);
    glUniform1d(glGetUniformLocation(p, "s.b"), 6.5);

    glGetUniformiv(p, glGetUniformLocation(p, "d"), &iv);
    CHECK_EQ_INT(iv, 12);
    glGetUniformuiv(p, glGetUniformLocation(p, "n"), &uv);
    CHECK_EQ_UINT(uv, 0);
    glGetUniformfv(p, glGetUniformLocation(p, "i"), &fv);
    CHECK_MSG(fv == -7.0f, "int read as float gave %g", fv);
    glGetUniformdv(p, glGetUniformLocation(p, "s.b"), &dv);
    CHECK_MSG(dv == 6.5, "struct member read %g", dv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(p);
}

/* ---------- the location table: relinks, elements, members, other programs ---------- */

static const char *VS_QUAD =
    "#version 430 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";

static GLuint shaderOf(GLenum type, const char *src)
{
    GLuint sh = glCreateShader(type);
    GLint ok = GL_FALSE;
    char log[1024] = "";

    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    glGetShaderInfoLog(sh, sizeof log, NULL, log);
    CHECK_MSG(ok == GL_TRUE, "compile: %s", log);
    return sh;
}

// Draws the full-screen quad with the current program and reads the centre.
static void drawCentre(MGLTestTarget *t, GLuint vao, unsigned char out[4])
{
    unsigned char *px;

    mgl_target_bind(t);
    glViewport(0, 0, t->width, t->height);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    memset(out, 0, 4);
    px = mgl_read_rgba8(t);
    if (px)
        mgl_pixel_at(px, t, t->width / 2, t->height / 2, out);
    free(px);
}

#define PX_NEAR(a, b) (abs((int)(a) - (int)(b)) <= 3)
#define PX_IS(p, r, g, b, a) (PX_NEAR((p)[0], r) && PX_NEAR((p)[1], g) && PX_NEAR((p)[2], b) && PX_NEAR((p)[3], a))

// A relink moves a program's uniforms. A write after it must land on the
// uniform now at that location, not on whatever was there before the link.
GPU_TEST(program_uniform, a_write_after_relink_lands_on_the_new_uniform)
{
    static const char *FS_A =
        "#version 430 core\n"
        "layout(location = 0) uniform vec4 colour;\n"
        "out vec4 o;\n"
        "void main() { o = colour; }\n";
    static const char *FS_B =
        "#version 430 core\n"
        "layout(location = 0) uniform vec4 other;\n"
        "layout(location = 1) uniform float scale[2];\n"
        "layout(location = 3) uniform vec4 colour;\n"
        "out vec4 o;\n"
        "void main() { o = colour * scale[1] + other; }\n";
    MGLTestTarget t;
    GLuint vbo, vao, prog = glCreateProgram();
    GLuint vs = shaderOf(GL_VERTEX_SHADER, VS_QUAD);
    GLuint fa = shaderOf(GL_FRAGMENT_SHADER, FS_A), fb = shaderOf(GL_FRAGMENT_SHADER, FS_B);
    GLint ok = GL_FALSE;
    GLfloat got[4] = { 0 };
    unsigned char p[4];

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) return;
    vao = mgl_fullscreen_quad(&vbo);

    glAttachShader(prog, vs);
    glAttachShader(prog, fa);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_TRUE);
    glUseProgram(prog);
    glUniform4f(0, 1, 0, 0, 1);
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 255, 0, 0, 255), "before the relink %d %d %d %d", p[0], p[1], p[2], p[3]);

    glDetachShader(prog, fa);
    glAttachShader(prog, fb);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_TRUE);
    CHECK_EQ_INT(glGetUniformLocation(prog, "colour"), 3);
    CHECK_EQ_INT(glGetUniformLocation(prog, "scale[1]"), 2);

    glUseProgram(prog);
    glUniform4f(0, 0, 0, 0, 0);
    glUniform1f(2, 1.0f);
    glUniform4f(3, 0, 1, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetUniformfv(prog, 3, got);
    CHECK_MSG(got[0] == 0 && got[1] == 1 && got[3] == 1, "colour %g %g %g %g", got[0], got[1], got[2], got[3]);
    glGetUniformfv(prog, 2, got);
    CHECK_MSG(got[0] == 1, "scale[1] %g", got[0]);
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 0, 255, 0, 255), "after the relink %d %d %d %d", p[0], p[1], p[2], p[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteShader(vs);
    glDeleteShader(fa);
    glDeleteShader(fb);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// Elements of an array and members of a struct each have a location of their
// own; a write to one, or a count running over several, changes only those.
GPU_TEST(program_uniform, array_elements_and_struct_members_by_location)
{
    static const char *FS =
        "#version 430 core\n"
        "struct S { vec4 a; float b; };\n"
        "layout(location = 0) uniform vec4 arr[3];\n"
        "layout(location = 3) uniform S s;\n"
        "out vec4 o;\n"
        "void main() { o = arr[0] + arr[1] + arr[2] + s.a + vec4(s.b); }\n";
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS_QUAD, FS, log, sizeof log), vbo, vao;
    GLint l_arr1, l_arr2, l_sa, l_sb;
    GLfloat got[4] = { 0 };
    MGLTestTarget t;
    unsigned char p[4];

    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) return;
    vao = mgl_fullscreen_quad(&vbo);

    l_arr1 = glGetUniformLocation(prog, "arr[1]");
    l_arr2 = glGetUniformLocation(prog, "arr[2]");
    l_sa = glGetUniformLocation(prog, "s.a");
    l_sb = glGetUniformLocation(prog, "s.b");
    CHECK_EQ_INT(l_arr1, 1);
    CHECK_EQ_INT(l_arr2, 2);
    CHECK(l_sa >= 0 && l_sb >= 0 && l_sa != l_sb);

    glUseProgram(prog);
    glUniform4fv(0, 3, (const GLfloat[12]){ 0.5f, 0, 0, 0,  0, 0, 0, 0,  0, 0, 0, 0 });
    // a count of two from the middle: arr[1] and arr[2], arr[0] untouched
    glUniform4fv(l_arr1, 2, (const GLfloat[8]){ 0, 0.25f, 0, 0.25f,  0, 0.25f, 0, 0.25f });
    glUniform4f(0, 0, 0, 0, 0);
    glUniform4f(l_sa, 0, 0.5f, 0, 0.5f);
    glUniform1f(l_sb, 0.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetUniformfv(prog, 0, got);
    CHECK_MSG(got[0] == 0 && got[1] == 0, "arr[0] %g %g", got[0], got[1]);
    glGetUniformfv(prog, l_arr2, got);
    CHECK_MSG(got[1] == 0.25f && got[3] == 0.25f, "arr[2] %g %g", got[1], got[3]);
    glGetUniformfv(prog, l_sa, got);
    CHECK_MSG(got[1] == 0.5f, "s.a %g", got[1]);

    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 0, 255, 0, 255), "sum %d %d %d %d", p[0], p[1], p[2], p[3]);

    // the member after it, then the element in the middle, on their own
    glUniform1f(l_sb, 0.5f);
    glUniform4f(l_arr2, 0, 0, 0, 0);
    glGetUniformfv(prog, l_sb, got);
    CHECK_MSG(got[0] == 0.5f, "s.b %g", got[0]);
    glGetUniformfv(prog, l_arr1, got);
    CHECK_MSG(got[1] == 0.25f, "arr[1] after arr[2] %g", got[1]);
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 128, 255, 128, 255), "after s.b %d %d %d %d", p[0], p[1], p[2], p[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// glProgramUniform names its program: the current one keeps its own values.
GPU_TEST(program_uniform, program_uniform_on_a_program_not_in_use)
{
    static const char *FS =
        "#version 430 core\n"
        "uniform float pad;\n"
        "uniform vec4 colour;\n"
        "uniform sampler2D tex[2];\n"
        "out vec4 o;\n"
        "void main() { o = colour + vec4(pad) + texture(tex[1], vec2(0.5)) * 0.0; }\n";
    char log[2048] = { 0 };
    GLuint p = mgl_build_program(VS_QUAD, FS, log, sizeof log);
    GLuint q = mgl_build_program(VS_QUAD, FS, log, sizeof log);
    GLuint vbo, vao;
    GLint lp, lq, ltex;
    GLfloat got[4] = { 0 };
    GLint unit = -1;
    MGLTestTarget t;
    unsigned char px[4];

    CHECK_MSG(p != 0 && q != 0, "link: %s", log);
    if (!p || !q || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) return;
    vao = mgl_fullscreen_quad(&vbo);

    lp = glGetUniformLocation(p, "colour");
    lq = glGetUniformLocation(q, "colour");
    ltex = glGetUniformLocation(q, "tex[1]");
    CHECK(lp >= 0 && lq >= 0 && ltex >= 0);

    glUseProgram(p);
    glUniform4f(lp, 1, 0, 0, 1);
    glProgramUniform4f(q, lq, 0, 0, 1, 1);
    glProgramUniform1i(q, ltex, 3);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetUniformfv(p, lp, got);
    CHECK_MSG(got[0] == 1 && got[2] == 0, "current %g %g", got[0], got[2]);
    glGetUniformfv(q, lq, got);
    CHECK_MSG(got[0] == 0 && got[2] == 1, "other %g %g", got[0], got[2]);
    glGetUniformiv(q, ltex, &unit);
    CHECK_EQ_INT(unit, 3);
    glGetUniformiv(p, glGetUniformLocation(p, "tex[1]"), &unit);
    CHECK_EQ_INT(unit, 0);

    drawCentre(&t, vao, px);
    CHECK_MSG(PX_IS(px, 255, 0, 0, 255), "current program %d %d %d", px[0], px[1], px[2]);
    glUseProgram(q);
    drawCentre(&t, vao, px);
    CHECK_MSG(PX_IS(px, 0, 0, 255, 255), "other program %d %d %d", px[0], px[1], px[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // -1 is ignored; a location no uniform could have is an error
    glUniform4f(-1, 1, 1, 1, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glProgramUniform4f(p, -1, 1, 1, 1, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUniform4f(-2, 1, 1, 1, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glProgramUniform4f(p, 1 << 20, 1, 1, 1, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glGetUniformfv(q, lq, got);
    CHECK_MSG(got[0] == 0 && got[2] == 1, "after the bad writes %g %g", got[0], got[2]);

    glUseProgram(0);
    glDeleteProgram(p);
    glDeleteProgram(q);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// gl_DepthRange is written by the driver before each draw; a change between
// two draws of one program reaches the second, and so does changing it back.
GPU_TEST(program_uniform, depth_range_changes_between_draws_of_one_program)
{
    static const char *FS =
        "#version 430 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(gl_DepthRange.near, gl_DepthRange.far, gl_DepthRange.diff, 1.0); }\n";
    char log[2048] = { 0 };
    GLuint prog = mgl_build_program(VS_QUAD, FS, log, sizeof log), vbo, vao;
    MGLTestTarget t;
    unsigned char p[4];

    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) return;
    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);

    glDepthRange(0.0, 1.0);
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 0, 255, 255, 255), "0..1 %d %d %d", p[0], p[1], p[2]);
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 0, 255, 255, 255), "0..1 again %d %d %d", p[0], p[1], p[2]);

    glDepthRange(0.5, 1.0);
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 128, 255, 128, 255), "0.5..1 %d %d %d", p[0], p[1], p[2]);

    glDepthRange(0.0, 1.0);
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 0, 255, 255, 255), "back to 0..1 %d %d %d", p[0], p[1], p[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

/* ---------- a relink starts the uniforms over; a failed one keeps them ---------- */

// GL 4.6 §7.6: a successful link initialises every active default-block
// uniform as GLSL says (its initialiser, else zero; a sampler to its
// layout(binding), else 0), and block bindings start again from
// layout(binding), else 0 (§7.6.3). A failed link leaves the executable and
// its values alone (§7.3).
static const char *FS_RESET =
    "#version 430 core\n"
    "uniform vec4 c;\n"
    "uniform float k = 0.5;\n"
    "uniform sampler2D s;\n"
    "layout(binding = 2) uniform sampler2D s2;\n"
    "layout(std140) uniform Blk { vec4 b; };\n"
    "layout(std140, binding = 4) uniform Blk2 { vec4 b2; };\n"
    "out vec4 o;\n"
    "void main() {\n"
    "    o = c + vec4(0.0, k, 0.0, 0.0) + texture(s, vec2(0.5)) * vec4(0.0, 0.0, 1.0, 0.0) +\n"
    "        0.0 * (texture(s2, vec2(0.5)) + b + b2);\n"
    "}\n";

// a 1x1 texture of one colour on a unit
static GLuint unitTexture(GLuint unit, GLubyte r, GLubyte g, GLubyte b)
{
    GLubyte px[4] = { r, g, b, 255 };
    GLuint tex = 0;

    glActiveTexture(GL_TEXTURE0 + unit);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glActiveTexture(GL_TEXTURE0);
    return tex;
}

// the locations setResetUniforms set through: a link that fails assigns none
// (GL 4.6 7.3.1), so what is checked after one goes through these
static GLint setLoc[4];

static void setResetUniforms(GLuint prog)
{
    static const char *names[4] = { "c", "k", "s", "s2" };

    for (int i = 0; i < 4; i++)
        setLoc[i] = glGetUniformLocation(prog, names[i]);
    glProgramUniform4f(prog, setLoc[0], 1, 0, 0, 1);
    glProgramUniform1f(prog, setLoc[1], 1.0f);
    glProgramUniform1i(prog, setLoc[2], 3);
    glProgramUniform1i(prog, setLoc[3], 5);
    glUniformBlockBinding(prog, glGetUniformBlockIndex(prog, "Blk"), 6);
    glUniformBlockBinding(prog, glGetUniformBlockIndex(prog, "Blk2"), 7);
}

// what setResetUniforms set, still there
static void checkSetUniforms(GLuint prog, const char *when)
{
    GLfloat f[4] = { 0 };
    GLint i = -1;

    glGetUniformfv(prog, setLoc[0], f);
    CHECK_MSG(f[0] == 1 && f[1] == 0 && f[3] == 1, "%s: c reads %g %g %g %g", when, f[0], f[1], f[2], f[3]);
    glGetUniformfv(prog, setLoc[1], f);
    CHECK_MSG(f[0] == 1, "%s: k reads %g", when, f[0]);
    glGetUniformiv(prog, setLoc[2], &i);
    CHECK_MSG(i == 3, "%s: s reads %d", when, i);
    glGetUniformiv(prog, setLoc[3], &i);
    CHECK_MSG(i == 5, "%s: s2 reads %d", when, i);

    // a failed link leaves no active block to ask about (GL 4.6 7.3: "any
    // information about a previous link ... is lost"), so the bindings the
    // kept executable still has cannot be read back
    GLint linked = GL_FALSE;

    glGetProgramiv(prog, GL_LINK_STATUS, &linked);
    if (!linked)
    {
        CHECK_MSG(glGetUniformBlockIndex(prog, "Blk") == GL_INVALID_INDEX, "%s: Blk is still an active block", when);
        CHECK_MSG(glGetUniformBlockIndex(prog, "Blk2") == GL_INVALID_INDEX, "%s: Blk2 is still an active block", when);
        return;
    }
    glGetActiveUniformBlockiv(prog, glGetUniformBlockIndex(prog, "Blk"), GL_UNIFORM_BLOCK_BINDING, &i);
    CHECK_MSG(i == 6, "%s: Blk's binding reads %d", when, i);
    glGetActiveUniformBlockiv(prog, glGetUniformBlockIndex(prog, "Blk2"), GL_UNIFORM_BLOCK_BINDING, &i);
    CHECK_MSG(i == 7, "%s: Blk2's binding reads %d", when, i);
}

// what a link starts them with
static void checkLinkUniforms(GLuint prog, const char *when)
{
    GLfloat f[4] = { -1, -1, -1, -1 };
    GLint i = -1;

    glGetUniformfv(prog, glGetUniformLocation(prog, "c"), f);
    CHECK_MSG(f[0] == 0 && f[1] == 0 && f[2] == 0 && f[3] == 0, "%s: c reads %g %g %g %g", when, f[0], f[1], f[2], f[3]);
    glGetUniformfv(prog, glGetUniformLocation(prog, "k"), f);
    CHECK_MSG(f[0] == 0.5f, "%s: k reads %g, want its initialiser 0.5", when, f[0]);
    glGetUniformiv(prog, glGetUniformLocation(prog, "s"), &i);
    CHECK_MSG(i == 0, "%s: s reads %d", when, i);
    glGetUniformiv(prog, glGetUniformLocation(prog, "s2"), &i);
    CHECK_MSG(i == 2, "%s: s2 reads %d, want its layout binding 2", when, i);
    glGetActiveUniformBlockiv(prog, glGetUniformBlockIndex(prog, "Blk"), GL_UNIFORM_BLOCK_BINDING, &i);
    CHECK_MSG(i == 0, "%s: Blk's binding reads %d", when, i);
    glGetActiveUniformBlockiv(prog, glGetUniformBlockIndex(prog, "Blk2"), GL_UNIFORM_BLOCK_BINDING, &i);
    CHECK_MSG(i == 4, "%s: Blk2's binding reads %d, want its layout binding 4", when, i);
}

GPU_TEST(program_uniform, a_relink_starts_every_uniform_over)
{
    MGLTestTarget t;
    GLuint vbo, vao, prog = glCreateProgram();
    GLuint vs = shaderOf(GL_VERTEX_SHADER, VS_QUAD), fs = shaderOf(GL_FRAGMENT_SHADER, FS_RESET);
    GLuint blue, black;
    GLint ok = GL_FALSE;
    unsigned char p[4];

    // the target's own texture goes on unit 0 first
    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) return;
    vao = mgl_fullscreen_quad(&vbo);
    blue = unitTexture(0, 0, 0, 255);
    black = unitTexture(3, 0, 0, 0);
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_TRUE);
    checkLinkUniforms(prog, "first link");

    glUseProgram(prog);
    setResetUniforms(prog);
    checkSetUniforms(prog, "set");
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 255, 255, 0, 255), "before the relink %d %d %d %d", p[0], p[1], p[2], p[3]);

    // relinked while in use, with nothing changed
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_TRUE);
    checkLinkUniforms(prog, "relink");
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 0, 128, 255, 0), "after the relink %d %d %d %d, want 0 128 255 0", p[0], p[1], p[2], p[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glDeleteProgram(prog);
    glDeleteTextures(1, &blue);
    glDeleteTextures(1, &black);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(program_uniform, a_failed_relink_keeps_the_program_and_its_values)
{
    static const char *FS_BAD = "#version 430 core\nout vec4 o;\nvoid main() { o = nothing; }\n";
    MGLTestTarget t;
    GLuint vbo, vao, prog = glCreateProgram();
    GLuint vs = shaderOf(GL_VERTEX_SHADER, VS_QUAD), fs = shaderOf(GL_FRAGMENT_SHADER, FS_RESET);
    GLuint bad = glCreateShader(GL_FRAGMENT_SHADER);
    GLuint blue, black;
    GLint ok = GL_FALSE;
    unsigned char p[4];

    // the target's own texture goes on unit 0 first
    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) return;
    vao = mgl_fullscreen_quad(&vbo);
    blue = unitTexture(0, 0, 0, 255);
    black = unitTexture(3, 0, 0, 0);
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glUseProgram(prog);
    setResetUniforms(prog);

    glShaderSource(bad, 1, &FS_BAD, NULL);
    glCompileShader(bad);
    glDetachShader(prog, fs);
    glAttachShader(prog, bad);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_FALSE);
    mgl_drain_errors();

    checkSetUniforms(prog, "failed relink");
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 255, 255, 0, 255), "after the failed relink %d %d %d %d", p[0], p[1], p[2], p[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // no location is handed out for it now (7.3.1)
    CHECK_EQ_INT(glGetUniformLocation(prog, "c"), -1);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);

    // and a value set after it, through the location from before, still
    // reaches the old executable
    glUniform4f(setLoc[0], 0, 0, 0, 1);
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 0, 255, 0, 255), "set after the failed relink %d %d %d %d", p[0], p[1], p[2], p[3]);

    glUseProgram(0);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glDeleteShader(bad);
    glDeleteProgram(prog);
    glDeleteTextures(1, &blue);
    glDeleteTextures(1, &black);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A relink that glslang accepts but the library refuses later on -- a
// feedback varying no stage writes, a lone tessellation control stage, a
// compute stage beside the others, two stages giving one uniform location,
// two stages redeclaring gl_PerVertex differently -- still leaves the program in use drawing with
// its old executable and its old values (§7.3).
enum { LATE_XFB_NAME, LATE_LONE_TCS, LATE_COMPUTE, LATE_LOCATION, LATE_INTERFACE, LATE_KINDS };
static const char *const LATE_NAME[LATE_KINDS] = {
    "a feedback varying no stage writes", "a lone tessellation control stage",
    "a compute stage beside the others", "one uniform location in two stages",
    "two stages redeclaring gl_PerVertex differently",
};

static void lateRelinkFailure(int kind)
{
    static const char *TCS =
        "#version 430 core\n"
        "layout(vertices = 3) out;\n"
        "void main() { gl_TessLevelOuter[0] = 1.0; gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position; }\n";
    static const char *CS =
        "#version 430 core\nlayout(local_size_x = 1) in;\nvoid main() {}\n";
    static const char *VS_LOC =
        "#version 430 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "layout(location = 9) uniform vec4 vloc;\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0) + 0.0 * vloc; }\n";
    static const char *FS_LOC =
        "#version 430 core\n"
        "layout(location = 9) uniform vec4 floc;\n"
        "out vec4 o;\n"
        "void main() { o = floc; }\n";
    static const char *VS_PV =
        "#version 430 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "out gl_PerVertex { vec4 gl_Position; };\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *GS_PV =
        "#version 430 core\n"
        "layout(triangles) in;\n"
        "layout(triangle_strip, max_vertices = 3) out;\n"
        "in gl_PerVertex { vec4 gl_Position; float gl_PointSize; } gl_in[];\n"
        "void main() { for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); } EndPrimitive(); }\n";
    static const char *misspelt[] = { "misspelt" };
    MGLTestTarget t;
    GLuint vbo, vao, prog = glCreateProgram();
    GLuint vs = shaderOf(GL_VERTEX_SHADER, VS_QUAD), fs = shaderOf(GL_FRAGMENT_SHADER, FS_RESET);
    GLuint extra[2] = { 0, 0 };
    GLuint blue, black;
    GLint ok = GL_FALSE;
    unsigned char p[4];
    char when[128];

    snprintf(when, sizeof when, "after a relink refused for %s", LATE_NAME[kind]);
    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) return;
    vao = mgl_fullscreen_quad(&vbo);
    blue = unitTexture(0, 0, 0, 255);
    black = unitTexture(3, 0, 0, 0);
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glUseProgram(prog);
    setResetUniforms(prog);
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 255, 255, 0, 255), "%s: before it %d %d %d %d", LATE_NAME[kind], p[0], p[1], p[2], p[3]);

    switch (kind)
    {
        case LATE_XFB_NAME:
            glTransformFeedbackVaryings(prog, 1, misspelt, GL_INTERLEAVED_ATTRIBS);
            break;
        case LATE_LONE_TCS:
            extra[0] = shaderOf(GL_TESS_CONTROL_SHADER, TCS);
            glAttachShader(prog, extra[0]);
            break;
        case LATE_COMPUTE:
            extra[0] = shaderOf(GL_COMPUTE_SHADER, CS);
            glAttachShader(prog, extra[0]);
            break;
        case LATE_LOCATION:
            extra[0] = shaderOf(GL_VERTEX_SHADER, VS_LOC);
            extra[1] = shaderOf(GL_FRAGMENT_SHADER, FS_LOC);
            glDetachShader(prog, vs);
            glDetachShader(prog, fs);
            glAttachShader(prog, extra[0]);
            glAttachShader(prog, extra[1]);
            break;
        case LATE_INTERFACE:
            extra[0] = shaderOf(GL_VERTEX_SHADER, VS_PV);
            extra[1] = shaderOf(GL_GEOMETRY_SHADER, GS_PV);
            glDetachShader(prog, vs);
            glAttachShader(prog, extra[0]);
            glAttachShader(prog, extra[1]);
            break;
    }
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_MSG(ok == GL_FALSE, "%s: the relink was accepted", LATE_NAME[kind]);
    mgl_drain_errors();

    checkSetUniforms(prog, when);
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 255, 255, 0, 255), "%s: drew %d %d %d %d", when, p[0], p[1], p[2], p[3]);
    mgl_drain_errors();

    glUseProgram(0);
    glDeleteShader(vs);
    glDeleteShader(fs);
    for (int i = 0; i < 2; i++)
        if (extra[i])
            glDeleteShader(extra[i]);
    glDeleteProgram(prog);
    glDeleteTextures(1, &blue);
    glDeleteTextures(1, &black);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(program_uniform, a_relink_refused_after_glslang_accepted_it_keeps_the_program_and_its_values)
{
    for (int kind = 0; kind < LATE_KINDS; kind++)
        lateRelinkFailure(kind);
}

GPU_TEST(program_uniform, a_relinked_separable_program_starts_over_in_its_pipeline)
{
    MGLTestTarget t;
    GLuint vbo, vao, pipe = 0;
    GLuint vsp = glCreateProgram(), fsp = glCreateProgram();
    GLuint vs = shaderOf(GL_VERTEX_SHADER, VS_QUAD), fs = shaderOf(GL_FRAGMENT_SHADER, FS_RESET);
    GLuint blue, black;
    GLint ok = GL_FALSE;
    unsigned char p[4];

    // the target's own texture goes on unit 0 first
    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) return;
    vao = mgl_fullscreen_quad(&vbo);
    blue = unitTexture(0, 0, 0, 255);
    black = unitTexture(3, 0, 0, 0);
    glProgramParameteri(vsp, GL_PROGRAM_SEPARABLE, GL_TRUE);
    glProgramParameteri(fsp, GL_PROGRAM_SEPARABLE, GL_TRUE);
    glAttachShader(vsp, vs);
    glAttachShader(fsp, fs);
    glLinkProgram(vsp);
    glLinkProgram(fsp);
    glGetProgramiv(fsp, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_TRUE);
    glGenProgramPipelines(1, &pipe);
    glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, vsp);
    glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, fsp);
    glBindProgramPipeline(pipe);

    setResetUniforms(fsp);
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 255, 255, 0, 255), "before the relink %d %d %d %d", p[0], p[1], p[2], p[3]);

    glLinkProgram(fsp);
    glGetProgramiv(fsp, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_TRUE);
    checkLinkUniforms(fsp, "separable relink");
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 0, 128, 255, 0), "after the relink %d %d %d %d, want 0 128 255 0", p[0], p[1], p[2], p[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindProgramPipeline(0);
    glDeleteProgramPipelines(1, &pipe);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glDeleteProgram(vsp);
    glDeleteProgram(fsp);
    glDeleteTextures(1, &blue);
    glDeleteTextures(1, &black);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// GL 4.6 7.3 after a failed relink: a program in use keeps its executable and
// values -- in use as the current program, or as a stage of any program
// pipeline object, bound or not -- but cannot be made current again
// (UseProgram, UseProgramStages) until it links; BindProgramPipeline still
// brings back a pipeline that holds it. Queries see no trace of the old link.
static const char *FS_COL =
    "#version 430 core\nuniform vec4 col;\nout vec4 o;\nvoid main() { o = col; }\n";
static const char *CS_EMPTY = "#version 430 core\nlayout(local_size_x = 1) in;\nvoid main() {}\n";

GPU_TEST(program_uniform, a_failed_relink_of_a_program_in_an_unbound_pipeline_keeps_it_there)
{
    MGLTestTarget t;
    GLuint vbo, vao, pipe = 0;
    GLuint vp = glCreateProgram(), fp = glCreateProgram();
    GLuint vs = shaderOf(GL_VERTEX_SHADER, VS_QUAD), fs = shaderOf(GL_FRAGMENT_SHADER, FS_COL),
           cs = shaderOf(GL_COMPUTE_SHADER, CS_EMPTY);
    GLint ok = GL_TRUE;
    unsigned char p[4];

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) return;
    vao = mgl_fullscreen_quad(&vbo);
    glProgramParameteri(vp, GL_PROGRAM_SEPARABLE, GL_TRUE);
    glProgramParameteri(fp, GL_PROGRAM_SEPARABLE, GL_TRUE);
    glAttachShader(vp, vs);
    glLinkProgram(vp);
    glAttachShader(fp, fs);
    glLinkProgram(fp);
    glProgramUniform4f(fp, glGetUniformLocation(fp, "col"), 0, 1, 0, 1);
    glGenProgramPipelines(1, &pipe);
    glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, vp);
    glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, fp);

    // compute beside a fragment stage: the link fails only after glslang
    glAttachShader(fp, cs);
    glLinkProgram(fp);
    glGetProgramiv(fp, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_FALSE);
    mgl_drain_errors();

    glBindProgramPipeline(pipe);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 0, 255, 0, 255), "the unbound pipeline lost its fragment program: %d %d %d %d",
              p[0], p[1], p[2], p[3]);

    // and it cannot be put in a pipeline again until it links
    glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, fp);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 0, 255, 0, 255), "the refused glUseProgramStages changed the pipeline: %d %d %d %d",
              p[0], p[1], p[2], p[3]);

    glBindProgramPipeline(0);
    mgl_drain_errors();
    glDeleteProgramPipelines(1, &pipe);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glDeleteShader(cs);
    glDeleteProgram(vp);
    glDeleteProgram(fp);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

GPU_TEST(program_uniform, a_program_whose_last_link_failed_cannot_be_made_current)
{
    static const char *misspelt[] = { "misspelt" };
    GLuint vs = shaderOf(GL_VERTEX_SHADER, VS_QUAD), fs = shaderOf(GL_FRAGMENT_SHADER, FS_COL);

    // not in use: the late failure tears it down, and it cannot be used
    // in use: it keeps drawing, but once put down cannot be taken up again
    for (int in_use = 0; in_use < 2; in_use++)
    {
        GLuint prog = glCreateProgram();
        GLint ok = GL_TRUE;

        glAttachShader(prog, vs);
        glAttachShader(prog, fs);
        glLinkProgram(prog);
        if (in_use)
            glUseProgram(prog);
        glTransformFeedbackVaryings(prog, 1, misspelt, GL_INTERLEAVED_ATTRIBS);
        glLinkProgram(prog);
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        CHECK_EQ_INT(ok, GL_FALSE);
        mgl_drain_errors();

        glUseProgram(0);
        glUseProgram(prog);
        CHECK_MSG(glGetError() == GL_INVALID_OPERATION, "glUseProgram took a program whose last link failed (%s)",
                  in_use ? "in use at the relink" : "not in use");

        glUseProgram(0);
        mgl_drain_errors();
        glDeleteProgram(prog);
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
}

GPU_TEST(program_uniform, a_failed_relink_in_use_leaves_nothing_of_the_old_link_to_query)
{
    static const char *misspelt[] = { "misspelt" };
    MGLTestTarget t;
    GLuint vbo, vao, prog = glCreateProgram();
    GLuint vs = shaderOf(GL_VERTEX_SHADER, VS_QUAD), fs = shaderOf(GL_FRAGMENT_SHADER, FS_COL);
    GLint n = -1, ok = GL_TRUE;
    GLsizei len;
    GLint size;
    GLenum type;
    char name[64];
    unsigned char p[4];

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) return;
    vao = mgl_fullscreen_quad(&vbo);
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glUseProgram(prog);
    glUniform4f(glGetUniformLocation(prog, "col"), 0, 0, 1, 1);
    glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &n);
    CHECK_EQ_INT(n, 1);

    glTransformFeedbackVaryings(prog, 1, misspelt, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_FALSE);
    mgl_drain_errors();

    static const GLenum counts[] = { GL_ACTIVE_UNIFORMS, GL_ACTIVE_UNIFORM_MAX_LENGTH, GL_ACTIVE_ATTRIBUTES,
                                     GL_ACTIVE_ATTRIBUTE_MAX_LENGTH, GL_ACTIVE_UNIFORM_BLOCKS };
    for (size_t i = 0; i < sizeof counts / sizeof counts[0]; i++)
    {
        n = -1;
        glGetProgramiv(prog, counts[i], &n);
        CHECK_MSG(n == 0, "glGetProgramiv(0x%x) after the failed relink reports %d of the old link", counts[i], n);
    }
    glGetActiveUniform(prog, 0, sizeof name, &len, &size, &type, name);
    CHECK_MSG(glGetError() == GL_INVALID_VALUE, "glGetActiveUniform(0) still named a uniform of the old link");

    // no locations either (7.3.1): each location command refuses. A
    // subroutine index is a resource index (7.10), which raises no error for
    // a failed link: it is simply not found
    mgl_drain_errors();
    {
        GLint r[8];
        static const char *what[8] = {
            "glGetUniformLocation", "glGetProgramResourceLocation", "glGetProgramResourceLocationIndex",
            "glGetAttribLocation", "glGetFragDataLocation", "glGetFragDataIndex",
            "glGetSubroutineUniformLocation", "glGetSubroutineIndex",
        };
        GLenum e[8];

        r[0] = glGetUniformLocation(prog, "col");                              e[0] = glGetError();
        r[1] = glGetProgramResourceLocation(prog, GL_UNIFORM, "col");          e[1] = glGetError();
        r[2] = glGetProgramResourceLocationIndex(prog, GL_PROGRAM_OUTPUT, "o"); e[2] = glGetError();
        r[3] = glGetAttribLocation(prog, "pos");                               e[3] = glGetError();
        r[4] = glGetFragDataLocation(prog, "o");                               e[4] = glGetError();
        r[5] = glGetFragDataIndex(prog, "o");                                  e[5] = glGetError();
        r[6] = glGetSubroutineUniformLocation(prog, GL_FRAGMENT_SHADER, "x");  e[6] = glGetError();
        r[7] = (GLint)glGetSubroutineIndex(prog, GL_FRAGMENT_SHADER, "x");     e[7] = glGetError();
        for (int i = 0; i < 8; i++)
        {
            GLint none = i == 7 ? (GLint)GL_INVALID_INDEX : -1;
            GLenum want = i == 7 ? GL_NO_ERROR : GL_INVALID_OPERATION;

            CHECK_MSG(e[i] == want && r[i] == none, "%s after the failed relink gave %d, error 0x%x; want %d, 0x%x",
                      what[i], r[i], e[i], none, want);
        }
    }
    n = -1;
    glGetProgramInterfaceiv(prog, GL_UNIFORM, GL_ACTIVE_RESOURCES, &n);
    CHECK_MSG(n == 0, "GL_UNIFORM's active resources after the failed relink: %d", n);
    n = -1;
    glGetProgramInterfaceiv(prog, GL_PROGRAM_INPUT, GL_ACTIVE_RESOURCES, &n);
    CHECK_MSG(n == 0, "GL_PROGRAM_INPUT's active resources after the failed relink: %d", n);
    mgl_drain_errors();

    // the executable in use still draws, with its value
    drawCentre(&t, vao, p);
    CHECK_MSG(PX_IS(p, 0, 0, 255, 255), "the program in use stopped drawing its value: %d %d %d %d",
              p[0], p[1], p[2], p[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A subroutine of a program whose last link failed is not found, by either
// query, and neither raises an error (GL 4.6 7.10: GetSubroutineIndex is
// GetProgramResourceIndex, which lists no error for it; 7.3.1)
GPU_TEST(program_uniform, a_failed_link_finds_no_subroutine_and_raises_no_error)
{
    static const char *vs =
        "#version 430 core\nlayout(location = 0) in vec2 pos;\nvoid main() { gl_Position = vec4(pos, 0, 1); }\n";
    static const char *fs =
        "#version 430 core\nsubroutine vec4 Col();\nsubroutine(Col) vec4 red() { return vec4(1,0,0,1); }\n"
        "subroutine uniform Col col;\nout vec4 o;\nvoid main() { o = col(); }\n";
    static const char *cs = "#version 430 core\nlayout(local_size_x = 1) in;\nvoid main() {}\n";
    GLuint p = glCreateProgram(), v = shaderOf(GL_VERTEX_SHADER, vs), f = shaderOf(GL_FRAGMENT_SHADER, fs);
    GLuint c = shaderOf(GL_COMPUTE_SHADER, cs), idx;
    GLint st = GL_TRUE;

    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    CHECK_EQ_UINT(glGetSubroutineIndex(p, GL_FRAGMENT_SHADER, "red"), 0);

    glAttachShader(p, c);
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &st);
    CHECK_EQ_INT(st, GL_FALSE);
    mgl_drain_errors();

    idx = glGetSubroutineIndex(p, GL_FRAGMENT_SHADER, "red");
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    CHECK_EQ_UINT(idx, GL_INVALID_INDEX);
    idx = glGetProgramResourceIndex(p, GL_FRAGMENT_SUBROUTINE, "red");
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    CHECK_EQ_UINT(idx, GL_INVALID_INDEX);

    glDeleteProgram(p);
    glDeleteShader(v);
    glDeleteShader(f);
    glDeleteShader(c);
}

// GL 4.6 7.3: a link fails when an attached shader object is not compiled
// successfully. A program linked once kept its stages' trees, and a shader
// put in a stage's place with source but no compile linked the old stage
// instead: the program was in use or not, the shader replaced the stage's
// first one or was a second of the same stage.
GPU_TEST(program_uniform, a_relink_with_a_shader_never_compiled_fails)
{
    static const char *vs =
        "#version 430 core\nlayout(location = 0) in vec2 pos;\nvoid main() { gl_Position = vec4(pos, 0, 1); }\n";
    static const char *fs = "#version 430 core\nout vec4 o;\nvoid main() { o = vec4(0, 1, 0, 1); }\n";
    static const char *fs2 = "#version 430 core\nout vec4 o;\nvoid main() { o = vec4(1, 0, 0, 1); }\n";
    static const char *helper = "#version 430 core\nvec4 colour() { return vec4(0, 0, 1, 1); }\n";

    for (int how = 0; how < 3; how++)
    {
        GLuint p = glCreateProgram(), v = shaderOf(GL_VERTEX_SHADER, vs), f = shaderOf(GL_FRAGMENT_SHADER, fs);
        GLuint raw = glCreateShader(GL_FRAGMENT_SHADER);
        GLint st = GL_FALSE;

        glShaderSource(raw, 1, how == 2 ? &helper : &fs2, NULL);
        glAttachShader(p, v);
        glAttachShader(p, f);
        glLinkProgram(p);
        glGetProgramiv(p, GL_LINK_STATUS, &st);
        CHECK_EQ_INT(st, GL_TRUE);

        if (how == 1)
            glUseProgram(p);
        if (how < 2)
            glDetachShader(p, f);
        glAttachShader(p, raw);
        glLinkProgram(p);
        glGetProgramiv(p, GL_LINK_STATUS, &st);
        CHECK_MSG(st == GL_FALSE, "%s: linked a shader never compiled",
                  how == 0 ? "replaced" : how == 1 ? "replaced in use" : "a second unit");
        mgl_drain_errors();

        glUseProgram(0);
        glDeleteProgram(p);
        glDeleteShader(v);
        glDeleteShader(f);
        glDeleteShader(raw);
    }
}

// GL 4.6 7.3: a relink takes the shaders attached now. With a stage's shader
// detached and nothing in its place, nothing of that stage is left: its
// uniform and its output are gone.
GPU_TEST(program_uniform, a_relink_after_a_stage_is_detached_drops_the_stage)
{
    static const char *vs =
        "#version 430 core\nlayout(location = 0) in vec2 pos;\nvoid main() { gl_Position = vec4(pos, 0, 1); }\n";
    static const char *fs =
        "#version 430 core\nuniform vec4 tint;\nout vec4 o;\nvoid main() { o = tint; }\n";
    GLuint p = glCreateProgram(), v = shaderOf(GL_VERTEX_SHADER, vs), f = shaderOf(GL_FRAGMENT_SHADER, fs);
    GLint st = GL_FALSE, n = -1;

    glAttachShader(p, v);
    glAttachShader(p, f);
    glLinkProgram(p);
    CHECK(glGetUniformLocation(p, "tint") >= 0);

    glDetachShader(p, f);
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &st);
    CHECK_EQ_INT(st, GL_TRUE);
    CHECK_EQ_INT(glGetUniformLocation(p, "tint"), -1);
    glGetProgramiv(p, GL_ACTIVE_UNIFORMS, &n);
    CHECK_EQ_INT(n, 0);
    CHECK_EQ_UINT(glGetProgramResourceIndex(p, GL_PROGRAM_OUTPUT, "o"), GL_INVALID_INDEX);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteShader(v);
    glDeleteShader(f);
}

// A failed relink of a program that is a stage of a pipeline leaves the
// pipeline its executable "and associated state" (GL 4.6 7.3): a pipeline
// first drawn after it, which MGL draws with one program merged from the
// stages, still has the uniform-block and storage-block bindings and the
// uniform values set before
GPU_TEST(program_uniform, a_pipeline_first_drawn_after_a_failed_relink_keeps_the_stage_state)
{
    static const char *vs =
        "#version 430 core\nlayout(location = 0) in vec2 pos;\n"
        "out gl_PerVertex { vec4 gl_Position; };\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 430 core\n"
        "layout(std140) uniform C { vec4 col; };\n"
        "layout(std430) buffer S { vec4 add; };\n"
        "uniform float k;\n"
        "out vec4 o;\n"
        "void main() { o = col * k + add; }\n";
    static const char *cs = "#version 430 core\nlayout(local_size_x = 1) in;\nvoid main() {}\n";
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 }, blue[4] = { 0, 0, 1, 0 },
                       none[4] = { 0, 0, 0, 0 };
    MGLTestTarget t;
    GLuint vbo, vao, pipe, buf[4], vp, fp, v, f, c;
    unsigned char px[4];
    GLint ok = GL_TRUE;

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) SKIP("no target");
    vao = mgl_fullscreen_quad(&vbo);
    vp = glCreateProgram();
    fp = glCreateProgram();
    v = shaderOf(GL_VERTEX_SHADER, vs);
    f = shaderOf(GL_FRAGMENT_SHADER, fs);
    c = shaderOf(GL_COMPUTE_SHADER, cs);
    glProgramParameteri(vp, GL_PROGRAM_SEPARABLE, GL_TRUE);
    glProgramParameteri(fp, GL_PROGRAM_SEPARABLE, GL_TRUE);
    glAttachShader(vp, v);
    glLinkProgram(vp);
    glAttachShader(fp, f);
    glLinkProgram(fp);
    glUniformBlockBinding(fp, glGetUniformBlockIndex(fp, "C"), 3);
    glShaderStorageBlockBinding(fp, glGetProgramResourceIndex(fp, GL_SHADER_STORAGE_BLOCK, "S"), 2);
    glProgramUniform1f(fp, glGetUniformLocation(fp, "k"), 1.0f);

    // what the declared bindings, 0, would read is wrong: red, and blue added
    glGenBuffers(4, buf);
    glBindBuffer(GL_UNIFORM_BUFFER, buf[0]);
    glBufferData(GL_UNIFORM_BUFFER, 16, red, GL_STATIC_DRAW);
    glBindBuffer(GL_UNIFORM_BUFFER, buf[1]);
    glBufferData(GL_UNIFORM_BUFFER, 16, green, GL_STATIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[2]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 16, blue, GL_STATIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[3]);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 16, none, GL_STATIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, buf[0]);
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, buf[1]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf[2]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, buf[3]);
    glGenProgramPipelines(1, &pipe);
    glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, vp);
    glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, fp);

    // fails late: a compute shader with graphics stages
    glAttachShader(fp, c);
    glLinkProgram(fp);
    glGetProgramiv(fp, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_FALSE);
    mgl_drain_errors();

    glBindProgramPipeline(pipe);
    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    {
        unsigned char *rgba = mgl_read_rgba8(&t);

        memset(px, 0, sizeof px);
        if (rgba)
            mgl_pixel_at(rgba, &t, 4, 4, px);
        free(rgba);
    }
    CHECK_MSG(PX_IS(px, 0, 255, 0, 255), "drew %d,%d,%d,%d, want green: block bindings 3 and 2 and k = 1", px[0],
              px[1], px[2], px[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindProgramPipeline(0);
    glDeleteProgramPipelines(1, &pipe);
    glDeleteProgram(vp);
    glDeleteProgram(fp);
    glDeleteShader(v);
    glDeleteShader(f);
    glDeleteShader(c);
    glDeleteBuffers(4, buf);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

// A program in use links once when it relinks: one that would fail is tried
// on a copy, and the copy's link, when it succeeds, is the program's (GL 4.6
// 7.3 keeps the old executable only for a link that fails)
GPU_TEST(program_uniform, a_program_in_use_that_relinks_builds_its_executable_once)
{
    static const char *vs =
        "#version 430 core\nlayout(location = 0) in vec2 pos;\n"
        "out gl_PerVertex { vec4 gl_Position; };\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 430 core\nuniform vec4 col;\nout vec4 o;\nvoid main() { o = col; }\n";
    MGLTestTarget t;
    GLuint vbo, vao, pipe, vp, fp, v, f, before, after;
    GLint ok = GL_FALSE;
    unsigned char px[4];

    if (!mgl_target_create(&t, 8, 8, GL_RGBA8, 0)) SKIP("no target");
    vao = mgl_fullscreen_quad(&vbo);
    vp = glCreateProgram();
    fp = glCreateProgram();
    v = shaderOf(GL_VERTEX_SHADER, vs);
    f = shaderOf(GL_FRAGMENT_SHADER, fs);
    glProgramParameteri(vp, GL_PROGRAM_SEPARABLE, GL_TRUE);
    glProgramParameteri(fp, GL_PROGRAM_SEPARABLE, GL_TRUE);
    glAttachShader(vp, v);
    glLinkProgram(vp);
    glAttachShader(fp, f);
    glLinkProgram(fp);
    glGenProgramPipelines(1, &pipe);
    glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, vp);
    glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, fp);

    MGLget(NULL, MGL_STAT_PROGRAM_REBUILDS, &before);
    glLinkProgram(fp);
    MGLget(NULL, MGL_STAT_PROGRAM_REBUILDS, &after);
    glGetProgramiv(fp, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_TRUE);
    CHECK_MSG(after - before == 1, "the relink built %u executables, want 1", after - before);

    // and what it built is the program's: its uniform, drawn through the pipeline
    glProgramUniform4f(fp, glGetUniformLocation(fp, "col"), 0, 1, 0, 1);
    glBindProgramPipeline(pipe);
    mgl_target_bind(&t);
    glViewport(0, 0, 8, 8);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    {
        unsigned char *rgba = mgl_read_rgba8(&t);

        memset(px, 0, sizeof px);
        if (rgba)
            mgl_pixel_at(rgba, &t, 4, 4, px);
        free(rgba);
    }
    CHECK_MSG(PX_IS(px, 0, 255, 0, 255), "drew %d,%d,%d,%d, want green", px[0], px[1], px[2], px[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindProgramPipeline(0);
    glDeleteProgramPipelines(1, &pipe);
    glDeleteProgram(vp);
    glDeleteProgram(fp);
    glDeleteShader(v);
    glDeleteShader(f);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
}

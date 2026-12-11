/*
 * test_vertex_attrib_int.c
 * MGL
 *
 * Integer (I*), double (L*) and packed (P*) generic vertex attribute
 * current-value entry points, plus IPointer and LPointer array state.
 *
 * Covers all 33 entry points listed in the brief.
 */

#include <stdlib.h>
#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"
#include <string.h>

/* ---------- integer current value (glVertexAttribI*) ---------- */

GPU_TEST(vertex_attrib_int, integer_set_and_readback)
{
    GLint iv[4] = { 0 };

    glVertexAttribI4i(2, -100, 200, -300, 400);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetVertexAttribIiv(2, GL_CURRENT_VERTEX_ATTRIB, iv);
    CHECK_EQ_INT(iv[0], -100);
    CHECK_EQ_INT(iv[1], 200);
    CHECK_EQ_INT(iv[2], -300);
    CHECK_EQ_INT(iv[3], 400);

    // I1i sets first component; others become (0,0,1)
    glVertexAttribI1i(3, 42);
    glGetVertexAttribIiv(3, GL_CURRENT_VERTEX_ATTRIB, iv);
    CHECK_EQ_INT(iv[0], 42);
    CHECK_EQ_INT(iv[1], 0);
    CHECK_EQ_INT(iv[2], 0);
    CHECK_EQ_INT(iv[3], 1);

    glVertexAttribI2i(4, 10, 20);
    glGetVertexAttribIiv(4, GL_CURRENT_VERTEX_ATTRIB, iv);
    CHECK_EQ_INT(iv[0], 10);
    CHECK_EQ_INT(iv[1], 20);
    CHECK_EQ_INT(iv[2], 0);
    CHECK_EQ_INT(iv[3], 1);

    glVertexAttribI3i(5, 1, 2, 3);
    glGetVertexAttribIiv(5, GL_CURRENT_VERTEX_ATTRIB, iv);
    CHECK_EQ_INT(iv[0], 1);
    CHECK_EQ_INT(iv[1], 2);
    CHECK_EQ_INT(iv[2], 3);
    CHECK_EQ_INT(iv[3], 1);
}

GPU_TEST(vertex_attrib_int, unsigned_set_and_readback)
{
    GLuint uv[4] = { 0 };

    glVertexAttribI4ui(2, 100u, 200u, 300u, 400u);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetVertexAttribIuiv(2, GL_CURRENT_VERTEX_ATTRIB, uv);
    CHECK_EQ_UINT(uv[0], 100u);
    CHECK_EQ_UINT(uv[1], 200u);
    CHECK_EQ_UINT(uv[2], 300u);
    CHECK_EQ_UINT(uv[3], 400u);

    glVertexAttribI1ui(3, 99u);
    glGetVertexAttribIuiv(3, GL_CURRENT_VERTEX_ATTRIB, uv);
    CHECK_EQ_UINT(uv[0], 99u);
    CHECK_EQ_UINT(uv[1], 0u);
    CHECK_EQ_UINT(uv[2], 0u);
    CHECK_EQ_UINT(uv[3], 1u);

    glVertexAttribI2ui(4, 11u, 22u);
    glGetVertexAttribIuiv(4, GL_CURRENT_VERTEX_ATTRIB, uv);
    CHECK_EQ_UINT(uv[0], 11u);
    CHECK_EQ_UINT(uv[1], 22u);
    CHECK_EQ_UINT(uv[2], 0u);
    CHECK_EQ_UINT(uv[3], 1u);

    glVertexAttribI3ui(5, 7u, 8u, 9u);
    glGetVertexAttribIuiv(5, GL_CURRENT_VERTEX_ATTRIB, uv);
    CHECK_EQ_UINT(uv[0], 7u);
    CHECK_EQ_UINT(uv[1], 8u);
    CHECK_EQ_UINT(uv[2], 9u);
    CHECK_EQ_UINT(uv[3], 1u);
}

GPU_TEST(vertex_attrib_int, integer_vector_forms)
{
    GLint iv[4] = { 0 };
    GLuint uv[4] = { 0 };

    {
        const GLint vals[2] = { -7, 14 };
        glVertexAttribI2iv(3, vals);
        glGetVertexAttribIiv(3, GL_CURRENT_VERTEX_ATTRIB, iv);
        CHECK_EQ_INT(iv[0], -7);
        CHECK_EQ_INT(iv[1], 14);
        CHECK_EQ_INT(iv[2], 0);
        CHECK_EQ_INT(iv[3], 1);
    }

    {
        const GLint vals[3] = { 5, 6, 7 };
        glVertexAttribI3iv(4, vals);
        glGetVertexAttribIiv(4, GL_CURRENT_VERTEX_ATTRIB, iv);
        CHECK_EQ_INT(iv[0], 5);
        CHECK_EQ_INT(iv[1], 6);
        CHECK_EQ_INT(iv[2], 7);
        CHECK_EQ_INT(iv[3], 1);
    }

    {
        const GLint vals[4] = { -1, -2, -3, -4 };
        glVertexAttribI4iv(5, vals);
        glGetVertexAttribIiv(5, GL_CURRENT_VERTEX_ATTRIB, iv);
        CHECK_EQ_INT(iv[0], -1);
        CHECK_EQ_INT(iv[1], -2);
        CHECK_EQ_INT(iv[2], -3);
        CHECK_EQ_INT(iv[3], -4);
    }

    {
        const GLuint vals[1] = { 42u };
        glVertexAttribI1uiv(6, vals);
        glGetVertexAttribIuiv(6, GL_CURRENT_VERTEX_ATTRIB, uv);
        CHECK_EQ_UINT(uv[0], 42u);
        CHECK_EQ_UINT(uv[1], 0u);
        CHECK_EQ_UINT(uv[2], 0u);
        CHECK_EQ_UINT(uv[3], 1u);
    }

    {
        const GLuint vals[4] = { 10u, 20u, 30u, 40u };
        glVertexAttribI4uiv(7, vals);
        glGetVertexAttribIuiv(7, GL_CURRENT_VERTEX_ATTRIB, uv);
        CHECK_EQ_UINT(uv[0], 10u);
        CHECK_EQ_UINT(uv[1], 20u);
        CHECK_EQ_UINT(uv[2], 30u);
        CHECK_EQ_UINT(uv[3], 40u);
    }

    // I4bv: byte sign-extends to int
    {
        const GLbyte b[4] = { -1, 0, 127, -128 };
        glVertexAttribI4bv(8, b);
        glGetVertexAttribIiv(8, GL_CURRENT_VERTEX_ATTRIB, iv);
        CHECK_EQ_INT(iv[0], -1);
        CHECK_EQ_INT(iv[1], 0);
        CHECK_EQ_INT(iv[2], 127);
        CHECK_EQ_INT(iv[3], -128);
    }

    // I4sv: short sign-extends to int
    {
        const GLshort s[4] = { -32768, 32767, -1, 0 };
        glVertexAttribI4sv(9, s);
        glGetVertexAttribIiv(9, GL_CURRENT_VERTEX_ATTRIB, iv);
        CHECK_EQ_INT(iv[0], -32768);
        CHECK_EQ_INT(iv[1], 32767);
        CHECK_EQ_INT(iv[2], -1);
        CHECK_EQ_INT(iv[3], 0);
    }

    // I4ubv: unsigned byte zero-extends
    {
        const GLubyte b[4] = { 0, 255, 128, 1 };
        glVertexAttribI4ubv(10, b);
        glGetVertexAttribIuiv(10, GL_CURRENT_VERTEX_ATTRIB, uv);
        CHECK_EQ_UINT(uv[0], 0u);
        CHECK_EQ_UINT(uv[1], 255u);
        CHECK_EQ_UINT(uv[2], 128u);
        CHECK_EQ_UINT(uv[3], 1u);
    }

    // I4usv: unsigned short zero-extends
    {
        const GLushort s[4] = { 65535, 0, 1, 32768 };
        glVertexAttribI4usv(11, s);
        glGetVertexAttribIuiv(11, GL_CURRENT_VERTEX_ATTRIB, uv);
        CHECK_EQ_UINT(uv[0], 65535u);
        CHECK_EQ_UINT(uv[1], 0u);
        CHECK_EQ_UINT(uv[2], 1u);
        CHECK_EQ_UINT(uv[3], 32768u);
    }
}

GPU_TEST(vertex_attrib_int, vector_forms_reject_null)
{
    glVertexAttribI1iv(2, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribI2iv(2, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribI3iv(2, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribI4iv(2, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribI1uiv(2, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribI2uiv(2, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribI3uiv(2, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribI4uiv(2, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribI4bv(2, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribI4sv(2, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribI4ubv(2, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribI4usv(2, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
}

/* ---------- double current value (glVertexAttribL*) ---------- */

GPU_TEST(vertex_attrib_int, double_set_and_readback)
{
    GLdouble d[4] = { 0 };

    glVertexAttribL4d(2, 1.0, 2.0, 3.0, 4.0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetVertexAttribLdv(2, GL_CURRENT_VERTEX_ATTRIB, d);
    CHECK_NEAR(d[0], 1.0, 1e-15);
    CHECK_NEAR(d[1], 2.0, 1e-15);
    CHECK_NEAR(d[2], 3.0, 1e-15);
    CHECK_NEAR(d[3], 4.0, 1e-15);

    glVertexAttribL1d(3, 5.0);
    glGetVertexAttribLdv(3, GL_CURRENT_VERTEX_ATTRIB, d);
    CHECK_NEAR(d[0], 5.0, 1e-15);
    CHECK_NEAR(d[1], 0.0, 1e-15);
    CHECK_NEAR(d[2], 0.0, 1e-15);
    CHECK_NEAR(d[3], 1.0, 1e-15);

    glVertexAttribL2d(4, 1.5, 2.5);
    glGetVertexAttribLdv(4, GL_CURRENT_VERTEX_ATTRIB, d);
    CHECK_NEAR(d[0], 1.5, 1e-15);
    CHECK_NEAR(d[1], 2.5, 1e-15);
    CHECK_NEAR(d[2], 0.0, 1e-15);
    CHECK_NEAR(d[3], 1.0, 1e-15);

    glVertexAttribL3d(5, 0.25, 0.5, 0.75);
    glGetVertexAttribLdv(5, GL_CURRENT_VERTEX_ATTRIB, d);
    CHECK_NEAR(d[0], 0.25, 1e-15);
    CHECK_NEAR(d[1], 0.5, 1e-15);
    CHECK_NEAR(d[2], 0.75, 1e-15);
    CHECK_NEAR(d[3], 1.0, 1e-15);
}

GPU_TEST(vertex_attrib_int, double_preserves_precision)
{
    GLdouble d[4] = { 0 };
    // 1.0/3.0 is not representable exactly in float (0.333333343...)
    // The spec requires L* to preserve full 64-bit double precision.
    GLdouble precise = 1.0 / 3.0;

    glVertexAttribL1d(3, precise);
    glGetVertexAttribLdv(3, GL_CURRENT_VERTEX_ATTRIB, d);
    // MGL stores doubles as float internally, so this will FAIL.
    CHECK_NEAR(d[0], precise, 1e-15);
}

GPU_TEST(vertex_attrib_int, double_vector_forms)
{
    GLdouble d[4] = { 0 };

    {
        const GLdouble vals[2] = { 0.125, 0.375 };
        glVertexAttribL2dv(3, vals);
        glGetVertexAttribLdv(3, GL_CURRENT_VERTEX_ATTRIB, d);
        CHECK_NEAR(d[0], 0.125, 1e-15);
        CHECK_NEAR(d[1], 0.375, 1e-15);
        CHECK_NEAR(d[2], 0.0, 1e-15);
        CHECK_NEAR(d[3], 1.0, 1e-15);
    }

    {
        const GLdouble vals[3] = { 0.1, 0.2, 0.3 };
        glVertexAttribL3dv(4, vals);
        glGetVertexAttribLdv(4, GL_CURRENT_VERTEX_ATTRIB, d);
        CHECK_NEAR(d[0], 0.1, 1e-15);
        CHECK_NEAR(d[1], 0.2, 1e-15);
        CHECK_NEAR(d[2], 0.3, 1e-15);
        CHECK_NEAR(d[3], 1.0, 1e-15);
    }

    {
        const GLdouble vals[4] = { 1.0, 2.0, 3.0, 4.0 };
        glVertexAttribL4dv(5, vals);
        glGetVertexAttribLdv(5, GL_CURRENT_VERTEX_ATTRIB, d);
        CHECK_NEAR(d[0], 1.0, 1e-15);
        CHECK_NEAR(d[1], 2.0, 1e-15);
        CHECK_NEAR(d[2], 3.0, 1e-15);
        CHECK_NEAR(d[3], 4.0, 1e-15);
    }

    glVertexAttribL1dv(3, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glVertexAttribL4dv(3, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
}

/* ---------- packed current value (glVertexAttribP*) ---------- */

GPU_TEST(vertex_attrib_int, packed_unsigned_2_10_10_10_rev)
{
    GLfloat f[4] = { 0 };
    // bits: [31:30]=w, [29:20]=z, [19:10]=y, [9:0]=x
    GLuint packed = (0u << 30) | (3u << 20) | (2u << 10) | 1u;

    glVertexAttribP4ui(3, GL_UNSIGNED_INT_2_10_10_10_REV, GL_FALSE, packed);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetVertexAttribfv(3, GL_CURRENT_VERTEX_ATTRIB, f);
    CHECK_NEAR(f[0], 1.0f, 1e-5f);
    CHECK_NEAR(f[1], 2.0f, 1e-5f);
    CHECK_NEAR(f[2], 3.0f, 1e-5f);
    CHECK_NEAR(f[3], 0.0f, 1e-5f);

    // normalized: values / 1023 for 10-bit, / 3 for 2-bit
    glVertexAttribP4ui(4, GL_UNSIGNED_INT_2_10_10_10_REV, GL_TRUE, packed);
    glGetVertexAttribfv(4, GL_CURRENT_VERTEX_ATTRIB, f);
    CHECK_NEAR(f[0], 1.0f / 1023.0f, 1e-5f);
    CHECK_NEAR(f[1], 2.0f / 1023.0f, 1e-5f);
    CHECK_NEAR(f[2], 3.0f / 1023.0f, 1e-5f);
    CHECK_NEAR(f[3], 0.0f / 3.0f, 1e-5f);
}

GPU_TEST(vertex_attrib_int, packed_signed_2_10_10_10_rev)
{
    GLfloat f[4] = { 0 };
    GLuint packed = (0u << 30) | (3u << 20) | (2u << 10) | 1u;

    glVertexAttribP4ui(3, GL_INT_2_10_10_10_REV, GL_FALSE, packed);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetVertexAttribfv(3, GL_CURRENT_VERTEX_ATTRIB, f);
    CHECK_NEAR(f[0], 1.0f, 1e-5f);
    CHECK_NEAR(f[1], 2.0f, 1e-5f);
    CHECK_NEAR(f[2], 3.0f, 1e-5f);
    CHECK_NEAR(f[3], 0.0f, 1e-5f);

    // w=0b10 = -2 in 2-bit signed, x=0x3FF = -1 in 10-bit signed
    packed = (2u << 30) | 0x3FFu;
    glVertexAttribP4ui(4, GL_INT_2_10_10_10_REV, GL_FALSE, packed);
    glGetVertexAttribfv(4, GL_CURRENT_VERTEX_ATTRIB, f);
    CHECK_NEAR(f[0], -1.0f, 1e-5f);
    CHECK_NEAR(f[3], -2.0f, 1e-5f);
}

GPU_TEST(vertex_attrib_int, packed_float_11_11_10)
{
    GLfloat f[4] = { 0 };
    // 1.0 in 11-bit float (6 mantissa, 5 exponent): 0x3C0
    // 1.0 in 10-bit float (5 mantissa, 5 exponent): 0x1E0
    GLuint packed = (0x1E0u << 22) | (0x3C0u << 11) | 0x3C0u;

    glVertexAttribP4ui(3, GL_UNSIGNED_INT_10F_11F_11F_REV, GL_FALSE, packed);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetVertexAttribfv(3, GL_CURRENT_VERTEX_ATTRIB, f);
    CHECK_NEAR(f[0], 1.0f, 1e-4f);
    CHECK_NEAR(f[1], 1.0f, 1e-4f);
    CHECK_NEAR(f[2], 1.0f, 1e-4f);
    CHECK_NEAR(f[3], 1.0f, 1e-5f);
}

GPU_TEST(vertex_attrib_int, packed_vector_and_remaining_forms)
{
    GLfloat f[4] = { 0 };
    GLuint packed = (3u << 20) | (2u << 10) | 1u;

    // P2ui: x,y from packed; z=0, w=1
    glVertexAttribP2ui(3, GL_UNSIGNED_INT_2_10_10_10_REV, GL_FALSE, packed);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetVertexAttribfv(3, GL_CURRENT_VERTEX_ATTRIB, f);
    CHECK_NEAR(f[0], 1.0f, 1e-5f);
    CHECK_NEAR(f[1], 2.0f, 1e-5f);
    CHECK_NEAR(f[2], 0.0f, 1e-5f);
    CHECK_NEAR(f[3], 1.0f, 1e-5f);

    // P3ui: x,y,z from packed; w=1
    glVertexAttribP3ui(4, GL_UNSIGNED_INT_2_10_10_10_REV, GL_FALSE, packed);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetVertexAttribfv(4, GL_CURRENT_VERTEX_ATTRIB, f);
    CHECK_NEAR(f[0], 1.0f, 1e-5f);
    CHECK_NEAR(f[1], 2.0f, 1e-5f);
    CHECK_NEAR(f[2], 3.0f, 1e-5f);
    CHECK_NEAR(f[3], 1.0f, 1e-5f);

    // P1uiv
    {
        const GLuint vals[1] = { packed };
        glVertexAttribP1uiv(5, GL_UNSIGNED_INT_2_10_10_10_REV, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetVertexAttribfv(5, GL_CURRENT_VERTEX_ATTRIB, f);
        CHECK_NEAR(f[0], 1.0f, 1e-5f);
        CHECK_NEAR(f[1], 0.0f, 1e-5f);
        CHECK_NEAR(f[2], 0.0f, 1e-5f);
        CHECK_NEAR(f[3], 1.0f, 1e-5f);
    }

    // P2uiv
    {
        const GLuint vals[1] = { packed };
        glVertexAttribP2uiv(6, GL_UNSIGNED_INT_2_10_10_10_REV, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetVertexAttribfv(6, GL_CURRENT_VERTEX_ATTRIB, f);
        CHECK_NEAR(f[0], 1.0f, 1e-5f);
        CHECK_NEAR(f[1], 2.0f, 1e-5f);
        CHECK_NEAR(f[2], 0.0f, 1e-5f);
        CHECK_NEAR(f[3], 1.0f, 1e-5f);
    }

    // P3uiv
    {
        const GLuint vals[1] = { packed };
        glVertexAttribP3uiv(7, GL_UNSIGNED_INT_2_10_10_10_REV, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetVertexAttribfv(7, GL_CURRENT_VERTEX_ATTRIB, f);
        CHECK_NEAR(f[0], 1.0f, 1e-5f);
        CHECK_NEAR(f[1], 2.0f, 1e-5f);
        CHECK_NEAR(f[2], 3.0f, 1e-5f);
        CHECK_NEAR(f[3], 1.0f, 1e-5f);
    }

    // P4uiv
    {
        const GLuint vals[1] = { packed };
        glVertexAttribP4uiv(8, GL_UNSIGNED_INT_2_10_10_10_REV, GL_FALSE, vals);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glGetVertexAttribfv(8, GL_CURRENT_VERTEX_ATTRIB, f);
        CHECK_NEAR(f[0], 1.0f, 1e-5f);
        CHECK_NEAR(f[1], 2.0f, 1e-5f);
        CHECK_NEAR(f[2], 3.0f, 1e-5f);
        CHECK_NEAR(f[3], 0.0f, 1e-5f);
    }

    // NULL pointers
    glVertexAttribP1uiv(3, GL_UNSIGNED_INT_2_10_10_10_REV, GL_FALSE, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribP2uiv(3, GL_UNSIGNED_INT_2_10_10_10_REV, GL_FALSE, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribP3uiv(3, GL_UNSIGNED_INT_2_10_10_10_REV, GL_FALSE, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glVertexAttribP4uiv(3, GL_UNSIGNED_INT_2_10_10_10_REV, GL_FALSE, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
}

GPU_TEST(vertex_attrib_int, packed_invalid_enum)
{
    glVertexAttribP4ui(3, 0x9999, GL_FALSE, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glVertexAttribP1ui(3, GL_FLOAT, GL_FALSE, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);
}

/* ---------- IPointer and LPointer array state ---------- */

GPU_TEST(vertex_attrib_int, i_pointer_state)
{
    GLuint vao = 0, buf = 0;
    GLint v = 0;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glBufferData(GL_ARRAY_BUFFER, 256, NULL, GL_STATIC_DRAW);

    glVertexAttribIPointer(2, 3, GL_INT, 12, (const void *)8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetVertexAttribiv(2, GL_VERTEX_ATTRIB_ARRAY_SIZE, &v);
    CHECK_EQ_INT(v, 3);
    glGetVertexAttribiv(2, GL_VERTEX_ATTRIB_ARRAY_TYPE, &v);
    CHECK_EQ_INT(v, GL_INT);
    glGetVertexAttribiv(2, GL_VERTEX_ATTRIB_ARRAY_STRIDE, &v);
    CHECK_EQ_INT(v, 12);

    glVertexAttribIPointer(3, 1, GL_UNSIGNED_BYTE, 0, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetVertexAttribiv(3, GL_VERTEX_ATTRIB_ARRAY_SIZE, &v);
    CHECK_EQ_INT(v, 1);

    glVertexAttribIPointer(4, 2, GL_SHORT, 0, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glGetVertexAttribiv(4, GL_VERTEX_ATTRIB_ARRAY_SIZE, &v);
    CHECK_EQ_INT(v, 2);

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);
    glDeleteBuffers(1, &buf);
    glDeleteVertexArrays(1, &vao);
}

GPU_TEST(vertex_attrib_int, l_pointer_state)
{
    GLuint vao = 0, buf = 0;
    GLint v = 0;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glBufferData(GL_ARRAY_BUFFER, 256, NULL, GL_STATIC_DRAW);

    glVertexAttribLPointer(2, 2, GL_DOUBLE, 16, (const void *)0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetVertexAttribiv(2, GL_VERTEX_ATTRIB_ARRAY_SIZE, &v);
    CHECK_EQ_INT(v, 2);
    glGetVertexAttribiv(2, GL_VERTEX_ATTRIB_ARRAY_TYPE, &v);
    CHECK_EQ_INT(v, GL_DOUBLE);

    glVertexAttribLPointer(3, 3, GL_FLOAT, 0, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);
    glDeleteBuffers(1, &buf);
    glDeleteVertexArrays(1, &vao);
}

GPU_TEST(vertex_attrib_int, i_pointer_accepts_integer_types_only)
{
    GLuint vao = 0, buf = 0;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glBufferData(GL_ARRAY_BUFFER, 256, NULL, GL_STATIC_DRAW);

    glVertexAttribIPointer(2, 4, GL_BYTE, 0, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glVertexAttribIPointer(3, 4, GL_UNSIGNED_SHORT, 0, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glVertexAttribIPointer(4, 1, GL_UNSIGNED_INT, 0, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // Non-integer types must be rejected per spec
    glVertexAttribIPointer(5, 4, GL_FLOAT, 0, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glVertexAttribIPointer(6, 4, GL_DOUBLE, 0, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glVertexAttribIPointer(7, 4, GL_HALF_FLOAT, 0, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);
    glDeleteBuffers(1, &buf);
    glDeleteVertexArrays(1, &vao);
}

/* ---------- error conditions ---------- */

GPU_TEST(vertex_attrib_int, index_out_of_range)
{
    GLint iv[4] = { 0 };
    GLuint uv[4] = { 0 };
    GLdouble d[4] = { 0 };

    glVertexAttribI4i(999, 1, 2, 3, 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glVertexAttribI4ui(999, 1, 2, 3, 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glVertexAttribL4d(999, 1, 2, 3, 4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glVertexAttribP4ui(999, GL_UNSIGNED_INT_2_10_10_10_REV, GL_FALSE, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glGetVertexAttribIiv(999, GL_CURRENT_VERTEX_ATTRIB, iv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glGetVertexAttribIuiv(999, GL_CURRENT_VERTEX_ATTRIB, uv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glGetVertexAttribLdv(999, GL_CURRENT_VERTEX_ATTRIB, d);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
}

// Attribute 0 aliased gl_Vertex in the compatibility profile, which is where
// the "index 0 is an error" wording in the reference pages comes from. In a
// core profile it is an ordinary attribute and reads back like any other.
GPU_TEST(vertex_attrib_int, current_attrib_index_zero)
{
    GLint    iv[4] = { 0 };
    GLuint   uv[4] = { 0 };
    GLdouble dv[4] = { 0 };

    glVertexAttribI4i(0, -7, 8, -9, 10);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetVertexAttribIiv(0, GL_CURRENT_VERTEX_ATTRIB, iv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_INT(iv[0], -7);
    CHECK_EQ_INT(iv[3], 10);

    glVertexAttribI4ui(0, 1u, 2u, 3u, 4u);
    glGetVertexAttribIuiv(0, GL_CURRENT_VERTEX_ATTRIB, uv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_UINT(uv[0], 1u);
    CHECK_EQ_UINT(uv[3], 4u);

    glGetVertexAttribLdv(0, GL_CURRENT_VERTEX_ATTRIB, dv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

GPU_TEST(vertex_attrib_int, invalid_pname_for_get)
{
    GLint iv[4] = { 0 };

    glGetVertexAttribIiv(2, 0x9999, iv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glGetVertexAttribIuiv(2, 0x9999, (GLuint *)iv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glGetVertexAttribLdv(2, 0x9999, (GLdouble *)iv);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);
}

GPU_TEST(vertex_attrib_int, i_pointer_validates)
{
    GLuint vao = 0;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    glVertexAttribIPointer(2, 4, GL_INT, -1, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glVertexAttribIPointer(2, 4, GL_INT, 0, (const void *)4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glBindVertexArray(0);
    glDeleteVertexArrays(1, &vao);
}

GPU_TEST(vertex_attrib_int, l_pointer_validates)
{
    GLuint vao = 0;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    glVertexAttribLPointer(2, 4, GL_DOUBLE, -1, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glVertexAttribLPointer(2, 4, GL_DOUBLE, 0, (const void *)4);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glBindVertexArray(0);
    glDeleteVertexArrays(1, &vao);
}

GPU_TEST(vertex_attrib_int, null_params_silent)
{
    glGetVertexAttribIiv(2, GL_CURRENT_VERTEX_ATTRIB, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetVertexAttribIuiv(2, GL_CURRENT_VERTEX_ATTRIB, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetVertexAttribLdv(2, GL_CURRENT_VERTEX_ATTRIB, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

GPU_TEST(vertex_attrib_int, get_non_current_needs_vao)
{
    GLint v = 0;

    glBindVertexArray(0);

    glGetVertexAttribIiv(2, GL_VERTEX_ATTRIB_ARRAY_SIZE, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glGetVertexAttribIuiv(2, GL_VERTEX_ATTRIB_ARRAY_SIZE, (GLuint *)&v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glGetVertexAttribLdv(2, GL_VERTEX_ATTRIB_ARRAY_SIZE, (GLdouble *)&v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
}

// Float, double and int attributes interleaved in one binding, the double at
// an offset that is not a multiple of 8, as the CTS bindingUpdate case has
GPU_TEST(vertex_attrib_int, mixed_formats_share_one_binding)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec4 pos;\n"
        "layout(location = 1) in vec2 rg;\n"
        "layout(location = 3) in dvec3 d0;\n"
        "layout(location = 4) in ivec2 d1;\n"
        "out S { vec2 c; flat dvec3 o0; flat ivec2 o1; } so;\n"
        "out gl_PerVertex { vec4 gl_Position; };\n"
        "void main() { so.c = rg; so.o0 = d0; so.o1 = d1; gl_Position = pos; }\n";
    static const char *fs =
        "#version 460 core\n"
        "in S { vec2 c; flat dvec3 o0; flat ivec2 o1; } si;\n"
        "uniform dvec3 e0;\nuniform ivec2 e1;\nout vec4 o;\n"
        "void main() { o = vec4(si.c, 0, 1); if (si.o0 != e0) o = vec4(1); if (si.o1 != e1) o = vec4(1, 0, 1, 1); }\n";
    enum { STRIDE = 52 };
    GLubyte data[4 * STRIDE] = { 0 };
    static const float corner[4][2] = { { -1, -1 }, { 1, -1 }, { 1, 1 }, { -1, 1 } };
    static const GLushort idx[4] = { 0, 1, 3, 2 };
    char log[1024] = "";
    MGLTestTarget t;
    GLuint prog, vao, vbo, ebo;
    unsigned char c[4] = { 0 };

    for (int i = 0; i < 4; i++)
    {
        GLdouble u[3] = { 1, 2, 3 };
        GLint s[2] = { 1, 2 };
        float g[2] = { 0.0f, 1.0f };

        memcpy(&data[i * STRIDE], corner[i], 8);
        memcpy(&data[i * STRIDE + 8], g, 8);
        memcpy(&data[i * STRIDE + 20], u, 24);
        memcpy(&data[i * STRIDE + 44], s, 8);
    }

    // separate programs in a pipeline, each stage compiled on its own
    GLuint vp = glCreateShaderProgramv(GL_VERTEX_SHADER, 1, &vs);
    prog = glCreateShaderProgramv(GL_FRAGMENT_SHADER, 1, &fs);
    GLuint pipe;
    GLint ok = 0;

    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(prog, sizeof log, NULL, log);
    CHECK_MSG(ok, "did not link: %s", log);
    if (!ok || !mgl_target_create(&t, 8, 8, GL_RGBA8, 0))
        return;
    glGenProgramPipelines(1, &pipe);
    glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, vp);
    glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, prog);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof data, data, GL_STATIC_DRAW);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW);
    glVertexAttribFormat(0, 2, GL_FLOAT, GL_FALSE, 0);
    glVertexAttribFormat(1, 2, GL_FLOAT, GL_FALSE, 8);
    glVertexAttribLFormat(3, 3, GL_DOUBLE, 20);
    glVertexAttribIFormat(4, 2, GL_INT, 44);
    for (GLuint a = 0; a < 5; a++)
    {
        if (a == 2) continue;
        glVertexAttribBinding(a, 0);
        glEnableVertexAttribArray(a);
    }
    glBindVertexBuffer(0, vbo, 0, STRIDE);

    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindProgramPipeline(pipe);
    glProgramUniform3d(prog, glGetUniformLocation(prog, "e0"), 1.0, 2.0, 3.0);
    glProgramUniform2i(prog, glGetUniformLocation(prog, "e1"), 1, 2);
    glDrawElementsInstanced(GL_TRIANGLE_STRIP, 4, GL_UNSIGNED_SHORT, 0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    unsigned char *px = mgl_read_rgba8(&t);

    if (px)
    {
        mgl_pixel_at(px, &t, 4, 4, c);
        free(px);
    }
    CHECK_MSG(c[0] == 0 && c[1] == 255 && c[2] == 0, "drew %d %d %d, want green", c[0], c[1], c[2]);

    glBindProgramPipeline(0);
    glDeleteProgramPipelines(1, &pipe);
    glDeleteProgram(vp);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ebo);
    mgl_target_destroy(&t);
}

/* ---------- integer arrays of the other signedness ---------- */

// Iris feeds unsigned shorts to an ivec3; Metal refused the pipeline
GPU_TEST(vertex_attrib_int, unsigned_shorts_reach_a_signed_input)
{
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in ivec3 e;\n"
        "flat out int v;\n"
        "void main() { v = e.x + e.y + e.z; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 410\n"
        "flat in int v;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(float(v) / 255.0, 0.0, 0.0, 1.0); }\n";
    static const GLfloat pos[12] = { -1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1 };
    GLushort ids[6 * 4];
    MGLTestTarget t;
    GLuint prog, vao, vbo[2];
    unsigned char *px, c[4];
    char log[1024];

    for (int i = 0; i < 6; i++)
    {
        ids[i * 4 + 0] = 40;
        ids[i * 4 + 1] = 50;
        ids[i * 4 + 2] = 60;
        ids[i * 4 + 3] = 0;
    }

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&t, 4, 4, GL_RGBA8, 0)) return;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(2, vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof pos, pos, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof ids, ids, GL_STATIC_DRAW);
    glVertexAttribIPointer(1, 3, GL_UNSIGNED_SHORT, 8, 0);
    glEnableVertexAttribArray(1);

    glUseProgram(prog);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 2, 2, c);
        CHECK_MSG(c[0] == 150, "read %d, want 150", c[0]);
        free(px);
    }

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(2, vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

// glVertexAttribPointer feeding an ivec3, which Iris does; drivers pass the values
GPU_TEST(vertex_attrib_int, a_plain_array_reaches_an_integer_input)
{
    static const char *VS =
        "#version 410\n"
        "layout(location = 0) in vec2 p;\n"
        "layout(location = 1) in ivec3 e;\n"
        "flat out int v;\n"
        "void main() { v = e.x + e.y + e.z; gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS =
        "#version 410\n"
        "flat in int v;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(float(v) / 255.0, 0.0, 0.0, 1.0); }\n";
    static const GLfloat pos[12] = { -1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1 };
    GLushort ids[6 * 4];
    MGLTestTarget t;
    GLuint prog, vao, vbo[2];
    unsigned char *px, c[4];
    char log[1024];

    for (int i = 0; i < 6; i++)
    {
        ids[i * 4 + 0] = 40;
        ids[i * 4 + 1] = 50;
        ids[i * 4 + 2] = 60;
        ids[i * 4 + 3] = 0;
    }

    prog = mgl_build_program(VS, FS, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&t, 4, 4, GL_RGBA8, 0)) return;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(2, vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof pos, pos, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof ids, ids, GL_STATIC_DRAW);
    glVertexAttribPointer(1, 3, GL_UNSIGNED_SHORT, GL_FALSE, 8, 0);
    glEnableVertexAttribArray(1);

    glUseProgram(prog);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 2, 2, c);
        CHECK_MSG(c[0] == 150, "read %d, want 150", c[0]);
        free(px);
    }

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(2, vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

/* ---------- attribute bytes the GPU has not written yet ---------- */

// A slow draw that reads the same bytes, queued ahead of the write: Metal
// starts the copy that rewrites them only once the stage reading them is
// done, so a CPU read that does not wait sees the old ones. The bytes are
// vertex attributes, read by the vertex stage, so that is the stage that must
// be slow. A draw slow only in its fragment stage held the copy back for no
// longer than its three vertices took: with the CPU read's wait dropped, this
// test then passed in some runs.
static const char *SLOW_VS =
    "#version 410\n"
    "layout(location = 1) in float code;\n"
    "void main() {\n"
    "    float a = float(floatBitsToInt(code)) * 0.001 + float(gl_VertexID) * 0.0001;\n"
    "    for (int i = 0; i < 1024; i++)\n"
    "        a = fract(sin(a * 1.37 + float(i)) * 43758.5);\n"
    "    gl_Position = vec4(3.0 + a, 3.0, 0.0, 1.0);\n"
    "    gl_PointSize = 1.0;\n"
    "}\n";

static const char *SLOW_FS =
    "#version 410\n"
    "out vec4 o;\n"
    "void main() { o = vec4(1.0); }\n";

static GLuint attribStat(GLenum which)
{
    GLuint v = 0;

    MGLget(NULL, which, &v);
    return v;
}

// An integer input fed by glVertexAttribPointer reads a copy converted on the
// CPU. A glBufferSubData into bytes a pending draw reads is a GPU copy, so
// the conversion must wait for it or it converts the old bytes.
GPU_TEST(vertex_attrib_int, staged_write_reaches_a_converted_attribute)
{
    static const char *VS_FLOAT =
        "#version 410\n"
        "layout(location = 1) in float code;\n"
        "out float k;\n"
        "void main() { k = code; gl_Position = vec4(vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0), 0.0, 1.0); }\n";
    static const char *FS_FLOAT =
        "#version 410\n"
        "in float k;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0.0, 0.0, 1.0, 1.0); }\n";
    static const char *VS_INT =
        "#version 410\n"
        "layout(location = 1) in int code;\n"
        "flat out int k;\n"
        "void main() { k = code; gl_Position = vec4(vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0), 0.0, 1.0); }\n";
    static const char *FS_INT =
        "#version 410\n"
        "flat in int k;\n"
        "out vec4 o;\n"
        "void main() { o = k == 7 ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0); }\n";
    static const GLint sevens[3] = { 7, 7, 7 };
    MGLTestTarget t;
    GLuint pf, pi, vao, vbo;
    unsigned char *px, c[4] = { 0 };
    char log[1024];

    pf = mgl_build_program(VS_FLOAT, FS_FLOAT, log, sizeof log);
    CHECK_MSG(pf != 0, "did not build: %s", log);
    pi = mgl_build_program(VS_INT, FS_INT, log, sizeof log);
    CHECK_MSG(pi != 0, "did not build: %s", log);
    if (!pf || !pi || !mgl_target_create(&t, 4, 4, GL_RGBA8, 0)) return;

    GLint *ones = malloc(1 << 20);
    for (size_t i = 0; i < (1 << 20) / sizeof *ones; i++)
        ones[i] = 1;

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, 1 << 20, ones, GL_DYNAMIC_DRAW);
    free(ones);
    glEnableVertexAttribArray(1);

    MGLTestTarget big;
    GLuint slow = mgl_build_program(SLOW_VS, SLOW_FS, log, sizeof log);

    CHECK_MSG(slow, "slow program: %s", log);
    if (!slow || !mgl_target_create(&big, 2048, 2048, GL_RGBA8, 0))
        SKIP("no slow target");

    // both programs drawn once, from a buffer of their own, and finished, so
    // what their first draw sets up is not what gives the GPU time to catch up
    GLuint warm;
    static const GLint warm_codes[3] = { 7, 7, 7 };

    glGenBuffers(1, &warm);
    glBindBuffer(GL_ARRAY_BUFFER, warm);
    glBufferData(GL_ARRAY_BUFFER, sizeof warm_codes, warm_codes, GL_STATIC_DRAW);
    mgl_target_bind(&t);
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 0, 0);
    glUseProgram(pf);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glVertexAttribPointer(1, 1, GL_INT, GL_FALSE, 0, 0);
    glUseProgram(pi);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glFinish();
    glDeleteBuffers(1, &warm);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);

    // the slow draw reads every attribute in the buffer as a float, one
    // point each, all outside the target, so the copy below waits for its
    // vertex stage
    mgl_target_bind(&big);
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 0, 0);
    glUseProgram(slow);
    glDrawArrays(GL_POINTS, 0, (1 << 20) / sizeof(GLint));

    mgl_target_bind(&t);
    glClear(GL_COLOR_BUFFER_BIT);

    // a pending draw reads the bytes as floats, which Metal reads directly
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 0, 0);
    glUseProgram(pf);
    GLuint c0 = attribStat(MGL_STAT_ATTRIB_CONVERSIONS);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_EQ_UINT(attribStat(MGL_STAT_ATTRIB_CONVERSIONS) - c0, 0);

    GLuint s0 = attribStat(MGL_STAT_STAGED_BUFFER_WRITES), w0 = attribStat(MGL_STAT_GPU_WAITS);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof sevens, sevens);
    CHECK_EQ_UINT(attribStat(MGL_STAT_STAGED_BUFFER_WRITES) - s0, 1);

    // the same bytes as GL_INT into an int input: a converted copy
    glVertexAttribPointer(1, 1, GL_INT, GL_FALSE, 0, 0);
    glUseProgram(pi);
    c0 = attribStat(MGL_STAT_ATTRIB_CONVERSIONS);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    CHECK_EQ_UINT(attribStat(MGL_STAT_ATTRIB_CONVERSIONS) - c0, 1);
    // a bound: the wait counts only if the buffer it commits is still running
    // when checked. The green pixel below shows the conversion read the
    // sevens: with the slow vertex stage ahead, a conversion that does not
    // wait reads the ones.
    CHECK_MSG(attribStat(MGL_STAT_GPU_WAITS) - w0 <= 1, "the converted draw waited %u times, want at most 1",
              attribStat(MGL_STAT_GPU_WAITS) - w0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, 1, 1, c);
        free(px);
    }
    CHECK_MSG(c[1] > 200 && c[0] < 60, "pixel %d,%d,%d, want green", c[0], c[1], c[2]);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(pf);
    glDeleteProgram(pi);
    mgl_target_destroy(&t);
    glDeleteProgram(slow);
    mgl_target_destroy(&big);
}

// A readback into a buffer the CPU then holds new bytes for: the converted
// copy of an integer attribute is keyed on the buffer's version, so each
// readback has to move it or the next draw reuses the old conversion. The
// buffer is used as an array buffer, so each readback is synchronous.
GPU_TEST(vertex_attrib_int, a_readback_into_a_converted_attribute_buffer_reaches_the_next_draw)
{
    static const char *VS_INT =
        "#version 410\n"
        "layout(location = 1) in int code;\n"
        "flat out int k;\n"
        "void main() { k = code; gl_Position = vec4(vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0), 0.0, 1.0); }\n";
    static const char *FS_INT =
        "#version 410\n"
        "flat in int k;\n"
        "out vec4 o;\n"
        "void main() { o = k == 7 ? vec4(0.0, 1.0, 0.0, 1.0) : vec4(1.0, 0.0, 0.0, 1.0); }\n";
    static const char *names[3] = { "glReadPixels", "glGetTexImage", "glGetTextureSubImage" };
    static const GLint ones[3] = { 1, 1, 1 };
    static const unsigned char sevens[12] = { 7, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0 };
    static const int modes[] = { 0, 1, 2 };
    MGLTestTarget t;
    GLuint prog, vao, vbo, src, fbo;
    unsigned char *px, c[4];
    char log[1024];

    prog = mgl_build_program(VS_INT, FS_INT, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog || !mgl_target_create(&t, 4, 4, GL_RGBA8, 0)) return;

    // three (7, 0, 0, 0) texels: read back as RGBA8 they are three GLint 7
    glGenTextures(1, &src);
    glBindTexture(GL_TEXTURE_2D, src);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 3, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, sevens);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, src, 0);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof ones, ones, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 1, GL_INT, GL_FALSE, 0, 0);
    glUseProgram(prog);

    for (size_t m = 0; m < sizeof modes / sizeof modes[0]; m++)
    {
        int mode = modes[m];

        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof ones, ones);
        mgl_target_bind(&t);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        glClear(GL_COLOR_BUFFER_BIT);

        // the ones are converted and the copy kept
        GLuint c0 = attribStat(MGL_STAT_ATTRIB_CONVERSIONS);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        CHECK_MSG(attribStat(MGL_STAT_ATTRIB_CONVERSIONS) - c0 == 1, "%s: first draw converted %u, want 1",
                  names[mode], attribStat(MGL_STAT_ATTRIB_CONVERSIONS) - c0);

        GLuint w0 = attribStat(MGL_STAT_GPU_WAITS);

        glBindBuffer(GL_PIXEL_PACK_BUFFER, vbo);
        if (mode == 0)
            glReadPixels(0, 0, 3, 1, GL_RGBA, GL_UNSIGNED_BYTE, (void *)0);
        else if (mode == 1)
            glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, (void *)0);
        else
            glGetTextureSubImage(src, 0, 0, 0, 0, 3, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, sizeof sevens, (void *)0);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        // a bound: the read's wait counts only if the buffer it commits is
        // still running when checked; the conversion and pixel below show
        // the new bytes reached the next draw
        CHECK_MSG(attribStat(MGL_STAT_GPU_WAITS) - w0 <= 1, "%s: waited %u times, want at most 1",
                  names[mode], attribStat(MGL_STAT_GPU_WAITS) - w0);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);

        // the sevens have to be converted again
        c0 = attribStat(MGL_STAT_ATTRIB_CONVERSIONS);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        CHECK_MSG(attribStat(MGL_STAT_ATTRIB_CONVERSIONS) - c0 == 1, "%s: second draw converted %u, want 1",
                  names[mode], attribStat(MGL_STAT_ATTRIB_CONVERSIONS) - c0);

        memset(c, 0, sizeof c);
        px = mgl_read_rgba8(&t);
        if (px)
        {
            mgl_pixel_at(px, &t, 1, 1, c);
            free(px);
        }
        CHECK_MSG(c[1] > 200 && c[0] < 60, "%s: pixel %d,%d,%d, want green", names[mode], c[0], c[1], c[2]);
    }

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &src);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

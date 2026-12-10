/*
 * test_cts_findings.c
 * MGL
 *
 * Regressions for bugs the Khronos CTS found that this suite did not. Each one
 * gated a large group of CTS tests, so they are worth pinning here where they
 * are cheap to run.
 */

#include "mgl_test.h"
#include "harness.h"

/* ---------- glDeleteShader defers while the shader is attached ---------- */

GPU_TEST(cts_findings, delete_shader_defers_while_attached)
{
    // GL 4.6 section 7.2: a shader attached to a program is flagged for
    // deletion, not deleted. The CTS uses create/attach/delete/source/compile
    // as its ordinary idiom, so destroying it early failed the link every time.
    GLuint p = glCreateProgram();
    GLuint s = glCreateShader(GL_VERTEX_SHADER);
    const char *src =
        "#version 460 core\n"
        "void main() { gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";

    glAttachShader(p, s);
    glDeleteShader(s);

    CHECK_EQ_INT(glIsShader(s), GL_TRUE);

    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    {
        GLint compiled = GL_FALSE;
        glGetShaderiv(s, GL_COMPILE_STATUS, &compiled);
        CHECK_EQ_INT(compiled, GL_TRUE);
    }

    glDeleteProgram(p);
}

GPU_TEST(cts_findings, deleted_shader_name_dies_on_detach)
{
    GLuint p = glCreateProgram();
    GLuint s = glCreateShader(GL_VERTEX_SHADER);

    glAttachShader(p, s);
    glDeleteShader(s);
    CHECK_EQ_INT(glIsShader(s), GL_TRUE);      // still attached

    glDetachShader(p, s);
    CHECK_EQ_INT(glIsShader(s), GL_FALSE);     // last reference gone
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
}

GPU_TEST(cts_findings, delete_shader_not_attached_dies_at_once)
{
    GLuint s = glCreateShader(GL_FRAGMENT_SHADER);

    CHECK_EQ_INT(glIsShader(s), GL_TRUE);
    glDeleteShader(s);
    CHECK_EQ_INT(glIsShader(s), GL_FALSE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

/* ---------- clip distances through the non-indexed enables ---------- */

GPU_TEST(cts_findings, clip_distance_enables_without_the_indexed_call)
{
    // glEnable(CLIP_DISTANCEi) is the same state as glEnablei(CLIP_DISTANCE0, i).
    // Only the indexed form worked, so every CTS clipping test took an
    // INVALID_ENUM on the first line.
    GLint maxcd = 0;
    int i;

    glGetIntegerv(GL_MAX_CLIP_DISTANCES, &maxcd);
    CHECK(maxcd >= 8);

    for (i = 0; i < 8; i++)
    {
        glEnable((GLenum)(GL_CLIP_DISTANCE0 + i));
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_EQ_INT(glIsEnabled((GLenum)(GL_CLIP_DISTANCE0 + i)), GL_TRUE);
    }

    for (i = 0; i < 8; i++)
    {
        glDisable((GLenum)(GL_CLIP_DISTANCE0 + i));
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_EQ_INT(glIsEnabled((GLenum)(GL_CLIP_DISTANCE0 + i)), GL_FALSE);
    }
}

GPU_TEST(cts_findings, clip_distance_agrees_with_the_indexed_call)
{
    glEnable(GL_CLIP_DISTANCE3);
    CHECK_EQ_INT(glIsEnabledi(GL_CLIP_DISTANCE0, 3), GL_TRUE);

    glDisablei(GL_CLIP_DISTANCE0, 3);
    CHECK_EQ_INT(glIsEnabled(GL_CLIP_DISTANCE3), GL_FALSE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

/* ---------- a zero-sized viewport is legal ---------- */

GPU_TEST(cts_findings, viewport_accepts_a_zero_size)
{
    // GL 4.6 section 13.6.1: only a negative width or height is an error.
    // MGL demanded a positive one, so gluStateReset threw on a headless
    // render target and took every CTS run with it after the first test.
    GLint vp[4] = {0};

    mgl_drain_errors();

    glViewport(0, 0, 0, 0);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glGetIntegerv(GL_VIEWPORT, vp);
    CHECK_EQ_INT(0, vp[2]);
    CHECK_EQ_INT(0, vp[3]);

    glViewport(0, 0, -1, 4);
    CHECK_EQ_UINT(GL_INVALID_VALUE, glGetError());

    glViewport(0, 0, 4, -1);
    CHECK_EQ_UINT(GL_INVALID_VALUE, glGetError());

    glViewport(0, 0, 64, 64);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());
}

/* ---------- glDrawBuffer takes GL_BACK ---------- */

GPU_TEST(cts_findings, draw_buffer_accepts_back)
{
    // GL_BACK is what a double-buffered default framebuffer draws to. It was
    // missing from the switch while glReadBuffer had it, so the ordinary case
    // raised GL_INVALID_ENUM.
    mgl_drain_errors();

    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glDrawBuffer(GL_BACK);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glDrawBuffer(GL_FRONT);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glDrawBuffer(GL_NONE);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glDrawBuffer(0x1234);
    CHECK_EQ_UINT(GL_INVALID_ENUM, glGetError());

    glDrawBuffer(GL_BACK);
    mgl_drain_errors();
}

/* ---------- a shader that will not build is not a GL error ---------- */

GPU_TEST(cts_findings, failed_compile_sets_status_not_error)
{
    // GL 4.6 section 7.1: glCompileShader reports failure through
    // GL_COMPILE_STATUS and the info log. Raising GL_INVALID_OPERATION as well
    // made every negative CTS test fail, because they check glGetError first.
    GLuint s = glCreateShader(GL_VERTEX_SHADER);
    const char *bad = "#version 460 core\nthis is not glsl\n";
    GLint ok = 1;

    mgl_drain_errors();

    glShaderSource(s, 1, &bad, NULL);
    glCompileShader(s);

    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    CHECK_EQ_INT(GL_FALSE, ok);

    glDeleteShader(s);
}

GPU_TEST(cts_findings, failed_link_sets_status_not_error)
{
    // Section 7.3 says the same for glLinkProgram. 2,580 enhanced_layouts
    // cases turned on this one behaviour.
    GLuint p = glCreateProgram();
    GLuint v = glCreateShader(GL_VERTEX_SHADER);
    const char *src =
        "#version 460 core\n"
        "layout(std140) uniform B { layout(offset = 3) vec4 v; } b;\n"
        "void main() { gl_Position = b.v; }\n";
    GLint ok = 1;

    mgl_drain_errors();

    glShaderSource(v, 1, &src, NULL);
    glCompileShader(v);
    glAttachShader(p, v);
    glLinkProgram(p);

    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(GL_FALSE, ok);

    glDeleteShader(v);
    glDeleteProgram(p);
}

/* A program that does build still has to link cleanly and raise nothing. */
GPU_TEST(cts_findings, successful_link_raises_nothing)
{
    GLuint p = glCreateProgram();
    GLuint v = glCreateShader(GL_VERTEX_SHADER);
    GLuint f = glCreateShader(GL_FRAGMENT_SHADER);
    const char *vs = "#version 460 core\nvoid main(){gl_Position=vec4(0,0,0,1);}\n";
    const char *fs = "#version 460 core\nout vec4 o;void main(){o=vec4(1);}\n";
    GLint ok = 0;

    mgl_drain_errors();

    glShaderSource(v, 1, &vs, NULL); glCompileShader(v);
    glShaderSource(f, 1, &fs, NULL); glCompileShader(f);
    glAttachShader(p, v); glAttachShader(p, f);
    glLinkProgram(p);

    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(GL_TRUE, ok);

    glDeleteShader(v);
    glDeleteShader(f);
    glDeleteProgram(p);
}

/* ---------- compile errors that five-stage linking used to hide ---------- */

static GLint compiles(GLenum type, const char *src)
{
    GLuint s = glCreateShader(type);
    GLint ok = GL_FALSE;

    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    glDeleteShader(s);
    return ok;
}

GPU_TEST(cts_findings, output_location_past_the_limit_fails)
{
    GLint comps = 0;
    char src[512];

    glGetIntegerv(GL_MAX_VERTEX_OUTPUT_COMPONENTS, &comps);

    const char *fmt =
        "#version 440 core\n"
        "layout(location = %d) out vec4 v;\n"
        "void main() { v = vec4(1.0); gl_Position = vec4(0.0); }\n";

    snprintf(src, sizeof src, fmt, comps / 4 - 1);
    CHECK_EQ_INT(compiles(GL_VERTEX_SHADER, src), GL_TRUE);

    snprintf(src, sizeof src, fmt, comps / 4);
    CHECK_EQ_INT(compiles(GL_VERTEX_SHADER, src), GL_FALSE);

    // a mat4 takes four locations, so the last one it can start at is limit - 4
    snprintf(src, sizeof src,
             "#version 440 core\n"
             "layout(location = %d) out mat4 m;\n"
             "void main() { m = mat4(1.0); gl_Position = vec4(0.0); }\n", comps / 4 - 3);
    CHECK_EQ_INT(compiles(GL_VERTEX_SHADER, src), GL_FALSE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

GPU_TEST(cts_findings, packed_block_cannot_place_members)
{
    // offset and align only work with std140 and std430
    CHECK_EQ_INT(compiles(GL_FRAGMENT_SHADER,
        "#version 440 core\n"
        "layout(packed) uniform Block { layout(offset = 16) vec4 b; } blk;\n"
        "out vec4 c;\n"
        "void main() { c = blk.b; }\n"), GL_FALSE);

    CHECK_EQ_INT(compiles(GL_FRAGMENT_SHADER,
        "#version 440 core\n"
        "layout(shared) uniform Block { vec4 b; } blk;\n"
        "out vec4 c;\n"
        "void main() { c = blk.b; }\n"), GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

/* ---------- crashes and hangs from the 18 Sep sweep ---------- */

GPU_TEST(cts_findings, patch_state_starts_at_gl_defaults)
{
    GLint verts = 0;
    GLfloat outer[4] = { 0 }, inner[2] = { 0 };

    glGetIntegerv(GL_PATCH_VERTICES, &verts);
    glGetFloatv(GL_PATCH_DEFAULT_OUTER_LEVEL, outer);
    glGetFloatv(GL_PATCH_DEFAULT_INNER_LEVEL, inner);

    // tests save this and put it back, and 0 is not a legal value to put back
    CHECK_EQ_INT(verts, 3);
    CHECK_NEAR(outer[3], 1.0f, 0.0f);
    CHECK_NEAR(inner[1], 1.0f, 0.0f);
}

GPU_TEST(cts_findings, depth_1d_array_with_mips_is_usable)
{
    // Metal has no 1D depth textures and no 1D mip chains
    GLuint tex;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_1D_ARRAY, tex);
    glTexStorage2D(GL_TEXTURE_1D_ARRAY, 4, GL_DEPTH_COMPONENT32F, 8, 3);
    glGenerateMipmap(GL_TEXTURE_1D_ARRAY);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &tex);
}

GPU_TEST(cts_findings, stride_only_feedback_buffer_needs_no_binding)
{
    static const char *vs =
        "#version 440 core\n"
        "layout(xfb_buffer = 0, xfb_offset = 0) out vec4 v;\n"
        "layout(xfb_buffer = 1, xfb_stride = 64) out;\n"
        "void main() { v = vec4(1.0); gl_Position = vec4(0.0); }\n";
    static const char *fs =
        "#version 440 core\n"
        "in vec4 v;\n"
        "out vec4 c;\n"
        "void main() { c = v; }\n";
    char log[1024] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);
    GLuint buf;

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    glGenBuffers(1, &buf);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buf);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 64, NULL, GL_DYNAMIC_DRAW);
    glUseProgram(prog);

    // buffer 1 has a stride but nothing written to it
    glBeginTransformFeedback(GL_POINTS);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glEndTransformFeedback();

    glUseProgram(0);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
}

/* ---------- depth/stencil blits against a renderbuffer "default" framebuffer ---------- */

// The CTS in FBO surface mode stands its default framebuffer in for a user
// framebuffer: an RGBA8 colour renderbuffer and one DEPTH24_STENCIL8
// renderbuffer attached at both DEPTH_ATTACHMENT and STENCIL_ATTACHMENT. Its
// blit tests then copy depth and stencil between that and DEPTH24_STENCIL8
// textures made with glTexImage2D. The formats agree (GL 4.6 18.3.1), so the
// blit must not raise INVALID_OPERATION.
static GLuint cts_surface_fbo(GLuint rbo[2], int w, int h)
{
    GLuint fbo;

    glGenRenderbuffers(2, rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, rbo[0]);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, w, h);
    glBindRenderbuffer(GL_RENDERBUFFER, rbo[1]);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, w, h);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbo[0]);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rbo[1]);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rbo[1]);
    return fbo;
}

// KHR-GL46.framebuffer_blit.scissor_blit: surface framebuffer -> textures at
// COLOR0, DEPTH and STENCIL (one D24S8 texture at both), scissored.
GPU_TEST(cts_findings, scissored_depth_stencil_blit_from_a_renderbuffer_framebuffer)
{
    GLuint rbo[2], src, dst, tex[2];
    GLfloat d_in = -1.0f, d_out = -1.0f;
    GLubyte s_in = 0xff, s_out = 0xff, c_in[4] = { 0 }, c_out[4] = { 0 };

    src = cts_surface_fbo(rbo, 64, 64);
    glClearColor(0.0f, 1.0f, 0.0f, 1.0f);
    glClearDepth(0.25);
    glClearStencil(1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    glGenTextures(2, tex);
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, 64, 64, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, NULL);
    glBindTexture(GL_TEXTURE_2D, 0);
    glGenFramebuffers(1, &dst);
    glBindFramebuffer(GL_FRAMEBUFFER, dst);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, tex[1], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D, tex[1], 0);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClearDepth(0.0);
    glClearStencil(0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, src);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, dst);
    glScissor(0, 0, 32, 32);
    glEnable(GL_SCISSOR_TEST);
    glBlitFramebuffer(0, 0, 64, 64, 0, 0, 64, 64,
                      GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDisable(GL_SCISSOR_TEST);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, dst);
    glReadPixels(16, 16, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, c_in);
    glReadPixels(48, 48, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, c_out);
    glReadPixels(16, 16, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d_in);
    glReadPixels(48, 48, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d_out);
    glReadPixels(16, 16, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &s_in);
    glReadPixels(48, 48, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &s_out);
    CHECK_MSG(c_in[1] == 255 && c_out[1] == 0, "green in %d out %d, want 255 and 0", c_in[1], c_out[1]);
    CHECK_MSG(d_in > 0.24f && d_in < 0.26f, "depth inside %g, want 0.25", d_in);
    CHECK_MSG(d_out < 0.01f, "depth outside %g, want 0", d_out);
    CHECK_MSG(s_in == 1 && s_out == 0, "stencil in %d out %d, want 1 and 0", s_in, s_out);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glClearColor(0, 0, 0, 0);
    glClearDepth(1.0);
    glDeleteFramebuffers(1, &src);
    glDeleteFramebuffers(1, &dst);
    glDeleteRenderbuffers(2, rbo);
    glDeleteTextures(2, tex);
}

// KHR-GL46.framebuffer_blit.multisampled_to_singlesampled_blit_depth_config_test:
// a multisampled D24S8 texture at DEPTH_STENCIL_ATTACHMENT, no colour, resolved
// into the surface framebuffer's depth.
GPU_TEST(cts_findings, multisampled_depth_blit_into_a_renderbuffer_framebuffer)
{
    GLuint rbo[2], src, dst, tex;
    GLfloat d = -1.0f;

    dst = cts_surface_fbo(rbo, 64, 64);
    glClearDepth(0.0);
    glClear(GL_DEPTH_BUFFER_BIT);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex);
    glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_DEPTH24_STENCIL8, 64, 64, GL_TRUE);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, 0);
    glGenFramebuffers(1, &src);
    glBindFramebuffer(GL_FRAMEBUFFER, src);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D_MULTISAMPLE, tex, 0);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    glClearDepth(0.75);
    glClear(GL_DEPTH_BUFFER_BIT);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, src);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, dst);
    glBlitFramebuffer(0, 0, 64, 64, 0, 0, 64, 64, GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, dst);
    glReadPixels(32, 32, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
    CHECK_MSG(d > 0.74f && d < 0.76f, "resolved depth %g, want 0.75", d);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glClearDepth(1.0);
    glDeleteFramebuffers(1, &src);
    glDeleteFramebuffers(1, &dst);
    glDeleteRenderbuffers(2, rbo);
    glDeleteTextures(1, &tex);
}

// Why the two CTS cases above fail under run-cts.sh's default config: with no
// --deqp-gl-config-name the CTS's FBO surface picks DEPTH32F_STENCIL8 (first
// in its list) for its stand-in default framebuffer, while the blit tests
// assume DEPTH24_STENCIL8 whenever the default framebuffer is an FBO. Blitting
// depth or stencil between different formats is INVALID_OPERATION (GL 4.6
// 18.3.1), so those failures are the CTS setup's. With
// --deqp-gl-config-name=rgba8888d24s8ms0 every framebuffer_blit case passes.
GPU_TEST(cts_findings, depth_stencil_blit_between_different_formats_is_refused)
{
    GLuint rbo[2], dst, src, ds;

    dst = cts_surface_fbo(rbo, 16, 16);
    glGenRenderbuffers(1, &ds);
    glBindRenderbuffer(GL_RENDERBUFFER, ds);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH32F_STENCIL8, 16, 16);
    glBindRenderbuffer(GL_RENDERBUFFER, 0);
    glGenFramebuffers(1, &src);
    glBindFramebuffer(GL_FRAMEBUFFER, src);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, ds);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, src);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, dst);
    glBlitFramebuffer(0, 0, 16, 16, 0, 0, 16, 16, GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);
    glBlitFramebuffer(0, 0, 16, 16, 0, 0, 16, 16, GL_STENCIL_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &src);
    glDeleteFramebuffers(1, &dst);
    glDeleteRenderbuffers(2, rbo);
    glDeleteRenderbuffers(1, &ds);
}

/*
 * test_framebuffer.c
 * MGL
 *
 * Renderbuffers and the direct state access framebuffer surface. Almost all of
 * this used to abort on call.
 */

#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"
#include "legacy_gl.h"

#include <dlfcn.h>
#include <locale.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <spawn.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define FW 64
#define FH 64

/* ---------- renderbuffers ---------- */

GPU_TEST(rbo, storage_and_query_roundtrip)
{
    GLuint rb = 0;
    GLint w = 0, h = 0, fmt = 0;

    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, FW, FH);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_WIDTH, &w);
    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_HEIGHT, &h);
    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_INTERNAL_FORMAT, &fmt);

    CHECK_EQ_INT(w, FW);
    CHECK_EQ_INT(h, FH);
    CHECK_EQ_UINT(fmt, GL_RGBA8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteRenderbuffers(1, &rb);
}

GPU_TEST(rbo, query_before_storage_is_legal)
{
    GLuint rb = 0;
    GLint w = -1;

    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);

    // no storage yet, so the image is 0x0 rather than an error
    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_WIDTH, &w);
    CHECK_EQ_INT(w, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteRenderbuffers(1, &rb);
}

GPU_TEST(rbo, depth_and_stencil_sizes_report)
{
    GLuint rb = 0;
    GLint d = -1, sten = -1;

    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, FW, FH);

    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_DEPTH_SIZE, &d);
    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_STENCIL_SIZE, &sten);

    CHECK_MSG(d >= 0, "depth size came back %d", d);
    CHECK_MSG(sten >= 0, "stencil size came back %d", sten);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteRenderbuffers(1, &rb);
}

GPU_TEST(rbo, respecifying_storage_replaces_the_image)
{
    GLuint rb = 0;
    GLint w = 0;

    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);

    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 16, 16);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 48, 48);

    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_WIDTH, &w);
    CHECK_EQ_INT(w, 48);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteRenderbuffers(1, &rb);
}

GPU_TEST(rbo, bad_target_and_size_error)
{
    GLuint rb = 0;

    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);

    glRenderbufferStorage(GL_TEXTURE_2D, GL_RGBA8, 16, 16);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, -1, 16);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteRenderbuffers(1, &rb);
}

GPU_TEST(rbo, attaches_to_a_framebuffer_and_clears)
{
    GLuint fbo = 0, rb = 0;
    unsigned char px[16 * 16 * 4];

    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 16, 16);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE)
    {
        glDeleteFramebuffers(1, &fbo);
        glDeleteRenderbuffers(1, &rb);
        SKIP("renderbuffer attachment not complete yet");
    }

    glViewport(0, 0, 16, 16);
    glClearColor(0.0f, 1.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, 16, 16, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    CHECK_MSG(px[1] > 200, "renderbuffer clear gave G = %d, want green", px[1]);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteRenderbuffers(1, &rb);
}

GPU_TEST(rbo, delete_unbinds_and_detaches)
{
    GLuint fbo = 0, rb = 0;

    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 16, 16);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);

    glDeleteRenderbuffers(1, &rb);
    CHECK_MSG(glIsRenderbuffer(rb) == GL_FALSE, "renderbuffer %u survived delete", rb);

    // the framebuffer must still be usable with the attachment gone
    glCheckFramebufferStatus(GL_FRAMEBUFFER);
    mgl_drain_errors();

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
}

/* ---------- DSA renderbuffers ---------- */

GPU_TEST(dsa_rbo, create_storage_and_query_without_binding)
{
    GLuint rb = 0;
    GLint w = 0, h = 0;

    glCreateRenderbuffers(1, &rb);
    CHECK_MSG(rb != 0, "glCreateRenderbuffers gave 0");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glNamedRenderbufferStorage(rb, GL_RGBA8, 32, 24);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetNamedRenderbufferParameteriv(rb, GL_RENDERBUFFER_WIDTH, &w);
    glGetNamedRenderbufferParameteriv(rb, GL_RENDERBUFFER_HEIGHT, &h);

    CHECK_EQ_INT(w, 32);
    CHECK_EQ_INT(h, 24);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteRenderbuffers(1, &rb);
}

GPU_TEST(dsa_rbo, unknown_name_errors)
{
    GLint w = 0;

    glNamedRenderbufferStorage(9999, GL_RGBA8, 16, 16);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glGetNamedRenderbufferParameteriv(9999, GL_RENDERBUFFER_WIDTH, &w);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
}

GPU_TEST(dsa_rbo, multisample_storage_accepted)
{
    GLuint rb = 0;
    GLint samples = -1;

    glCreateRenderbuffers(1, &rb);
    glNamedRenderbufferStorageMultisample(rb, 4, GL_RGBA8, 32, 32);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetNamedRenderbufferParameteriv(rb, GL_RENDERBUFFER_SAMPLES, &samples);
    CHECK_MSG(samples >= 0, "samples came back %d", samples);

    glDeleteRenderbuffers(1, &rb);
}

/* ---------- DSA framebuffers ---------- */

GPU_TEST(dsa_fbo, create_attach_and_check_without_binding)
{
    GLuint fbo = 0, tex = 0;
    GLenum status;

    glCreateFramebuffers(1, &fbo);
    CHECK_MSG(fbo != 0, "glCreateFramebuffers gave 0");

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, FW, FH);

    glNamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT0, tex, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    status = glCheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER);
    CHECK_MSG(status == GL_FRAMEBUFFER_COMPLETE,
              "named framebuffer status 0x%x, want COMPLETE", status);

    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

GPU_TEST(dsa_fbo, binding_is_left_alone_by_dsa_calls)
{
    GLuint a = 0, b = 0, tex = 0;
    GLint bound = -1;

    glGenFramebuffers(1, &a);
    glCreateFramebuffers(1, &b);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, FW, FH);

    glBindFramebuffer(GL_FRAMEBUFFER, a);

    // operating on b must not disturb the binding to a
    glNamedFramebufferTexture(b, GL_COLOR_ATTACHMENT0, tex, 0);
    glCheckNamedFramebufferStatus(b, GL_FRAMEBUFFER);

    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &bound);
    CHECK_MSG(bound == (GLint)a, "binding moved to %d, expected %u", bound, a);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &a);
    glDeleteFramebuffers(1, &b);
    glDeleteTextures(1, &tex);
    mgl_drain_errors();
}

GPU_TEST(dsa_fbo, named_renderbuffer_attachment)
{
    GLuint fbo = 0, rb = 0;

    glCreateFramebuffers(1, &fbo);
    glCreateRenderbuffers(1, &rb);
    glNamedRenderbufferStorage(rb, GL_RGBA8, 32, 32);

    glNamedFramebufferRenderbuffer(fbo, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteFramebuffers(1, &fbo);
    glDeleteRenderbuffers(1, &rb);
}

GPU_TEST(dsa_fbo, parameters_roundtrip)
{
    GLuint fbo = 0;
    GLint v = 0;

    glCreateFramebuffers(1, &fbo);

    glNamedFramebufferParameteri(fbo, GL_FRAMEBUFFER_DEFAULT_WIDTH, 128);
    glNamedFramebufferParameteri(fbo, GL_FRAMEBUFFER_DEFAULT_HEIGHT, 96);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetNamedFramebufferParameteriv(fbo, GL_FRAMEBUFFER_DEFAULT_WIDTH, &v);
    CHECK_EQ_INT(v, 128);

    glGetNamedFramebufferParameteriv(fbo, GL_FRAMEBUFFER_DEFAULT_HEIGHT, &v);
    CHECK_EQ_INT(v, 96);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glNamedFramebufferParameteri(fbo, GL_FRAMEBUFFER_DEFAULT_WIDTH, -1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteFramebuffers(1, &fbo);
}

GPU_TEST(dsa_fbo, draw_and_read_buffer_selection)
{
    GLuint fbo = 0, tex = 0;
    static const GLenum bufs[] = { GL_COLOR_ATTACHMENT0 };

    glCreateFramebuffers(1, &fbo);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, FW, FH);
    glNamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT0, tex, 0);

    glNamedFramebufferDrawBuffer(fbo, GL_COLOR_ATTACHMENT0);
    mgl_drain_errors();

    glNamedFramebufferDrawBuffers(fbo, 1, bufs);
    mgl_drain_errors();

    glNamedFramebufferReadBuffer(fbo, GL_COLOR_ATTACHMENT0);
    mgl_drain_errors();

    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

GPU_TEST(dsa_fbo, unknown_name_errors)
{
    GLint v = 0;

    glNamedFramebufferParameteri(9999, GL_FRAMEBUFFER_DEFAULT_WIDTH, 16);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glGetNamedFramebufferParameteriv(9999, GL_FRAMEBUFFER_DEFAULT_WIDTH, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
}

/* ---------- invalidate ---------- */

GPU_TEST(fbo_invalidate, accepts_valid_input)
{
    MGLTestTarget t;
    static const GLenum att[] = { GL_COLOR_ATTACHMENT0 };

    if (!mgl_target_create(&t, FW, FH, GL_RGBA8, 0)) SKIP("no target");

    mgl_target_bind(&t);

    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, att);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glInvalidateSubFramebuffer(GL_FRAMEBUFFER, 1, att, 0, 0, 8, 8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    mgl_target_destroy(&t);
}

GPU_TEST(fbo_invalidate, rejects_bad_input)
{
    static const GLenum att[] = { GL_COLOR_ATTACHMENT0 };

    glInvalidateFramebuffer(0x9999, 1, att);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glInvalidateFramebuffer(GL_FRAMEBUFFER, -1, att);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glInvalidateSubFramebuffer(GL_FRAMEBUFFER, 1, att, 0, 0, -1, 8);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
}

/* ---------- attachment queries ---------- */

GPU_TEST(fbo_query, attachment_object_type_and_name)
{
    MGLTestTarget t;
    GLint type = 0, name = 0;

    if (!mgl_target_create(&t, FW, FH, GL_RGBA8, 0)) SKIP("no target");

    mgl_target_bind(&t);

    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                          GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &type);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                          GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &name);

    CHECK_MSG(type == GL_TEXTURE, "attachment type 0x%x, want GL_TEXTURE", type);
    CHECK_MSG(name == (GLint)t.color, "attachment name %d, want %u", name, t.color);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    mgl_target_destroy(&t);
}

GPU_TEST(fbo_query, default_framebuffer_attachment_is_queryable)
{
    GLint type = -1;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_BACK_LEFT,
                                          GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &type);

    CHECK_MSG(type == GL_FRAMEBUFFER_DEFAULT, "default attachment type 0x%x", type);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

GPU_TEST(fbo_query, framebuffer_parameters_on_bound_object)
{
    GLuint fbo = 0;
    GLint v = 0;

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);

    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, 64);
    glGetFramebufferParameteriv(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, &v);

    CHECK_EQ_INT(v, 64);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetFramebufferParameteriv(GL_FRAMEBUFFER, 0x9999, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
}

GPU_TEST(fbo_query, bad_framebuffer_target_errors)
{
    GLint v = 0;

    glGetFramebufferParameteriv(0x9999, GL_FRAMEBUFFER_DEFAULT_WIDTH, &v);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glFramebufferParameteri(0x9999, GL_FRAMEBUFFER_DEFAULT_WIDTH, 16);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);
}

GPU_TEST(fbo_query, bad_texture_target_errors_not_aborts)
{
    GLuint fbo = 0, tex = 0;

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 16, 16);

    // GL_TEXTURE_3D is not a legal textarget for FramebufferTexture2D
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_3D, tex, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

/* Two textures take turns on one framebuffer; each keeps what it was given. */
GPU_TEST(framebuffer, swapped_attachments_keep_their_contents)
{
    GLuint tex[2], fbo = 0;

    glGenTextures(2, tex);

    for (int i = 0; i < 2; i++)
    {
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    }

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, 8, 8);

    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[1], 0);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    GLubyte px[4];

    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[0] == 255 && px[1] == 0, "first texture reads %u %u %u", px[0], px[1], px[2]);

    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[1], 0);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[0] == 0 && px[1] == 255, "second texture reads %u %u %u", px[0], px[1], px[2]);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(2, tex);
}

/* The same with a draw rather than a clear, the way the base vertex tests do it. */
GPU_TEST(framebuffer, swapped_attachments_keep_what_was_drawn)
{
    static const char *vs =
        "#version 430 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 430 core\n"
        "uniform vec4 c;\n"
        "out vec4 o;\n"
        "void main() { o = c; }\n";
    char log[1024] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    GLuint tex[2], fbo = 0, vbo = 0;
    GLuint vao = mgl_fullscreen_quad(&vbo);

    glGenTextures(2, tex);

    for (int i = 0; i < 2; i++)
    {
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
    }

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, 8, 8);
    glUseProgram(prog);
    glClearColor(0, 0, 0, 1);

    for (int i = 0; i < 2; i++)
    {
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[i], 0);
        glClear(GL_COLOR_BUFFER_BIT);
        glUniform4f(glGetUniformLocation(prog, "c"), i ? 0.0f : 1.0f, i ? 1.0f : 0.0f, 0.0f, 1.0f);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }

    GLubyte px[4];

    for (int i = 0; i < 2; i++)
    {
        glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[i], 0);
        glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        CHECK_MSG(px[i ? 1 : 0] == 255 && px[i ? 0 : 1] == 0,
                  "texture %d reads %u %u %u", i, px[0], px[1], px[2]);
    }

    glUseProgram(0);
    glDeleteProgram(prog);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(2, tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
}

// glBindFramebuffer of the framebuffer already bound skips the render pass
// change, unless its attachments changed since: then the next draw has to go
// into the new texture.
GPU_TEST(framebuffer, reattaching_on_the_bound_framebuffer_then_rebinding_it_draws_to_the_new_texture)
{
    static const char *vs =
        "#version 430 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 430 core\n"
        "uniform vec4 c;\n"
        "out vec4 o;\n"
        "void main() { o = c; }\n";
    char log[1024] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    GLuint tex[2], fbo = 0, vbo = 0;
    GLuint vao = mgl_fullscreen_quad(&vbo);
    GLubyte px[4];

    glGenTextures(2, tex);
    for (int i = 0; i < 2; i++)
    {
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
    }

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0);
    glViewport(0, 0, 8, 8);
    glUseProgram(prog);
    glUniform4f(glGetUniformLocation(prog, "c"), 1.0f, 0.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[1], 0);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glUniform4f(glGetUniformLocation(prog, "c"), 0.0f, 1.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[0] == 0 && px[1] == 255, "new texture reads %u %u %u, want green", px[0], px[1], px[2]);

    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[0] == 255 && px[1] == 0, "old texture reads %u %u %u, want red", px[0], px[1], px[2]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(2, tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
}

/* ---------- completeness is actually worked out ---------- */

// glCheckFramebufferStatus answered COMPLETE for everything, and read colour
// attachment 0's texture whether or not one was there.

static GLuint tex2D(GLenum internalformat, GLsizei w, GLsizei h)
{
    GLuint t = 0;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexStorage2D(GL_TEXTURE_2D, 1, internalformat, w, h);

    return t;
}

GPU_TEST(framebuffer_status, nothing_attached_is_missing_an_attachment)
{
    GLuint fbo = 0;

    glCreateFramebuffers(1, &fbo);
    CHECK_EQ_UINT(glCheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER),
                  GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT);

    // unless the defaults say how big it is
    glNamedFramebufferParameteri(fbo, GL_FRAMEBUFFER_DEFAULT_WIDTH, 16);
    glNamedFramebufferParameteri(fbo, GL_FRAMEBUFFER_DEFAULT_HEIGHT, 16);
    CHECK_EQ_UINT(glCheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);

    glDeleteFramebuffers(1, &fbo);
}

GPU_TEST(framebuffer_status, a_depth_image_in_a_colour_slot_is_incomplete)
{
    GLuint fbo = 0, depth = tex2D(GL_DEPTH_COMPONENT24, 16, 16);

    glCreateFramebuffers(1, &fbo);
    glNamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT0, depth, 0);
    CHECK_EQ_UINT(glCheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER),
                  GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);

    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &depth);
}

GPU_TEST(framebuffer_status, a_layer_past_the_end_is_incomplete)
{
    GLuint fbo = 0, arr = 0;

    glGenTextures(1, &arr);
    glBindTexture(GL_TEXTURE_2D_ARRAY, arr);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, 16, 16, 2);

    glCreateFramebuffers(1, &fbo);
    glNamedFramebufferTextureLayer(fbo, GL_COLOR_ATTACHMENT0, arr, 0, 1);
    CHECK_EQ_UINT(glCheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);

    glNamedFramebufferTextureLayer(fbo, GL_COLOR_ATTACHMENT0, arr, 0, 2);
    CHECK_EQ_UINT(glCheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER),
                  GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);

    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &arr);
}

GPU_TEST(framebuffer_status, a_layered_and_a_flat_attachment_do_not_mix)
{
    GLuint fbo = 0, arr = 0, flat = tex2D(GL_RGBA8, 16, 16);

    glGenTextures(1, &arr);
    glBindTexture(GL_TEXTURE_2D_ARRAY, arr);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, 16, 16, 2);

    glCreateFramebuffers(1, &fbo);
    glNamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT0, arr, 0);   // every layer
    glNamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT1, flat, 0);
    CHECK_EQ_UINT(glCheckNamedFramebufferStatus(fbo, GL_FRAMEBUFFER),
                  GL_FRAMEBUFFER_INCOMPLETE_LAYER_TARGETS);

    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &arr);
    glDeleteTextures(1, &flat);
}

GPU_TEST(framebuffer_status, clearing_an_incomplete_framebuffer_is_an_error_not_a_crash)
{
    GLuint fbo = 0;
    static const GLfloat red[4] = { 1, 0, 0, 1 };

    glCreateFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);

    glClear(GL_COLOR_BUFFER_BIT);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_FRAMEBUFFER_OPERATION);

    glClearBufferfv(GL_COLOR, 0, red);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_FRAMEBUFFER_OPERATION);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
}

// Metal pairs a packed depth-stencil image only with itself, so depth from
// one image and stencil from another went on to a pipeline Metal's own
// validation aborts the process over. GL lets the driver answer UNSUPPORTED,
// and a draw into it has to be refused.
GPU_TEST(framebuffer_status, depth_and_stencil_from_different_images_are_unsupported)
{
    GLuint fbo = 0, rb[3] = { 0 }, vao, vbo, prog;
    char log[512];

    prog = mgl_build_program("#version 430 core\nlayout(location = 0) in vec2 p;\n"
                             "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n",
                             "#version 430 core\nout vec4 o;\nvoid main() { o = vec4(1.0); }\n",
                             log, sizeof log);

    glGenRenderbuffers(3, rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb[0]);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 16, 16);
    glBindRenderbuffer(GL_RENDERBUFFER, rb[1]);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, 16, 16);
    glBindRenderbuffer(GL_RENDERBUFFER, rb[2]);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, 16, 16);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb[0]);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rb[1]);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb[2]);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_UNSUPPORTED);

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glViewport(0, 0, 16, 16);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_FRAMEBUFFER_OPERATION);

    // the same packed image in both slots is fine
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rb[1]);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteRenderbuffers(3, rb);
}

// A renderbuffer deleted while attached to a framebuffer that is not bound
// was freed and left behind in that framebuffer, and the next status check
// read through the dangling pointer.
GPU_TEST(framebuffer_status, deleting_an_attached_renderbuffer_leaves_no_dangling_image)
{
    GLuint fbo = 0, rb = 0;

    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 16, 16);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteRenderbuffers(1, &rb);

    // allocations that would reuse the freed memory
    for (int i = 0; i < 64; i++)
    {
        GLuint t = 0;

        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_2D, t);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);
        glDeleteTextures(1, &t);
    }

    // GL keeps the image alive for a framebuffer that was not bound when it
    // was deleted, so it is still complete -- and still reads real memory
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    mgl_drain_errors();

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
}

// A texture deleted while attached to the bound framebuffer leaves it, as GL
// says, and the next pass has nothing stale to set up. The pass raised
// GL_INVALID_FRAMEBUFFER_OPERATION, and the next glGetError reported it.
GPU_TEST(framebuffer, deleting_an_attached_texture_detaches_it)
{
    GLuint fbo, tex, status_tex;
    GLint name = -1;

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 16, 16);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glClearBufferuiv(GL_COLOR, 0, (const GLuint[]){ 1, 0, 0, 0 });
    glFinish();

    glDeleteTextures(1, &tex);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                          GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &name);
    CHECK_EQ_INT(name, 0);

    // anything that sets up a pass now
    glGenTextures(1, &status_tex);
    glFinish();
    glDeleteFramebuffers(1, &fbo);
    glFinish();
    glDeleteTextures(1, &status_tex);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// A blit naming colour between framebuffers with no colour image leaves the
// colour bit out and still copies depth, GL 4.6 18.3.1. It raised
// GL_INVALID_FRAMEBUFFER_OPERATION and copied nothing.
GPU_TEST(framebuffer, a_blit_without_colour_images_ignores_the_colour_bit)
{
    GLuint fbo[2], rbo[2];
    GLfloat depth = -1.0f;

    glGenFramebuffers(2, fbo);
    glGenRenderbuffers(2, rbo);

    for (int i = 0; i < 2; i++)
    {
        glBindRenderbuffer(GL_RENDERBUFFER, rbo[i]);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, 8, 8);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rbo[i]);
        glDrawBuffer(GL_NONE);
        glReadBuffer(GL_NONE);
        glClearDepth(i == 0 ? 0.25 : 1.0);
        glClear(GL_DEPTH_BUFFER_BIT);
    }

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[0]);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo[1]);
    glBlitFramebuffer(0, 0, 8, 8, 0, 0, 8, 8, GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[1]);
    glReadPixels(4, 4, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &depth);
    CHECK_MSG(depth > 0.24f && depth < 0.26f, "depth read %g, want 0.25", depth);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glClearDepth(1.0);
    glDeleteFramebuffers(2, fbo);
    glDeleteRenderbuffers(2, rbo);
}

// A blit obeys the scissor test, GL 4.6 18.3.1
GPU_TEST(framebuffer, a_blit_obeys_the_scissor)
{
    GLuint fbo[2], tex[2];
    GLubyte inside[4] = { 0 }, outside[4] = { 0 };

    glGenFramebuffers(2, fbo);
    glGenTextures(2, tex);

    for (int i = 0; i < 2; i++)
    {
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[i], 0);
        glClearColor(0.0f, i == 0 ? 1.0f : 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
    }

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[0]);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo[1]);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 4, 4);
    glBlitFramebuffer(0, 0, 8, 8, 0, 0, 8, 8, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glDisable(GL_SCISSOR_TEST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[1]);
    glReadPixels(1, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, inside);
    glReadPixels(6, 6, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, outside);
    CHECK_MSG(inside[1] == 255, "inside the scissor green is %d, want 255", inside[1]);
    CHECK_MSG(outside[1] == 0, "outside the scissor green is %d, want 0", outside[1]);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glClearColor(0, 0, 0, 0);
    glDeleteFramebuffers(2, fbo);
    glDeleteTextures(2, tex);
}

// GL_CLAMP_READ_COLOR starts as GL_FIXED_ONLY, which clamps a signed
// normalised buffer's colours to [0, 1] when read as floats
GPU_TEST(framebuffer, reads_from_snorm_clamp_by_default)
{
    GLuint fbo, tex;
    GLint mode = 0;
    GLfloat v = 99.0f;

    glGetIntegerv(GL_CLAMP_READ_COLOR, &mode);
    CHECK_EQ_INT(mode, GL_FIXED_ONLY);

    glGenFramebuffers(1, &fbo);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R8_SNORM, 4, 4);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glClearColor(-0.5f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glReadPixels(1, 1, 1, 1, GL_RED, GL_FLOAT, &v);
    CHECK_MSG(v == 0.0f, "clamped read gave %g, want 0", v);

    glClampColor(GL_CLAMP_READ_COLOR, GL_FALSE);
    glReadPixels(1, 1, 1, 1, GL_RED, GL_FLOAT, &v);
    CHECK_MSG(v < -0.49f && v > -0.51f, "unclamped read gave %g, want -0.5", v);
    glClampColor(GL_CLAMP_READ_COLOR, GL_FIXED_ONLY);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glClearColor(0, 0, 0, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

// Clearing one level and layer of a mipmapped depth-stencil array must reach
// the texture itself, not just a view of it.
GPU_TEST(framebuffer, depth_stencil_array_layers_clear_into_the_texture)
{
    static const GLint picks[2][2] = { { 0, 0 }, { 1, 0 } };
    static GLuint texels[256 * 256];
    GLuint tex, fbo;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_ARRAY, tex);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 8, GL_DEPTH24_STENCIL8, 256, 256, 1);
    glCreateFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);

    for (int k = 0; k < 2; k++)
    {
        GLint level = picks[k][0], layer = picks[k][1], size = 256 >> level, st = -1;
        GLfloat d = -1;

        glNamedFramebufferTextureLayer(fbo, GL_DEPTH_STENCIL_ATTACHMENT, tex, level, layer);
        glClearDepth(0.5);
        glClearStencil(7 + k);
        glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        glReadPixels(0, 0, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
        glReadPixels(0, 0, 1, 1, GL_STENCIL_INDEX, GL_INT, &st);
        CHECK_MSG(st == 7 + k && fabsf(d - 0.5f) < 0.01f, "level %d layer %d read depth %g stencil %d, want 0.5 and %d",
                  level, layer, d, st, 7 + k);

        glGetTexImage(GL_TEXTURE_2D_ARRAY, level, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, texels);
        CHECK_MSG((texels[layer * size * size] & 0xff) == (GLuint)(7 + k),
                  "level %d layer %d holds stencil %u, want %d", level, layer, texels[layer * size * size] & 0xff, 7 + k);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

// Blits into and out of the default framebuffer, from a multisampled image
// too, keep the picture the right way up
GPU_TEST(framebuffer, blits_reach_the_default_framebuffer)
{
    for (int ms = 0; ms < 2; ms++)
    {
        GLenum target = ms ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D;
        GLuint tex[2], fbo[2];
        GLubyte low[4] = { 0 }, high[4] = { 0 };

        glGenTextures(2, tex);
        glGenFramebuffers(2, fbo);
        glBindTexture(target, tex[0]);
        if (ms)
            glTexStorage2DMultisample(target, 2, GL_RGBA8, 32, 32, GL_TRUE);
        else
            glTexStorage2D(target, 1, GL_RGBA8, 32, 32);
        glBindTexture(GL_TEXTURE_2D, tex[1]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 32, 32);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, target, tex[0], 0);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[1], 0);

        // red below the middle, green above
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, 32, 16);
        glClearColor(1, 0, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glScissor(0, 16, 32, 16);
        glClearColor(0, 1, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glDisable(GL_SCISSOR_TEST);

        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[0]);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
        glBlitFramebuffer(0, 0, 32, 32, 0, 0, 32, 32, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glReadPixels(8, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, low);
        glReadPixels(8, 28, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, high);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        CHECK_MSG(low[0] == 255 && low[1] == 0 && high[0] == 0 && high[1] == 255,
                  "samples %d: window read %u,%u low and %u,%u high", ms ? 2 : 1, low[0], low[1], high[0], high[1]);

        // and back out into a texture
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo[1]);
        glBlitFramebuffer(0, 0, 32, 32, 0, 0, 32, 32, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
        glReadPixels(8, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, low);
        glReadPixels(8, 28, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, high);
        CHECK_MSG(low[0] == 255 && high[1] == 255, "samples %d: copied back %u low and %u high",
                  ms ? 2 : 1, low[0], high[1]);

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(2, fbo);
        glDeleteTextures(2, tex);
    }
    glClearColor(0, 0, 0, 0);
}

// A stretched blit into another format keeps the bottom row at the bottom
GPU_TEST(framebuffer, stretched_blits_keep_rows_in_order)
{
    GLuint tex[2], fbo[2];
    GLubyte low[4] = { 0 }, high[4] = { 0 };

    glGenTextures(2, tex);
    glGenFramebuffers(2, fbo);
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 32, 32);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA16F, 64, 64);
    for (int i = 0; i < 2; i++)
    {
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[i], 0);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 32, 16);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glScissor(0, 16, 32, 16);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[0]);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo[1]);
    glBlitFramebuffer(0, 0, 32, 32, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, low);
    glReadPixels(8, 56, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, high);
    CHECK_MSG(low[0] == 255 && low[1] == 0 && high[0] == 0 && high[1] == 255,
              "read %u,%u at the bottom and %u,%u at the top", low[0], low[1], high[0], high[1]);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(2, fbo);
    glDeleteTextures(2, tex);
    glClearColor(0, 0, 0, 0);
}

// A blit drawn into part of a target (here into another format, so it is
// drawn, not copied) leaves the rest of the target as it was; one over all of
// it replaces every pixel. Reads the whole target, not a sample of it.
static GLuint blit_fbo(GLuint *tex, GLenum format, int size)
{
    GLuint fbo;

    glGenTextures(1, tex);
    glBindTexture(GL_TEXTURE_2D, *tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, format, size, size);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, *tex, 0);
    return fbo;
}

// how many pixels of the 64x64 target are green inside [x0,x1)x[y0,y1) and blue outside it
static int blit_count_right(GLuint fbo, int x0, int y0, int x1, int y1)
{
    static GLubyte px[64 * 64 * 4];
    int right = 0;

    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glReadPixels(0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, px);
    for (int y = 0; y < 64; y++)
        for (int x = 0; x < 64; x++)
        {
            const GLubyte *p = px + (y * 64 + x) * 4;
            int in = x >= x0 && x < x1 && y >= y0 && y < y1;

            if (in ? (p[0] < 8 && p[1] > 247 && p[2] < 8) : (p[0] < 8 && p[1] < 8 && p[2] > 247))
                right++;
        }
    return right;
}

GPU_TEST(framebuffer, a_drawn_blit_over_part_of_the_target_keeps_the_rest)
{
    GLuint stex, dtex, src = blit_fbo(&stex, GL_RGBA8, 32), dst = blit_fbo(&dtex, GL_RGBA16F, 64);
    // destination rectangles, and one set by the scissor around a whole-target blit
    static const int rects[4][4] = { { 16, 16, 48, 48 }, { 0, 0, 64, 32 }, { 0, 0, 32, 64 }, { 8, 0, 64, 64 } };

    glBindFramebuffer(GL_FRAMEBUFFER, src);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    for (int i = 0; i < 4; i++)
    {
        const int *r = rects[i];

        glBindFramebuffer(GL_FRAMEBUFFER, dst);
        glClearColor(0, 0, 1, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, src);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, dst);
        if (i == 3)
        {
            glEnable(GL_SCISSOR_TEST);
            glScissor(r[0], r[1], r[2] - r[0], r[3] - r[1]);
            glBlitFramebuffer(0, 0, 32, 32, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glDisable(GL_SCISSOR_TEST);
        }
        else
            glBlitFramebuffer(0, 0, 32, 32, r[0], r[1], r[2], r[3], GL_COLOR_BUFFER_BIT, GL_NEAREST);

        int right = blit_count_right(dst, r[0], r[1], r[2], r[3]);
        CHECK_MSG(right == 64 * 64, "blit %d into (%d,%d)-(%d,%d): %d of 4096 pixels right",
                  i, r[0], r[1], r[2], r[3], right);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &src);
    glDeleteFramebuffers(1, &dst);
    glDeleteTextures(1, &stex);
    glDeleteTextures(1, &dtex);
    glClearColor(0, 0, 0, 0);
}

GPU_TEST(framebuffer, a_drawn_blit_over_all_of_the_target_replaces_it)
{
    GLuint stex, dtex, src = blit_fbo(&stex, GL_RGBA8, 32), dst = blit_fbo(&dtex, GL_RGBA16F, 64);

    glBindFramebuffer(GL_FRAMEBUFFER, src);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    // stretched with either filter
    for (int i = 0; i < 2; i++)
    {
        glBindFramebuffer(GL_FRAMEBUFFER, dst);
        glClearColor(0, 0, 1, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, src);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, dst);
        if (i == 0)
            glBlitFramebuffer(0, 0, 32, 32, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        else
            glBlitFramebuffer(0, 0, 32, 32, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_LINEAR);

        int right = blit_count_right(dst, 0, 0, 64, 64);
        CHECK_MSG(right == 64 * 64, "blit %d over the whole target: %d of 4096 pixels green", i, right);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &src);
    glDeleteFramebuffers(1, &dst);
    glDeleteTextures(1, &stex);
    glDeleteTextures(1, &dtex);
    glClearColor(0, 0, 0, 0);
}

// Each sample of a multisampled stencil texture keeps the value its own
// draw wrote, through the sample mask, and texelFetch reads it back
GPU_TEST(framebuffer, multisampled_stencil_keeps_each_sample)
{
    static const char *vs =
        "#version 330 core\nlayout(location = 0) in vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs_any = "#version 330 core\nout vec4 o;\nvoid main() { o = vec4(1.0); }\n";
    static const char *fs_check =
        "#version 330 core\nuniform usampler2DMS s;\nout vec4 o;\n"
        "void main() { o = vec4(float(texelFetch(s, ivec2(0), 0).r), float(texelFetch(s, ivec2(0), 1).r),\n"
        "                       float(texelFetch(s, ivec2(0), 2).r), float(texelFetch(s, ivec2(0), 3).r)) / 255.0; }\n";
    static const GLubyte ref[4] = { 0, 64, 128, 255 };
    char log[1024] = "";
    GLuint draw = mgl_build_program(vs, fs_any, log, sizeof log);
    GLuint check = mgl_build_program(vs, fs_check, log, sizeof log);
    GLuint tex, fbo, vao, vbo;
    MGLTestTarget target;
    GLubyte px[4];
    unsigned char *img;

    CHECK_MSG(draw && check, "did not build: %s", log);
    if (!draw || !check || !mgl_target_create(&target, 2, 2, GL_RGBA8, 0))
        return;

    vao = mgl_fullscreen_quad(&vbo);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex);
    glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_STENCIL_INDEX8, 2, 2, GL_TRUE);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_STENCIL_ATTACHMENT, GL_TEXTURE_2D_MULTISAMPLE, tex, 0);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);

    glUseProgram(draw);
    glViewport(0, 0, 2, 2);
    glStencilOp(GL_REPLACE, GL_REPLACE, GL_REPLACE);
    glEnable(GL_STENCIL_TEST);
    glClearStencil(1);
    glClear(GL_STENCIL_BUFFER_BIT);
    glEnable(GL_SAMPLE_MASK);
    for (int s = 0; s < 4; s++)
    {
        glSampleMaski(0, 1u << s);
        glStencilFunc(GL_ALWAYS, ref[s], ~0u);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    glDisable(GL_SAMPLE_MASK);
    glDisable(GL_STENCIL_TEST);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    glClearStencil(0);

    mgl_target_bind(&target);
    glUseProgram(check);
    glUniform1i(glGetUniformLocation(check, "s"), 0);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    img = mgl_read_rgba8(&target);
    mgl_pixel_at(img, &target, 0, 0, px);
    free(img);
    CHECK_MSG(px[0] == 0 && px[1] == 64 && px[2] == 128 && px[3] == 255,
              "samples read %u %u %u %u, want 0 64 128 255", px[0], px[1], px[2], px[3]);

    glUseProgram(0);
    glSampleMaski(0, ~0u);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(draw);
    glDeleteProgram(check);
    mgl_target_destroy(&target);
}

// gl_FragCoord counts from the bottom left on the default framebuffer too
GPU_TEST(framebuffer, default_framebuffer_frag_coord_from_bottom)
{
    static const char *vs =
        "#version 420 core\nlayout(location = 0) in vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 420 core\nout vec4 o;\nvoid main() { o = vec4(gl_FragCoord.xy / 255.0, 0.0, 1.0); }\n";
    char log[512] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log), vao, vbo;
    GLubyte px[4] = { 0 };

    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog)
        return;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 8, 8);
    glUseProgram(prog);
    vao = mgl_fullscreen_quad(&vbo);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glReadPixels(3, 5, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[0] == 4 && px[1] == 6, "pixel (3, 5) saw gl_FragCoord %u, %u, want 3.5, 5.5", px[0], px[1]);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
}

GPU_TEST(framebuffer, a_level_the_texture_lacks_is_incomplete_not_an_error)
{
    GLuint tex, fbo;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    mgl_drain_errors();

    // 16x16 has levels 0 to 4; 6 is still a level some 2D texture can have
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_INCOMPLETE_ATTACHMENT);

    // past log2 of the largest size is an error
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 30);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    // and an immutable texture has only the levels it was given
    GLuint fixed;
    glGenTextures(1, &fixed);
    glBindTexture(GL_TEXTURE_2D, fixed);
    glTexStorage2D(GL_TEXTURE_2D, 2, GL_RGBA8, 16, 16);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, fixed, 2);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glDeleteTextures(1, &fixed);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

GPU_TEST(framebuffer, adding_a_level_keeps_what_was_copied)
{
    GLuint src, tex, fbo;
    GLubyte px[4 * 4 * 4] = { 0 };

    glGenTextures(1, &src);
    glBindTexture(GL_TEXTURE_2D, src);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, src, 0);
    glViewport(0, 0, 4, 4);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 0, 0, 4, 4, 0);

    // a new level keeps what was copied into the old one
    glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[0] == 0 && px[1] == 255 && px[3] == 255, "level 0 reads %d %d %d %d", px[0], px[1], px[2], px[3]);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &src);
    glDeleteTextures(1, &tex);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

GPU_TEST(framebuffer, a_linear_blit_of_depth_is_an_error)
{
    mgl_drain_errors();
    glBlitFramebuffer(0, 0, 4, 4, 0, 0, 8, 8, GL_DEPTH_BUFFER_BIT, GL_LINEAR);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glBlitFramebuffer(0, 0, 4, 4, 0, 0, 8, 8, GL_COLOR_BUFFER_BIT | GL_STENCIL_BUFFER_BIT, GL_LINEAR);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
}

GPU_TEST(framebuffer, blits_depth_and_stencil_out_of_the_window)
{
    GLuint tex, fbo, packed[16] = { 0 };

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 4, 4);
    glClearDepth(0.25);
    glClearStencil(7);
    glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, 4, 4, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, NULL);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, tex, 0);

    glBlitFramebuffer(0, 0, 4, 4, 0, 0, 4, 4, GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetTexImage(GL_TEXTURE_2D, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, packed);
    double depth = (packed[0] >> 8) / 16777215.0;
    CHECK_MSG(depth > 0.24 && depth < 0.26 && (packed[0] & 0xff) == 7, "reads depth %f stencil %u", depth,
              packed[0] & 0xff);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glClearDepth(1.0);
    glClearStencil(0);
}

GPU_TEST(framebuffer, layer_and_default_size_rules)
{
    GLuint tex[2], fbo;
    GLint most = 0;

    glGenTextures(2, tex);
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex[1]);
    glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 4, 4, GL_TRUE);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    mgl_drain_errors();

    // only a texture with layers or faces takes a layer
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex[0], 0, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex[1], 0, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glGetIntegerv(GL_MAX_FRAMEBUFFER_WIDTH, &most);
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, most);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, most + 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);
    glGetIntegerv(GL_MAX_FRAMEBUFFER_SAMPLES, &most);
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_SAMPLES, most + 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(2, tex);
}

static GLuint colorFbo(GLenum target, GLenum internalformat, GLsizei w, GLsizei h, GLuint *tex)
{
    GLuint fbo;

    glGenTextures(1, tex);
    glBindTexture(GL_TEXTURE_2D, *tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, internalformat, w, h);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(target, fbo);
    glFramebufferTexture2D(target, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, *tex, 0);
    return fbo;
}

GPU_TEST(framebuffer, blit_format_rules_and_mirroring)
{
    GLuint tex[3], fbo[3];
    GLubyte px[4 * 4 * 4];

    fbo[0] = colorFbo(GL_READ_FRAMEBUFFER, GL_RGBA8, 4, 4, &tex[0]);
    fbo[1] = colorFbo(GL_DRAW_FRAMEBUFFER, GL_RGBA8, 4, 4, &tex[1]);

    // the left column of the source red, the rest black
    for (int i = 0; i < 16; i++)
    {
        px[i * 4 + 0] = i % 4 == 0 ? 255 : 0;
        px[i * 4 + 1] = px[i * 4 + 2] = 0;
        px[i * 4 + 3] = 255;
    }
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, px);

    // a destination given right to left mirrors the copy
    glBlitFramebuffer(0, 0, 4, 4, 4, 0, 0, 4, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[3 * 4] == 255 && px[0] == 0, "right column %d, left column %d", px[3 * 4], px[0]);

    // integer and normalised colour do not mix, and integers are not filtered
    fbo[2] = colorFbo(GL_DRAW_FRAMEBUFFER, GL_RGBA32UI, 4, 4, &tex[2]);
    glBlitFramebuffer(0, 0, 4, 4, 0, 0, 4, 4, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[2]);
    glBlitFramebuffer(0, 0, 4, 4, 0, 0, 2, 2, GL_COLOR_BUFFER_BIT, GL_LINEAR);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(3, fbo);
    glDeleteTextures(3, tex);
}

GPU_TEST(framebuffer, scissored_clears_keep_the_earlier_clear)
{
    GLubyte px[8 * 8 * 4];

    // the window's framebuffer
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 2, 2);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glScissor(6, 6, 2, 2);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    // wholly off the target, so nothing
    glScissor(-20, -20, 10, 10);
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);

    glReadPixels(0, 0, 8, 8, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[0] == 255 && px[1] == 0, "corner %d %d %d", px[0], px[1], px[2]);
    CHECK_MSG(px[(4 * 8 + 4) * 4 + 1] == 255 && px[(4 * 8 + 4) * 4 + 2] == 0, "middle %d %d %d",
              px[(4 * 8 + 4) * 4], px[(4 * 8 + 4) * 4 + 1], px[(4 * 8 + 4) * 4 + 2]);
    CHECK_MSG(px[(7 * 8 + 7) * 4 + 2] == 255, "far corner %d %d %d", px[(7 * 8 + 7) * 4],
              px[(7 * 8 + 7) * 4 + 1], px[(7 * 8 + 7) * 4 + 2]);

    glClearColor(0, 0, 0, 0);
}

GPU_TEST(framebuffer, read_and_bind_rules)
{
    GLuint tex, rbo, fbo = 0;
    GLint bound = -1;
    GLubyte px[4];

    glBindFramebuffer(GL_RENDERBUFFER, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_ENUM);
    glDeleteFramebuffers(-1, &fbo);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    // a multisampled framebuffer is read through a blit
    glGenRenderbuffers(1, &rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, rbo);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_RGBA8, 4, 4);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbo);
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);

    // deleting the bound framebuffer binds the window
    glDeleteFramebuffers(1, &fbo);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &bound);
    CHECK_EQ_INT(bound, 0);

    // too big for any texture
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glCompressedTexImage2D(GL_TEXTURE_2D, 0, GL_COMPRESSED_RGBA8_ETC2_EAC, 16385 * 4, 4, 0, 16385 * 16, NULL);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_VALUE);

    glDeleteTextures(1, &tex);
    glDeleteRenderbuffers(1, &rbo);
}

GPU_TEST(framebuffer, rgb_formats_keep_alpha_at_one)
{
    GLuint rbo, fbo;
    GLubyte px[4] = { 0 };
    GLint most = 0, levels = 0;

    glGenRenderbuffers(1, &rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, rbo);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGB8, 4, 4);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbo);

    glClearColor(1, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[0] == 255 && px[3] == 255, "reads %d %d %d %d", px[0], px[1], px[2], px[3]);

    // the smallest level a texture could have can be attached
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &most);
    for (GLint m = most; m > 1; m >>= 1)
        levels++;
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, tex, levels);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteRenderbuffers(1, &rbo);
    glDeleteTextures(1, &tex);
}

GPU_TEST(framebuffer, a_depth_only_blit_keeps_the_stencil)
{
    GLuint rb[2], fbo[2];
    GLubyte st = 0;

    glGenRenderbuffers(2, rb);
    glGenFramebuffers(2, fbo);
    for (int i = 0; i < 2; i++)
    {
        glBindRenderbuffer(GL_RENDERBUFFER, rb[i]);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, 4, 4);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rb[i]);
        glClearStencil(i ? 7 : 3);
        glClearDepth(i ? 1.0 : 0.25);
        glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    }

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[0]);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo[1]);
    glBlitFramebuffer(0, 0, 4, 4, 0, 0, 4, 4, GL_DEPTH_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[1]);
    glReadPixels(1, 1, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &st);
    CHECK_EQ_INT(st, 7);

    glClearStencil(0);
    glClearDepth(1.0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(2, fbo);
    glDeleteRenderbuffers(2, rb);
}

// a framebuffer with no attachments and a sample count Metal lacks still draws
GPU_TEST(framebuffer, no_attachments_with_three_samples_draws)
{
    static const char *VS =
        "#version 450 core\n"
        "void main() {\n"
        "    vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;\n"
        "    gl_Position = vec4(p, 0.0, 1.0);\n"
        "}\n";
    static const char *FS = "#version 450 core\nout vec4 o;\nvoid main() { o = vec4(1.0); }\n";
    char log[1024] = { 0 };
    GLuint prog = mgl_build_program(VS, FS, log, sizeof log), fbo, vao, q;
    GLuint passed = 0;
    GLint samples = 0;

    CHECK_MSG(prog != 0, "%s", log);
    if (!prog)
        return;

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, 32);
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_HEIGHT, 32);
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_SAMPLES, 3);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    glGetIntegerv(GL_SAMPLES, &samples);
    CHECK(samples >= 3);

    glViewport(0, 0, 32, 32);
    glUseProgram(prog);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenQueries(1, &q);
    glBeginQuery(GL_ANY_SAMPLES_PASSED, q);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glEndQuery(GL_ANY_SAMPLES_PASSED);
    glGetQueryObjectuiv(q, GL_QUERY_RESULT, &passed);
    CHECK_EQ_UINT(passed, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteQueries(1, &q);
    glDeleteVertexArrays(1, &vao);
    glUseProgram(0);
    glDeleteProgram(prog);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
}

GPU_TEST(framebuffer, draws_into_an_rgb9_e5_renderbuffer)
{
    static const char *VS =
        "#version 450 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *FS = "#version 450 core\nout vec4 o;\nvoid main() { o = vec4(0.5, 0.25, 2.0, 1.0); }\n";
    char log[1024] = { 0 };
    GLuint prog = mgl_build_program(VS, FS, log, sizeof log), rbo, fbo, vao, vbo;
    GLfloat px[3] = { 0 };

    CHECK_MSG(prog != 0, "%s", log);
    if (!prog)
        return;

    glGenRenderbuffers(1, &rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, rbo);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGB9_E5, 8, 8);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbo);

    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE)
    {
        glViewport(0, 0, 8, 8);
        glUseProgram(prog);
        vao = mgl_fullscreen_quad(&vbo);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glReadPixels(4, 4, 1, 1, GL_RGB, GL_FLOAT, px);
        CHECK_MSG(px[0] == 0.5f && px[1] == 0.25f && px[2] == 2.0f, "read %f %f %f", px[0], px[1], px[2]);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteRenderbuffers(1, &rbo);
}

// fill a renderbuffer, delete it and make another the same size, which Metal
// tends to give the same memory
static GLuint leftover_rbo(GLsizei samples, GLuint fbo)
{
    GLuint rb = 0;

    for (int pass = 0; pass < 2; pass++)
    {
        glGenRenderbuffers(1, &rb);
        glBindRenderbuffer(GL_RENDERBUFFER, rb);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_RGBA8, 256, 256);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
        if (pass == 1)
            break;
        glViewport(0, 0, 256, 256);
        glClearColor(1.0f, 0.0f, 1.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glFinish();
        glDeleteRenderbuffers(1, &rb);
    }
    return rb;
}

static int nonzero_bytes(const unsigned char *px, int n)
{
    int count = 0;

    for (int i = 0; i < n; i++)
        count += px[i] != 0;
    return count;
}

// Mac drivers hand out new render targets zeroed, and games show whatever is
// left in one they never clear (Half-Life's menu showed magenta)
GPU_TEST(rbo, new_renderbuffer_reads_zero)
{
    static unsigned char px[256 * 256 * 4];
    GLuint fbo = 0;

    glGenFramebuffers(1, &fbo);
    GLuint rb = leftover_rbo(0, fbo);

    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, 256, 256, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(nonzero_bytes(px, sizeof px) == 0, "%d of %d bytes not zero",
              nonzero_bytes(px, sizeof px), (int)sizeof px);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteRenderbuffers(1, &rb);
}

GPU_TEST(rbo, new_multisample_renderbuffer_resolves_to_zero)
{
    static unsigned char px[256 * 256 * 4];
    GLuint ms_fbo = 0, fbo = 0, rb = 0;

    glGenFramebuffers(1, &ms_fbo);
    GLuint ms = leftover_rbo(4, ms_fbo);

    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 256, 256);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    glClearColor(0.0f, 1.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, ms_fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    glBlitFramebuffer(0, 0, 256, 256, 0, 0, 256, 256, GL_COLOR_BUFFER_BIT, GL_NEAREST);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, 256, 256, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(nonzero_bytes(px, sizeof px) == 0, "%d of %d bytes not zero",
              nonzero_bytes(px, sizeof px), (int)sizeof px);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteFramebuffers(1, &ms_fbo);
    glDeleteRenderbuffers(1, &rb);
    glDeleteRenderbuffers(1, &ms);
}


GPU_TEST(framebuffer, blending_is_skipped_for_an_integer_target)
{
    // GL 4.6 17.3.6: an integer colour buffer is not blended, whatever
    // GL_BLEND says. Metal aborts on a pipeline that asks for it.
    static const char *vs =
        "#version 430 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 430 core\n"
        "out uint o;\n"
        "void main() { o = 7u; }\n";
    char log[1024] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog)
        return;

    GLuint tex = 0, fbo = 0, vbo = 0, got = 0;
    GLuint vao = mgl_fullscreen_quad(&vbo);
    const GLuint zero[4] = { 0, 0, 0, 0 };

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R16UI, 8, 8);

    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glViewport(0, 0, 8, 8);
    glClearBufferuiv(GL_COLOR, 0, zero);

    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ZERO);

    glReadPixels(4, 4, 1, 1, GL_RED_INTEGER, GL_UNSIGNED_INT, &got);
    CHECK_EQ_UINT(got, 7);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
}

/* ---------- clears between draws ---------- */

static const char *CLEAR_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "uniform float z;\n"
    "void main() { gl_Position = vec4(pos, z, 1.0); }\n";

static const char *CLEAR_FS =
    "#version 460 core\n"
    "uniform vec4 c;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() { o = c; }\n";

// a uniform-colour program drawing a full-viewport quad
typedef struct {
    GLuint prog, vao, vbo;
    GLint c, z;
} ClearKit;

static int clearKitMake(ClearKit *k)
{
    char log[1024];

    k->prog = mgl_build_program(CLEAR_VS, CLEAR_FS, log, sizeof log);
    if (!k->prog)
        return 0;
    k->vao = mgl_fullscreen_quad(&k->vbo);
    k->c = glGetUniformLocation(k->prog, "c");
    k->z = glGetUniformLocation(k->prog, "z");
    glUseProgram(k->prog);
    glBindVertexArray(k->vao);
    glUniform1f(k->z, 0.0f);
    return 1;
}

static void clearKitFree(ClearKit *k)
{
    glUseProgram(0);
    glDeleteProgram(k->prog);
    glDeleteVertexArrays(1, &k->vao);
    glDeleteBuffers(1, &k->vbo);
}

// one draw of colour (r,g,b,a) over the viewport box (x,y,w,h) at NDC depth z
static void clearKitDraw(const ClearKit *k, int x, int y, int w, int h, float r, float g, float b, float a, float z)
{
    glUseProgram(k->prog);
    glBindVertexArray(k->vao);
    glViewport(x, y, w, h);
    glUniform4f(k->c, r, g, b, a);
    glUniform1f(k->z, z);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

static void rgbaAt(int x, int y, GLubyte out[4])
{
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, out);
}

#define NEAR8(c, r, g, b) (abs((int)(c)[0] - (r)) <= 2 && abs((int)(c)[1] - (g)) <= 2 && abs((int)(c)[2] - (b)) <= 2)
#define CHECK_PX(x, y, r, g, b, what) do { GLubyte _c[4]; rgbaAt(x, y, _c); \
    CHECK_MSG(NEAR8(_c, r, g, b), "%s at (%d,%d) is %d,%d,%d, want %d,%d,%d", what, x, y, _c[0], _c[1], _c[2], r, g, b); } while (0)

GPU_TEST(framebuffer, a_masked_scissored_clear_between_draws_lands_between_them)
{
    ClearKit k;
    GLuint tex, fbo;

    if (!clearKitMake(&k)) { CHECK(0); return; }
    fbo = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex);

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    clearKitDraw(&k, 0, 0, FW, FH, 0, 1, 0, 1, 0);

    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 32, 64);
    glColorMask(GL_TRUE, GL_FALSE, GL_TRUE, GL_TRUE);
    glClearColor(1, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    clearKitDraw(&k, 0, 0, 64, 32, 0, 0, 1, 1, 0);

    CHECK_PX(16, 48, 255, 255, 255, "top left");
    CHECK_PX(48, 48, 0, 255, 0, "top right");
    CHECK_PX(16, 16, 0, 0, 255, "bottom left");
    CHECK_PX(48, 16, 0, 0, 255, "bottom right");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    clearKitFree(&k);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

GPU_TEST(framebuffer, clear_buffer_between_draws_clears_one_of_two_draw_buffers)
{
    static const char *FS2 =
        "#version 460 core\n"
        "layout(location = 0) out vec4 o0;\n"
        "layout(location = 1) out vec4 o1;\n"
        "void main() { o0 = vec4(1, 0, 0, 1); o1 = vec4(0, 1, 0, 1); }\n";
    static const GLenum bufs[2] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 };
    static const GLfloat blue[4] = { 0, 0, 1, 1 };
    char log[1024];
    GLuint prog, vao, vbo, tex[2], fbo;

    prog = mgl_build_program(CLEAR_VS, FS2, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    if (!prog) return;
    vao = mgl_fullscreen_quad(&vbo);

    glGenTextures(2, tex);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    for (int i = 0; i < 2; i++)
    {
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, FW, FH);
        glFramebufferTexture2D(GL_FRAMEBUFFER, bufs[i], GL_TEXTURE_2D, tex[i], 0);
    }
    glDrawBuffers(2, bufs);
    glUseProgram(prog);
    glBindVertexArray(vao);

    glViewport(0, 0, FW, FH);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glEnable(GL_SCISSOR_TEST);
    glScissor(32, 0, 32, 64);
    glClearBufferfv(GL_COLOR, 1, blue);
    glDisable(GL_SCISSOR_TEST);

    glViewport(0, 0, 64, 32);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glReadBuffer(GL_COLOR_ATTACHMENT0);
    CHECK_PX(16, 48, 255, 0, 0, "ATT0 top left");
    CHECK_PX(48, 48, 255, 0, 0, "ATT0 top right");
    CHECK_PX(48, 16, 255, 0, 0, "ATT0 bottom right");
    glReadBuffer(GL_COLOR_ATTACHMENT1);
    CHECK_PX(16, 48, 0, 255, 0, "ATT1 top left");
    CHECK_PX(48, 48, 0, 0, 255, "ATT1 top right");
    CHECK_PX(16, 16, 0, 255, 0, "ATT1 bottom left");
    CHECK_PX(48, 16, 0, 255, 0, "ATT1 bottom right");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(2, tex);
}

// glClearBuffer* writes through the colour mask as glClear does (GL 4.6
// 17.4.3.1), also when it opens a pass of its own
GPU_TEST(framebuffer, a_masked_clear_buffer_keeps_the_masked_channels)
{
    static const GLfloat white[4] = { 1, 1, 1, 1 };
    ClearKit k;
    GLuint tex[2], fbo[2];
    GLubyte c[4];

    if (!clearKitMake(&k)) { CHECK(0); return; }
    fbo[1] = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[1]);
    fbo[0] = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[0]);

    // content in an earlier pass, then a pass on another framebuffer
    clearKitDraw(&k, 0, 0, FW, FH, 0.2f, 0, 0, 1, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    clearKitDraw(&k, 0, 0, FW, FH, 0, 0, 1, 1, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);

    glColorMask(GL_FALSE, GL_TRUE, GL_TRUE, GL_TRUE);
    glClearBufferfv(GL_COLOR, 0, white);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    rgbaAt(32, 32, c);
    CHECK_MSG(abs(c[0] - 51) <= 2 && c[1] == 255 && c[2] == 255,
              "masked glClearBufferfv gave %d,%d,%d, want 51,255,255 (red kept)", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    clearKitFree(&k);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(2, fbo);
    glDeleteTextures(2, tex);
}

GPU_TEST(framebuffer, an_integer_attachment_clears_between_draws)
{
    static const char *FSU =
        "#version 460 core\n"
        "layout(location = 0) out uvec4 o;\n"
        "void main() { o = uvec4(7); }\n";
    static const GLuint v[4] = { 1, 2, 3, 4 };
    char log[1024];
    GLuint prog, vao, vbo, tex, fbo, got[4];

    prog = mgl_build_program(CLEAR_VS, FSU, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    if (!prog) return;
    vao = mgl_fullscreen_quad(&vbo);
    fbo = colorFbo(GL_FRAMEBUFFER, GL_RGBA32UI, FW, FH, &tex);
    glUseProgram(prog);
    glBindVertexArray(vao);
    glViewport(0, 0, FW, FH);

    glDrawArrays(GL_TRIANGLES, 0, 6);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 32, 64);
    glClearBufferuiv(GL_COLOR, 0, v);
    glDisable(GL_SCISSOR_TEST);

    glReadPixels(16, 32, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, got);
    CHECK_MSG(got[0] == 1 && got[1] == 2 && got[2] == 3 && got[3] == 4, "left %u,%u,%u,%u, want 1,2,3,4",
              got[0], got[1], got[2], got[3]);
    glReadPixels(48, 32, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_INT, got);
    CHECK_MSG(got[0] == 7 && got[1] == 7 && got[2] == 7 && got[3] == 7, "right %u,%u,%u,%u, want 7",
              got[0], got[1], got[2], got[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

// a colour + depth/stencil framebuffer object
static GLuint depthStencilFbo(GLuint tex[2])
{
    GLuint fbo = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[0]);

    glGenTextures(1, &tex[1]);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH24_STENCIL8, FW, FH);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, tex[1], 0);
    return fbo;
}

GPU_TEST(framebuffer, a_depth_and_stencil_clear_between_draws)
{
    ClearKit k;
    GLuint tex[2], fbo;

    if (!clearKitMake(&k)) { CHECK(0); return; }
    fbo = depthStencilFbo(tex);
    glViewport(0, 0, FW, FH);
    glClearColor(0, 0, 0, 1);
    glClearDepth(1.0);
    glClearStencil(0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);

    clearKitDraw(&k, 0, 0, FW, FH, 0, 1, 0, 1, 0.0f);

    glClearDepth(1.0);
    glClearStencil(3);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 32, 64);
    glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);

    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_EQUAL, 3, 0xFF);
    clearKitDraw(&k, 0, 0, FW, FH, 1, 0, 0, 1, 0.5f);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_DEPTH_TEST);

    CHECK_PX(16, 32, 255, 0, 0, "left");
    CHECK_PX(48, 32, 0, 255, 0, "right");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearStencil(0);
    glClearColor(0, 0, 0, 0);
    clearKitFree(&k);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(2, tex);
}

GPU_TEST(framebuffer, a_depth_clear_with_depth_writes_off_keeps_the_depth)
{
    ClearKit k;
    GLuint tex[2], fbo;

    if (!clearKitMake(&k)) { CHECK(0); return; }
    fbo = depthStencilFbo(tex);
    glViewport(0, 0, FW, FH);
    glClearColor(0, 0, 0, 1);
    glClearDepth(1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);

    clearKitDraw(&k, 0, 0, FW, FH, 0, 1, 0, 1, 0.0f);
    glDepthMask(GL_FALSE);
    glClear(GL_DEPTH_BUFFER_BIT);
    glDepthMask(GL_TRUE);
    clearKitDraw(&k, 0, 0, FW, FH, 1, 0, 0, 1, 0.5f);
    glDisable(GL_DEPTH_TEST);

    CHECK_PX(32, 32, 0, 255, 0, "after a depth clear with writes off");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    clearKitFree(&k);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(2, tex);
}

// A clear drawn in an open pass converts to sRGB as a load action does
GPU_TEST(framebuffer, srgb_clears_match_in_and_out_of_a_pass)
{
    ClearKit k;
    GLuint tex[2], fbo[2];

    if (!clearKitMake(&k)) { CHECK(0); return; }
    fbo[0] = colorFbo(GL_FRAMEBUFFER, GL_SRGB8_ALPHA8, FW, FH, &tex[0]);
    fbo[1] = colorFbo(GL_FRAMEBUFFER, GL_SRGB8_ALPHA8, FW, FH, &tex[1]);

    for (int srgb = 1; srgb >= 0; srgb--)
    {
        GLubyte x[4], y[4];

        if (srgb)
            glEnable(GL_FRAMEBUFFER_SRGB);
        else
            glDisable(GL_FRAMEBUFFER_SRGB);
        glClearColor(0.5f, 0.5f, 0.5f, 1);

        // X: the clear alone, a load action
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
        glViewport(0, 0, FW, FH);
        glClear(GL_COLOR_BUFFER_BIT);
        rgbaAt(32, 32, x);

        // Y: a draw, then the same clear through a scissor box over the whole target
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
        clearKitDraw(&k, 0, 0, FW, FH, 1, 0, 0, 1, 0);
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, FW, FH);
        glClear(GL_COLOR_BUFFER_BIT);
        glDisable(GL_SCISSOR_TEST);
        rgbaAt(32, 32, y);

        CHECK_MSG(abs(x[0] - y[0]) <= 1 && abs(x[1] - y[1]) <= 1 && abs(x[2] - y[2]) <= 1,
                  "sRGB %s: load action %d,%d,%d, drawn %d,%d,%d", srgb ? "on" : "off",
                  x[0], x[1], x[2], y[0], y[1], y[2]);
        CHECK_MSG(abs(x[0] - (srgb ? 188 : 128)) <= 2, "sRGB %s: cleared to %d", srgb ? "on" : "off", x[0]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDisable(GL_FRAMEBUFFER_SRGB);
    glClearColor(0, 0, 0, 0);
    clearKitFree(&k);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(2, fbo);
    glDeleteTextures(2, tex);
}

GPU_TEST(framebuffer, a_clear_after_binding_away_and_back_lands_in_order)
{
    ClearKit k;
    GLuint tex[2], fbo[2];

    if (!clearKitMake(&k)) { CHECK(0); return; }
    fbo[1] = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[1]);
    fbo[0] = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[0]);

    clearKitDraw(&k, 0, 0, FW, FH, 0, 1, 0, 1, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 32, 64);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    clearKitDraw(&k, 0, 0, 64, 32, 0, 0, 1, 1, 0);

    CHECK_PX(16, 48, 255, 0, 0, "top left");
    CHECK_PX(48, 48, 0, 255, 0, "top right");
    CHECK_PX(16, 16, 0, 0, 255, "bottom left");
    CHECK_PX(48, 16, 0, 0, 255, "bottom right");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    clearKitFree(&k);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(2, fbo);
    glDeleteTextures(2, tex);
}

// The clear drawn into an open pass reaches memory when a switch ends the pass
GPU_TEST(framebuffer, a_clear_with_no_draw_after_it_on_a_framebuffer_left)
{
    ClearKit k;
    GLuint tex[2], fbo[2];

    if (!clearKitMake(&k)) { CHECK(0); return; }
    fbo[1] = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[1]);
    fbo[0] = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[0]);

    clearKitDraw(&k, 0, 0, FW, FH, 0, 1, 0, 1, 0);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 32, 64);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    clearKitDraw(&k, 0, 0, FW, FH, 0, 0, 1, 1, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    CHECK_PX(16, 32, 255, 0, 0, "A left");
    CHECK_PX(48, 32, 0, 255, 0, "A right");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    clearKitFree(&k);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(2, fbo);
    glDeleteTextures(2, tex);
}

// A scissor box covering a smaller target drawn earlier does not cover this
// one: the clear stays in its box
GPU_TEST(framebuffer, a_scissored_clear_after_a_smaller_target_stays_in_its_box)
{
    ClearKit k;
    GLuint tex[2], fbo[2];

    if (!clearKitMake(&k)) { CHECK(0); return; }
    fbo[0] = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, 32, 32, &tex[0]);
    fbo[1] = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[1]);
    glViewport(0, 0, FW, FH);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    CHECK_PX(48, 48, 0, 0, 255, "B before");

    // the last pass is on the 32x32 target
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    clearKitDraw(&k, 0, 0, 32, 32, 0, 1, 0, 1, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 32, 32);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);

    CHECK_PX(16, 16, 255, 0, 0, "inside the box");
    CHECK_PX(48, 48, 0, 0, 255, "outside the box");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    clearKitFree(&k);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(2, fbo);
    glDeleteTextures(2, tex);
}

// A glClear waiting as a load action, then a scissored glClearBuffer*: the
// second keeps its scissor box
GPU_TEST(framebuffer, a_scissored_clear_buffer_after_a_waiting_clear_keeps_its_box)
{
    static const GLfloat blue[4] = { 0, 0, 1, 1 };
    GLuint tex, fbo;

    fbo = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex);
    glViewport(0, 0, FW, FH);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 32, 64);
    glClearBufferfv(GL_COLOR, 0, blue);
    glDisable(GL_SCISSOR_TEST);

    CHECK_PX(16, 32, 0, 0, 255, "inside the box");
    CHECK_PX(48, 32, 255, 0, 0, "outside the box");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

/* ---------- the pipeline across framebuffers of other formats ---------- */

// A float target drawn after an 8-bit one, in a pass of its own, keeps
// values above one.
GPU_TEST(framebuffer, an_rgba16f_target_after_an_rgba8_one_keeps_its_values)
{
    ClearKit k;
    GLuint tex[2], fbo[2];
    GLubyte c8[4] = { 0 };
    GLfloat cf[4] = { 0 };

    if (!clearKitMake(&k)) { CHECK(0); return; }
    fbo[0] = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[0]);
    fbo[1] = colorFbo(GL_FRAMEBUFFER, GL_RGBA16F, FW, FH, &tex[1]);

    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    clearKitDraw(&k, 0, 0, FW, FH, 2.5f, 0.5f, 0, 1, 0.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    clearKitDraw(&k, 0, 0, FW, FH, 2.5f, 0.5f, 0, 1, 0.0f);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[1]);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_FLOAT, cf);
    CHECK_MSG(fabsf(cf[0] - 2.5f) < 0.01f && fabsf(cf[1] - 0.5f) < 0.01f, "float target %f,%f, want 2.5,0.5",
              cf[0], cf[1]);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[0]);
    rgbaAt(4, 4, c8);
    CHECK_MSG(c8[0] == 255 && abs(c8[1] - 128) <= 1, "8-bit target %d,%d, want 255,128", c8[0], c8[1]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    clearKitFree(&k);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(2, fbo);
    glDeleteTextures(2, tex);
}

// An RGB target drawn after an RGBA one of the same Metal format keeps its
// alpha at one, while the RGBA one takes the shader's alpha. GL reads an RGB
// buffer's alpha as one, so what is stored shows through a blend that
// multiplies by the destination alpha.
GPU_TEST(framebuffer, an_rgb_target_after_an_rgba_one_keeps_alpha_one)
{
    ClearKit k;
    GLuint tex[2], fbo[2];
    GLubyte a[4] = { 0 }, b[4] = { 0 };

    if (!clearKitMake(&k)) { CHECK(0); return; }
    fbo[0] = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[0]);
    fbo[1] = colorFbo(GL_FRAMEBUFFER, GL_RGB8, FW, FH, &tex[1]);

    glClearColor(0, 0, 0, 1);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    glClear(GL_COLOR_BUFFER_BIT);

    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    clearKitDraw(&k, 0, 0, FW, FH, 1, 0, 0, 0.25f, 0.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    clearKitDraw(&k, 0, 0, FW, FH, 1, 0, 0, 0.25f, 0.0f);

    // green scaled by the destination alpha: all of it where the alpha is one
    glEnable(GL_BLEND);
    glBlendFunc(GL_DST_ALPHA, GL_ZERO);
    clearKitDraw(&k, 0, 0, FW, FH, 0, 1, 0, 1, 0.0f);
    glDisable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ZERO);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[0]);
    rgbaAt(4, 4, a);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[1]);
    rgbaAt(4, 4, b);
    CHECK_MSG(a[0] == 255 && abs(a[3] - 64) <= 1, "RGBA target %d,%d,%d,%d, want red with alpha 64",
              a[0], a[1], a[2], a[3]);
    CHECK_MSG(b[0] == 0 && b[1] == 255, "RGB target %d,%d,%d,%d, want full green (alpha one)", b[0], b[1], b[2], b[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    clearKitFree(&k);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(2, fbo);
    glDeleteTextures(2, tex);
}

// Switching to a second framebuffer of the same formats starts a new pass
// that reuses the pipeline; every piece of state set before still applies.
GPU_TEST(framebuffer, a_new_pass_after_a_framebuffer_switch_has_all_state)
{
    // in the viewport: the left half counter-clockwise (front), the right
    // half clockwise (back)
    static const GLfloat quads[] = {
        -1,-1,  0,-1,  0, 1,  -1,-1,  0, 1,  -1, 1,
         0,-1,  0, 1,  1, 1,   0,-1,  1, 1,   1,-1,
    };
    ClearKit k;
    GLuint tex[2][2], fbo[2], vao, vbo;

    if (!clearKitMake(&k)) { CHECK(0); return; }
    fbo[0] = depthStencilFbo(tex[0]);
    fbo[1] = depthStencilFbo(tex[1]);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quads, quads, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);

    glClearColor(0.25f, 0.25f, 0.25f, 1);
    glClearDepth(0.0);
    glClearStencil(0);
    for (int i = 0; i < 2; i++)
    {
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    }

    glUseProgram(k.prog);
    glUniform1f(k.z, 0.0f);
    glUniform4f(k.c, 0.5f, 0.5f, 0.5f, 1);
    glViewport(FW / 2, 0, FW / 2, FH);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, FH / 2, FW, FH / 2);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_GREATER);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_FRONT);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_EQUAL, 0, 0xFF);
    glColorMask(GL_TRUE, GL_TRUE, GL_FALSE, GL_TRUE);

    glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
    glDrawArrays(GL_TRIANGLES, 0, 12);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
    glDrawArrays(GL_TRIANGLES, 0, 12);

    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDisable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glDisable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ZERO);
    glDisable(GL_STENCIL_TEST);
    glStencilFunc(GL_ALWAYS, 0, 0xFFFFFFFF);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[1]);
    // drawn: blended onto the clear, blue masked
    CHECK_PX(7 * FW / 8, 3 * FH / 4, 191, 191, 64, "drawn quarter");
    // the culled front face
    CHECK_PX(5 * FW / 8, 3 * FH / 4, 64, 64, 64, "culled half of the viewport");
    // scissored out
    CHECK_PX(7 * FW / 8, FH / 4, 64, 64, 64, "below the scissor box");
    // outside the viewport
    CHECK_PX(FW / 4, 3 * FH / 4, 64, 64, 64, "left of the viewport");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    glClearDepth(1.0);
    glViewport(0, 0, FW, FH);
    clearKitFree(&k);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(2, fbo);
    glDeleteTextures(2, tex[0]);
    glDeleteTextures(2, tex[1]);
}

// A target with a depth and/or stencil image, one without, and the first
// again: each pass's pipeline names the depth and stencil formats the pass
// has (Metal's validation layer reports a mismatch).
GPU_TEST(framebuffer, targets_with_and_without_depth_alternate_cleanly)
{
    static const struct { GLenum format, attach; const char *what; } kinds[] = {
        { GL_DEPTH24_STENCIL8,  GL_DEPTH_STENCIL_ATTACHMENT, "depth-stencil" },
        { GL_DEPTH_COMPONENT32F, GL_DEPTH_ATTACHMENT,        "depth only" },
        { GL_STENCIL_INDEX8,    GL_STENCIL_ATTACHMENT,       "stencil only" },
    };
    ClearKit k;

    if (!clearKitMake(&k)) { CHECK(0); return; }

    for (int n = 0; n < 3; n++)
    {
        GLuint tex[3], fbo[2];
        int depth = kinds[n].attach != GL_STENCIL_ATTACHMENT;

        fbo[0] = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[0]);
        glGenTextures(1, &tex[1]);
        glBindTexture(GL_TEXTURE_2D, tex[1]);
        glTexStorage2D(GL_TEXTURE_2D, 1, kinds[n].format, FW, FH);
        glFramebufferTexture2D(GL_FRAMEBUFFER, kinds[n].attach, GL_TEXTURE_2D, tex[1], 0);
        CHECK_MSG(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE, "%s incomplete", kinds[n].what);
        fbo[1] = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[2]);

        glClearColor(0, 0, 0, 1);
        glClearDepth(1.0);
        for (int i = 0; i < 2; i++)
        {
            glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        }
        if (depth)
        {
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_LESS);
        }

        // the first target: near red, then (with depth) a far green it hides
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
        clearKitDraw(&k, 0, 0, FW, FH, 1, 0, 0, 1, -0.5f);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
        clearKitDraw(&k, 0, 0, FW, FH, 0, 0, 1, 1, -0.5f);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
        clearKitDraw(&k, 0, 0, FW, FH, 0, 1, 0, 1, 0.5f);
        glDisable(GL_DEPTH_TEST);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[0]);
        if (depth)
            CHECK_PX(FW / 2, FH / 2, 255, 0, 0, kinds[n].what);
        else
            CHECK_PX(FW / 2, FH / 2, 0, 255, 0, kinds[n].what);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo[1]);
        CHECK_PX(FW / 2, FH / 2, 0, 0, 255, "target without depth or stencil");

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(2, fbo);
        glDeleteTextures(3, tex);
    }

    clearKitFree(&k);
}

// GL_FRAMEBUFFER_SRGB switched on after a glFlush: the next draw into an
// sRGB target is encoded
GPU_TEST(framebuffer, framebuffer_srgb_enabled_after_a_new_pass_encodes)
{
    ClearKit k;
    GLuint tex, fbo;
    GLubyte l[4] = { 0 }, r[4] = { 0 };

    if (!clearKitMake(&k)) { CHECK(0); return; }
    fbo = colorFbo(GL_FRAMEBUFFER, GL_SRGB8_ALPHA8, FW, FH, &tex);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    clearKitDraw(&k, 0, 0, FW, FH, 0.5f, 0.5f, 0.5f, 1, 0.0f);
    glFlush();
    glEnable(GL_FRAMEBUFFER_SRGB);
    clearKitDraw(&k, FW / 2, 0, FW / 2, FH, 0.5f, 0.5f, 0.5f, 1, 0.0f);
    glDisable(GL_FRAMEBUFFER_SRGB);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    rgbaAt(FW / 4, FH / 2, l);
    rgbaAt(3 * FW / 4, FH / 2, r);
    // stored as written, 128; encoded, 0.5 linear is 188
    CHECK_MSG(abs(l[0] - 128) <= 2, "left (unencoded) %d, want 128", l[0]);
    CHECK_MSG(abs(r[0] - 188) <= 3, "right (encoded) %d, want 188", r[0]);

    clearKitFree(&k);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

// glClear writes the buffers selected for drawing now (§17.4.3): after
// glDrawBuffer(GL_FRONT) on the default framebuffer, a clear lands in FRONT
// and leaves what was drawn into BACK alone, even with BACK's pass open.
GPU_TEST(framebuffer, a_clear_after_switching_the_default_draw_buffer_leaves_the_old_one)
{
    static const char *vs =
        "#version 420 core\nlayout(location = 0) in vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 420 core\nout vec4 o;\nvoid main() { o = vec4(1.0, 0.0, 0.0, 1.0); }\n";
    char log[512] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log), vao, vbo;
    GLubyte back[4] = { 0 }, front[4] = { 0 };

    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog)
        return;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 8, 8);
    glDrawBuffer(GL_BACK);
    glUseProgram(prog);
    vao = mgl_fullscreen_quad(&vbo);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    glDrawBuffer(GL_FRONT);
    glClearColor(0.0f, 1.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);

    glReadBuffer(GL_BACK);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, back);
    glReadBuffer(GL_FRONT);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, front);
    CHECK_MSG(back[0] == 255 && back[1] == 0, "BACK is %u,%u,%u, want the red draw", back[0], back[1], back[2]);
    CHECK_MSG(front[0] == 0 && front[1] == 255, "FRONT is %u,%u,%u, want the green clear", front[0], front[1], front[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
}

// glClearBuffer* depth outside [0,1] while the pass is open (§17.4.3.1): a
// fixed-point depth buffer takes it clamped, with glClearBufferfi's stencil
// as well; a floating-point one takes it as given.
GPU_TEST(framebuffer, a_depth_clear_buffer_outside_zero_one_between_draws)
{
    static const GLfloat two = 2.0f;
    ClearKit k;
    GLuint tex[2], fbo;
    GLfloat depth = 0.0f;
    GLubyte st = 0;

    if (!clearKitMake(&k)) { CHECK(0); return; }

    // D24S8: clamped to 1, and the stencil is cleared too
    fbo = depthStencilFbo(tex);
    glViewport(0, 0, FW, FH);
    glClearColor(0, 0, 0, 1);
    glClearDepth(1.0);
    glClearStencil(0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    clearKitDraw(&k, 0, 0, FW, FH, 0, 1, 0, 1, 0.0f);
    glClearBufferfi(GL_DEPTH_STENCIL, 0, 1.5f, 7);
    glDisable(GL_DEPTH_TEST);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(32, 32, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &depth);
    glReadPixels(32, 32, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &st);
    CHECK_MSG(depth > 0.999f, "D24S8 depth is %g after clearing to 1.5, want 1", depth);
    CHECK_MSG(st == 7, "D24S8 stencil is %u after clearing to 7", st);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(2, tex);

    // D32F keeps 2.0 as given
    fbo = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[0]);
    glGenTextures(1, &tex[1]);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, FW, FH);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, tex[1], 0);
    glViewport(0, 0, FW, FH);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    clearKitDraw(&k, 0, 0, FW, FH, 0, 1, 0, 1, 0.0f);
    glClearBufferfv(GL_DEPTH, 0, &two);
    glDisable(GL_DEPTH_TEST);
    depth = 0.0f;
    glReadPixels(32, 32, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &depth);
    CHECK_MSG(depth == 2.0f, "D32F depth is %g after clearing to 2, want 2", depth);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0, 0, 0, 0);
    clearKitFree(&k);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(2, tex);
}

// New storage for an attached texture or renderbuffer while its framebuffer's
// pass is open: the clear and the draws after it reach the new image (§9.2.8).
GPU_TEST(framebuffer, a_clear_and_draw_after_respecifying_an_attachment_reach_the_new_image)
{
    ClearKit k;
    GLuint tex, rbo, fbo;

    if (!clearKitMake(&k)) { CHECK(0); return; }

    for (int pass = 0; pass < 2; pass++)
    {
        const char *what = pass == 0 ? "texture" : "renderbuffer";

        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        if (pass == 0)
        {
            glGenTextures(1, &tex);
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 32, 32, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        }
        else
        {
            glGenRenderbuffers(1, &rbo);
            glBindRenderbuffer(GL_RENDERBUFFER, rbo);
            glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 32, 32);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbo);
        }

        clearKitDraw(&k, 0, 0, 32, 32, 1, 0, 0, 1, 0.0f);

        if (pass == 0)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, FW, FH, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        else
            glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, FW, FH);
        CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);

        glClearColor(0, 1, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        clearKitDraw(&k, 0, 0, FW / 2, FH, 0, 0, 1, 1, 0.0f);

        GLubyte c[4] = { 0 };

        rgbaAt(48, 48, c);
        CHECK_MSG(NEAR8(c, 0, 255, 0), "%s (48,48) is %d,%d,%d, want the clear's green", what, c[0], c[1], c[2]);
        rgbaAt(8, 8, c);
        CHECK_MSG(NEAR8(c, 0, 0, 255), "%s (8,8) is %d,%d,%d, want the draw's blue", what, c[0], c[1], c[2]);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fbo);
        if (pass == 0)
            glDeleteTextures(1, &tex);
        else
            glDeleteRenderbuffers(1, &rbo);
    }

    glClearColor(0, 0, 0, 0);
    clearKitFree(&k);
}

// The same with the attachment's storage remade at the same size: by
// glTexStorage2D on a mutable texture, or glTexImage2D again.
GPU_TEST(framebuffer, a_clear_and_draw_after_remaking_an_attachment_at_the_same_size_reach_the_new_image)
{
    ClearKit k;
    GLuint tex, fbo;

    if (!clearKitMake(&k)) { CHECK(0); return; }

    for (int pass = 0; pass < 2; pass++)
    {
        const char *what = pass == 0 ? "glTexStorage2D" : "glTexImage2D";

        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, FW, FH, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);

        clearKitDraw(&k, 0, 0, FW, FH, 1, 0, 0, 1, 0.0f);

        if (pass == 0)
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, FW, FH);
        else
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, FW, FH, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);

        glClearColor(0, 1, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        clearKitDraw(&k, 0, 0, FW / 2, FH, 0, 0, 1, 1, 0.0f);

        GLubyte c[4] = { 0 };

        rgbaAt(3 * FW / 4, FH / 2, c);
        CHECK_MSG(NEAR8(c, 0, 255, 0), "%s right is %d,%d,%d, want the clear's green", what, c[0], c[1], c[2]);
        rgbaAt(FW / 4, FH / 2, c);
        CHECK_MSG(NEAR8(c, 0, 0, 255), "%s left is %d,%d,%d, want the draw's blue", what, c[0], c[1], c[2]);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &tex);
    }

    glClearColor(0, 0, 0, 0);
    clearKitFree(&k);
}

/* glBlitFramebuffer after a dispatch, a draw, a clear or a fence that left an
   encoder open: a resolve out of a multisampled framebuffer, then a blit
   twice the size, which is drawn across. Neither may open its encoder while
   another is open, and both see the work. */
GPU_TEST(framebuffer, blit_after_work_left_open)
{
    int how = mgl_open_work_child("framebuffer.blit_after_work_left_open");
    MGLTestTarget t, big;
    GLuint ms_fbo, ms_rbo;
    GLubyte got[8 * 8 * 4], *px;
    const char *why;

    if (how < 0)
        return;

    CHECK(mgl_target_create(&big, 16, 16, GL_RGBA8, 0));
    CHECK(mgl_target_create(&t, 8, 8, GL_RGBA8, 0));
    glGenRenderbuffers(1, &ms_rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, ms_rbo);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_RGBA8, 8, 8);
    glGenFramebuffers(1, &ms_fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, ms_fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, ms_rbo);
    CHECK_EQ_UINT(glCheckFramebufferStatus(GL_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
    glViewport(0, 0, 8, 8);
    mgl_drain_errors();

    mgl_leave_open((MGLOpenWork)how);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, t.fbo);
    glBlitFramebuffer(0, 0, 8, 8, 0, 0, 8, 8, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    px = mgl_read_rgba8(&t);
    why = px ? mgl_open_work_check((MGLOpenWork)how, px, 8, 8) : "no pixels";
    CHECK_MSG(why == NULL, "resolved: %s", why);
    free(px);

    mgl_target_bind(&t);
    mgl_leave_open((MGLOpenWork)how);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, big.fbo);
    glBlitFramebuffer(0, 0, 8, 8, 0, 0, 16, 16, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    px = mgl_read_rgba8(&big);
    for (int y = 0; px && y < 8; y++)
        for (int x = 0; x < 8; x++)
            memcpy(got + (y * 8 + x) * 4, px + ((2 * y) * 16 + 2 * x) * 4, 4);
    why = px ? mgl_open_work_check((MGLOpenWork)how, got, 8, 8) : "no pixels";
    CHECK_MSG(why == NULL, "scaled: %s", why);
    free(px);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &ms_fbo);
    glDeleteRenderbuffers(1, &ms_rbo);
    mgl_target_destroy(&t);
    mgl_target_destroy(&big);
}

// Reads one pixel of a default-framebuffer colour buffer
static void read_default_buffer(GLenum buf, GLubyte rgba[4])
{
    glReadBuffer(buf);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
}

static GLuint solid_colour_program(void)
{
    static const char *vs =
        "#version 420 core\nlayout(location = 0) in vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 420 core\nuniform vec4 colour;\nout vec4 o;\nvoid main() { o = colour; }\n";
    char log[512] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "did not build: %s", log);
    return prog;
}

// GL 4.6 17.4.1 / 17.4.3.2: with glDrawBuffer(GL_NONE) on the default
// framebuffer no colour buffer is written, by a draw, a glClear or a
// glClearBuffer. GL_NONE (0) was taken for GL_BACK.
GPU_TEST(framebuffer, default_draw_buffer_none_writes_no_colour)
{
    GLuint prog = solid_colour_program(), vao, vbo;
    GLubyte back[4] = { 0 };
    static const GLfloat blue[4] = { 0.0f, 0.0f, 1.0f, 1.0f };

    if (!prog)
        return;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 8, 8);
    glDrawBuffer(GL_BACK);
    glUseProgram(prog);
    vao = mgl_fullscreen_quad(&vbo);
    glUniform4f(glGetUniformLocation(prog, "colour"), 1.0f, 0.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // the pass for BACK is open
    glDrawBuffer(GL_NONE);
    glClearColor(0.0f, 1.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glClearBufferfv(GL_COLOR, 0, blue);
    glUniform4f(glGetUniformLocation(prog, "colour"), 1.0f, 1.0f, 1.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // and with no pass open
    glFinish();
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();

    read_default_buffer(GL_BACK, back);
    CHECK_MSG(back[0] == 255 && back[1] == 0 && back[2] == 0,
              "BACK is %u,%u,%u, want the red drawn before glDrawBuffer(GL_NONE)", back[0], back[1], back[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
}

// A draw after glDrawBuffer switches the default framebuffer's draw buffer
// lands in the new buffer, even with the old buffer's pass still open.
GPU_TEST(framebuffer, a_draw_after_switching_the_default_draw_buffer_leaves_the_old_one)
{
    GLuint prog = solid_colour_program(), vao, vbo;
    GLubyte back[4] = { 0 }, front[4] = { 0 };

    if (!prog)
        return;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 8, 8);
    glUseProgram(prog);
    vao = mgl_fullscreen_quad(&vbo);

    glDrawBuffer(GL_FRONT);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawBuffer(GL_BACK);
    glClear(GL_COLOR_BUFFER_BIT);
    glUniform4f(glGetUniformLocation(prog, "colour"), 1.0f, 0.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // BACK's pass is open
    glDrawBuffer(GL_FRONT);
    glUniform4f(glGetUniformLocation(prog, "colour"), 0.0f, 1.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    read_default_buffer(GL_BACK, back);
    read_default_buffer(GL_FRONT, front);
    CHECK_MSG(back[0] == 255 && back[1] == 0, "BACK is %u,%u,%u, want the red draw", back[0], back[1], back[2]);
    CHECK_MSG(front[0] == 0 && front[1] == 255, "FRONT is %u,%u,%u, want the green draw", front[0], front[1], front[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
}

// glClearBuffer* takes its value as an argument and leaves the glClearColor,
// glClearDepth and glClearStencil state alone (GL 4.6 17.4.3.1), on the
// default framebuffer too.
GPU_TEST(framebuffer, clear_buffer_on_the_default_framebuffer_keeps_the_clear_values)
{
    static const GLfloat red[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    static const GLfloat depth = 0.25f;
    static const GLint stencil = 7;
    GLfloat colour[4] = { 0 }, d = 0.0f;
    GLint s = 0;
    GLubyte back[4] = { 0 };

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDrawBuffer(GL_BACK);
    glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
    glClearDepth(0.5);
    glClearStencil(3);

    glClearBufferfv(GL_COLOR, 0, red);
    glClearBufferfv(GL_DEPTH, 0, &depth);
    glClearBufferiv(GL_STENCIL, 0, &stencil);
    glClearBufferfi(GL_DEPTH_STENCIL, 0, 0.75f, 9);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glGetFloatv(GL_COLOR_CLEAR_VALUE, colour);
    glGetFloatv(GL_DEPTH_CLEAR_VALUE, &d);
    glGetIntegerv(GL_STENCIL_CLEAR_VALUE, &s);
    CHECK_MSG(colour[0] == 0.0f && colour[2] == 1.0f, "GL_COLOR_CLEAR_VALUE is %g,%g,%g, want 0,0,1",
              colour[0], colour[1], colour[2]);
    CHECK_MSG(d == 0.5f, "GL_DEPTH_CLEAR_VALUE is %g, want 0.5", d);
    CHECK_EQ_INT(s, 3);

    // the clear itself landed
    read_default_buffer(GL_BACK, back);
    CHECK_MSG(back[0] == 255 && back[2] == 0, "BACK is %u,%u,%u, want glClearBuffer's red", back[0], back[1], back[2]);

    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glClearDepth(1.0);
    glClearStencil(0);
}

// A glClear waiting on a framebuffer object stays its own: a DSA clear of the
// default framebuffer must not apply it to the window.
GPU_TEST(framebuffer, dsa_clear_of_the_default_framebuffer_leaves_another_framebuffers_clear)
{
    GLuint fbo, tex;
    GLubyte back[4] = { 0 }, mine[4] = { 0 };
    static const GLfloat depth = 0.5f;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDrawBuffer(GL_BACK);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glFinish();

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
    glBindTexture(GL_TEXTURE_2D, 0);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glFinish();

    // no pass is open, so this clear waits for the next pass on fbo
    glClearColor(0.0f, 1.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glClearNamedFramebufferfv(0, GL_DEPTH, 0, &depth);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, mine);
    CHECK_MSG(mine[1] == 255, "the framebuffer object is %u,%u,%u, want its green clear", mine[0], mine[1], mine[2]);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    read_default_buffer(GL_BACK, back);
    CHECK_MSG(back[0] == 0 && back[1] == 0 && back[2] == 0,
              "BACK is %u,%u,%u, want the black it was cleared to", back[0], back[1], back[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

// glClearBuffer* depth outside [0,1] is stored as given in a floating-point
// depth buffer (GL 4.6 17.4.3.1 clamps only fixed-point ones), whole or
// scissored, with or without a pass open, and glClearBufferfi's stencil lands
// beside it. Metal refuses a clearDepth outside [0,1] and clamps drawn depth,
// so the value goes in by a blit copy. A multisampled depth buffer cannot be
// a blit destination, so it gets the value clamped (not tested here).
GPU_TEST(framebuffer, a_float_depth_buffer_keeps_a_clear_buffer_depth_outside_zero_one)
{
    static const GLenum formats[2] = { GL_DEPTH_COMPONENT32F, GL_DEPTH32F_STENCIL8 };
    ClearKit k;

    if (!clearKitMake(&k)) { CHECK(0); return; }

    for (int f = 0; f < 2; f++)
    {
        GLuint tex[2], fbo;
        GLenum at = f == 0 ? GL_DEPTH_ATTACHMENT : GL_DEPTH_STENCIL_ATTACHMENT;
        GLfloat d = 0.0f, inside = 0.0f, outside = 0.0f;
        GLubyte st = 0;
        static const GLfloat two = 2.0f, minus = -0.5f;

        fbo = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &tex[0]);
        glGenTextures(1, &tex[1]);
        glBindTexture(GL_TEXTURE_2D, tex[1]);
        glTexStorage2D(GL_TEXTURE_2D, 1, formats[f], FW, FH);
        glFramebufferTexture2D(GL_FRAMEBUFFER, at, GL_TEXTURE_2D, tex[1], 0);
        glViewport(0, 0, FW, FH);

        // no pass open
        glFinish();
        glClearBufferfv(GL_DEPTH, 0, &two);
        glReadPixels(32, 32, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
        CHECK_MSG(d == 2.0f, "%s: depth %g after glClearBufferfv(2) with no pass open", f ? "D32F_S8" : "D32F", d);

        // a pass open
        glClearDepth(0.5);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        clearKitDraw(&k, 0, 0, FW, FH, 0, 1, 0, 1, 0.0f);
        glClearBufferfv(GL_DEPTH, 0, &minus);
        glReadPixels(32, 32, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
        CHECK_MSG(d == -0.5f, "%s: depth %g after glClearBufferfv(-0.5) between draws", f ? "D32F_S8" : "D32F", d);

        // scissored
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, FW / 2, FH / 2);
        glClearBufferfv(GL_DEPTH, 0, &two);
        glDisable(GL_SCISSOR_TEST);
        glReadPixels(2, 2, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &inside);
        glReadPixels(FW - 2, FH - 2, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &outside);
        CHECK_MSG(inside == 2.0f && outside == -0.5f, "%s: scissored clear to 2 gives %g inside, %g outside (want 2, -0.5)",
                  f ? "D32F_S8" : "D32F", inside, outside);

        // a masked depth write clears nothing
        glDepthMask(GL_FALSE);
        glClearBufferfv(GL_DEPTH, 0, &minus);
        glDepthMask(GL_TRUE);
        glReadPixels(2, 2, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
        CHECK_MSG(d == 2.0f, "%s: depth %g after a clear with the depth mask off, want 2", f ? "D32F_S8" : "D32F", d);

        if (f == 1)
        {
            glClearBufferfi(GL_DEPTH_STENCIL, 0, 1.5f, 7);
            glReadPixels(32, 32, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
            glReadPixels(32, 32, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &st);
            CHECK_MSG(d == 1.5f && st == 7, "D32F_S8: glClearBufferfi(1.5, 7) gives %g, %u", d, st);
        }
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        glClearDepth(1.0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(2, tex);
    }

    clearKitFree(&k);
}

// Clears the window's colour buffer buf to (r, g, b) with nothing else
// selected afterwards changed: glDrawBuffer is left at buf.
static void clear_default_buffer(GLenum buf, GLfloat r, GLfloat g, GLfloat b)
{
    glDrawBuffer(buf);
    glClearColor(r, g, b, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
}

// GL 4.6 17.4.1, table 17.4: the window is mono and double-buffered, so the
// right buffers do not exist (INVALID_OPERATION); a glDrawBuffers list may not
// name FRONT, LEFT, RIGHT or FRONT_AND_BACK (INVALID_ENUM). A failed call
// leaves the draw buffer as it was.
GPU_TEST(framebuffer, default_draw_buffer_errors_follow_the_buffers_the_window_has)
{
    static const GLenum missing[] = { GL_FRONT_RIGHT, GL_BACK_RIGHT, GL_RIGHT };
    static const GLenum present[] = { GL_FRONT_LEFT, GL_BACK_LEFT, GL_LEFT, GL_FRONT_AND_BACK, GL_FRONT, GL_BACK, GL_NONE };
    static const GLenum multi[] = { GL_FRONT, GL_LEFT, GL_RIGHT, GL_FRONT_AND_BACK };
    GLint db = 0;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    mgl_drain_errors();

    for (unsigned i = 0; i < sizeof present / sizeof present[0]; i++)
    {
        glDrawBuffer(present[i]);
        CHECK_MSG(glGetError() == GL_NO_ERROR, "glDrawBuffer(0x%x) on the window raised an error", present[i]);
        glGetIntegerv(GL_DRAW_BUFFER, &db);
        CHECK_MSG((GLenum)db == present[i], "GL_DRAW_BUFFER is 0x%x after glDrawBuffer(0x%x)", db, present[i]);
    }

    glDrawBuffer(GL_BACK);
    for (unsigned i = 0; i < sizeof missing / sizeof missing[0]; i++)
    {
        glDrawBuffer(missing[i]);
        CHECK_MSG(glGetError() == GL_INVALID_OPERATION, "glDrawBuffer(0x%x) on a mono window, want INVALID_OPERATION", missing[i]);
        glDrawBuffers(1, &missing[i]);
        CHECK_MSG(glGetError() == (missing[i] == GL_RIGHT ? GL_INVALID_ENUM : GL_INVALID_OPERATION),
                  "glDrawBuffers(0x%x) on a mono window raised the wrong error", missing[i]);
        glReadBuffer(missing[i]);
        CHECK_MSG(glGetError() == GL_INVALID_OPERATION, "glReadBuffer(0x%x) on a mono window, want INVALID_OPERATION", missing[i]);
        glGetIntegerv(GL_DRAW_BUFFER, &db);
        CHECK_MSG(db == GL_BACK, "GL_DRAW_BUFFER is 0x%x after a refused call, want BACK", db);
    }

    for (unsigned i = 0; i < sizeof multi / sizeof multi[0]; i++)
    {
        glDrawBuffers(1, &multi[i]);
        CHECK_MSG(glGetError() == GL_INVALID_ENUM, "glDrawBuffers(0x%x), want INVALID_ENUM", multi[i]);
    }

    glDrawBuffers(1, (const GLenum[]){ GL_BACK_LEFT });
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
}

// FRONT_LEFT and BACK_LEFT are the mono window's FRONT and BACK buffers, not
// buffers of their own; a draw under GL_LEFT is drawn, not dropped.
GPU_TEST(framebuffer, left_buffers_are_the_mono_windows_front_and_back)
{
    GLuint prog = solid_colour_program(), vao, vbo;
    GLubyte front[4] = { 0 }, back[4] = { 0 };
    GLint colour;

    if (!prog)
        return;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 8, 8);
    clear_default_buffer(GL_FRONT, 0, 0, 0);
    clear_default_buffer(GL_BACK, 0, 0, 0);
    glUseProgram(prog);
    vao = mgl_fullscreen_quad(&vbo);
    colour = glGetUniformLocation(prog, "colour");

    glDrawBuffer(GL_FRONT_LEFT);
    glUniform4f(colour, 1.0f, 0.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDrawBuffer(GL_BACK_LEFT);
    glUniform4f(colour, 0.0f, 1.0f, 0.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    read_default_buffer(GL_FRONT, front);
    read_default_buffer(GL_BACK, back);
    CHECK_MSG(front[0] == 255 && front[1] == 0, "FRONT is %u,%u,%u, want the red drawn under FRONT_LEFT",
              front[0], front[1], front[2]);
    CHECK_MSG(back[0] == 0 && back[1] == 255, "BACK is %u,%u,%u, want the green drawn under BACK_LEFT",
              back[0], back[1], back[2]);

    glDrawBuffer(GL_LEFT);
    glUniform4f(colour, 0.0f, 0.0f, 1.0f, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    read_default_buffer(GL_BACK, back);
    CHECK_MSG(back[2] == 255 && back[1] == 0, "BACK is %u,%u,%u after a blue draw under GL_LEFT", back[0], back[1], back[2]);

    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    glClearColor(0, 0, 0, 0);
    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
}

// GL_FRONT_AND_BACK and GL_LEFT select both the front and the back buffer of a
// mono double-buffered window: glClear and glClearBuffer(GL_COLOR, 0) clear both.
GPU_TEST(framebuffer, front_and_back_clears_both_window_buffers)
{
    static const GLenum both[2] = { GL_FRONT_AND_BACK, GL_LEFT };
    static const GLfloat white[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    GLubyte front[4] = { 0 }, back[4] = { 0 };

    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    for (int i = 0; i < 2; i++)
    {
        clear_default_buffer(GL_FRONT, 1, 0, 0);
        clear_default_buffer(GL_BACK, 0, 0, 1);
        clear_default_buffer(both[i], 0, 1, 0);
        read_default_buffer(GL_FRONT, front);
        read_default_buffer(GL_BACK, back);
        CHECK_MSG(front[1] == 255 && front[0] == 0 && back[1] == 255 && back[2] == 0,
                  "glClear under 0x%x: FRONT %u,%u,%u BACK %u,%u,%u, want both green", both[i],
                  front[0], front[1], front[2], back[0], back[1], back[2]);

        glDrawBuffer(both[i]);
        glClearBufferfv(GL_COLOR, 0, white);
        read_default_buffer(GL_FRONT, front);
        read_default_buffer(GL_BACK, back);
        CHECK_MSG(front[0] == 255 && front[2] == 255 && back[0] == 255 && back[2] == 255,
                  "glClearBuffer under 0x%x: FRONT %u,%u,%u BACK %u,%u,%u, want both white", both[i],
                  front[0], front[1], front[2], back[0], back[1], back[2]);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    }

    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    glClearColor(0, 0, 0, 0);
}

// glReadPixels, glCopyTexSubImage2D and glBlitFramebuffer read the window
// buffer glReadBuffer names (GL 4.6 18.2.1), not the one drawn into last.
// GL_NONE is INVALID_OPERATION for the first two; a blit ignores its colour bit.
GPU_TEST(framebuffer, reads_from_the_window_follow_glreadbuffer)
{
    GLubyte front[4] = { 0 }, back[4] = { 0 }, texel[4] = { 0 };
    GLuint tex, fbo;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    clear_default_buffer(GL_FRONT, 1, 0, 0);
    clear_default_buffer(GL_BACK, 0, 1, 0);

    glReadBuffer(GL_FRONT);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, front);
    glReadBuffer(GL_BACK);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, back);
    CHECK_MSG(front[0] == 255 && front[1] == 0, "glReadPixels from FRONT gave %u,%u,%u, want red", front[0], front[1], front[2]);
    CHECK_MSG(back[0] == 0 && back[1] == 255, "glReadPixels from BACK gave %u,%u,%u, want green", back[0], back[1], back[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // a copy into a texture
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
    glReadBuffer(GL_FRONT);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 8, 8);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, texel);
    CHECK_MSG(texel[0] == 255 && texel[1] == 0, "glCopyTexSubImage2D from FRONT gave %u,%u,%u, want red",
              texel[0], texel[1], texel[2]);

    // a blit out of the window into the texture
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glReadBuffer(GL_BACK);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    glBlitFramebuffer(0, 0, 8, 8, 0, 0, 8, 8, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, texel);
    CHECK_MSG(texel[1] == 255 && texel[0] == 0, "a blit from BACK gave %u,%u,%u, want green", texel[0], texel[1], texel[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // nothing to read
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glReadBuffer(GL_NONE);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, back);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);
    glBindTexture(GL_TEXTURE_2D, tex);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 8, 8);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);

    // a blit's colour bit is ignored when the read buffer is NONE (18.3.1)
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBlitFramebuffer(0, 0, 8, 8, 0, 0, 8, 8, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, texel);
    CHECK_MSG(texel[0] == 0 && texel[1] == 0, "a blit with read buffer NONE copied %u,%u,%u", texel[0], texel[1], texel[2]);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    glClearColor(0, 0, 0, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

// Under glDrawBuffer(GL_FRONT_AND_BACK) or GL_LEFT a draw writes both colour
// buffers of the double-buffered mono window, each blended against its own
// contents and under the same write mask (GL 4.6 17.4.1, 17.3.6), whatever
// stages the program has.

#ifndef GL_MESH_SHADER_EXT
#define GL_MESH_SHADER_EXT 0x9559
#endif

static const char *both_vs =
    "#version 450 core\nlayout(location = 0) in vec2 p;\n"
    "out gl_PerVertex { vec4 gl_Position; };\n"
    "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
static const char *both_fs =
    "#version 450 core\nuniform vec4 colour;\nout vec4 o;\nvoid main() { o = colour; }\n";

static GLuint both_compile(GLenum type, const char *src, char *log, int n)
{
    GLuint sh = glCreateShader(type);
    GLint ok = 0;

    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok)
        glGetShaderInfoLog(sh, n, NULL, log);
    return ok ? sh : 0;
}

static GLuint both_link(const GLenum *types, const char **srcs, int count)
{
    GLuint prog = glCreateProgram();
    GLint ok = 0;
    char log[1024] = "";

    for (int i = 0; i < count; i++)
    {
        GLuint sh = both_compile(types[i], srcs[i], log, sizeof log);

        CHECK_MSG(sh != 0, "stage 0x%x did not compile: %s", types[i], log);
        if (!sh)
            return 0;
        glAttachShader(prog, sh);
        glDeleteShader(sh);
    }
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok)
        glGetProgramInfoLog(prog, sizeof log, NULL, log);
    CHECK_MSG(ok, "did not link: %s", log);
    return ok ? prog : 0;
}

typedef enum { BOTH_TRIANGLES, BOTH_PATCHES, BOTH_MESH } BothDraw;

static void both_draw(BothDraw how)
{
    if (how == BOTH_PATCHES)
    {
        glPatchParameteri(GL_PATCH_VERTICES, 3);
        glDrawArrays(GL_PATCHES, 0, 6);
    }
    else if (how == BOTH_MESH)
    {
        void (*draw)(GLuint, GLuint, GLuint) =
            (void (*)(GLuint, GLuint, GLuint))dlsym(RTLD_DEFAULT, "glDrawMeshTasksEXT");

        CHECK(draw != NULL);
        if (draw)
            draw(1, 1, 1);
    }
    else
        glDrawArrays(GL_TRIANGLES, 0, 6);
}

static int both_is(const GLubyte p[4], int r, int g, int b)
{
    return abs(p[0] - r) <= 2 && abs(p[1] - g) <= 2 && abs(p[2] - b) <= 2;
}

// Draws with prog (or the bound pipeline, colour set in colour_prog) under
// FRONT_AND_BACK with additive blending, then under LEFT with a write mask
static void both_buffers_check(const char *what, GLuint colour_prog, BothDraw how)
{
    GLint colour = glGetUniformLocation(colour_prog, "colour");
    GLubyte front[4] = { 0 }, back[4] = { 0 };

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 8, 8);
    clear_default_buffer(GL_FRONT, 1, 0, 0);
    clear_default_buffer(GL_BACK, 0, 0, 1);

    glDrawBuffer(GL_FRONT_AND_BACK);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glProgramUniform4f(colour_prog, colour, 0, 1, 0, 1);
    both_draw(how);
    glDisable(GL_BLEND);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    read_default_buffer(GL_FRONT, front);
    read_default_buffer(GL_BACK, back);
    CHECK_MSG(both_is(front, 255, 255, 0) && both_is(back, 0, 255, 255),
              "%s under FRONT_AND_BACK, green added: FRONT %u,%u,%u (want yellow), BACK %u,%u,%u (want cyan)",
              what, front[0], front[1], front[2], back[0], back[1], back[2]);

    glDrawBuffer(GL_LEFT);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glColorMask(GL_TRUE, GL_FALSE, GL_TRUE, GL_TRUE);
    glProgramUniform4f(colour_prog, colour, 1, 1, 1, 1);
    both_draw(how);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    read_default_buffer(GL_FRONT, front);
    read_default_buffer(GL_BACK, back);
    CHECK_MSG(both_is(front, 255, 0, 255) && both_is(back, 255, 0, 255),
              "%s under LEFT, white with green masked: FRONT %u,%u,%u, BACK %u,%u,%u, want magenta in both",
              what, front[0], front[1], front[2], back[0], back[1], back[2]);

    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
}

GPU_TEST(framebuffer, front_and_back_draws_write_both_window_buffers)
{
    GLuint vao, vbo, prog;

    vao = mgl_fullscreen_quad(&vbo);

    // vertex and fragment
    {
        const GLenum t[] = { GL_VERTEX_SHADER, GL_FRAGMENT_SHADER };
        const char *s[] = { both_vs, both_fs };

        if ((prog = both_link(t, s, 2)))
        {
            glUseProgram(prog);
            both_buffers_check("vertex and fragment", prog, BOTH_TRIANGLES);
            glUseProgram(0);
            glDeleteProgram(prog);
        }
    }

    // alpha-tested, which draws with the coverage variant of the function
    // that writes both buffers; blending must still apply to the second
    // (bindBlendStateToPipelineStateDescriptor). The alpha test is
    // compatibility-only, so a core-only build leaves this out.
#ifndef MGL_NO_COMPAT_PROFILE
    {
        const GLenum t[] = { GL_VERTEX_SHADER, GL_FRAGMENT_SHADER };
        const char *s[] = { both_vs, both_fs };

        if ((prog = both_link(t, s, 2)))
        {
            glUseProgram(prog);
            glAlphaFunc(GL_GREATER, 0.5f);
            glEnable(GL_ALPHA_TEST);
            both_buffers_check("alpha-tested", prog, BOTH_TRIANGLES);

            // and a test that fails discards in both buffers
            GLubyte front[4] = { 0 }, back[4] = { 0 };

            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glViewport(0, 0, 8, 8);
            clear_default_buffer(GL_FRONT, 1, 0, 0);
            clear_default_buffer(GL_BACK, 0, 0, 1);
            glDrawBuffer(GL_FRONT_AND_BACK);
            glAlphaFunc(GL_LESS, 0.5f);
            glProgramUniform4f(prog, glGetUniformLocation(prog, "colour"), 0, 1, 0, 1);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            read_default_buffer(GL_FRONT, front);
            read_default_buffer(GL_BACK, back);
            CHECK_MSG(both_is(front, 255, 0, 0) && both_is(back, 0, 0, 255),
                      "alpha 1 is not less than 0.5: FRONT %u,%u,%u (want red), BACK %u,%u,%u (want blue)",
                      front[0], front[1], front[2], back[0], back[1], back[2]);
            glDrawBuffer(GL_BACK);
            glReadBuffer(GL_BACK);

            glDisable(GL_ALPHA_TEST);
            glAlphaFunc(GL_ALWAYS, 0.0f);
            glUseProgram(0);
            glDeleteProgram(prog);
        }
    }
#endif

    // writing cull distances, which draws through a copy with a geometry stage
    {
        static const char *cull_vs =
            "#version 450 core\nlayout(location = 0) in vec2 p;\n"
            "out gl_PerVertex { vec4 gl_Position; float gl_CullDistance[1]; };\n"
            "void main() { gl_CullDistance[0] = 1.0; gl_Position = vec4(p, 0.0, 1.0); }\n";
        const GLenum t[] = { GL_VERTEX_SHADER, GL_FRAGMENT_SHADER };
        const char *s[] = { cull_vs, both_fs };

        if ((prog = both_link(t, s, 2)))
        {
            glUseProgram(prog);
            both_buffers_check("writing cull distances", prog, BOTH_TRIANGLES);
            glUseProgram(0);
            glDeleteProgram(prog);
        }
    }

    // with a geometry stage
    {
        static const char *gs =
            "#version 450 core\nlayout(triangles) in;\nlayout(triangle_strip, max_vertices = 3) out;\n"
            "in gl_PerVertex { vec4 gl_Position; } gl_in[];\nout gl_PerVertex { vec4 gl_Position; };\n"
            "void main() { for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); } "
            "EndPrimitive(); }\n";
        const GLenum t[] = { GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER };
        const char *s[] = { both_vs, gs, both_fs };

        if ((prog = both_link(t, s, 3)))
        {
            glUseProgram(prog);
            both_buffers_check("with a geometry stage", prog, BOTH_TRIANGLES);
            glUseProgram(0);
            glDeleteProgram(prog);
        }
    }

    // tessellating
    {
        static const char *tcs =
            "#version 450 core\nlayout(vertices = 3) out;\n"
            "in gl_PerVertex { vec4 gl_Position; } gl_in[];\nout gl_PerVertex { vec4 gl_Position; } gl_out[];\n"
            "void main() { gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
            "  if (gl_InvocationID == 0) { gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0;\n"
            "    gl_TessLevelOuter[2] = 1.0; gl_TessLevelInner[0] = 1.0; } }\n";
        static const char *tes =
            "#version 450 core\nlayout(triangles) in;\n"
            "in gl_PerVertex { vec4 gl_Position; } gl_in[];\nout gl_PerVertex { vec4 gl_Position; };\n"
            "void main() { gl_Position = gl_TessCoord.x * gl_in[0].gl_Position + gl_TessCoord.y * "
            "gl_in[1].gl_Position + gl_TessCoord.z * gl_in[2].gl_Position; }\n";
        const GLenum t[] = { GL_VERTEX_SHADER, GL_TESS_CONTROL_SHADER, GL_TESS_EVALUATION_SHADER, GL_FRAGMENT_SHADER };
        const char *s[] = { both_vs, tcs, tes, both_fs };

        if ((prog = both_link(t, s, 4)))
        {
            glUseProgram(prog);
            both_buffers_check("tessellating", prog, BOTH_PATCHES);
            glUseProgram(0);
            glDeleteProgram(prog);
        }
    }

    // a mesh stage
    {
        static const char *ms =
            "#version 460\n#extension GL_EXT_mesh_shader : require\nlayout(local_size_x = 1) in;\n"
            "layout(triangles, max_vertices = 3, max_primitives = 1) out;\n"
            "void main() { SetMeshOutputsEXT(3u, 1u);\n"
            "  gl_MeshVerticesEXT[0].gl_Position = vec4(-1.0, -1.0, 0.0, 1.0);\n"
            "  gl_MeshVerticesEXT[1].gl_Position = vec4(3.0, -1.0, 0.0, 1.0);\n"
            "  gl_MeshVerticesEXT[2].gl_Position = vec4(-1.0, 3.0, 0.0, 1.0);\n"
            "  gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0u, 1u, 2u); }\n";
        static const char *mfs =
            "#version 460\nuniform vec4 colour;\nlayout(location = 0) out vec4 o;\nvoid main() { o = colour; }\n";
        const GLenum t[] = { GL_MESH_SHADER_EXT, GL_FRAGMENT_SHADER };
        const char *s[] = { ms, mfs };

        if ((prog = both_link(t, s, 2)))
        {
            glUseProgram(prog);
            both_buffers_check("a mesh stage", prog, BOTH_MESH);
            glUseProgram(0);
            glDeleteProgram(prog);
        }
    }

    // a program pipeline of separate stages
    {
        GLuint vp = glCreateShaderProgramv(GL_VERTEX_SHADER, 1, &both_vs);
        GLuint fp = glCreateShaderProgramv(GL_FRAGMENT_SHADER, 1, &both_fs);
        GLuint pipe;

        glGenProgramPipelines(1, &pipe);
        glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, vp);
        glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, fp);
        glBindProgramPipeline(pipe);
        both_buffers_check("a program pipeline", fp, BOTH_TRIANGLES);
        glBindProgramPipeline(0);
        glDeleteProgramPipelines(1, &pipe);
        glDeleteProgram(vp);
        glDeleteProgram(fp);
    }

    glBindVertexArray(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
}

// A fragment shader writing no colour leaves both buffers as they were; a
// switch between BACK and FRONT_AND_BACK with a pass open draws each draw
// where it belongs
GPU_TEST(framebuffer, front_and_back_draws_follow_the_draw_buffer_and_the_shader)
{
    static const char *nothing = "#version 450 core\nvoid main() { }\n";
    const GLenum t[] = { GL_VERTEX_SHADER, GL_FRAGMENT_SHADER };
    const char *plain[] = { both_vs, both_fs }, *silent[] = { both_vs, nothing };
    GLuint vao, vbo, prog = both_link(t, plain, 2), quiet = both_link(t, silent, 2);
    GLubyte front[4] = { 0 }, back[4] = { 0 };
    GLint colour;

    if (!prog || !quiet)
        return;

    vao = mgl_fullscreen_quad(&vbo);
    colour = glGetUniformLocation(prog, "colour");
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, 8, 8);
    clear_default_buffer(GL_FRONT, 1, 0, 0);
    clear_default_buffer(GL_BACK, 0, 0, 1);

    glDrawBuffer(GL_FRONT_AND_BACK);
    glUseProgram(quiet);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    read_default_buffer(GL_FRONT, front);
    read_default_buffer(GL_BACK, back);
    CHECK_MSG(both_is(front, 255, 0, 0) && both_is(back, 0, 0, 255),
              "a shader writing no colour changed FRONT to %u,%u,%u or BACK to %u,%u,%u",
              front[0], front[1], front[2], back[0], back[1], back[2]);

    // black in both, then red into BACK and green added to both, one pass
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glDrawBuffer(GL_BACK);
    glUniform4f(colour, 1, 0, 0, 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDrawBuffer(GL_FRONT_AND_BACK);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glUniform4f(colour, 0, 1, 0, 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_BLEND);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    read_default_buffer(GL_FRONT, front);
    read_default_buffer(GL_BACK, back);
    CHECK_MSG(both_is(front, 0, 255, 0) && both_is(back, 255, 255, 0),
              "FRONT %u,%u,%u (want green), BACK %u,%u,%u (want yellow)",
              front[0], front[1], front[2], back[0], back[1], back[2]);

    // a scissored clear and a colour-masked one, both drawn rather than
    // loaded, reach both buffers
    glDisable(GL_BLEND);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 6, 6);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_FALSE, GL_FALSE, GL_TRUE);
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    read_default_buffer(GL_FRONT, front);
    read_default_buffer(GL_BACK, back);
    CHECK_MSG(both_is(front, 255, 0, 255) && both_is(back, 255, 0, 255),
              "scissored blue then red-only white: FRONT %u,%u,%u, BACK %u,%u,%u, want magenta in both",
              front[0], front[1], front[2], back[0], back[1], back[2]);
    glReadBuffer(GL_FRONT);
    glReadPixels(7, 7, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, front);
    glReadBuffer(GL_BACK);
    glReadPixels(7, 7, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, back);
    CHECK_MSG(both_is(front, 255, 0, 0) && both_is(back, 255, 0, 0),
              "outside the scissor: FRONT %u,%u,%u, BACK %u,%u,%u, want red in both",
              front[0], front[1], front[2], back[0], back[1], back[2]);

    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteProgram(quiet);
    glBindVertexArray(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
}

// These tests each made Metal's API validation report a misuse: a window depth
// buffer sampled without ShaderRead (the window blit's mgl_fill_d/mgl_fill_s),
// an X32_Stencil8 view of a D32F_S8 image made without PixelFormatView (blit
// into multisample), a pass with no attachment and no size (a framebuffer left
// empty by deleting its texture), a clearDepth outside [0,1], and the
// default framebuffer's GL_NONE draw buffer, and a shader writing gl_Layer into
// a pass with no layer count. This runs them in a child process
// of this binary with validation on, which aborts the child on the first error.
extern char **environ;

GPU_TEST(framebuffer, framebuffer_paths_pass_metal_validation)
{
    static const char *tests[] = {
        "framebuffer_dsa.depth_and_stencil_blit_into_multisample",
        "framebuffer_dsa.a_depth_ramp_round_trips_through_multisample",
        "framebuffer.deleting_an_attached_texture_detaches_it",
        "framebuffer.blits_depth_and_stencil_out_of_the_window",
        "framebuffer.a_float_depth_buffer_keeps_a_clear_buffer_depth_outside_zero_one",
        "framebuffer.default_draw_buffer_none_writes_no_colour",
        "framebuffer.front_and_back_draws_write_both_window_buffers",
        "framebuffer.front_and_back_draws_follow_the_draw_buffer_and_the_shader",
        "framebuffer.stencil_blits_off_the_edge_and_between_multisample_packed_images",
        "framebuffer.depth_and_stencil_read_from_the_window_are_depth_and_stencil",
        "layered_rendering.gl_layer_is_ignored_on_a_framebuffer_that_is_not_layered",
        "transform_feedback_gs.gl_layer_is_captured",
        "ssbo.a_draw_whose_storage_blocks_have_too_small_buffers_still_draws",
        "ssbo.a_draw_writing_a_storage_block_too_big_for_its_buffer_lands_the_bytes_there_are",
        "ssbo.a_dispatch_whose_storage_block_is_too_big_for_its_buffer_runs_and_lands_the_bytes_there_are",
        "ssbo.a_draw_whose_uniform_block_is_too_big_for_its_buffer_still_draws",
    };
    const int count = sizeof tests / sizeof tests[0];
    const char *tmp = getenv("TMPDIR");
    char exe[4096], out[1024], filter[4096] = "", line[512], first[512] = "", want[64];
    uint32_t len = sizeof exe;
    char *argv[] = { exe, "--filter", filter, NULL };
    char *envp[512];
    int n = 0, fd, status = 0, passed = 0;
    posix_spawn_file_actions_t fa;
    pid_t pid;
    FILE *f;

    for (int i = 0; i < count; i++)
    {
        strlcat(filter, i ? "," : "", sizeof filter);
        strlcat(filter, tests[i], sizeof filter);
    }
    snprintf(want, sizeof want, "%d passed, 0 failed", count);

    CHECK(_NSGetExecutablePath(exe, &len) == 0);
    snprintf(out, sizeof out, "%s/mgl_validation_XXXXXX", tmp && *tmp ? tmp : "/tmp");
    fd = mkstemp(out);
    CHECK(fd >= 0);
    if (fd < 0)
        return;

    for (char **e = environ; *e && n < 509; e++)
        if (strncmp(*e, "MTL_DEBUG_LAYER", 15))
            envp[n++] = *e;
    envp[n++] = "MTL_DEBUG_LAYER=1";
    envp[n++] = "MTL_DEBUG_LAYER_ERROR_MODE=assert";
    envp[n] = NULL;

    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fd, 1);
    posix_spawn_file_actions_adddup2(&fa, fd, 2);
    CHECK(posix_spawn(&pid, exe, &fa, NULL, argv, envp) == 0 && waitpid(pid, &status, 0) == pid);
    posix_spawn_file_actions_destroy(&fa);
    close(fd);

    f = fopen(out, "r");
    while (f && fgets(line, sizeof line, f))
    {
        passed |= strstr(line, want) != NULL;
        if (!first[0] && (strstr(line, "assertion") || strstr(line, "FAIL")))
            snprintf(first, sizeof first, "%s", line);
    }
    if (f)
        fclose(f);
    unlink(out);

    CHECK_MSG(WIFEXITED(status) && WEXITSTATUS(status) == 0 && passed,
              "under validation the child %s %d: %s", WIFSIGNALED(status) ? "died of signal" : "exited",
              WIFSIGNALED(status) ? WTERMSIG(status) : WEXITSTATUS(status), first[0] ? first : "(no message)");
}

// GL_DOUBLEBUFFER and GL_STEREO are state of the draw framebuffer (GL 4.6
// table 23.73), queried with every glGet form; GL_DRAW_BUFFER follows the
// bound draw framebuffer too, whichever object a DSA call changed last
GPU_TEST(framebuffer, doublebuffer_stereo_and_draw_buffer_follow_the_draw_framebuffer)
{
    GLboolean b = 9;
    GLint i = 9, db = 0;
    GLfloat f = 9;
    GLuint fbo = 0, rb = 0;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    mgl_drain_errors();
    glGetBooleanv(GL_DOUBLEBUFFER, &b);
    glGetIntegerv(GL_DOUBLEBUFFER, &i);
    glGetFloatv(GL_DOUBLEBUFFER, &f);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    CHECK_MSG(b == GL_TRUE && i == 1 && f == 1.0f, "the window's GL_DOUBLEBUFFER is %d %d %f", b, i, f);
    glGetBooleanv(GL_STEREO, &b);
    glGetIntegerv(GL_STEREO, &i);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    CHECK_MSG(b == GL_FALSE && i == 0, "the window's GL_STEREO is %d %d", b, i);

    glGenRenderbuffers(1, &rb);
    glBindRenderbuffer(GL_RENDERBUFFER, rb);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 4, 4);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rb);
    glGetBooleanv(GL_DOUBLEBUFFER, &b);
    glGetIntegerv(GL_STEREO, &i);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    CHECK_MSG(b == GL_FALSE && i == 0, "an FBO's GL_DOUBLEBUFFER/GL_STEREO are %d %d", b, i);

    // the window's draw buffer changed while the FBO is bound
    glNamedFramebufferDrawBuffer(0, GL_FRONT);
    glGetIntegerv(GL_DRAW_BUFFER, &db);
    CHECK_MSG(db == GL_COLOR_ATTACHMENT0, "GL_DRAW_BUFFER with the FBO bound is 0x%x", db);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glGetIntegerv(GL_DRAW_BUFFER, &db);
    CHECK_MSG(db == GL_FRONT, "GL_DRAW_BUFFER of the window is 0x%x, want FRONT", db);

    // and the FBO's changed while the window is bound
    glNamedFramebufferDrawBuffer(fbo, GL_NONE);
    glGetIntegerv(GL_DRAW_BUFFER, &db);
    CHECK_MSG(db == GL_FRONT, "GL_DRAW_BUFFER of the window is 0x%x after a DSA call on the FBO", db);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGetIntegerv(GL_DRAW_BUFFER, &db);
    CHECK_MSG(db == GL_NONE, "GL_DRAW_BUFFER of the FBO is 0x%x, want NONE", db);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDrawBuffer(GL_BACK);
    glDeleteFramebuffers(1, &fbo);
    glDeleteRenderbuffers(1, &rb);
}

// GL_LEFT and GL_FRONT_AND_BACK as the window's read buffer read the front
// left buffer (GL 4.6 18.2.1), for glReadPixels and glCopyTexSubImage alike
GPU_TEST(framebuffer, left_and_front_and_back_read_the_windows_front_buffer)
{
    static const GLenum which[] = { GL_LEFT, GL_FRONT_AND_BACK };
    GLubyte px[4], texel[4];
    GLuint tex, fbo;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
    glGenFramebuffers(1, &fbo);

    for (unsigned i = 0; i < 2; i++)
    {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        clear_default_buffer(GL_FRONT, 1, 0, 0);
        clear_default_buffer(GL_BACK, 0, 1, 0);
        mgl_drain_errors();

        memset(px, 0, sizeof px);
        glReadBuffer(which[i]);
        CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
        glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
        CHECK_MSG(px[0] == 255 && px[1] == 0, "glReadPixels under 0x%x gave %u,%u,%u, want FRONT's red",
                  which[i], px[0], px[1], px[2]);

        glBindTexture(GL_TEXTURE_2D, tex);
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 8, 8);
        CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
        memset(texel, 0, sizeof texel);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, texel);
        CHECK_MSG(texel[0] == 255 && texel[1] == 0, "glCopyTexSubImage2D under 0x%x gave %u,%u,%u, want red",
                  which[i], texel[0], texel[1], texel[2]);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glReadBuffer(GL_BACK);
    glDrawBuffer(GL_BACK);
    glClearColor(0, 0, 0, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

// Stencil-only blits between packed depth-stencil images: a source region
// running off the edge (the pixels outside are undefined, but nothing fails),
// and two multisample images of one size, which keep their depth
static GLuint packedFbo(GLuint *tex, int samples, int size)
{
    GLuint fbo;
    GLenum target = samples ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D;

    glGenTextures(1, tex);
    glBindTexture(target, *tex);
    if (samples)
        glTexImage2DMultisample(target, samples, GL_DEPTH32F_STENCIL8, size, size, GL_TRUE);
    else
        glTexStorage2D(target, 1, GL_DEPTH32F_STENCIL8, size, size);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, target, *tex, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    return fbo;
}

static void clearDepthStencil(GLuint fbo, float depth, int stencil)
{
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glClearBufferfi(GL_DEPTH_STENCIL, 0, depth, stencil);
}

GPU_TEST(framebuffer, stencil_blits_off_the_edge_and_between_multisample_packed_images)
{
    GLuint t[5], src, dst, msa, msb, res;
    GLubyte s = 0;
    GLfloat d = 0;

    src = packedFbo(&t[0], 0, 8);
    dst = packedFbo(&t[1], 0, 8);
    clearDepthStencil(src, 0.5f, 5);
    clearDepthStencil(dst, 1.0f, 0);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, src);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, dst);
    glBlitFramebuffer(4, 4, 12, 12, 0, 0, 8, 8, GL_STENCIL_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, dst);
    glReadPixels(1, 1, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &s);
    CHECK_MSG(s == 5, "the part of the region inside the source copied stencil %u, want 5", s);

    msa = packedFbo(&t[2], 4, 8);
    msb = packedFbo(&t[3], 4, 8);
    res = packedFbo(&t[4], 0, 8);
    clearDepthStencil(msa, 0.25f, 7);
    clearDepthStencil(msb, 1.0f, 0);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, msa);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, msb);
    glBlitFramebuffer(0, 0, 8, 8, 0, 0, 8, 8, GL_STENCIL_BUFFER_BIT, GL_NEAREST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, msb);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, res);
    glBlitFramebuffer(0, 0, 8, 8, 0, 0, 8, 8, GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, res);
    glReadPixels(3, 3, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &s);
    glReadPixels(3, 3, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    CHECK_MSG(s == 7, "the multisample stencil blit gave %u, want 7", s);
    CHECK_MSG(d > 0.99f, "the multisample stencil blit changed depth to %f", d);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    GLuint fbos[5] = { src, dst, msa, msb, res };
    glDeleteFramebuffers(5, fbos);
    glDeleteTextures(5, t);
}

// The window has one depth buffer and one stencil buffer whichever colour
// buffer is drawn (GL 4.6 9.2, 17.4.1): what a pass into FRONT leaves in them
// is what the next pass into BACK tests against
GPU_TEST(framebuffer, the_window_has_one_depth_and_stencil_buffer_for_both_colour_buffers)
{
    static const char *vs =
        "#version 330 core\nlayout(location = 0) in vec2 p;\nuniform float z;\n"
        "void main() { gl_Position = vec4(p, z, 1.0); }\n";
    static const char *fs =
        "#version 330 core\nout vec4 o;\nvoid main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    char log[512] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log), vao, vbo;
    GLubyte px[4];
    GLint depth_bits = 0, stencil_bits = 0;

    CHECK_MSG(prog != 0, "%s", log);
    if (!prog)
        return;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_DEPTH, GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE, &depth_bits);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_STENCIL, GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE, &stencil_bits);
    mgl_drain_errors();
    if (depth_bits == 0)
        SKIP("the window has no depth buffer");

    vao = mgl_fullscreen_quad(&vbo);
    glUseProgram(prog);
    glUniform1f(glGetUniformLocation(prog, "z"), 0.0f);

    // the quad lands where it is read
    glDrawBuffer(GL_BACK);
    glViewport(0, 0, 8, 8);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glReadBuffer(GL_BACK);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[1] == 255, "the quad did not land: %u,%u,%u", px[0], px[1], px[2]);

    // BACK: black, depth 1
    glDrawBuffer(GL_BACK);
    glClearColor(0, 0, 0, 1);
    glClearDepth(1.0);
    glClearStencil(0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    // FRONT: depth 0 and stencil 3, both the window's only ones
    glDrawBuffer(GL_FRONT);
    glClearDepth(0.0);
    glClearStencil(3);
    glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    // BACK again: a draw at z 0 (depth 0.5) fails a LESS test against 0
    glDrawBuffer(GL_BACK);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_DEPTH_TEST);
    glReadBuffer(GL_BACK);
    glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[1] == 0, "a draw into BACK passed against FRONT's depth clear of 0: %u,%u,%u", px[0], px[1], px[2]);

    if (stencil_bits)
    {
        glClear(GL_COLOR_BUFFER_BIT);
        glEnable(GL_STENCIL_TEST);
        glStencilFunc(GL_EQUAL, 3, 0xFF);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glDisable(GL_STENCIL_TEST);
        glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        CHECK_MSG(px[1] == 255, "a draw into BACK did not see FRONT's stencil clear of 3: %u,%u,%u", px[0], px[1], px[2]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glClearDepth(1.0);
    glClearStencil(0);
    glClearColor(0, 0, 0, 0);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
}

// Depth and stencil read back from the window come from its depth and stencil
// buffers, whatever its read buffer -- GL_NONE included, since that only
// governs colour (GL 4.6 18.2.2) -- and a copy into a depth texture copies depth
GPU_TEST(framebuffer, depth_and_stencil_read_from_the_window_are_depth_and_stencil)
{
    GLfloat d = -1;
    GLubyte s = 0;
    GLuint ds = 0, tex, fbo;
    GLint depth_bits = 0, stencil_bits = 0;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_DEPTH, GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE, &depth_bits);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_STENCIL, GL_FRAMEBUFFER_ATTACHMENT_STENCIL_SIZE, &stencil_bits);
    mgl_drain_errors();
    if (depth_bits == 0 || stencil_bits == 0)
        SKIP("the window has no depth or stencil buffer");

    glDrawBuffer(GL_BACK);
    glClearColor(1, 1, 1, 1);
    glClearDepth(0.25);
    glClearStencil(9);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    for (int none = 0; none < 2; none++)
    {
        glReadBuffer(none ? GL_NONE : GL_BACK);
        d = -1;
        s = 0;
        ds = 0;
        glReadPixels(2, 2, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
        glReadPixels(2, 2, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &s);
        glReadPixels(2, 2, 1, 1, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, &ds);
        CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
        CHECK_MSG(d > 0.249f && d < 0.251f, "depth read from the window (read buffer %s) is %f, want 0.25",
                  none ? "NONE" : "BACK", d);
        CHECK_MSG(s == 9, "stencil read from the window (read buffer %s) is %u, want 9", none ? "NONE" : "BACK", s);
        CHECK_MSG((ds & 0xFF) == 9 && (ds >> 8) > 0x3FFF00u && (ds >> 8) < 0x400100u,
                  "depth-stencil read from the window is 0x%08x, want depth 0.25, stencil 9", ds);
    }

    glReadBuffer(GL_BACK);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, 8, 8);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 8, 8);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, tex, 0);
    d = -1;
    glReadPixels(2, 2, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
    CHECK_MSG(d > 0.249f && d < 0.251f, "a copy of the window's depth into a texture holds %f, want 0.25", d);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // Texture copies (GL 4.6 8.6): read buffer NONE is INVALID_OPERATION for
    // a colour destination, from the window or a framebuffer object; a depth
    // destination needs the read framebuffer's depth buffer, not its read
    // buffer (as Mesa and the desktop drivers have it), so the window's depth
    // still copies with NONE, and an FBO with no depth image is
    // INVALID_OPERATION. A failed glCopyTexImage leaves the level undefined.
    {
        GLuint cfbo, ctex, cdst, ddst, fresh;
        GLint lw;

        glGenTextures(1, &cdst);
        glBindTexture(GL_TEXTURE_2D, cdst);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
        glGenTextures(1, &ddst);
        glBindTexture(GL_TEXTURE_2D, ddst);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, 8, 8);
        glGenTextures(1, &ctex);
        glBindTexture(GL_TEXTURE_2D, ctex);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
        glGenFramebuffers(1, &cfbo);
        glBindFramebuffer(GL_FRAMEBUFFER, cfbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ctex, 0);
        CHECK_EQ_UINT(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER), GL_FRAMEBUFFER_COMPLETE);
        mgl_drain_errors();

        for (int window = 0; window < 2; window++)
        {
            const char *from = window ? "the window" : "an FBO";

            glBindFramebuffer(GL_READ_FRAMEBUFFER, window ? 0 : cfbo);
            glReadBuffer(GL_NONE);
            mgl_drain_errors();
            glBindTexture(GL_TEXTURE_2D, cdst);
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 8, 8);
            CHECK_MSG(glGetError() == GL_INVALID_OPERATION,
                      "glCopyTexSubImage2D of colour from %s with read buffer NONE raised no INVALID_OPERATION", from);
            glGenTextures(1, &fresh);
            glBindTexture(GL_TEXTURE_2D, fresh);
            glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 0, 0, 8, 8, 0);
            CHECK_MSG(glGetError() == GL_INVALID_OPERATION,
                      "glCopyTexImage2D of colour from %s with read buffer NONE raised no INVALID_OPERATION", from);
            lw = -1;
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &lw);
            CHECK_MSG(lw == 0, "a failed glCopyTexImage2D from %s defined the level (width %d)", from, lw);
            glDeleteTextures(1, &fresh);
        }

        // the window's depth, read buffer still NONE: allowed
        glBindTexture(GL_TEXTURE_2D, ddst);
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 8, 8);
        CHECK_MSG(glGetError() == GL_NO_ERROR, "a depth copy from the window with read buffer NONE was refused");

        // an FBO with colour only has no depth to copy
        glBindFramebuffer(GL_READ_FRAMEBUFFER, cfbo);
        glReadBuffer(GL_COLOR_ATTACHMENT0);
        mgl_drain_errors();
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 8, 8);
        CHECK_MSG(glGetError() == GL_INVALID_OPERATION,
                  "glCopyTexSubImage2D of depth from an FBO with no depth raised no INVALID_OPERATION");
        glGenTextures(1, &fresh);
        glBindTexture(GL_TEXTURE_2D, fresh);
        glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, 0, 0, 8, 8, 0);
        CHECK_MSG(glGetError() == GL_INVALID_OPERATION,
                  "glCopyTexImage2D of depth from an FBO with no depth raised no INVALID_OPERATION");
        glDeleteTextures(1, &fresh);

        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        glReadBuffer(GL_BACK);
        mgl_drain_errors();
        glDeleteFramebuffers(1, &cfbo);
        GLuint texs[3] = { ctex, cdst, ddst };
        glDeleteTextures(3, texs);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glClearDepth(1.0);
    glClearStencil(0);
    glClearColor(0, 0, 0, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
}

// A swap on the double-buffered window, headless too, shows BACK's frame and
// makes it FRONT (GL 4.6 17.4.1), even when the last thing drawn went into
// FRONT; a swap with nothing drawn since shows the same frame again
GPU_TEST(framebuffer, a_swap_makes_backs_frame_the_front_buffer)
{
    GLboolean dbl = GL_FALSE;
    GLubyte px[4];

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glGetBooleanv(GL_DOUBLEBUFFER, &dbl);
    CHECK(dbl == GL_TRUE);
    glDisable(GL_SCISSOR_TEST);

    clear_default_buffer(GL_FRONT, 0, 0, 0);
    clear_default_buffer(GL_BACK, 1, 0, 0);
    MGLswapBuffers(NULL);
    glReadBuffer(GL_FRONT);
    glReadPixels(2, 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[0] == 255 && px[1] == 0 && px[2] == 0, "after a swap FRONT is %u,%u,%u, want BACK's red",
              px[0], px[1], px[2]);

    clear_default_buffer(GL_BACK, 0, 0, 1);
    clear_default_buffer(GL_FRONT, 0, 1, 0);
    MGLswapBuffers(NULL);
    glReadPixels(2, 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[0] == 0 && px[1] == 0 && px[2] == 255,
              "a swap after drawing into FRONT left FRONT %u,%u,%u, want BACK's blue", px[0], px[1], px[2]);

    MGLswapBuffers(NULL);
    glReadPixels(2, 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    CHECK_MSG(px[0] == 0 && px[1] == 0 && px[2] == 255,
              "a swap with nothing drawn left FRONT %u,%u,%u, want the blue shown", px[0], px[1], px[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glReadBuffer(GL_BACK);
    glDrawBuffer(GL_BACK);
    glClearColor(0, 0, 0, 0);
}

/* ---------- frame latency (MGL_FRAME_LATENCY) ---------- */

extern void *CppCreateMGLRendererHeadless(void *glm_ctx);

// A context of its own (its stats start at zero), made current
static GLMContext latencyContext(void)
{
    GLMContext c = createGLMContext(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV,
                                    GL_DEPTH_COMPONENT, GL_FLOAT, GL_STENCIL_INDEX8, GL_UNSIGNED_BYTE);

    if (c)
    {
        MGLsetCurrentContext(c);
        CppCreateMGLRendererHeadless(c);
    }
    return c;
}

typedef struct {
    GLuint prog, vao, vbo;
    MGLTestTarget target;
} SlowFrame;

// A frame the GPU takes milliseconds over: a long loop in every fragment of a
// 1024x1024 target
static int slowFrameMake(SlowFrame *f)
{
    static const char *vs = "#version 330 core\nlayout(location = 0) in vec2 p;\n"
                            "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs = "#version 330 core\nout vec4 c;\nuniform int n;\n"
                            "void main() {\n"
                            "    float a = gl_FragCoord.x * 0.001;\n"
                            "    for (int i = 0; i < n; i++) a = fract(sin(a * 12.9898 + float(i)) * 43758.5453);\n"
                            "    c = vec4(a, 0.0, 0.0, 1.0);\n"
                            "}\n";
    char log[1024];

    memset(f, 0, sizeof *f);
    f->prog = mgl_build_program(vs, fs, log, sizeof log);
    if (f->prog == 0 || !mgl_target_create(&f->target, 1024, 1024, GL_RGBA8, 0))
        return 0;
    f->vao = mgl_fullscreen_quad(&f->vbo);
    return 1;
}

static void slowFrameDraw(SlowFrame *f)
{
    mgl_target_bind(&f->target);
    glViewport(0, 0, 1024, 1024);
    glUseProgram(f->prog);
    glUniform1i(glGetUniformLocation(f->prog, "n"), 400);
    glBindVertexArray(f->vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

static void slowFrameFree(SlowFrame *f)
{
    glDeleteProgram(f->prog);
    glDeleteVertexArrays(1, &f->vao);
    glDeleteBuffers(1, &f->vbo);
    mgl_target_destroy(&f->target);
}

static GLuint latencyStat(GLenum which)
{
    GLuint v = 0;

    MGLget(NULL, which, &v);
    return v;
}

typedef struct {
    GLMContext c;
    GLuint waits;
} FrameRelease;

// Lets the held frames complete once a swap has started waiting for a slot
// (or after 5 s): so the swap past the cap is seen waiting every time
static void *releaseFramesWhenASwapWaits(void *p)
{
    FrameRelease *r = p;

    for (int i = 0; i < 5000; i++)
    {
        MGLget(r->c, MGL_STAT_FRAME_LATENCY_WAITS, &r->waits);
        if (r->waits > 0)
            break;
        usleep(1000);
    }
    MGLset(r->c, MGL_TEST_HOLD_FRAMES, 0);
    return NULL;
}

// With the frames' completion held (MGL_TEST_HOLD_FRAMES), cap swaps fill
// the cap without waiting, and the next swap waits until a frame completes;
// with cap 0 (unlimited) four held swaps are all on the GPU at once. Timing
// plays no part: the frames cannot complete before the test lets them.
static void latencyHeld(GLuint cap, const char *what)
{
    GLMContext was = MGLgetCurrentContext(), c = latencyContext();
    GLuint fill = cap ? cap : 4;

    if (c == NULL) { CHECK(0); MGLsetCurrentContext(was); return; }
    MGLset(c, MGL_TEST_HOLD_FRAMES, 1);
    for (GLuint i = 0; i < fill; i++)
    {
        glClearColor(0, 0, (float)i / 4.0f, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        MGLswapBuffers(NULL);
    }

    GLuint most = latencyStat(MGL_STAT_FRAMES_IN_FLIGHT_MAX), waits = latencyStat(MGL_STAT_FRAME_LATENCY_WAITS);

    CHECK_MSG(most == fill, "%s: %u held frames were on the GPU at once after %u swaps, want %u", what, most, fill, fill);
    CHECK_MSG(waits == 0, "%s: %u of the first %u swaps waited", what, waits, fill);

    if (cap)
    {
        FrameRelease r = { c, 0 };
        pthread_t t;

        if (pthread_create(&t, NULL, releaseFramesWhenASwapWaits, &r) != 0)
        {
            CHECK(0);
            MGLset(c, MGL_TEST_HOLD_FRAMES, 0);
        }
        else
        {
            glClear(GL_COLOR_BUFFER_BIT);
            MGLswapBuffers(NULL);
            pthread_join(t, NULL);
            most = latencyStat(MGL_STAT_FRAMES_IN_FLIGHT_MAX);
            CHECK_MSG(r.waits == 1, "%s: the swap past %u held frames waited %u times, want once", what, cap, r.waits);
            CHECK_MSG(most == cap, "%s: %u frames were on the GPU at once, want the cap, %u", what, most, cap);
        }
    }
    MGLset(c, MGL_TEST_HOLD_FRAMES, 0);
    glFinish();
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    MGLsetCurrentContext(was);
    destroyGLMContext(c);
}

// Swaps hold the CPU to two frames ahead of the GPU, as drivers do: with
// vsync off nothing else did, and an application streaming through buffers
// mapped GL_MAP_UNSYNCHRONIZED_BIT, its ring sized for the frames a driver
// queues, overwrote vertices of a frame not yet drawn (Project Zomboid: a
// door lit wrongly for one frame several times a second). Headless swaps take
// the same slots as the window's.
GPU_TEST(framebuffer, swaps_keep_at_most_two_frames_on_the_gpu)
{
    latencyHeld(2, "default");

    GLMContext was = MGLgetCurrentContext(), c = latencyContext();
    SlowFrame f;

    if (c == NULL) { CHECK(0); return; }
    if (!slowFrameMake(&f)) { CHECK(0); MGLsetCurrentContext(was); destroyGLMContext(c); return; }

    for (int i = 0; i < 8; i++)
    {
        slowFrameDraw(&f);
        MGLswapBuffers(NULL);
    }

    GLuint most = latencyStat(MGL_STAT_FRAMES_IN_FLIGHT_MAX);

    CHECK_MSG(most >= 1 && most <= 2, "%u frames were on the GPU at once, want at most 2", most);
    glFinish();
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    slowFrameFree(&f);
    MGLsetCurrentContext(was);
    destroyGLMContext(c);
}

// MGL_FRAME_LATENCY=0 lets the CPU run ahead as before, for a measurement
// that wants it
static const char *const kNoLatencyEnv[] = { "MGL_FRAME_LATENCY=0", NULL };

GPU_TEST(framebuffer, frame_latency_zero_lets_frames_queue)
{
    if (!mgl_run_in_child("framebuffer.frame_latency_zero_lets_frames_queue", kNoLatencyEnv))
        return;
    latencyHeld(0, "MGL_FRAME_LATENCY=0");
}

// Runs 8 slow swapped frames in a context of its own and reports the most
// frames on the GPU at once and the swaps that waited. For the tests that
// run in a child with MGL_FRAME_LATENCY set.
static int latencyRun(GLuint *most, GLuint *waits, int failCompletions, double *seconds)
{
    GLMContext was = MGLgetCurrentContext(), c = latencyContext();
    SlowFrame f;
    struct timespec t0, t1;

    if (c == NULL || !slowFrameMake(&f)) { CHECK(0); return 0; }
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (failCompletions)
        MGLset(NULL, MGL_TEST_FAIL_COMPLETIONS, failCompletions);
    for (int i = 0; i < 8; i++)
    {
        slowFrameDraw(&f);
        MGLswapBuffers(NULL);
    }
    glFinish();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETIONS, 0);
    *most = latencyStat(MGL_STAT_FRAMES_IN_FLIGHT_MAX);
    *waits = latencyStat(MGL_STAT_FRAME_LATENCY_WAITS);
    *seconds = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
    slowFrameFree(&f);
    MGLsetCurrentContext(was);
    destroyGLMContext(c);
    return 1;
}

// MGL_FRAME_LATENCY=n sets the cap: held frames reach it and the next swap
// waits; slow frames left to complete on their own never pass it
static const char *const kLatencyOneEnv[] = { "MGL_FRAME_LATENCY=1", NULL };
static const char *const kLatencyThreeEnv[] = { "MGL_FRAME_LATENCY=3", NULL };

GPU_TEST(framebuffer, frame_latency_env_sets_the_cap_to_one)
{
    GLuint most, waits;
    double s;

    if (!mgl_run_in_child("framebuffer.frame_latency_env_sets_the_cap_to_one", kLatencyOneEnv))
        return;
    latencyHeld(1, "MGL_FRAME_LATENCY=1");
    if (!latencyRun(&most, &waits, 0, &s)) return;
    CHECK_EQ_UINT(most, 1);
}

GPU_TEST(framebuffer, frame_latency_env_sets_the_cap_to_three)
{
    GLuint most, waits;
    double s;

    if (!mgl_run_in_child("framebuffer.frame_latency_env_sets_the_cap_to_three", kLatencyThreeEnv))
        return;
    latencyHeld(3, "MGL_FRAME_LATENCY=3");
    if (!latencyRun(&most, &waits, 0, &s)) return;
    CHECK_MSG(most >= 1 && most <= 3, "%u frames at once with a cap of 3", most);
}

// an unparsable or negative value is the default, 2, not unlimited
static const char *const kLatencyJunkEnv[] = { "MGL_FRAME_LATENCY=abc", NULL };
static const char *const kLatencyNegativeEnv[] = { "MGL_FRAME_LATENCY=-3", NULL };

GPU_TEST(framebuffer, frame_latency_junk_value_means_the_default)
{
    if (!mgl_run_in_child("framebuffer.frame_latency_junk_value_means_the_default", kLatencyJunkEnv))
        return;
    latencyHeld(2, "MGL_FRAME_LATENCY=abc");
}

GPU_TEST(framebuffer, frame_latency_negative_value_means_the_default)
{
    if (!mgl_run_in_child("framebuffer.frame_latency_negative_value_means_the_default", kLatencyNegativeEnv))
        return;
    latencyHeld(2, "MGL_FRAME_LATENCY=-3");
}

// Frames whose command buffers complete with an error give their slot back:
// with a cap of 1 a leaked slot would make every later swap wait out the
// two-second timeout.
GPU_TEST(framebuffer, a_frame_that_fails_gives_its_slot_back)
{
    GLuint most, waits;
    double s;

    if (!mgl_run_in_child("framebuffer.a_frame_that_fails_gives_its_slot_back", kLatencyOneEnv))
        return;
    if (!latencyRun(&most, &waits, 4, &s)) return;
    CHECK_MSG(s < 1.5, "8 swaps with failing frames took %.2f s: a slot was not given back", s);
    CHECK_EQ_UINT(most, 1);
}

// The slots are per context: a context with two slow frames queued holds
// back only its own next swap, not another context's. A context destroyed
// with frames still queued leaves nothing held: the next context swaps at
// once, and the slots its frames hold come back as they complete.
GPU_TEST(framebuffer, frame_slots_are_per_context_and_survive_its_destruction)
{
    GLMContext was = MGLgetCurrentContext(), a = latencyContext();
    SlowFrame f;

    if (a == NULL || !slowFrameMake(&f)) { CHECK(0); MGLsetCurrentContext(was); return; }
    for (int i = 0; i < 2; i++)
    {
        slowFrameDraw(&f);
        MGLswapBuffers(NULL);
    }

    GLMContext b = latencyContext();

    if (b == NULL) { CHECK(0); MGLsetCurrentContext(was); destroyGLMContext(a); return; }
    for (int i = 0; i < 2; i++)
    {
        glClearColor(0, 0, 1, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        MGLswapBuffers(NULL);
    }
    CHECK_MSG(latencyStat(MGL_STAT_FRAME_LATENCY_WAITS) == 0,
              "a second context's swaps waited %u times for the first context's frames",
              latencyStat(MGL_STAT_FRAME_LATENCY_WAITS));
    MGLsetCurrentContext(was);
    destroyGLMContext(b);

    // a, with frames queued again, goes before they complete
    MGLsetCurrentContext(a);
    for (int i = 0; i < 3; i++)
    {
        slowFrameDraw(&f);
        MGLswapBuffers(NULL);
    }
    MGLsetCurrentContext(was);
    destroyGLMContext(a);

    GLMContext d = latencyContext();

    if (d == NULL) { CHECK(0); MGLsetCurrentContext(was); return; }
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    MGLswapBuffers(NULL);
    glFinish();
    CHECK_MSG(latencyStat(MGL_STAT_FRAMES_IN_FLIGHT_MAX) == 1, "a new context had %u frames in flight after one swap",
              latencyStat(MGL_STAT_FRAMES_IN_FLIGHT_MAX));
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    MGLsetCurrentContext(was);
    destroyGLMContext(d);
}

/* ---------- MGL_RENDER_SCALE ---------- */

extern void *CppCreateMGLRendererHeadlessSize(void *glm_ctx, int width, int height);

static GLMContext scaleContext(const char *scale, int asks, int w, int h, float *factor)
{
    GLMContext c = createGLMContext(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV,
                                    GL_DEPTH_COMPONENT, GL_FLOAT, GL_STENCIL_INDEX8, GL_UNSIGNED_BYTE);

    if (scale)
        setenv("MGL_RENDER_SCALE", scale, 1);
    else
        unsetenv("MGL_RENDER_SCALE");
    *factor = asks ? MGLenableRenderScale(c) : 1.0f;
    unsetenv("MGL_RENDER_SCALE");

    MGLsetCurrentContext(c);
    CppCreateMGLRendererHeadlessSize(c, w, h);
    return c;
}

// MGL_RENDER_SCALE: a context whose windowing layer turns the scale on
// (MGLenableRenderScale) has a default framebuffer that much of its view's
// size, and everything GL shows of that framebuffer agrees: the viewport and
// scissor box it starts with (GL 4.6 13.6.1, 14.9.2: the window's size when
// first made current), gl_FragCoord, glReadPixels, and the front buffer after
// a swap. A context that does not ask keeps the view's size with the variable
// set; one that asks with it unset, 1 or out of range keeps it too. Without
// the renderer's part, the first viewport and the framebuffer were the view's
// size while the windowing layer reported half of it.
GPU_TEST(framebuffer, render_scale_sizes_the_default_framebuffer_of_a_context_that_asks)
{
    static const char *vs =
        "#version 330 core\n"
        "void main() {\n"
        "    vec2 p = vec2((gl_VertexID & 1) * 4.0 - 1.0, (gl_VertexID & 2) * 2.0 - 1.0);\n"
        "    gl_Position = vec4(p, 0.0, 1.0);\n"
        "}\n";
    static const char *fs =
        "#version 330 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(gl_FragCoord.xy / 255.0, 0.0, 1.0); }\n";
    GLMContext mine = MGLgetCurrentContext();
    const char *outer = getenv("MGL_RENDER_SCALE");
    char *saved = outer ? strdup(outer) : NULL;
    float f = 0.0f;
    GLint vp[4] = { 0 }, sc[4] = { 0 };
    int w = 200, h = 100;

    // asks, with 0.5: 100x50
    GLMContext a = scaleContext("0.5", 1, 200, 100, &f);
    CHECK_MSG(f == 0.5f, "factor %g", f);
    MGLscaleFramebufferSize(a, &w, &h);
    CHECK_MSG(w == 100 && h == 50, "a 200x100 view reports %dx%d", w, h);
    glGetIntegerv(GL_VIEWPORT, vp);
    glGetIntegerv(GL_SCISSOR_BOX, sc);
    CHECK_MSG(vp[2] == 100 && vp[3] == 50 && sc[2] == 100 && sc[3] == 50,
              "viewport %dx%d, scissor box %dx%d", vp[2], vp[3], sc[2], sc[3]);
    {
        char log[1024];
        GLuint prog = mgl_build_program(vs, fs, log, sizeof log), vao;
        GLubyte top[4] = { 0 }, low[4] = { 0 }, front[4] = { 0 };

        CHECK_MSG(prog != 0, "did not build: %s", log);
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glUseProgram(prog);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        // gl_FragCoord of the far corner is (99.5, 49.5): the draw covered 100x50
        glReadPixels(99, 49, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, top);
        glReadPixels(10, 5, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, low);
        CHECK_MSG(top[0] >= 99 && top[0] <= 100 && top[1] >= 49 && top[1] <= 50 && low[0] >= 10 && low[0] <= 11,
                  "read %u,%u at the far corner and %u at (10,5)", top[0], top[1], low[0]);
        MGLswapBuffers(a);
        glReadBuffer(GL_FRONT);
        glReadPixels(99, 49, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, front);
        glReadBuffer(GL_BACK);
        CHECK_MSG(front[0] == top[0] && front[1] == top[1], "the front buffer read %u,%u after the swap", front[0], front[1]);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glDeleteVertexArrays(1, &vao);
        glDeleteProgram(prog);
    }
    destroyGLMContext(a);

    // does not ask, with the variable set
    GLMContext b = scaleContext("0.5", 0, 200, 100, &f);
    w = 200, h = 100;
    MGLscaleFramebufferSize(b, &w, &h);
    glGetIntegerv(GL_VIEWPORT, vp);
    CHECK_MSG(w == 200 && h == 100 && vp[2] == 200 && vp[3] == 100,
              "a context that did not ask reports %dx%d, viewport %dx%d", w, h, vp[2], vp[3]);
    destroyGLMContext(b);

    // asks with it unset, 1, or out of range
    const char *values[] = { NULL, "1", "1.0", "0.3", "2", "abc", "0.5x", "", "0,5", " 0.5", "0.5 ", "5e-1",
                             "0x0.8p0", "+0.5", ".", "nan", "inf", "0.5.5", "0.5000000000000001", "0.99999999" };

    for (size_t i = 0; i < sizeof values / sizeof values[0]; i++)
    {
        GLMContext c = scaleContext(values[i], 1, 200, 100, &f);

        w = 200, h = 100;
        MGLscaleFramebufferSize(c, &w, &h);
        glGetIntegerv(GL_VIEWPORT, vp);
        CHECK_MSG(f == 1.0f && w == 200 && h == 100 && vp[2] == 200 && vp[3] == 100,
                  "MGL_RENDER_SCALE=%s: factor %g, reports %dx%d, viewport %dx%d",
                  values[i] ? values[i] : "(unset)", f, w, h, vp[2], vp[3]);
        destroyGLMContext(c);
    }

    // leading zeros are not significant digits: these are 0.5 written at the
    // most precision taken (15 significant digits), and with extra zeros
    {
        const char *half[] = { "0.500000000000001", "000000000000000000.5", ".5", "0.50" };

        for (size_t i = 0; i < sizeof half / sizeof half[0]; i++)
        {
            GLMContext c = scaleContext(half[i], 1, 200, 100, &f);

            CHECK_MSG(f == 0.5f, "MGL_RENDER_SCALE=%s gives factor %g", half[i], f);
            destroyGLMContext(c);
        }
    }

    // in a decimal-comma locale the factor is still written with a point:
    // strtod followed LC_NUMERIC, and refused 0.5 there while taking 0,5
    {
        const char *loc = setlocale(LC_NUMERIC, NULL);
        char *was = loc ? strdup(loc) : NULL;

        if (setlocale(LC_NUMERIC, "de_DE.UTF-8") || setlocale(LC_NUMERIC, "de_DE"))
        {
            GLMContext c = scaleContext("0.5", 1, 200, 100, &f);

            CHECK_MSG(f == 0.5f, "under de_DE, MGL_RENDER_SCALE=0.5 gives factor %g", f);
            destroyGLMContext(c);
            c = scaleContext("0,5", 1, 200, 100, &f);
            CHECK_MSG(f == 1.0f, "under de_DE, MGL_RENDER_SCALE=0,5 gives factor %g", f);
            destroyGLMContext(c);
        }
        else
            CHECK_MSG(0, "no de_DE locale to test with");
        setlocale(LC_NUMERIC, was ? was : "C");
        free(was);
    }

    MGLsetCurrentContext(mine);
    if (saved)
        setenv("MGL_RENDER_SCALE", saved, 1);
    free(saved);
}

static GLuint back_buffer_restores(void)
{
    GLuint n = 0;

    MGLget(NULL, MGL_STAT_BACK_BUFFER_RESTORES, &n);
    return n;
}

// A pixel of the window's buffer buf at (x, y)
static void window_pixel(GLenum buf, int x, int y, GLubyte px[4])
{
    glReadBuffer(buf);
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glReadBuffer(GL_BACK);
}

static int window_pixel_is(GLenum buf, int x, int y, int r, int g, int b)
{
    GLubyte px[4];

    window_pixel(buf, x, y, px);
    return px[0] == r && px[1] == g && px[2] == b;
}

// a solid colour over the window, or over its left half
static void draw_window_colour(GLuint prog, GLfloat r, GLfloat g, GLfloat b, bool left_half)
{
    GLint vp[4];

    glGetIntegerv(GL_VIEWPORT, vp);
    if (left_half)
    {
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, vp[2] / 2, vp[3]);
    }
    glUseProgram(prog);
    glUniform4f(glGetUniformLocation(prog, "colour"), r, g, b, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_SCISSOR_TEST);
}

// Guard, not a regression test: without MGL_SWAP_UNDEFINED the back buffer
// keeps the frame shown across a swap (MGL's choice; GLX and EGL leave it
// undefined), copied in when a frame draws over part of it without clearing.
// It passes without the MGL_SWAP_UNDEFINED work and must keep passing.
GPU_TEST(framebuffer, a_swap_keeps_the_frame_shown_in_back_by_default)
{
    GLuint prog = solid_colour_program(), vao, vbo, before;
    GLint vp[4];

    if (!prog)
        return;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    glViewport(0, 0, 64, 64);
    glGetIntegerv(GL_VIEWPORT, vp);
    vao = mgl_fullscreen_quad(&vbo);
    CHECK(vao != 0);

    clear_default_buffer(GL_BACK, 1, 0, 0);
    MGLswapBuffers(NULL);
    before = back_buffer_restores();
    draw_window_colour(prog, 0, 1, 0, true);
    CHECK_MSG(window_pixel_is(GL_BACK, vp[2] / 4, vp[3] / 2, 0, 255, 0), "the half drawn is not green");
    CHECK_MSG(window_pixel_is(GL_BACK, 3 * vp[2] / 4, vp[3] / 2, 255, 0, 0),
              "the half not drawn lost the red frame shown");
    CHECK_EQ_UINT(back_buffer_restores() - before, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    glClearColor(0, 0, 0, 0);
}

// MGL_SWAP_UNDEFINED: the back buffer is undefined after a swap, as GLX,
// EGL_BUFFER_DESTROYED and CGL without kCGLPFABackingStore have it. Nothing is
// copied into it, and an application that redraws all of it draws correctly.
GPU_TEST(framebuffer, swap_undefined_copies_nothing_into_the_back_buffer)
{
    GLuint prog = solid_colour_program(), vao, vbo, before, was = 1;
    GLint vp[4];

    if (!prog)
        return;

    // a public option: its value is fixed, whatever counters are added
    CHECK_EQ_UINT(MGL_SWAP_UNDEFINED, 0x10000);
    MGLget(NULL, MGL_SWAP_UNDEFINED, &was);
    CHECK_MSG(was == 0, "MGL_SWAP_UNDEFINED is on before the test turned it on");
    MGLset(NULL, MGL_SWAP_UNDEFINED, 1);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    glViewport(0, 0, 64, 64);
    glGetIntegerv(GL_VIEWPORT, vp);
    vao = mgl_fullscreen_quad(&vbo);
    CHECK(vao != 0);

    clear_default_buffer(GL_BACK, 1, 0, 0);
    MGLswapBuffers(NULL);
    before = back_buffer_restores();

    // a frame drawn over all of the window, then blended over half of it
    draw_window_colour(prog, 0, 1, 0, false);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    draw_window_colour(prog, 0, 0, 1, true);
    glDisable(GL_BLEND);
    CHECK_MSG(window_pixel_is(GL_BACK, vp[2] / 4, vp[3] / 2, 0, 255, 255), "the blended half is not cyan");
    CHECK_MSG(window_pixel_is(GL_BACK, 3 * vp[2] / 4, vp[3] / 2, 0, 255, 0), "the other half is not green");
    MGLswapBuffers(NULL);
    CHECK_MSG(window_pixel_is(GL_FRONT, vp[2] / 4, vp[3] / 2, 0, 255, 255) &&
              window_pixel_is(GL_FRONT, 3 * vp[2] / 4, vp[3] / 2, 0, 255, 0),
              "the frame shown is not the frame drawn");

    // reading the back buffer after a swap copies nothing either
    {
        GLubyte px[4];

        window_pixel(GL_BACK, 4, 4, px);
    }
    CHECK_EQ_UINT(back_buffer_restores() - before, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    MGLset(NULL, MGL_SWAP_UNDEFINED, 0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    glClearColor(0, 0, 0, 0);
}

// GL 4.6 17.4.4: glInvalidateFramebuffer of the window's COLOR (BACK_LEFT
// when double-buffered) makes the back buffer's contents undefined, so the
// frame it owes after a swap is not copied in. FRONT or DEPTH alone leave the
// debt.
GPU_TEST(framebuffer, invalidating_the_window_back_buffer_drops_the_frame_it_owes)
{
    static const GLenum colour[] = { GL_COLOR }, back_left[] = { GL_BACK_LEFT };
    static const GLenum others[] = { GL_FRONT_LEFT, GL_DEPTH, GL_STENCIL };
    GLuint prog = solid_colour_program(), vao, vbo, before;
    GLint vp[4];

    if (!prog)
        return;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    glViewport(0, 0, 64, 64);
    glGetIntegerv(GL_VIEWPORT, vp);
    vao = mgl_fullscreen_quad(&vbo);
    CHECK(vao != 0);

    // COLOR, then BACK_LEFT: a whole-window draw after it costs no copy
    for (int i = 0; i < 2; i++)
    {
        clear_default_buffer(GL_BACK, 1, 0, 0);
        MGLswapBuffers(NULL);
        before = back_buffer_restores();
        glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, i ? back_left : colour);
        draw_window_colour(prog, 0, 1, 0, false);
        CHECK_MSG(window_pixel_is(GL_BACK, vp[2] / 2, vp[3] / 2, 0, 255, 0),
                  "after invalidating %s, the window drawn is not green", i ? "BACK_LEFT" : "COLOR");
        CHECK_MSG(back_buffer_restores() == before, "invalidating %s still copied the frame shown into BACK",
                  i ? "BACK_LEFT" : "COLOR");
    }

    // FRONT, depth and stencil: BACK still keeps the frame shown
    clear_default_buffer(GL_BACK, 1, 0, 0);
    MGLswapBuffers(NULL);
    before = back_buffer_restores();
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 3, others);
    draw_window_colour(prog, 0, 1, 0, true);
    CHECK_MSG(window_pixel_is(GL_BACK, 3 * vp[2] / 4, vp[3] / 2, 255, 0, 0),
              "invalidating FRONT, DEPTH and STENCIL lost BACK's copy of the frame shown");
    CHECK_EQ_UINT(back_buffer_restores() - before, 1);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    glClearColor(0, 0, 0, 0);
}

// A blit that overwrites all of BACK after a swap (GL 4.6 18.3.1: every
// destination pixel it covers is written, write masks do not apply) needs no
// copy of the frame shown first; a scissored one, or one whose source does not
// reach every pixel, still keeps the rest
GPU_TEST(framebuffer, a_blit_over_all_of_the_window_copies_nothing_into_back)
{
    MGLTestTarget blue;
    GLuint before;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    CHECK(mgl_target_create(&blue, 64, 64, GL_RGBA8, 0));
    mgl_target_bind(&blue);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // stretched over more than the window, with colour writes masked, which a
    // blit ignores: every pixel of BACK is written
    clear_default_buffer(GL_BACK, 1, 0, 0);
    MGLswapBuffers(NULL);
    before = back_buffer_restores();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, blue.fbo);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glBlitFramebuffer(0, 0, 64, 64, 0, 0, 8192, 8192, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    CHECK_MSG(window_pixel_is(GL_BACK, 10, 10, 0, 0, 255) && window_pixel_is(GL_BACK, 40, 40, 0, 0, 255),
              "a blit over all of the window did not leave it blue");
    CHECK_MSG(back_buffer_restores() == before, "a blit over all of BACK still copied the frame shown into it first");

    // scissored to the left half: the right half keeps the frame shown
    clear_default_buffer(GL_BACK, 1, 0, 0);
    MGLswapBuffers(NULL);
    before = back_buffer_restores();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, blue.fbo);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 32, 8192);
    glBlitFramebuffer(0, 0, 64, 64, 0, 0, 8192, 8192, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glDisable(GL_SCISSOR_TEST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    CHECK_MSG(window_pixel_is(GL_BACK, 10, 10, 0, 0, 255), "the scissored blit did not write the left half");
    CHECK_MSG(window_pixel_is(GL_BACK, 48, 10, 255, 0, 0), "the scissored blit lost the frame shown outside it");
    CHECK_EQ_UINT(back_buffer_restores() - before, 1);

    // a source that reaches only part of the window: the rest keeps the frame
    clear_default_buffer(GL_BACK, 1, 0, 0);
    MGLswapBuffers(NULL);
    before = back_buffer_restores();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, blue.fbo);
    glBlitFramebuffer(0, 0, 64, 64, 0, 0, 32, 32, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    CHECK_MSG(window_pixel_is(GL_BACK, 48, 48, 255, 0, 0), "a small blit lost the frame shown outside it");
    CHECK_EQ_UINT(back_buffer_restores() - before, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    mgl_target_destroy(&blue);
    glClearColor(0, 0, 0, 0);
}

// The tests below look for a pass on BACK that wrongly does not load it
// (DontCare). On this tile-based GPU a tile the pass draws nothing into keeps
// its old pixels whatever the load, so each one draws a pixel in the same tile
// as the pixel it checks: that tile is then loaded or left undefined.

static void window_setup(GLuint *vao, GLuint *vbo)
{
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    glViewport(0, 0, 64, 64);
    *vao = mgl_fullscreen_quad(vbo);
}

// one colour into a scissored rectangle of the window
static void draw_window_rect(GLuint prog, int x, int y, int w, int h, GLfloat r, GLfloat g, GLfloat b)
{
    glEnable(GL_SCISSOR_TEST);
    glScissor(x, y, w, h);
    glUseProgram(prog);
    glUniform4f(glGetUniformLocation(prog, "colour"), r, g, b, 1.0f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_SCISSOR_TEST);
}

static void window_teardown(GLuint prog, GLuint vao, GLuint vbo)
{
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    glClearColor(0, 0, 0, 0);
}

// GL 4.6 17.4.4 makes undefined only what BACK held before the invalidate.
// Passes end lazily, so the window's pass can still be open while an FBO is
// bound for drawing; an invalidate of the window through the read binding
// then must not throw away the draws that join that pass afterwards.
GPU_TEST(framebuffer, an_invalidate_of_the_window_through_the_read_binding_keeps_later_draws)
{
    static const GLenum colour[] = { GL_COLOR };
    GLuint prog = solid_colour_program(), vao, vbo;
    MGLTestTarget other;

    if (!prog)
        return;
    window_setup(&vao, &vbo);
    CHECK(mgl_target_create(&other, 64, 64, GL_RGBA8, 0));
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    clear_default_buffer(GL_BACK, 1, 0, 0);
    MGLswapBuffers(NULL);

    draw_window_colour(prog, 0, 1, 0, false);               // green, the window's pass stays open
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, other.fbo);
    glInvalidateFramebuffer(GL_READ_FRAMEBUFFER, 1, colour); // the read binding is the window
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    draw_window_colour(prog, 0, 0, 1, true);                // blue, left half, the same pass
    CHECK(window_pixel_is(GL_BACK, 16, 32, 0, 0, 255));
    draw_window_rect(prog, 17, 33, 1, 1, 1, 1, 0);          // a new pass touching that tile
    CHECK_MSG(window_pixel_is(GL_BACK, 16, 32, 0, 0, 255), "the blue drawn after the invalidate was lost");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    mgl_target_destroy(&other);
    window_teardown(prog, vao, vbo);
}

// An invalidate while the window's own pass is open is ignored (that pass has
// chosen how it loads): what the pass draws after it is kept by the next one
GPU_TEST(framebuffer, an_invalidate_while_the_window_pass_is_open_is_ignored)
{
    static const GLenum colour[] = { GL_COLOR };
    GLuint prog = solid_colour_program(), vao, vbo;
    GLubyte px[4];

    if (!prog)
        return;
    window_setup(&vao, &vbo);
    clear_default_buffer(GL_BACK, 1, 0, 0);
    MGLswapBuffers(NULL);
    draw_window_colour(prog, 0, 1, 0, false);               // green, the pass stays open
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, colour);
    draw_window_rect(prog, 0, 0, 34, 64, 0, 0, 1);          // blue, x 0..33, the same pass
    window_pixel(GL_BACK, 0, 0, px);                        // ends the pass
    draw_window_rect(prog, 34, 33, 1, 1, 1, 1, 0);          // a new pass touching the tile
    CHECK_MSG(window_pixel_is(GL_BACK, 33, 32, 0, 0, 255), "the pass open at the invalidate lost its draws");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    window_teardown(prog, vao, vbo);
}

// After an invalidate, what one pass draws into BACK is kept by the next
GPU_TEST(framebuffer, draws_after_an_invalidate_survive_the_next_pass)
{
    static const GLenum colour[] = { GL_COLOR };
    GLuint prog = solid_colour_program(), vao, vbo;
    GLubyte px[4];

    if (!prog)
        return;
    window_setup(&vao, &vbo);
    clear_default_buffer(GL_BACK, 1, 0, 0);
    MGLswapBuffers(NULL);
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, colour);
    draw_window_rect(prog, 0, 0, 34, 64, 0, 0, 1);          // blue, x 0..33
    window_pixel(GL_BACK, 0, 0, px);                        // ends the pass
    draw_window_rect(prog, 34, 33, 1, 1, 0, 1, 0);          // a new pass touching the tile
    CHECK_MSG(window_pixel_is(GL_BACK, 33, 32, 0, 0, 255), "the next pass lost what was drawn after the invalidate");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    window_teardown(prog, vao, vbo);
}

// A blit into BACK after an invalidate is kept by the next pass on BACK
GPU_TEST(framebuffer, a_blit_into_back_after_an_invalidate_survives_the_next_pass)
{
    static const GLenum colour[] = { GL_COLOR };
    GLuint prog = solid_colour_program(), vao, vbo;
    MGLTestTarget blue;

    if (!prog)
        return;
    window_setup(&vao, &vbo);
    CHECK(mgl_target_create(&blue, 64, 64, GL_RGBA8, 0));
    mgl_target_bind(&blue);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    clear_default_buffer(GL_BACK, 1, 0, 0);
    MGLswapBuffers(NULL);
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, colour);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, blue.fbo);
    glBlitFramebuffer(0, 0, 64, 64, 0, 0, 64, 64, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    mgl_target_bind(&blue);                                 // a pass on another target between
    draw_window_colour(prog, 1, 1, 0, false);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    draw_window_rect(prog, 57, 33, 1, 1, 0, 1, 0);          // a new pass on BACK touching the tile
    CHECK_MSG(window_pixel_is(GL_BACK, 56, 32, 0, 0, 255), "a blit into the invalidated BACK was lost by the draw after it");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    mgl_target_destroy(&blue);
    window_teardown(prog, vao, vbo);
}

// An invalidate of BACK before a swap is of the old BACK: after the swap the
// new BACK owes the frame shown as usual, and a partial draw keeps the rest
GPU_TEST(framebuffer, an_invalidate_before_a_swap_does_not_reach_the_next_frame)
{
    static const GLenum colour[] = { GL_COLOR };
    GLuint prog = solid_colour_program(), vao, vbo, before;
    GLubyte px[4];

    if (!prog)
        return;
    window_setup(&vao, &vbo);
    clear_default_buffer(GL_BACK, 1, 0, 0);
    MGLswapBuffers(NULL);
    draw_window_colour(prog, 0, 1, 0, false);               // green, the frame to be shown
    window_pixel(GL_BACK, 0, 0, px);                        // ends the pass
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, colour);
    MGLswapBuffers(NULL);
    before = back_buffer_restores();
    draw_window_rect(prog, 0, 0, 34, 64, 0, 0, 1);          // blue, x 0..33
    CHECK_EQ_UINT(back_buffer_restores() - before, 1);
    CHECK_MSG(window_pixel_is(GL_BACK, 34, 32, 0, 255, 0), "the next frame lost the frame shown");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    window_teardown(prog, vao, vbo);
}

/* ---------- invalidation and the next pass's load ---------- */

// glInvalidateFramebuffer and its sub and named forms (GL 4.6 17.4.4) let the
// next pass on the framebuffer skip loading what they named whole
// (MGL_STAT_INVALIDATED_LOADS counts it). The danger is skipping the load of
// contents something wrote after the invalidation. Those tests run in a child
// under Metal's load-action validation, which fills an attachment loaded
// DontCare with fuchsia: a wrong skip shows on every run, not only when the
// tile memory happens to hold something else.

static const char *const kLoadPoisonEnv[] = {
    "MTL_DEBUG_LAYER=1", "MTL_DEBUG_LAYER_ERROR_MODE=assert", "MTL_DEBUG_LAYER_VALIDATE_LOAD_ACTIONS=1", NULL
};

static GLuint invalidatedLoads(void)
{
    GLuint v = 0;

    MGLget(NULL, MGL_STAT_INVALIDATED_LOADS, &v);
    return v;
}

static const char *INV_FS =
    "#version 460 core\n"
    "uniform vec4 c;\n"
    "layout(location = 0) out vec4 o0;\n"
    "layout(location = 1) out vec4 o1;\n"
    "void main() { o0 = c; o1 = c; }\n";

// Two colour textures and a depth-stencil texture on fbo, drawn through two
// draw buffers, each holding a known value with no clear waiting: colour
// blue, depth 0.5, stencil 5. other is a framebuffer to switch to.
typedef struct {
    GLuint fbo, other, tex[3], other_tex;
    GLuint prog, vao, vbo;
    GLint c, z;
} InvKit;

static void invKitTouch(const InvKit *k);
static void invKitLeave(const InvKit *k);

static void invKitSeed(InvKit *k)
{
    GLubyte px[4];

    glBindFramebuffer(GL_FRAMEBUFFER, k->fbo);
    glViewport(0, 0, FW, FH);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glStencilMask(0xFF);
    glClearColor(0, 0, 1, 1);
    glClearDepth(0.5);
    glClearStencil(5);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    // the clear's pass runs and ends here
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glClearColor(0, 0, 0, 0);
    glClearDepth(1.0);
    glClearStencil(0);
}

static int invKitMake(InvKit *k)
{
    char log[1024];
    static const GLenum bufs[2] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1 };

    memset(k, 0, sizeof *k);
    k->prog = mgl_build_program(CLEAR_VS, INV_FS, log, sizeof log);
    if (!k->prog)
        return 0;
    k->vao = mgl_fullscreen_quad(&k->vbo);
    k->c = glGetUniformLocation(k->prog, "c");
    k->z = glGetUniformLocation(k->prog, "z");

    glGenTextures(3, k->tex);
    for (int i = 0; i < 3; i++)
    {
        glBindTexture(GL_TEXTURE_2D, k->tex[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, i < 2 ? GL_RGBA8 : GL_DEPTH24_STENCIL8, FW, FH);
    }
    glGenFramebuffers(1, &k->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, k->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, k->tex[0], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, k->tex[1], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, k->tex[2], 0);
    glDrawBuffers(2, bufs);

    k->other = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &k->other_tex);

    glUseProgram(k->prog);
    glBindVertexArray(k->vao);
    invKitSeed(k);
    // a draw takes up the new attachments (an invalidation is ignored until
    // one has), and the pass ends
    invKitTouch(k);
    invKitLeave(k);
    glFinish();
    return glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
}

static void invKitFree(InvKit *k)
{
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glUseProgram(0);
    glDeleteProgram(k->prog);
    glDeleteVertexArrays(1, &k->vao);
    glDeleteBuffers(1, &k->vbo);
    glDeleteFramebuffers(1, &k->fbo);
    glDeleteFramebuffers(1, &k->other);
    glDeleteTextures(3, k->tex);
    glDeleteTextures(1, &k->other_tex);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
}

// a draw of colour (r,g,b) into both draw buffers of the bound framebuffer,
// over its left half or all of it
static void invKitDraw(const InvKit *k, float r, float g, float b, bool left_half)
{
    glUseProgram(k->prog);
    glBindVertexArray(k->vao);
    glViewport(0, 0, left_half ? FW / 2 : FW, FH);
    glUniform4f(k->c, r, g, b, 1);
    glUniform1f(k->z, 0);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glViewport(0, 0, FW, FH);
}

// a pass on k->fbo that loads every attachment and writes none. It binds
// k->fbo only if it has to: in a share group that has had a second context, a
// bind after an invalidation spares what it re-attaches (5.3.2, 5.3.3 rule 4)
static void invKitTouch(const InvKit *k)
{
    GLint draw = 0, read = 0;

    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &draw);
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &read);
    if ((GLuint)draw != k->fbo || (GLuint)read != k->fbo)
        glBindFramebuffer(GL_FRAMEBUFFER, k->fbo);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    invKitDraw(k, 0, 0, 0, false);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
}

// a draw into other, which ends any pass on k->fbo; k->fbo is bound again after
static void invKitLeave(const InvKit *k)
{
    glBindFramebuffer(GL_FRAMEBUFFER, k->other);
    invKitDraw(k, 1, 1, 1, false);
    glBindFramebuffer(GL_FRAMEBUFFER, k->fbo);
}

static void invKitColour(const InvKit *k, int att, int x, GLubyte out[4])
{
    glBindFramebuffer(GL_READ_FRAMEBUFFER, k->fbo);
    glReadBuffer(GL_COLOR_ATTACHMENT0 + att);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(x, FH / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, out);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
}

#define INV_COLOUR(k, att, x, r, g, b, what) do { GLubyte _c[4]; invKitColour(k, att, x, _c); \
    CHECK_MSG(NEAR8(_c, r, g, b), "%s: colour attachment %d at x %d is %d,%d,%d, want %d,%d,%d", what, att, x, \
              _c[0], _c[1], _c[2], r, g, b); } while (0)

// The child's load-action validation is in effect: colour attachment 1,
// invalidated and then loaded, reads the fill. Without this a test could pass
// on a wrong DontCare load whenever the tile memory held the old colour.
// Leaves k as invKitMake made it.
static void invKitExpectFill(InvKit *k)
{
    static const GLenum colour1 = GL_COLOR_ATTACHMENT1;

    glFinish();
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &colour1);
    invKitTouch(k);
    invKitLeave(k);
    INV_COLOUR(k, 1, FW / 2, 255, 0, 255, "an invalidated attachment loaded under load-action validation");
    invKitSeed(k);
    invKitTouch(k);
    invKitLeave(k);
    glFinish();
}

// With no pass open, the next pass on the framebuffer does not load what the
// invalidation named, and only that pass: one on another framebuffer first,
// or the pass after, loads it.
GPU_TEST(invalidation, the_next_pass_does_not_load_what_was_invalidated)
{
    InvKit k;
    static const GLenum ds = GL_DEPTH_STENCIL_ATTACHMENT, colour1 = GL_COLOR_ATTACHMENT1;
    GLuint before;

    if (!invKitMake(&k)) { CHECK(0); return; }

    glFinish();
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &ds);
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &colour1);
    before = invalidatedLoads();
    invKitTouch(&k);
    CHECK_MSG(invalidatedLoads() - before == 3, "the next pass skipped %u loads, want 3 (colour 1, depth, stencil)",
              invalidatedLoads() - before);

    before = invalidatedLoads();
    invKitLeave(&k);
    invKitTouch(&k);
    CHECK_MSG(invalidatedLoads() == before, "the pass after skipped %u loads, want none", invalidatedLoads() - before);

    invKitLeave(&k);
    glFinish();
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &ds);
    invKitLeave(&k);
    before = invalidatedLoads();
    invKitTouch(&k);
    CHECK_MSG(invalidatedLoads() == before, "after a pass on another framebuffer %u loads were skipped, want none",
              invalidatedLoads() - before);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    invKitFree(&k);
}

// glDrawBuffers can put attachment n in another draw buffer than n. The
// invalidation names attachments: with the draw buffers swapped,
// invalidating colour attachment 1 must keep attachment 0, which the old
// code skipped the load of because it sits in draw buffer 1.
GPU_TEST(invalidation, an_invalidation_names_attachments_not_draw_buffers)
{
    InvKit k;
    static const GLenum swapped[2] = { GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT0 };
    static const GLenum colour1 = GL_COLOR_ATTACHMENT1;

    if (!mgl_run_in_child("invalidation.an_invalidation_names_attachments_not_draw_buffers", kLoadPoisonEnv))
        return;
    if (!invKitMake(&k)) { CHECK(0); return; }

    glDrawBuffers(2, swapped);
    // a pass with the new draw buffers, ended, before the invalidation
    invKitTouch(&k);
    glFinish();
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &colour1);
    invKitTouch(&k);
    invKitLeave(&k);

    INV_COLOUR(&k, 0, FW / 2, 0, 0, 255, "the attachment not invalidated");
    INV_COLOUR(&k, 1, FW / 2, 255, 0, 255, "the invalidated attachment, loaded DontCare under validation");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    invKitFree(&k);
}

// An invalidation waiting for the next pass is dropped when MGL's own pass
// writes the attachment first: here a drawn (scaled, linear) blit into it.
// The next pass loads it and blends over it.
GPU_TEST(invalidation, a_blit_after_an_invalidation_is_loaded_by_the_next_pass)
{
    InvKit k;
    static const GLenum colour0 = GL_COLOR_ATTACHMENT0;

    if (!mgl_run_in_child("invalidation.a_blit_after_an_invalidation_is_loaded_by_the_next_pass", kLoadPoisonEnv))
        return;
    if (!invKitMake(&k)) { CHECK(0); return; }
    invKitExpectFill(&k);

    // other holds green, half the size of what the blit writes
    glBindFramebuffer(GL_FRAMEBUFFER, k.other);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glClearColor(0, 0, 0, 0);
    glFinish();

    glBindFramebuffer(GL_FRAMEBUFFER, k.fbo);
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &colour0);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, k.other);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, k.fbo);
    glBlitFramebuffer(0, 0, FW / 2, FH / 2, 0, 0, FW, FH, GL_COLOR_BUFFER_BIT, GL_LINEAR);
    glBindFramebuffer(GL_FRAMEBUFFER, k.fbo);

    // adds red over what the blit left
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glColorMaski(1, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    invKitDraw(&k, 1, 0, 0, false);
    glColorMaski(1, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDisable(GL_BLEND);
    invKitLeave(&k);

    INV_COLOUR(&k, 0, FW / 2, 255, 255, 0, "blended over a blit made after an invalidation");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    invKitFree(&k);
}

// A copy or an upload into an attachment after its invalidation is loaded by
// the next pass. A guard: the copy's blit encoder and the upload have dropped
// a waiting invalidation since before this test.
GPU_TEST(invalidation, a_copy_or_upload_after_an_invalidation_is_loaded_by_the_next_pass)
{
    InvKit k;
    static const GLenum colour0 = GL_COLOR_ATTACHMENT0;
    GLubyte red[FW * FH * 4];
    GLuint src;

    if (!mgl_run_in_child("invalidation.a_copy_or_upload_after_an_invalidation_is_loaded_by_the_next_pass",
                          kLoadPoisonEnv))
        return;
    if (!invKitMake(&k)) { CHECK(0); return; }
    invKitExpectFill(&k);
    for (int i = 0; i < FW * FH; i++)
        red[i * 4] = 255, red[i * 4 + 1] = 0, red[i * 4 + 2] = 0, red[i * 4 + 3] = 255;
    glGenTextures(1, &src);
    glBindTexture(GL_TEXTURE_2D, src);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, FW, FH);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, FW, FH, GL_RGBA, GL_UNSIGNED_BYTE, red);

    for (int how = 0; how < 2; how++)
    {
        invKitSeed(&k);
        invKitLeave(&k);
        glFinish();
        glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &colour0);
        if (how == 0)
            glCopyImageSubData(src, GL_TEXTURE_2D, 0, 0, 0, 0, k.tex[0], GL_TEXTURE_2D, 0, 0, 0, 0, FW, FH, 1);
        else
        {
            glBindTexture(GL_TEXTURE_2D, k.tex[0]);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, FW, FH, GL_RGBA, GL_UNSIGNED_BYTE, red);
        }
        invKitTouch(&k);
        invKitLeave(&k);
        INV_COLOUR(&k, 0, FW / 2, 255, 0, 0, how ? "uploaded after an invalidation" : "copied after an invalidation");
    }
    glDeleteTextures(1, &src);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    invKitFree(&k);
}

// Which pass is open is a matter of the encoder, not of the bindings. With a
// pass open on fbo and another framebuffer bound for drawing, fbo is
// invalidated through the read binding, or by name; fbo is bound again and
// drawn red. The old code took the open pass for some other framebuffer's,
// left the invalidation waiting, and the red joined the open pass, so the
// next pass on fbo did not load it.
GPU_TEST(invalidation, an_invalidation_by_the_read_binding_or_by_name_spares_later_draws)
{
    InvKit k;
    static const GLenum colour0 = GL_COLOR_ATTACHMENT0;

    if (!mgl_run_in_child("invalidation.an_invalidation_by_the_read_binding_or_by_name_spares_later_draws",
                          kLoadPoisonEnv))
        return;
    if (!invKitMake(&k)) { CHECK(0); return; }
    invKitExpectFill(&k);

    for (int how = 0; how < 2; how++)
    {
        invKitSeed(&k);
        invKitDraw(&k, 0, 1, 0, false);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, k.other);
        if (how == 0)
        {
            glBindFramebuffer(GL_READ_FRAMEBUFFER, k.fbo);
            glInvalidateFramebuffer(GL_READ_FRAMEBUFFER, 1, &colour0);
        }
        else
            glInvalidateNamedFramebufferData(k.fbo, 1, &colour0);
        glBindFramebuffer(GL_FRAMEBUFFER, k.fbo);
        invKitDraw(&k, 1, 0, 0, false);
        glFinish();
        invKitTouch(&k);
        invKitLeave(&k);
        INV_COLOUR(&k, 0, FW / 2, 255, 0, 0, how ? "drawn after an invalidation by name" :
                                                   "drawn after an invalidation through the read binding");
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    invKitFree(&k);
}

// An invalidation of the framebuffer the open pass is on, still bound, is
// ignored: draws after it go on in that pass (no new pass, no load skipped),
// and the next pass loads what they wrote. The old code ignored it too; this
// fails if the pass is ended and the invalidation left for the next one.
GPU_TEST(invalidation, an_invalidation_of_the_pass_still_drawn_into_is_ignored)
{
    InvKit k;
    static const GLenum colour0 = GL_COLOR_ATTACHMENT0;
    GLuint loads, passes, now = 0;

    if (!mgl_run_in_child("invalidation.an_invalidation_of_the_pass_still_drawn_into_is_ignored", kLoadPoisonEnv))
        return;
    if (!invKitMake(&k)) { CHECK(0); return; }
    invKitExpectFill(&k);

    invKitDraw(&k, 0, 1, 0, false);
    loads = invalidatedLoads();
    MGLget(NULL, MGL_STAT_RENDER_PASSES, &passes);
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &colour0);
    invKitDraw(&k, 1, 0, 0, true);
    MGLget(NULL, MGL_STAT_RENDER_PASSES, &now);
    CHECK_MSG(now == passes, "the draw after the invalidation took %u new passes, want none", now - passes);
    glFinish();
    invKitTouch(&k);
    invKitLeave(&k);

    CHECK_MSG(invalidatedLoads() == loads, "%u loads skipped, want none", invalidatedLoads() - loads);
    INV_COLOUR(&k, 0, FW / 4, 255, 0, 0, "drawn after an invalidation in the same pass");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    invKitFree(&k);
}

// The same texture attached to two framebuffers. With a pass open on the
// other one, fbo is invalidated by name, and the other one's pass draws the
// texture red. The invalidation is ignored, so the next pass on fbo loads the
// red; the old code left it waiting and that pass discarded it.
GPU_TEST(invalidation, an_invalidation_during_another_framebuffers_pass_spares_its_draws)
{
    InvKit k;
    static const GLenum colour0 = GL_COLOR_ATTACHMENT0;
    GLuint alias;

    if (!mgl_run_in_child("invalidation.an_invalidation_during_another_framebuffers_pass_spares_its_draws",
                          kLoadPoisonEnv))
        return;
    if (!invKitMake(&k)) { CHECK(0); return; }
    invKitExpectFill(&k);

    glGenFramebuffers(1, &alias);
    glBindFramebuffer(GL_FRAMEBUFFER, alias);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, k.tex[0], 0);
    invKitDraw(&k, 0, 1, 0, false);
    glInvalidateNamedFramebufferData(k.fbo, 1, &colour0);
    invKitDraw(&k, 1, 0, 0, false);
    invKitTouch(&k);
    invKitLeave(&k);

    INV_COLOUR(&k, 0, FW / 2, 255, 0, 0, "drawn through another framebuffer after an invalidation");
    glDeleteFramebuffers(1, &alias);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    invKitFree(&k);
}

// An invalidation names the images attached when it is made. Another texture
// attached in their place before the next pass is loaded as usual.
GPU_TEST(invalidation, an_image_attached_after_an_invalidation_is_loaded)
{
    InvKit k;
    static const GLenum colour0 = GL_COLOR_ATTACHMENT0;
    static const GLubyte red[4] = { 255, 0, 0, 255 };
    GLuint t2;

    if (!mgl_run_in_child("invalidation.an_image_attached_after_an_invalidation_is_loaded", kLoadPoisonEnv))
        return;
    if (!invKitMake(&k)) { CHECK(0); return; }
    invKitExpectFill(&k);

    glGenTextures(1, &t2);
    glBindTexture(GL_TEXTURE_2D, t2);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, FW, FH);
    glClearTexImage(t2, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    invKitLeave(&k);
    glFinish();

    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &colour0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t2, 0);
    invKitTouch(&k);
    invKitLeave(&k);

    INV_COLOUR(&k, 0, FW / 2, 255, 0, 0, "a texture attached after the invalidation");
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, k.tex[0], 0);
    glDeleteTextures(1, &t2);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    invKitFree(&k);
}

// glInvalidateSubFramebuffer and glInvalidateNamedFramebufferSubData act on
// an attachment their area covers whole, as a whole invalidation; over part
// of it they keep it (17.4.4 allows either). They did nothing before.
GPU_TEST(invalidation, a_sub_invalidation_acts_only_on_what_it_covers)
{
    InvKit k;
    static const GLenum depth = GL_DEPTH_ATTACHMENT;
    GLuint skipped[4];

    if (!invKitMake(&k)) { CHECK(0); return; }

    for (int how = 0; how < 4; how++)
    {
        GLuint before;

        invKitLeave(&k);
        glFinish();
        if (how == 0)
            glInvalidateSubFramebuffer(GL_FRAMEBUFFER, 1, &depth, 0, 0, FW / 2, FH);
        else if (how == 1)
            glInvalidateSubFramebuffer(GL_FRAMEBUFFER, 1, &depth, -4, -4, FW + 8, FH + 8);
        else if (how == 2)
            glInvalidateNamedFramebufferSubData(k.fbo, 1, &depth, 0, 1, FW, FH);
        else
            glInvalidateNamedFramebufferSubData(k.fbo, 1, &depth, 0, 0, FW, FH);
        before = invalidatedLoads();
        invKitTouch(&k);
        skipped[how] = invalidatedLoads() - before;
    }
    CHECK_MSG(skipped[0] == 0 && skipped[2] == 0, "part of the depth invalidated skipped %u and %u loads, want none",
              skipped[0], skipped[2]);
    CHECK_MSG(skipped[1] == 1 && skipped[3] == 1, "all the depth invalidated skipped %u and %u loads, want 1",
              skipped[1], skipped[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    invKitFree(&k);
}

// As invKitExpectFill, for the window: BACK, invalidated and then loaded by a
// pass that draws nothing, reads the fill. Leaves BACK undefined.
static void windowExpectFill(const ClearKit *k)
{
    static const GLenum back = GL_BACK_LEFT;

    clearKitDraw(k, 0, 0, FW, FH, 0, 0, 1, 1, 0);
    glFinish();
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &back);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    clearKitDraw(k, 0, 0, FW, FH, 0, 0, 0, 1, 0);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glFinish();
    CHECK_PX(FW / 2, FH / 2, 255, 0, 255, "the window's BACK invalidated and loaded under load-action validation");
}

// The window's COLOR and DEPTH (17.4.4: COLOR is BACK double-buffered): the
// next pass on the window does not load them. They were ignored before.
GPU_TEST(invalidation, the_windows_buffers_can_be_invalidated)
{
    ClearKit k;
    static const GLenum colour = GL_COLOR, depth = GL_DEPTH, back = GL_BACK_LEFT;
    GLint depth_bits = 0;
    GLuint before, skipped[2];

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_DEPTH, GL_FRAMEBUFFER_ATTACHMENT_DEPTH_SIZE, &depth_bits);
    mgl_drain_errors();
    if (!clearKitMake(&k)) { CHECK(0); return; }
    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    // a window pass has depth only when something tests it
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);

    for (int how = 0; how < 2; how++)
    {
        clearKitDraw(&k, 0, 0, FW, FH, 0, 1, 0, 1, 0);
        glFinish();
        if (how == 0)
        {
            glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &colour);
            glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &depth);
        }
        else
            glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &back);
        before = invalidatedLoads();
        clearKitDraw(&k, 0, 0, FW, FH, 1, 0, 0, 1, 0);
        skipped[how] = invalidatedLoads() - before;
    }
    glFinish();
    glDisable(GL_DEPTH_TEST);

    CHECK_MSG(skipped[0] == 1u + (depth_bits > 0), "the window's COLOR and DEPTH skipped %u loads, want %u",
              skipped[0], 1u + (depth_bits > 0));
    CHECK_MSG(skipped[1] == 1, "the window's BACK_LEFT skipped %u loads, want 1", skipped[1]);
    CHECK_PX(FW / 2, FH / 2, 255, 0, 0, "the window drawn after an invalidation");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    clearKitFree(&k);
}

// Passes that write nothing keep every attachment, MRT included. A guard:
// every pass stores what it loaded; it fails if a pass ever discards an
// attachment it did not write, which Metal leaves undefined
// (docs/ai/design/g1-store-actions.md).
GPU_TEST(invalidation, passes_that_write_nothing_keep_every_attachment)
{
    InvKit k;
    GLfloat d = -1;
    GLubyte s = 0;

    if (!invKitMake(&k)) { CHECK(0); return; }

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    glDepthMask(GL_FALSE);
    for (int pass = 0; pass < 4; pass++)
    {
        invKitTouch(&k);
        glDisable(GL_DEPTH_TEST);
        invKitLeave(&k);
        glEnable(GL_DEPTH_TEST);
    }
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);

    INV_COLOUR(&k, 0, FW / 2, 0, 0, 255, "after four passes writing nothing");
    INV_COLOUR(&k, 1, FW / 2, 0, 0, 255, "after four passes writing nothing");
    glBindFramebuffer(GL_READ_FRAMEBUFFER, k.fbo);
    glReadPixels(FW / 2, FH / 2, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &d);
    glReadPixels(FW / 2, FH / 2, 1, 1, GL_STENCIL_INDEX, GL_UNSIGNED_BYTE, &s);
    CHECK_MSG(d > 0.498f && d < 0.502f, "depth after four passes writing nothing is %f, want 0.5", d);
    CHECK_MSG(s == 5, "stencil after four passes writing nothing is %u, want 5", s);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    invKitFree(&k);
}

// A window whose colour came from a blit (no pass of its own open), then
// DEPTH alone invalidated, then a HUD drawn: the next window pass loads the
// colour and only skips the depth. Guards the merge with the window lane,
// whose hook makes BACK undefined and must be called only when BACK's colour
// is named (the comment in invalidateAttachments).
GPU_TEST(invalidation, a_window_depth_invalidation_keeps_the_colour)
{
    ClearKit k;
    static const GLenum depth = GL_DEPTH;
    GLuint scene, scene_tex, before;

    if (!mgl_run_in_child("invalidation.a_window_depth_invalidation_keeps_the_colour", kLoadPoisonEnv))
        return;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (!clearKitMake(&k)) { CHECK(0); return; }
    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    windowExpectFill(&k);

    scene = colorFbo(GL_FRAMEBUFFER, GL_RGBA8, FW, FH, &scene_tex);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glClearColor(0, 0, 0, 0);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, scene);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
    glBlitFramebuffer(0, 0, FW, FH, 0, 0, FW, FH, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &depth);

    // the HUD: a depth-tested corner
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    before = invalidatedLoads();
    clearKitDraw(&k, 0, 0, FW / 4, FH / 4, 1, 0, 0, 1, 0);
    glDisable(GL_DEPTH_TEST);
    glFinish();

    CHECK_MSG(invalidatedLoads() - before <= 1, "%u loads skipped, want at most the depth's",
              invalidatedLoads() - before);
    CHECK_PX(FW / 2, FH / 2, 0, 255, 0, "the window's colour after DEPTH was invalidated");
    CHECK_PX(FW / 8, FH / 8, 255, 0, 0, "the HUD");
    glDeleteFramebuffers(1, &scene);
    glDeleteTextures(1, &scene_tex);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    clearKitFree(&k);
}

// An invalidation of the window's BACK named the buffer before a swap. After
// the swap BACK is another texture, into which the frame shown is restored
// (MGL keeps BACK across a swap); the invalidation must not skip that.
GPU_TEST(invalidation, a_window_invalidation_does_not_outlive_a_swap)
{
    ClearKit k;
    static const GLenum back = GL_BACK_LEFT;
    GLuint before;

    if (!mgl_run_in_child("invalidation.a_window_invalidation_does_not_outlive_a_swap", kLoadPoisonEnv))
        return;
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (!clearKitMake(&k)) { CHECK(0); return; }
    glDrawBuffer(GL_BACK);
    glReadBuffer(GL_BACK);
    windowExpectFill(&k);

    clearKitDraw(&k, 0, 0, FW, FH, 1, 0, 0, 1, 0);
    glFinish();
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &back);
    MGLswapBuffers(NULL);
    before = invalidatedLoads();
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    clearKitDraw(&k, 0, 0, FW, FH, 0, 0, 1, 1, 0);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glFinish();

    CHECK_MSG(invalidatedLoads() == before, "%u loads skipped after the swap, want none", invalidatedLoads() - before);
    CHECK_PX(FW / 2, FH / 2, 255, 0, 0, "BACK after a swap, restored from the frame shown");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    clearKitFree(&k);
}

extern void *CppCreateMGLRendererHeadless(void *glm_ctx);

static GLMContext invKitCompany(void)
{
    GLMContext a = MGLgetCurrentContext();
    GLMContext b = createGLMContextShared(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, GL_DEPTH_COMPONENT, GL_FLOAT,
                                          GL_STENCIL_INDEX8, GL_UNSIGNED_BYTE, a);

    if (b)
    {
        MGLsetCurrentContext(b);
        CppCreateMGLRendererHeadless(b);
        MGLsetCurrentContext(a);
    }

    return b;
}

// In context b, a clear of tex to (r,g,b); returns a fence on it
static GLsync invKitClearElsewhere(GLMContext a, GLMContext b, GLuint tex, float r, float g, float bl)
{
    GLuint bfb;
    GLsync done;

    MGLsetCurrentContext(b);
    glGenFramebuffers(1, &bfb);
    glBindFramebuffer(GL_FRAMEBUFFER, bfb);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glViewport(0, 0, FW, FH);
    glClearColor(r, g, bl, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    done = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFinish();
    glDeleteFramebuffers(1, &bfb);
    MGLsetCurrentContext(a);
    return done;
}

// Context A invalidates a shared texture's attachment, with no pass open.
// Context B then clears the texture; A waits on B's fence and re-attaches the
// texture, which makes B's contents visible in A (GL 4.6 5.3.3 rule 4): by
// binding the texture, or by binding the framebuffer it is attached to, which
// re-attaches what that holds (5.3.2). The next pass in A loads them.
GPU_TEST(invalidation, a_texture_bind_shows_another_contexts_writes_despite_an_invalidation)
{
    InvKit k;
    static const GLenum colour0 = GL_COLOR_ATTACHMENT0;
    static const char *const how[2] = { "binding the texture", "binding its framebuffer" };
    GLMContext a, b;
    GLsync done;

    if (!mgl_run_in_child("invalidation.a_texture_bind_shows_another_contexts_writes_despite_an_invalidation",
                          kLoadPoisonEnv))
        return;
    if (!invKitMake(&k)) { CHECK(0); return; }
    invKitExpectFill(&k);

    a = MGLgetCurrentContext();
    b = invKitCompany();
    CHECK(b);
    if (!b) { invKitFree(&k); return; }

    for (int mode = 0; mode < 2; mode++)
    {
        GLubyte c[4];

        glFinish();
        glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &colour0);
        done = invKitClearElsewhere(a, b, k.tex[0], mode ? 0 : 1, mode ? 1 : 0, 0);

        glWaitSync(done, 0, GL_TIMEOUT_IGNORED);
        glDeleteSync(done);
        if (mode == 0)
            glBindTexture(GL_TEXTURE_2D, k.tex[0]);
        else
            glBindFramebuffer(GL_FRAMEBUFFER, k.fbo);
        invKitTouch(&k);
        invKitLeave(&k);

        invKitColour(&k, 0, FW / 2, c);
        CHECK_MSG(mode ? NEAR8(c, 0, 255, 0) : NEAR8(c, 255, 0, 0),
                  "another context's clear, after %s: %d,%d,%d", how[mode], c[0], c[1], c[2]);
    }

    destroyGLMContext(b);
    MGLsetCurrentContext(a);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    invKitFree(&k);
}

// A bind of something not attached keeps a waiting invalidation, alone and in
// a share group that has had a second context (where binds are noted); alone,
// so does a bind of the framebuffer itself
GPU_TEST(invalidation, a_bind_of_something_else_keeps_an_invalidation)
{
    InvKit k;
    static const GLenum colour0 = GL_COLOR_ATTACHMENT0;
    GLMContext a, b = NULL;

    if (!mgl_run_in_child("invalidation.a_bind_of_something_else_keeps_an_invalidation", kLoadPoisonEnv))
        return;
    if (!invKitMake(&k)) { CHECK(0); return; }
    invKitExpectFill(&k);
    a = MGLgetCurrentContext();

    for (int company = 0; company < 2; company++)
    {
        GLuint before;

        if (company)
        {
            b = invKitCompany();
            CHECK(b);
            if (!b) break;
        }

        glFinish();
        glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &colour0);
        glBindTexture(GL_TEXTURE_2D, k.other_tex);
        glBindTexture(GL_TEXTURE_2D, 0);
        // alone, even a re-bind of the framebuffer keeps it: there is no
        // other context whose changes it could show
        if (!company)
            glBindFramebuffer(GL_FRAMEBUFFER, k.fbo);
        before = invalidatedLoads();
        invKitTouch(&k);
        CHECK_MSG(invalidatedLoads() - before == 1, "%s: %u loads skipped after an unrelated bind, want 1",
                  company ? "with a second context in the share group" : "alone", invalidatedLoads() - before);
        invKitLeave(&k);
        INV_COLOUR(&k, 0, FW / 2, 255, 0, 255, "the invalidated attachment, loaded");
        invKitSeed(&k);
        invKitTouch(&k);
        invKitLeave(&k);
    }

    if (b)
        destroyGLMContext(b);
    MGLsetCurrentContext(a);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    invKitFree(&k);
}

// The usual frame: Y's pass still open, bind X, invalidate X, bind a
// material, draw X. Y's pass ends at the invalidation instead of at X's first
// draw, so no pass is added, and X's pass does not load what was named.
GPU_TEST(invalidation, an_invalidation_after_binding_away_from_an_open_pass_acts)
{
    InvKit k;
    static const GLenum names[2] = { GL_COLOR_ATTACHMENT0, GL_DEPTH_ATTACHMENT };
    GLuint loads, passes, now;

    if (!invKitMake(&k)) { CHECK(0); return; }

    loads = invalidatedLoads();
    MGLget(NULL, MGL_STAT_RENDER_PASSES, &passes);
    glBindFramebuffer(GL_FRAMEBUFFER, k.other);
    invKitDraw(&k, 1, 1, 1, false);
    glBindFramebuffer(GL_FRAMEBUFFER, k.fbo);
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 2, names);
    glBindTexture(GL_TEXTURE_2D, k.other_tex);
    invKitDraw(&k, 1, 0, 0, false);
    glBindTexture(GL_TEXTURE_2D, 0);
    glFinish();
    MGLget(NULL, MGL_STAT_RENDER_PASSES, &now);

    CHECK_MSG(invalidatedLoads() - loads == 2, "%u loads skipped, want colour 0 and depth",
              invalidatedLoads() - loads);
    CHECK_MSG(now - passes == 2, "%u passes, want Y's and X's", now - passes);
    INV_COLOUR(&k, 0, FW / 2, 255, 0, 0, "drawn after the invalidation");
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    invKitFree(&k);
}

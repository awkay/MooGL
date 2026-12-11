/*
 * Copyright (C) The MooGL Project
 *
 * test_shared_contexts.c
 * MGL
 *
 * Contexts made to share (GL 4.6 chapter 5): buffers, textures,
 * renderbuffers, samplers, shaders, programs and syncs are common to them;
 * vertex arrays, framebuffers, transform feedback objects, program pipelines
 * and queries are each context's own.
 */

#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"
#include "mgl_compat.h"
#include "legacy_gl.h"
#include <ctype.h>
#include <dirent.h>
#include <mach/mach.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <stdbool.h>
#include <objc/message.h>
#include <objc/runtime.h>

#define W 16
#define H 16

extern void *CppCreateMGLRendererHeadless(void *glm_ctx);

// the process's physical footprint, as the memory tests read it
static size_t footprintBytes(void)
{
    task_vm_info_data_t info;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;

    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &n) != KERN_SUCCESS)
        return 0;

    return (size_t)info.phys_footprint;
}

static GLMContext newContext(GLMContext share)
{
    GLMContext was = MGLgetCurrentContext();
    GLMContext c = createGLMContextShared(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, GL_DEPTH_COMPONENT, GL_FLOAT,
                                          GL_STENCIL_INDEX8, GL_UNSIGNED_BYTE, share);

    if (c)
    {
        MGLsetCurrentContext(c);
        CppCreateMGLRendererHeadless(c);
    }

    MGLsetCurrentContext(was);
    return c;
}

static const char *VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *FS_GREEN =
    "#version 460 core\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = vec4(0, 1, 0, 1); }\n";

static const char *FS_TEX =
    "#version 460 core\n"
    "uniform sampler2D tex;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = texture(tex, vec2(0.5)); }\n";

// green, after enough work that another queue can overtake it
static const char *FS_SLOW_GREEN =
    "#version 460 core\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() {\n"
    "    float a = gl_FragCoord.x;\n"
    "    for (int i = 0; i < 20000; i++) a = fract(sin(a) * 43758.5453 + float(i));\n"
    "    frag = vec4(0, 1, step(2.0, a), 1);\n"
    "}\n";

static void centre(const MGLTestTarget *t, unsigned char out[4])
{
    unsigned char *px = mgl_read_rgba8(t);

    memset(out, 0, 4);
    if (px)
        mgl_pixel_at(px, t, t->width / 2, t->height / 2, out);
    free(px);
}

// draws a full-target quad with prog into t, in the current context
static void drawQuad(const MGLTestTarget *t, GLuint prog)
{
    GLuint vao, vbo;

    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(t);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
}

GPU_TEST(shared_contexts, shared_objects_are_common_and_containers_are_not)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a), c = newContext(a), lone = newContext(NULL);
    GLuint buf, tex, rbo, smp, prog, shader, vao, fbo;
    GLsync sync;

    CHECK(b && c && lone);
    if (!b || !c || !lone) return;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_ARRAY_BUFFER, buf);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glGenRenderbuffers(1, &rbo);
    glBindRenderbuffer(GL_RENDERBUFFER, rbo);
    glGenSamplers(1, &smp);
    glBindSampler(0, smp);
    prog = glCreateProgram();
    shader = glCreateShader(GL_VERTEX_SHADER);
    sync = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glObjectLabel(GL_TEXTURE, tex, -1, "shared label");

    MGLsetCurrentContext(b);
    CHECK(glIsBuffer(buf) && glIsTexture(tex) && glIsRenderbuffer(rbo) && glIsSampler(smp));
    CHECK(glIsProgram(prog) && glIsShader(shader) && glIsSync(sync));

    char label[32] = { 0 };
    glGetObjectLabel(GL_TEXTURE, tex, sizeof label, NULL, label);
    CHECK_MSG(!strcmp(label, "shared label"), "label in the other context: '%s'", label);

    // a name made in one context is new in the other: shaders and programs
    // share one namespace, and both contexts draw from it
    GLuint more = glCreateProgram();
    CHECK(more != prog && more != shader);
    glDeleteProgram(more);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindVertexArray(0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // another new context in the group has neither
    MGLsetCurrentContext(c);
    CHECK(!glIsVertexArray(vao) && !glIsFramebuffer(fbo));

    // a context that was not made to share sees none of it
    MGLsetCurrentContext(lone);
    CHECK(!glIsTexture(tex) && !glIsBuffer(buf) && !glIsProgram(prog) && !glIsSync(sync));

    MGLsetCurrentContext(b);
    glDeleteVertexArrays(1, &vao);
    glDeleteFramebuffers(1, &fbo);

    MGLsetCurrentContext(a);
    glDeleteBuffers(1, &buf);
    glDeleteTextures(1, &tex);
    glDeleteRenderbuffers(1, &rbo);
    glDeleteSamplers(1, &smp);
    glDeleteProgram(prog);
    glDeleteShader(shader);
    glDeleteSync(sync);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    destroyGLMContext(b);
    destroyGLMContext(c);
    destroyGLMContext(lone);
    MGLsetCurrentContext(a);
}

// A texture filled in one context and a program linked there draw in the other
GPU_TEST(shared_contexts, a_texture_and_program_from_one_context_draw_in_another)
{
    static const unsigned char red[16] = { 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    char log[1024];
    unsigned char c[4];
    GLuint tex, prog;
    MGLTestTarget t;

    CHECK(b);
    if (!b) return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    prog = mgl_build_program(VS, FS_TEX, log, sizeof log);
    CHECK(prog);
    glFinish();

    MGLsetCurrentContext(b);
    mgl_target_create(&t, W, H, GL_RGBA8, 0);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    drawQuad(&t, prog);
    centre(&t, c);
    CHECK_MSG(c[0] > 250 && c[1] < 5, "other context drew %d,%d,%d, want red", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    mgl_target_destroy(&t);

    MGLsetCurrentContext(a);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// Uploads are not waited for, so one queued in a busy context has to be
// waited for by another context that draws with the texture after a glFlush
GPU_TEST(shared_contexts, an_upload_reaches_another_context_after_a_flush)
{
    static const unsigned char red[16] = { 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    char log[1024];
    unsigned char c[4];
    GLuint tex, slow, prog;
    MGLTestTarget ta, tb;

    CHECK(b);
    if (!b) return;

    slow = mgl_build_program(VS, FS_SLOW_GREEN, log, sizeof log);
    prog = mgl_build_program(VS, FS_TEX, log, sizeof log);
    CHECK(slow && prog);
    mgl_target_create(&ta, W, H, GL_RGBA8, 0);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glFinish();

    // the upload is queued behind slow work
    drawQuad(&ta, slow);
    glFlush();
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    drawQuad(&ta, prog);
    glFlush();

    MGLsetCurrentContext(b);
    mgl_target_create(&tb, W, H, GL_RGBA8, 0);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    drawQuad(&tb, prog);
    centre(&tb, c);
    CHECK_MSG(c[0] > 250 && c[1] < 5, "other context drew %d,%d,%d, want red", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    mgl_target_destroy(&tb);

    MGLsetCurrentContext(a);
    mgl_target_destroy(&ta);
    glDeleteTextures(1, &tex);
    glDeleteProgram(slow);
    glDeleteProgram(prog);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// One context renders into a shared texture; another waits on its fence and
// samples what it drew
GPU_TEST(shared_contexts, a_fence_orders_rendering_between_contexts)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    char log[1024];
    unsigned char c[4];
    GLuint green, sampler;
    MGLTestTarget src, dst;

    CHECK(b);
    if (!b) return;

    green = mgl_build_program(VS, FS_SLOW_GREEN, log, sizeof log);
    sampler = mgl_build_program(VS, FS_TEX, log, sizeof log);
    mgl_target_create(&src, 256, 256, GL_RGBA8, 0);
    glFinish();
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    drawQuad(&src, green);

    GLsync done = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();

    MGLsetCurrentContext(b);
    glWaitSync(done, 0, GL_TIMEOUT_IGNORED);
    mgl_target_create(&dst, W, H, GL_RGBA8, 0);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, src.color);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    drawQuad(&dst, sampler);
    centre(&dst, c);
    CHECK_MSG(c[1] > 250 && c[2] < 5, "sampled %d,%d,%d, want what the other context drew", c[0], c[1], c[2]);

    GLenum r = glClientWaitSync(done, 0, 1000000000ull);
    CHECK(r == GL_ALREADY_SIGNALED || r == GL_CONDITION_SATISFIED);
    GLint status = 0;
    glGetSynciv(done, GL_SYNC_STATUS, 1, NULL, &status);
    CHECK_EQ_INT(status, GL_SIGNALED);
    glDeleteSync(done);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    mgl_target_destroy(&dst);

    MGLsetCurrentContext(a);
    mgl_target_destroy(&src);
    glDeleteProgram(green);
    glDeleteProgram(sampler);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// A fence that has not been reached times out instead of reporting done. With
// another context in the group a fence goes to the GPU at once (mtlGetSync),
// so slow draws go ahead of it: it cannot have gone off by the zero-timeout
// wait, whatever the GPU's speed.
GPU_TEST(shared_contexts, a_client_wait_on_a_fence_not_yet_reached_times_out)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    MGLTestTarget t;
    char log[1024];
    GLuint slow;

    CHECK(b);
    if (!b) return;

    MGLsetCurrentContext(b);
    slow = mgl_build_program(VS, FS_SLOW_GREEN, log, sizeof log);
    CHECK_MSG(slow, "%s", log);
    mgl_target_create(&t, 512, 512, GL_RGBA8, 0);
    // blended, so hidden-surface removal cannot drop all but the top layer
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    for (int i = 0; i < 4; i++)
        drawQuad(&t, slow);
    glDisable(GL_BLEND);
    GLsync s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);

    MGLsetCurrentContext(a);
    CHECK_EQ_UINT(glClientWaitSync(s, 0, 0), GL_TIMEOUT_EXPIRED);

    MGLsetCurrentContext(b);
    glFlush();
    MGLsetCurrentContext(a);
    GLenum r = glClientWaitSync(s, 0, 5000000000ull);
    CHECK(r == GL_CONDITION_SATISFIED || r == GL_ALREADY_SIGNALED);
    glDeleteSync(s);

    MGLsetCurrentContext(b);
    glDeleteProgram(slow);
    mgl_target_destroy(&t);
    MGLsetCurrentContext(a);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// Deleting objects another context is drawing with leaves them working
// there; only the names go
GPU_TEST(shared_contexts, deleting_in_one_context_keeps_what_another_uses)
{
    static const unsigned char red[16] = { 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    char log[1024];
    unsigned char c[4];
    GLuint tex, smp, prog, vao, vbo;
    MGLTestTarget t;

    CHECK(b);
    if (!b) return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glGenSamplers(1, &smp);
    glSamplerParameteri(smp, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    prog = mgl_build_program(VS, FS_TEX, log, sizeof log);
    glFinish();

    MGLsetCurrentContext(b);
    mgl_target_create(&t, W, H, GL_RGBA8, 0);
    vao = mgl_fullscreen_quad(&vbo);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glBindSampler(0, smp);
    glUseProgram(prog);

    MGLsetCurrentContext(a);
    glDeleteTextures(1, &tex);
    glDeleteSamplers(1, &smp);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    CHECK(!glIsTexture(tex) && !glIsSampler(smp) && !glIsBuffer(vbo));

    MGLsetCurrentContext(b);
    CHECK(!glIsTexture(tex));
    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    centre(&t, c);
    CHECK_MSG(c[0] > 250 && c[1] < 5, "drew %d,%d,%d with deleted objects, want red", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    // letting go of them frees them
    glUseProgram(0);
    glBindSampler(0, 0);
    glBindTexture(GL_TEXTURE_2D, 0);
    glDeleteVertexArrays(1, &vao);
    mgl_target_destroy(&t);

    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// Shared objects outlive the context that made them
GPU_TEST(shared_contexts, destroying_a_context_keeps_the_shared_objects)
{
    static const unsigned char red[16] = { 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    char log[1024];
    unsigned char c[4];
    GLuint tex, prog;
    MGLTestTarget t;

    CHECK(b);
    if (!b) return;

    MGLsetCurrentContext(b);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    prog = mgl_build_program(VS, FS_TEX, log, sizeof log);
    glUseProgram(prog);
    glFinish();
    destroyGLMContext(b);

    MGLsetCurrentContext(a);
    CHECK(glIsTexture(tex) && glIsProgram(prog));
    mgl_target_create(&t, W, H, GL_RGBA8, 0);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    drawQuad(&t, prog);
    centre(&t, c);
    CHECK_MSG(c[0] > 250, "drew %d,%d,%d, want red", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    mgl_target_destroy(&t);
}

/* ---------- two threads ---------- */

#define LOADS 40

typedef struct {
    GLMContext ctx;
    GLuint buffers[LOADS], textures[LOADS], programs[4];
    int current_ok;
} Loader;

// what a loading thread does: make objects, fill them, compile programs
static void *loader(void *arg)
{
    Loader *l = (Loader *)arg;
    unsigned char px[64];
    char log[1024];

    memset(px, 0x80, sizeof px);
    MGLsetCurrentContext(l->ctx);
    l->current_ok = MGLgetCurrentContext() == l->ctx;

    for (int i = 0; i < LOADS; i++)
    {
        GLuint spare;

        glGenBuffers(1, &l->buffers[i]);
        glBindBuffer(GL_ARRAY_BUFFER, l->buffers[i]);
        glBufferData(GL_ARRAY_BUFFER, 4096, px, GL_STATIC_DRAW);

        glGenTextures(1, &l->textures[i]);
        glBindTexture(GL_TEXTURE_2D, l->textures[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);

        // churn names, so both threads recycle them at once
        glGenBuffers(1, &spare);
        glDeleteBuffers(1, &spare);

        if (i % 10 == 0)
            l->programs[i / 10] = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    }

    glFinish();
    MGLsetCurrentContext(NULL);
    return NULL;
}

GPU_TEST(shared_contexts, contexts_on_two_threads_load_at_once)
{
    GLMContext a = MGLgetCurrentContext();
    Loader l[2];
    pthread_t th[2];

    memset(l, 0, sizeof l);
    l[0].ctx = newContext(a);
    l[1].ctx = newContext(a);
    CHECK(l[0].ctx && l[1].ctx);
    if (!l[0].ctx || !l[1].ctx) return;

    for (int i = 0; i < 2; i++)
        pthread_create(&th[i], NULL, loader, &l[i]);
    for (int i = 0; i < 2; i++)
        pthread_join(th[i], NULL);

    // each thread had its own current context, and this one kept its own
    CHECK(l[0].current_ok && l[1].current_ok);
    CHECK(MGLgetCurrentContext() == a);

    // every name is distinct, and all of it is here
    int clash = 0, missing = 0;

    for (int i = 0; i < LOADS; i++)
        for (int j = 0; j < LOADS; j++)
        {
            clash += l[0].buffers[i] == l[1].buffers[j];
            clash += l[0].textures[i] == l[1].textures[j];
        }

    for (int t = 0; t < 2; t++)
    {
        for (int i = 0; i < LOADS; i++)
            missing += !glIsBuffer(l[t].buffers[i]) + !glIsTexture(l[t].textures[i]);
        for (int i = 0; i < 4; i++)
            missing += !glIsProgram(l[t].programs[i]);
    }

    CHECK_EQ_INT(clash, 0);
    CHECK_EQ_INT(missing, 0);

    // and what one loader made draws here
    char log[1024];
    unsigned char c[4];
    MGLTestTarget t;

    (void)log;
    mgl_target_create(&t, W, H, GL_RGBA8, 0);
    drawQuad(&t, l[1].programs[3]);
    centre(&t, c);
    CHECK_MSG(c[1] > 250, "drew %d,%d,%d, want green", c[0], c[1], c[2]);
    mgl_target_destroy(&t);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    for (int k = 0; k < 2; k++)
    {
        glDeleteBuffers(LOADS, l[k].buffers);
        glDeleteTextures(LOADS, l[k].textures);
        for (int i = 0; i < 4; i++)
            glDeleteProgram(l[k].programs[i]);
        destroyGLMContext(l[k].ctx);
    }

    MGLsetCurrentContext(a);
}

// Draws of another context sharing the buffer are not recorded in its busy
// ranges, so while a second context exists every streamed write keeps the
// ordered path: staged after the pending draw, never written in place.
GPU_TEST(shared_contexts, a_second_context_keeps_streamed_writes_on_the_ordered_path)
{
    static const char *FS_UBO =
        "#version 460 core\n"
        "layout(std140, binding = 0) uniform Colour { vec4 colour; };\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = colour; }\n";
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 0 }, one = 1.0f;
    static const float junk[4] = { 0.5f, 0.5f, 0.5f, 0.5f };
    static const unsigned char zero16[16] = { 0 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, ubo, direct0, staged0;
    unsigned char *px, c[4];

    CHECK(b != NULL);
    if (!b) return;
    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) { destroyGLMContext(b); MGLsetCurrentContext(a); SKIP("no target"); }
    p = mgl_build_program(VS, FS_UBO, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);

    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferStorage(GL_UNIFORM_BUFFER, 1 << 20, NULL, GL_DYNAMIC_STORAGE_BIT);
    glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof red, red);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, 256, 16);
    mgl_target_bind(&t);
    glUseProgram(p);

    direct0 = 0;
    MGLget(NULL, MGL_STAT_DIRECT_BUFFER_WRITES, &direct0);
    staged0 = 0;
    MGLget(NULL, MGL_STAT_STAGED_BUFFER_WRITES, &staged0);

    // what would start the busy ranges in a context of its own
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBufferSubData(GL_UNIFORM_BUFFER, (1 << 20) - 16, 16, zero16);
    glFinish();

    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBufferSubData(GL_UNIFORM_BUFFER, 256, 16, green);
    glBufferSubData(GL_UNIFORM_BUFFER, 272, 16, junk);
    glBufferSubData(GL_UNIFORM_BUFFER, 240, 16, junk);
    glBufferSubData(GL_UNIFORM_BUFFER, 268, 4, &one);
    glViewport(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    GLuint direct = 0, staged = 0;

    MGLget(NULL, MGL_STAT_DIRECT_BUFFER_WRITES, &direct);
    MGLget(NULL, MGL_STAT_STAGED_BUFFER_WRITES, &staged);
    CHECK_EQ_UINT(direct - direct0, 0);
    CHECK_EQ_UINT(staged - staged0, 5);

    px = mgl_read_rgba8(&t);
    CHECK(px != NULL);
    if (px)
    {
        mgl_pixel_at(px, &t, W / 4, H / 2, c);
        CHECK_MSG(c[0] > 128 && c[1] < 128, "first draw %d,%d,%d, want red", c[0], c[1], c[2]);
        mgl_pixel_at(px, &t, 3 * W / 4, H / 2, c);
        CHECK_MSG(c[1] > 128 && c[0] < 128 && c[3] > 250, "second draw %d,%d,%d,%d, want green",
                  c[0], c[1], c[2], c[3]);
        free(px);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteBuffers(1, &ubo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// A small uniform buffer sent inline by one context, rewritten and drawn with
// by another: the first context's next draw, with nothing of its own changed,
// reads the new contents though the buffer's dirty bits are gone.
GPU_TEST(shared_contexts, a_uniform_buffer_another_context_rewrote_reaches_the_next_draw)
{
    static const char *fs_ubo =
        "#version 460 core\n"
        "layout(std140, binding = 0) uniform Colour { vec4 colour; };\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = colour; }\n";
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    char log[1024];
    unsigned char *px, c[4];
    GLuint prog, ubo, vao, vbo;
    MGLTestTarget ta, tb;

    CHECK(b);
    if (!b) return;

    prog = mgl_build_program(VS, fs_ubo, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, 256, NULL, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof red, red);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);

    mgl_target_create(&ta, W, H, GL_RGBA8, 0);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&ta);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    MGLsetCurrentContext(b);
    mgl_target_create(&tb, W, H, GL_RGBA8, 0);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof green, green);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
    drawQuad(&tb, prog);
    centre(&tb, c);
    CHECK_MSG(c[1] > 250 && c[0] < 5, "other context drew %d,%d,%d, want green", c[0], c[1], c[2]);
    mgl_target_destroy(&tb);

    MGLsetCurrentContext(a);
    glScissor(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_SCISSOR_TEST);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&ta);
    if (px)
    {
        mgl_pixel_at(px, &ta, W / 4, H / 2, c);
        CHECK_MSG(c[0] > 250 && c[1] < 5, "left %d,%d,%d, want red", c[0], c[1], c[2]);
        mgl_pixel_at(px, &ta, 3 * W / 4, H / 2, c);
        CHECK_MSG(c[1] > 250 && c[0] < 5, "right %d,%d,%d, want the other context's green", c[0], c[1], c[2]);
        free(px);
    }

    mgl_target_destroy(&ta);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ubo);
    glDeleteProgram(prog);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// glBufferData on a buffer another context may still be drawing from: the old
// data store must not be handed out again as some other buffer's store while
// that context's work can still read it, so with two contexts each orphan
// gets fresh storage instead of recycled storage.
GPU_TEST(shared_contexts, an_orphaned_store_is_not_recycled_while_another_context_shares_it)
{
    static float quad[4096] = { -1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo, made0 = 0, made = 0;
    unsigned char c[4];

    CHECK(b != NULL);
    if (!b) return;
    // b's renderer is new, so its pool starts empty
    MGLsetCurrentContext(b);
    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) { MGLsetCurrentContext(a); destroyGLMContext(b); SKIP("no target"); }
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glUseProgram(p);
    // big enough to live in a Metal buffer rather than be sent inline
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STREAM_DRAW);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();

    for (int frame = 0; frame < 6; frame++)
    {
        if (frame == 3)
            MGLget(NULL, MGL_STAT_BUFFERS_MADE, &made0);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STREAM_DRAW);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glFinish();
    }
    MGLget(NULL, MGL_STAT_BUFFERS_MADE, &made);
    CHECK_MSG(made - made0 == 3, "the last 3 orphans made %u Metal buffers, want 3 (none from the pool)", made - made0);

    centre(&t, c);
    CHECK_MSG(c[1] > 250 && c[0] < 5, "drew %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
    MGLsetCurrentContext(a);
    destroyGLMContext(b);
}

// A fence made while its context was alone in the share group, with that
// context's pass still open, then waited on from a context that joined the
// group later, while the first issues nothing more: the wait ends.
GPU_TEST(shared_contexts, a_fence_made_before_another_context_joined_is_reached)
{
    GLMContext a = MGLgetCurrentContext(), b;
    MGLTestTarget t;
    char log[1024];
    GLuint p, vao, vbo;
    GLsync s;

    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) SKIP("no target");
    p = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK_MSG(p, "%s", log);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glUseProgram(p);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);

    b = newContext(a);
    CHECK(b != NULL);
    if (b)
    {
        // bounded, so a fence that is never sent fails here instead of hanging
        MGLsetCurrentContext(b);
        GLenum r = glClientWaitSync(s, GL_SYNC_FLUSH_COMMANDS_BIT, 3000000000ull);
        CHECK_MSG(r == GL_CONDITION_SATISFIED || r == GL_ALREADY_SIGNALED, "wait in the new context gave 0x%x", r);
        MGLsetCurrentContext(a);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteSync(s);
    glDeleteProgram(p);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
    if (b)
        destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// A program linked again by another context with its blocks at other
// bindings: once this context uses it again, its draws run the new link with
// the buffers bound where the new link reads them (GL 4.6 appendix D.3.3).
GPU_TEST(shared_contexts, a_relink_in_another_context_reaches_the_next_draw)
{
    static const char *fs_first =
        "#version 460 core\n"
        "layout(std140, binding = 0) uniform First { vec4 first; };\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = first; }\n";
    static const char *fs_second =
        "#version 460 core\n"
        "layout(std140, binding = 2) uniform Pad { vec4 pad; };\n"
        "layout(std140, binding = 1) uniform Second { vec4 second; };\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = second + pad * 0.0; }\n";
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 }, blue[4] = { 0, 0, 1, 1 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vs, fs1, fs2, prog, ubo[3], vao, vbo;
    MGLTestTarget t;
    unsigned char c[4];
    GLint ok = 0;

    CHECK(b != NULL);
    if (!b) return;

    vs = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vs, 1, &VS, NULL);
    glCompileShader(vs);
    fs1 = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fs1, 1, &fs_first, NULL);
    glCompileShader(fs1);
    fs2 = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fs2, 1, &fs_second, NULL);
    glCompileShader(fs2);
    prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs1);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);

    glGenBuffers(3, ubo);
    const float *colours[3] = { red, green, blue };
    for (int i = 0; i < 3; i++)
    {
        glBindBuffer(GL_UNIFORM_BUFFER, ubo[i]);
        glBufferData(GL_UNIFORM_BUFFER, 256, NULL, GL_STATIC_DRAW);
        glBufferSubData(GL_UNIFORM_BUFFER, 0, 16, colours[i]);
        glBindBufferBase(GL_UNIFORM_BUFFER, (GLuint)i, ubo[i]);
    }

    mgl_target_create(&t, W, H, GL_RGBA8, 0);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    centre(&t, c);
    CHECK_MSG(c[0] > 250 && c[1] < 5, "first link drew %d,%d,%d, want red", c[0], c[1], c[2]);

    MGLsetCurrentContext(b);
    glDetachShader(prog, fs1);
    glAttachShader(prog, fs2);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);
    glFinish();
    MGLsetCurrentContext(a);

    glUseProgram(prog);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    centre(&t, c);
    CHECK_MSG(c[1] > 250 && c[0] < 5 && c[2] < 5, "after the relink drew %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    for (int i = 0; i < 3; i++)
        glBindBufferBase(GL_UNIFORM_BUFFER, (GLuint)i, 0);
    glDeleteBuffers(3, ubo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs1);
    glDeleteShader(fs2);
    mgl_target_destroy(&t);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// Two quads: 0..3 the left half of the target, 4..7 the right half. A fan
// over 0..3 or 4..7 fills one half; fans are cut into triangles on the CPU
// from their indices.
static const float HALVES[16] = {
    -1, -1,  0, -1,  0, 1,  -1, 1,
     0, -1,  1, -1,  1, 1,   0, 1,
};

static void fanSetup(GLuint *vao, GLuint *vbo, GLuint ebo)
{
    glGenVertexArrays(1, vao);
    glBindVertexArray(*vao);
    glGenBuffers(1, vbo);
    glBindBuffer(GL_ARRAY_BUFFER, *vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof HALVES, HALVES, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
}

// left half and right half of t
static void halves(const MGLTestTarget *t, unsigned char l[4], unsigned char r[4])
{
    unsigned char *px = mgl_read_rgba8(t);

    memset(l, 0, 4);
    memset(r, 0, 4);
    if (px)
    {
        mgl_pixel_at(px, t, t->width / 4, t->height / 2, l);
        mgl_pixel_at(px, t, 3 * t->width / 4, t->height / 2, r);
    }
    free(px);
}

// A buffer texture made in one context, then written through an image unit by
// a compute dispatch in another, which then draws a fan from it: the fan's
// indices are read on the CPU, after the barrier, so they are the ones the
// dispatch wrote (GL 4.6 7.13.2), whichever context made the buffer texture.
GPU_TEST(shared_contexts, indices_a_shader_wrote_into_a_buffer_texture_made_in_another_context_reach_a_fan)
{
    static const char *cs =
        "#version 460 core\n"
        "layout(local_size_x = 4) in;\n"
        "layout(r32ui, binding = 0) uniform writeonly uimageBuffer img;\n"
        "void main() { imageStore(img, int(gl_GlobalInvocationID.x), uvec4(4u + gl_GlobalInvocationID.x)); }\n";
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint tex, ebo, vao, vbo, comp, prog;
    MGLTestTarget t;
    char log[1024];
    unsigned char l[4], r[4];

    CHECK(b != NULL);
    if (!b) return;

    GLuint *init = calloc(1, 65536);
    for (GLuint i = 0; i < 4; i++)
        init[i] = i;
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_TEXTURE_BUFFER, ebo);
    glBufferData(GL_TEXTURE_BUFFER, 65536, init, GL_DYNAMIC_DRAW);
    free(init);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_R32UI, ebo);
    glFinish();

    MGLsetCurrentContext(b);
    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) { MGLsetCurrentContext(a); destroyGLMContext(b); SKIP("no target"); }
    comp = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(comp, "%s", log);
    prog = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    fanSetup(&vao, &vbo, ebo);
    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32UI);
    glUseProgram(comp);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ELEMENT_ARRAY_BARRIER_BIT);
    glUseProgram(prog);
    glDrawElements(GL_TRIANGLE_FAN, 4, GL_UNSIGNED_INT, NULL);

    halves(&t, l, r);
    CHECK_MSG(r[1] > 250 && r[0] < 5, "right half %d,%d,%d, want green", r[0], r[1], r[2]);
    CHECK_MSG(l[1] < 5, "left half %d,%d,%d, want black (the old indices)", l[0], l[1], l[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(comp);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
    MGLsetCurrentContext(a);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &ebo);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// A glBufferSubData into indices a pending draw reads is a GPU copy in that
// context. Another context that waits on a fence after it and draws a fan
// from the buffer reads the new indices (GL 4.6 5.3, D.3.3).
GPU_TEST(shared_contexts, a_staged_index_write_in_another_context_reaches_a_fan_after_a_wait_sync)
{
    static const GLuint left[6] = { 0, 1, 2, 0, 2, 3 }, fan[4] = { 4, 5, 6, 7 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint ebo, vao, vbo, vaob, vbob, slow, prog;
    MGLTestTarget ta, t;
    char log[1024];
    unsigned char l[4], r[4];
    GLsync s;

    CHECK(b != NULL);
    if (!b) return;

    GLuint *init = calloc(1, 1 << 20);
    memcpy(init, left, sizeof left);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, 1 << 20, init, GL_DYNAMIC_DRAW);
    free(init);

    // a slow pending draw reads [0, 24): the rewrite of [0, 16) is staged
    mgl_target_create(&ta, 256, 256, GL_RGBA8, 0);
    slow = mgl_build_program(VS, FS_SLOW_GREEN, log, sizeof log);
    CHECK_MSG(slow, "%s", log);
    prog = mgl_build_program(VS, FS_GREEN, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    fanSetup(&vao, &vbo, ebo);
    mgl_target_bind(&ta);
    glUseProgram(slow);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, NULL);
    GLuint s0 = 0, s1 = 0;
    MGLget(NULL, MGL_STAT_STAGED_BUFFER_WRITES, &s0);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, sizeof fan, fan);
    MGLget(NULL, MGL_STAT_STAGED_BUFFER_WRITES, &s1);
    CHECK_EQ_UINT(s1 - s0, 1);
    s = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();

    MGLsetCurrentContext(b);
    mgl_target_create(&t, W, H, GL_RGBA8, 0);
    fanSetup(&vaob, &vbob, ebo);
    mgl_target_bind(&t);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glWaitSync(s, 0, GL_TIMEOUT_IGNORED);
    glDrawElements(GL_TRIANGLE_FAN, 4, GL_UNSIGNED_INT, NULL);

    halves(&t, l, r);
    CHECK_MSG(r[1] > 250 && r[0] < 5, "right half %d,%d,%d, want green", r[0], r[1], r[2]);
    CHECK_MSG(l[1] < 5, "left half %d,%d,%d, want black (the old indices)", l[0], l[1], l[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vaob);
    glDeleteBuffers(1, &vbob);
    mgl_target_destroy(&t);
    MGLsetCurrentContext(a);
    glFinish();
    glDeleteSync(s);
    glDeleteProgram(slow);
    glDeleteProgram(prog);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ebo);
    mgl_target_destroy(&ta);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// The buffer behind a buffer texture given a new data store in another
// context: binding the texture again here, even where it is already bound,
// makes the draws after it read the new store (GL 4.6 D.3.3, rule 4).
GPU_TEST(shared_contexts, a_buffer_texture_whose_buffer_another_context_respecified_reads_the_new_store_when_rebound)
{
    static const char *fs_tbo =
        "#version 460 core\n"
        "uniform samplerBuffer tb;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = texelFetch(tb, 0); }\n";
    static const GLubyte red[4] = { 255, 0, 0, 255 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint tex, buf, prog, vao, vbo;
    MGLTestTarget t;
    char log[1024];
    unsigned char l[4], r[4];

    CHECK(b != NULL);
    if (!b) return;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, sizeof red, red, GL_STATIC_DRAW);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA8, buf);
    prog = mgl_build_program(VS, fs_tbo, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    glFinish();

    MGLsetCurrentContext(b);
    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) { MGLsetCurrentContext(a); destroyGLMContext(b); SKIP("no target"); }
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glUseProgram(prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    // the left half first, in a pass that stays open
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    MGLsetCurrentContext(a);
    GLubyte *green = calloc(1, 65536);
    green[1] = 255;
    green[3] = 255;
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, 65536, green, GL_STATIC_DRAW);
    free(green);
    glFinish();

    MGLsetCurrentContext(b);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glScissor(W / 2, 0, W / 4, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // the same through glBindTextureUnit
    MGLsetCurrentContext(a);
    GLubyte blue[4] = { 0, 0, 255, 255 };
    glBufferData(GL_TEXTURE_BUFFER, sizeof blue, blue, GL_STATIC_DRAW);
    glFinish();
    MGLsetCurrentContext(b);
    glBindTextureUnit(0, tex);
    glScissor(3 * W / 4, 0, W / 4, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_SCISSOR_TEST);

    unsigned char *px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, W / 4, H / 2, l);
        CHECK_MSG(l[0] > 250 && l[1] < 5, "first drew %d,%d,%d, want red", l[0], l[1], l[2]);
        mgl_pixel_at(px, &t, 5 * W / 8, H / 2, r);
        CHECK_MSG(r[1] > 250 && r[0] < 5, "after glBindTexture drew %d,%d,%d, want the new store's green", r[0], r[1], r[2]);
        mgl_pixel_at(px, &t, 7 * W / 8, H / 2, r);
        CHECK_MSG(r[2] > 250 && r[1] < 5, "after glBindTextureUnit drew %d,%d,%d, want the new store's blue", r[0], r[1], r[2]);
        free(px);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
    MGLsetCurrentContext(a);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// A texture handle made in one context makes the texture's state immutable
// for the whole share group (ARB_bindless_texture): another context cannot
// give the buffer texture another buffer.
GPU_TEST(shared_contexts, a_buffer_texture_with_a_handle_from_another_context_cannot_change_its_buffer)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint tex = 0, bufs[2] = { 0, 0 };
    GLint store = 0;
    GLuint64 h;

    CHECK(b != NULL);
    if (!b) return;

    glGenBuffers(2, bufs);
    for (int i = 0; i < 2; i++)
    {
        glBindBuffer(GL_TEXTURE_BUFFER, bufs[i]);
        glBufferData(GL_TEXTURE_BUFFER, 4096, NULL, GL_STATIC_DRAW);
    }
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA8, bufs[0]);
    h = glGetTextureHandleARB(tex);
    CHECK(h != 0);
    glMakeTextureHandleResidentARB(h);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    MGLsetCurrentContext(b);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA8, bufs[1]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glTextureBufferRange(tex, GL_RGBA8, bufs[1], 0, 256);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glGetTexLevelParameteriv(GL_TEXTURE_BUFFER, 0, GL_TEXTURE_BUFFER_DATA_STORE_BINDING, &store);
    CHECK_EQ_UINT((GLuint)store, bufs[0]);
    glBindTexture(GL_TEXTURE_BUFFER, 0);

    MGLsetCurrentContext(a);
    glMakeTextureHandleNonResidentARB(h);
    glBindTexture(GL_TEXTURE_BUFFER, 0);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(2, bufs);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// glUniformBlockBinding and glShaderStorageBlockBinding in another context on
// the program this one uses: once this context uses it again, its draws read
// the blocks from the new bindings (GL 4.6 D.3.3, rule 4).
GPU_TEST(shared_contexts, a_block_binding_changed_in_another_context_reaches_the_next_draw)
{
    static const char *fs_blocks =
        "#version 460 core\n"
        "layout(std140, binding = 0) uniform U { vec4 u; };\n"
        "layout(std430, binding = 0) readonly buffer S { vec4 s; };\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(u.rgb + s.rgb, 1.0); }\n";
    static const float red[4] = { 1, 0, 0, 0 }, none[4] = { 0, 0, 0, 0 }, blue[4] = { 0, 0, 1, 0 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint prog, ubo[2], ssbo[2], vao, vbo;
    MGLTestTarget t;
    char log[1024];
    unsigned char c[4];

    CHECK(b != NULL);
    if (!b) return;

    prog = mgl_build_program(VS, fs_blocks, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    glFinish();

    MGLsetCurrentContext(b);
    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) { MGLsetCurrentContext(a); destroyGLMContext(b); SKIP("no target"); }
    glGenBuffers(2, ubo);
    glGenBuffers(2, ssbo);
    const float *uc[2] = { red, none }, *sc[2] = { none, blue };
    for (int i = 0; i < 2; i++)
    {
        glBindBuffer(GL_UNIFORM_BUFFER, ubo[i]);
        glBufferData(GL_UNIFORM_BUFFER, 256, NULL, GL_STATIC_DRAW);
        glBufferSubData(GL_UNIFORM_BUFFER, 0, 16, uc[i]);
        glBindBufferBase(GL_UNIFORM_BUFFER, (GLuint)i, ubo[i]);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo[i]);
        glBufferData(GL_SHADER_STORAGE_BUFFER, 256, NULL, GL_STATIC_DRAW);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 16, sc[i]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, (GLuint)i, ssbo[i]);
    }
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glClearColor(0, 0, 0, 0);
    glUseProgram(prog);
    glEnable(GL_SCISSOR_TEST);
    // thirds of one open pass: both blocks at 0, U at 1, then S at 1 too
    glScissor(0, 0, W / 4, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    MGLsetCurrentContext(a);
    glUniformBlockBinding(prog, glGetUniformBlockIndex(prog, "U"), 1);
    glFinish();
    MGLsetCurrentContext(b);
    glUseProgram(prog);
    glScissor(W / 4, 0, W / 4, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    MGLsetCurrentContext(a);
    glShaderStorageBlockBinding(prog, glGetProgramResourceIndex(prog, GL_SHADER_STORAGE_BLOCK, "S"), 1);
    glFinish();
    MGLsetCurrentContext(b);
    glUseProgram(prog);
    glScissor(W / 2, 0, W / 4, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_SCISSOR_TEST);

    unsigned char *px = mgl_read_rgba8(&t);
    if (px)
    {
        mgl_pixel_at(px, &t, W / 8, H / 2, c);
        CHECK_MSG(c[0] > 250 && c[1] < 5 && c[2] < 5, "both at 0 drew %d,%d,%d, want red", c[0], c[1], c[2]);
        mgl_pixel_at(px, &t, 3 * W / 8, H / 2, c);
        CHECK_MSG(c[0] < 5 && c[1] < 5 && c[2] < 5, "U at 1 drew %d,%d,%d, want black", c[0], c[1], c[2]);
        mgl_pixel_at(px, &t, 5 * W / 8, H / 2, c);
        CHECK_MSG(c[0] < 5 && c[1] < 5 && c[2] > 250, "S at 1 drew %d,%d,%d, want blue", c[0], c[1], c[2]);
        free(px);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(2, ubo);
    glDeleteBuffers(2, ssbo);
    mgl_target_destroy(&t);
    MGLsetCurrentContext(a);
    glDeleteProgram(prog);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// A program with more plain uniforms than fit in arguments reads them through
// a table of buffer addresses. Another context sets one of them and draws,
// which consumes the uniform storage's upload; this context, with its pass
// still open, re-attaches the program (Appendix D.3.3) and draws: that draw
// reads the new value (§7.6, D.3.3), which only the table's serial can tell.
GPU_TEST(shared_contexts, a_plain_uniform_another_context_set_reaches_the_next_draw)
{
    static const char *fs_plain =
        "#version 460 core\n"
        "uniform float u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15, u16;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() {\n"
        "    float rest = u0 + u1 + u2 + u3 + u4 + u5 + u6 + u7 + u8 + u9 + u10 + u11 + u12 + u13 + u14 + u15;\n"
        "    frag = vec4(1.0 - u16, u16, rest, 1.0);\n"
        "}\n";
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    char log[1024];
    unsigned char *px, c[4];
    GLuint prog, vao, vbo;
    MGLTestTarget ta, tb;

    CHECK(b);
    if (!b) return;

    prog = mgl_build_program(VS, fs_plain, log, sizeof log);
    CHECK_MSG(prog != 0, "did not build: %s", log);
    if (!prog) { destroyGLMContext(b); MGLsetCurrentContext(a); return; }

    mgl_target_create(&ta, W, H, GL_RGBA8, 0);
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&ta);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    MGLsetCurrentContext(b);
    mgl_target_create(&tb, W, H, GL_RGBA8, 0);
    glUseProgram(prog);
    glUniform1f(glGetUniformLocation(prog, "u16"), 1.0f);
    drawQuad(&tb, prog);
    glFinish();
    centre(&tb, c);
    CHECK_MSG(c[1] > 250 && c[0] < 5, "other context drew %d,%d,%d, want green", c[0], c[1], c[2]);
    mgl_target_destroy(&tb);

    MGLsetCurrentContext(a);
    glUseProgram(prog);
    glViewport(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    px = mgl_read_rgba8(&ta);
    if (px)
    {
        mgl_pixel_at(px, &ta, W / 4, H / 2, c);
        CHECK_MSG(c[0] > 250 && c[1] < 5, "left %d,%d,%d, want red", c[0], c[1], c[2]);
        mgl_pixel_at(px, &ta, 3 * W / 4, H / 2, c);
        CHECK_MSG(c[1] > 250 && c[0] < 5, "right %d,%d,%d, want the other context's green", c[0], c[1], c[2]);
        free(px);
    }

    glUseProgram(0);
    mgl_target_destroy(&ta);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// A read into a pack buffer is left for later in the context that made it.
// When that context is destroyed and another context sharing the buffer reads
// it, the read lands there without touching the destroyed context. Run with
// MallocScribble=1 to make a use of the freed context crash.
GPU_TEST(shared_contexts, a_pack_read_left_by_a_destroyed_context_still_lands)
{
    GLMContext h = MGLgetCurrentContext(), a = newContext(NULL), b;
    MGLTestTarget t;
    GLuint buf, w0 = 0, w1 = 0;
    unsigned char got[4] = { 0, 0, 0, 0 };

    CHECK(a);
    if (!a) return;

    MGLsetCurrentContext(a);
    mgl_target_create(&t, W, H, GL_RGBA8, 0);
    mgl_target_bind(&t);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);

    glGenBuffers(1, &buf);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, buf);
    glBufferData(GL_PIXEL_PACK_BUFFER, 16, NULL, GL_STREAM_READ);

    MGLget(NULL, MGL_STAT_GPU_WAITS, &w0);
    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, (void *)0);
    MGLget(NULL, MGL_STAT_GPU_WAITS, &w1);
    CHECK_MSG(w1 - w0 == 0, "the read waited %u times, want 0 (left for later)", w1 - w0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    mgl_target_destroy(&t);

    b = newContext(a);
    CHECK(b);
    destroyGLMContext(a);
    if (!b)
    {
        MGLsetCurrentContext(h);
        return;
    }

    MGLsetCurrentContext(b);
    glBindBuffer(GL_COPY_READ_BUFFER, buf);
    glGetBufferSubData(GL_COPY_READ_BUFFER, 0, sizeof got, got);
    CHECK_MSG(got[0] < 5 && got[1] > 250 && got[2] < 5 && got[3] > 250, "read %d,%d,%d,%d, want green",
              got[0], got[1], got[2], got[3]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteBuffers(1, &buf);

    MGLsetCurrentContext(h);
    destroyGLMContext(b);
    MGLsetCurrentContext(h);
}

// GL 4.6 §5.3: an object another context of the share group changed is seen
// here once this context binds it again, even when it is the object already
// bound. Each quarter of the target is one draw. A texture respecified (a new
// image) and given a new parameter (swizzle) in the other context, with this
// context's pass still open, then rebound through glBindTexture and
// glBindTextureUnit; then, after a finish, given new texels and rebound
// through glBindTextures.
GPU_TEST(shared_contexts, a_texture_another_context_changed_is_seen_when_bound_again_here)
{
    static const GLubyte red[4] = { 255, 0, 0, 255 }, green[16] = { 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255, 0, 255 };
    static const GLubyte blue[4] = { 0, 0, 255, 255 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint tex, prog, vao, vbo;
    MGLTestTarget t;
    char log[1024];
    unsigned char c[4][4];

    CHECK(b != NULL);
    if (!b) return;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, red);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    prog = mgl_build_program(VS, FS_TEX, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    glFinish();

    MGLsetCurrentContext(b);
    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) { MGLsetCurrentContext(a); destroyGLMContext(b); SKIP("no target"); }
    vao = mgl_fullscreen_quad(&vbo);
    mgl_target_bind(&t);
    glUseProgram(prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, W / 4, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // a new, larger image: the draw above keeps the old one
    MGLsetCurrentContext(a);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, green);
    glFinish();
    MGLsetCurrentContext(b);
    glBindTexture(GL_TEXTURE_2D, tex);
    glScissor(W / 4, 0, W / 4, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // a parameter: green read as magenta
    MGLsetCurrentContext(a);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, GL_GREEN);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_G, GL_ZERO);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_B, GL_GREEN);
    glFinish();
    MGLsetCurrentContext(b);
    glBindTextureUnit(0, tex);
    glScissor(W / 2, 0, W / 4, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // new texels, once the draws reading the old ones are done
    glFinish();
    MGLsetCurrentContext(a);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R, GL_RED);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_G, GL_GREEN);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_B, GL_BLUE);
    for (int i = 0; i < 4; i++)
        glTexSubImage2D(GL_TEXTURE_2D, 0, i & 1, i >> 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, blue);
    glFinish();
    MGLsetCurrentContext(b);
    glBindTextures(0, 1, &tex);
    glScissor(3 * W / 4, 0, W / 4, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_SCISSOR_TEST);

    unsigned char *px = mgl_read_rgba8(&t);
    for (int i = 0; i < 4; i++)
        if (px)
            mgl_pixel_at(px, &t, i * W / 4 + W / 8, H / 2, c[i]);
    free(px);
    CHECK_MSG(c[0][0] > 250 && c[0][1] < 5, "first drew %d,%d,%d, want red", c[0][0], c[0][1], c[0][2]);
    CHECK_MSG(c[1][1] > 250 && c[1][0] < 5, "after a new image drew %d,%d,%d, want green", c[1][0], c[1][1], c[1][2]);
    CHECK_MSG(c[2][0] > 250 && c[2][1] < 5 && c[2][2] > 250, "after a new swizzle drew %d,%d,%d, want magenta", c[2][0], c[2][1], c[2][2]);
    CHECK_MSG(c[3][2] > 250 && c[3][0] < 5 && c[3][1] < 5, "after new texels drew %d,%d,%d, want blue", c[3][0], c[3][1], c[3][2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    mgl_target_destroy(&t);
    MGLsetCurrentContext(a);
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// GL 4.6 §5.3: a buffer whose storage another context replaced (glBufferData,
// a whole rewrite) is read from the new storage once this context binds it
// again, the same buffer as before: a vertex buffer through glBindBuffer and
// glVertexAttribPointer, then glBindVertexBuffer, and a uniform buffer
// through glBindBufferBase and glBindBufferRange.
GPU_TEST(shared_contexts, a_buffer_another_context_replaced_is_read_from_the_new_storage_when_bound_again_here)
{
    static const char *vs_off =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "layout(location = 1) in vec4 col;\n"
        "layout(std140, binding = 0) uniform B { vec4 tint; };\n"
        "out vec4 c;\n"
        "void main() { c = col * tint; gl_Position = vec4(pos, 0.0, 1.0); }\n";
    static const char *fs_col =
        "#version 460 core\n"
        "in vec4 c;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = c; }\n";
    static const float quad[12] = { -1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, 1 };
    static const float white[4] = { 1, 1, 1, 1 };
    float cols[4][24];
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint prog, vao, pos, col, ubo;
    MGLTestTarget t;
    char log[1024];
    unsigned char c[4][4];

    CHECK(b != NULL);
    if (!b) return;

    // red, green, blue, then yellow, a colour for every vertex
    for (int k = 0; k < 4; k++)
        for (int v = 0; v < 6; v++)
        {
            cols[k][v * 4 + 0] = k == 0 || k == 3;
            cols[k][v * 4 + 1] = k == 1 || k == 3;
            cols[k][v * 4 + 2] = k == 2;
            cols[k][v * 4 + 3] = 1;
        }

    glGenBuffers(1, &col);
    glBindBuffer(GL_ARRAY_BUFFER, col);
    glBufferData(GL_ARRAY_BUFFER, sizeof cols[0], cols[0], GL_STATIC_DRAW);
    glGenBuffers(1, &ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, sizeof white, white, GL_STATIC_DRAW);
    prog = mgl_build_program(vs_off, fs_col, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    glFinish();

    MGLsetCurrentContext(b);
    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0)) { MGLsetCurrentContext(a); destroyGLMContext(b); SKIP("no target"); }
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &pos);
    glBindBuffer(GL_ARRAY_BUFFER, pos);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, col);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(1);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
    mgl_target_bind(&t);
    glUseProgram(prog);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, W / 4, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // new storage for the colours: rebound through glBindBuffer and the pointer
    MGLsetCurrentContext(a);
    glBindBuffer(GL_ARRAY_BUFFER, col);
    glBufferData(GL_ARRAY_BUFFER, sizeof cols[1], cols[1], GL_STATIC_DRAW);
    glFinish();
    MGLsetCurrentContext(b);
    glBindBuffer(GL_ARRAY_BUFFER, col);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 0, 0);
    glScissor(W / 4, 0, W / 4, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // again, rebound through glBindVertexBuffer
    MGLsetCurrentContext(a);
    glBufferData(GL_ARRAY_BUFFER, sizeof cols[2], cols[2], GL_STATIC_DRAW);
    glFinish();
    MGLsetCurrentContext(b);
    glBindVertexBuffer(1, col, 0, 16);
    glScissor(W / 2, 0, W / 4, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    // yellow colours, and a uniform buffer whose new storage halves green
    MGLsetCurrentContext(a);
    glBufferData(GL_ARRAY_BUFFER, sizeof cols[3], cols[3], GL_STATIC_DRAW);
    {
        static const float half[4] = { 1, 0.5f, 1, 1 };
        glBindBuffer(GL_UNIFORM_BUFFER, ubo);
        glBufferData(GL_UNIFORM_BUFFER, sizeof half, half, GL_STATIC_DRAW);
    }
    glFinish();
    MGLsetCurrentContext(b);
    glBindVertexBuffer(1, col, 0, 16);
    glBindBufferRange(GL_UNIFORM_BUFFER, 0, ubo, 0, 16);
    glScissor(3 * W / 4, 0, W / 4, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_SCISSOR_TEST);

    unsigned char *px = mgl_read_rgba8(&t);
    for (int i = 0; i < 4; i++)
        if (px)
            mgl_pixel_at(px, &t, i * W / 4 + W / 8, H / 2, c[i]);
    free(px);
    CHECK_MSG(c[0][0] > 250 && c[0][1] < 5, "first drew %d,%d,%d, want red", c[0][0], c[0][1], c[0][2]);
    CHECK_MSG(c[1][1] > 250 && c[1][0] < 5, "after glBindBuffer drew %d,%d,%d, want green", c[1][0], c[1][1], c[1][2]);
    CHECK_MSG(c[2][2] > 250 && c[2][1] < 5, "after glBindVertexBuffer drew %d,%d,%d, want blue", c[2][0], c[2][1], c[2][2]);
    CHECK_MSG(c[3][0] > 250 && c[3][1] > 120 && c[3][1] < 135 && c[3][2] < 5,
              "after glBindBufferRange drew %d,%d,%d, want yellow with half its green", c[3][0], c[3][1], c[3][2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &pos);
    mgl_target_destroy(&t);
    MGLsetCurrentContext(a);
    glDeleteBuffers(1, &col);
    glDeleteBuffers(1, &ubo);
    glDeleteProgram(prog);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

typedef struct
{
    GLMContext ctx;
    GLuint prog;
    unsigned char px[4];
    volatile int done;
} SampleRateDraw;

// draws prog once per sample into a 4x target and resolves the centre
static void *sampleRateDraw(void *arg)
{
    SampleRateDraw *d = (SampleRateDraw *)arg;
    static const GLfloat quad[12] = { -1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1 };
    GLuint ms, fbo, vao, vbo;
    MGLTestTarget t;
    unsigned char *px;

    MGLsetCurrentContext(d->ctx);
    memset(d->px, 0, 4);
    if (mgl_target_create(&t, W, H, GL_RGBA8, 0))
    {
        glGenTextures(1, &ms);
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, ms);
        glTexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, W, H, GL_TRUE);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, ms, 0);
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, 0);
        glEnableVertexAttribArray(0);
        glViewport(0, 0, W, H);
        glEnable(GL_SAMPLE_SHADING);
        glMinSampleShading(1.0f);
        glUseProgram(d->prog);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glDisable(GL_SAMPLE_SHADING);

        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, t.fbo);
        glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        px = mgl_read_rgba8(&t);
        if (px)
            mgl_pixel_at(px, &t, W / 2, H / 2, d->px);
        free(px);

        glUseProgram(0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &ms);
        glDeleteVertexArrays(1, &vao);
        glDeleteBuffers(1, &vbo);
        mgl_target_destroy(&t);
    }
    glFinish();
    MGLsetCurrentContext(NULL);
    __atomic_store_n(&d->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

// The per-sample fragment stage is built by the first draw that shades per
// sample. That build must leave the program as other contexts see it alone:
// while one context's draw builds it, another keeps finding the fragment
// stage's uniform, and the value set on it reaches the draw.
GPU_TEST(shared_contexts, a_per_sample_build_in_one_context_leaves_the_program_alone_for_another)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    int lost = 0, probes = 0, wrong = 0;

    CHECK(b != NULL);
    if (!b) return;

    for (int i = 0; i < 12; i++)
    {
        char fs[512], log[1024];
        SampleRateDraw d;
        pthread_t th;

        // a stage of its own each time, so the build has to translate it
        snprintf(fs, sizeof fs,
                 "#version 460 core\n"
                 "uniform vec4 c;\n"
                 "uniform float k%d;\n"
                 "layout(location = 0) out vec4 frag;\n"
                 "void main() { frag = c + vec4(k%d * 0.0); }\n", i, i);
        memset(&d, 0, sizeof d);
        d.ctx = b;
        d.prog = mgl_build_program(VS, fs, log, sizeof log);
        CHECK_MSG(d.prog, "%s", log);
        if (!d.prog) break;
        glProgramUniform4f(d.prog, glGetUniformLocation(d.prog, "c"), 0, 1, 0, 1);
        glFinish();

        pthread_create(&th, NULL, sampleRateDraw, &d);
        while (!__atomic_load_n(&d.done, __ATOMIC_ACQUIRE))
        {
            lost += glGetUniformLocation(d.prog, "c") < 0;
            probes++;
        }
        pthread_join(th, NULL);

        wrong += !(d.px[1] > 250 && d.px[0] < 5);
        glDeleteProgram(d.prog);
    }

    CHECK_MSG(lost == 0, "the uniform went missing %d times in %d looks", lost, probes);
    CHECK_MSG(wrong == 0, "%d of 12 per-sample draws did not draw the uniform's green", wrong);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// Which stages of a program take their page-checked function is each
// context's own: it follows that context's image units, and the program
// is shared. One program, drawn in turn by two contexts of a share group:
// in B a texture is bound (the plain function: the load reads the store
// back, yellow), in A its image unit is empty (the checked one: the store is
// dropped and the load reads zero, green). Each draw must take its own
// context's choice, round after round. B draws first, so a choice kept with
// the program (shared, like the per-link fenced mask) instead of with the
// context would hand A the plain function: the empty unit's stand-in then
// takes the store and A reads it back, yellow.
GPU_TEST(shared_contexts, one_program_takes_page_checks_in_one_context_and_not_in_another)
{
    static const char *fs =
        "#version 460 core\n"
        "layout(rgba8, binding = 1) uniform image2D a;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() {\n"
        "    imageStore(a, ivec2(0), vec4(1.0, 0.0, 0.0, 1.0));\n"
        "    vec4 l = imageLoad(a, ivec2(0));\n"
        "    frag = vec4(l.r == 0.0 ? 0.0 : 1.0, 1.0, 0.0, 1.0);\n"
        "}\n";
    GLMContext ctx[2];
    MGLTestTarget t[2];
    GLuint vao[2], vbo[2], tex = 0, prog;
    char log[2048] = "";

    ctx[0] = MGLgetCurrentContext();
    ctx[1] = newContext(ctx[0]);
    CHECK(ctx[1] != NULL);
    if (!ctx[1]) return;

    prog = mgl_build_program(VS, fs, log, sizeof log);
    CHECK_MSG(prog != 0, "program did not build: %s", log);
    if (!prog) { destroyGLMContext(ctx[1]); MGLsetCurrentContext(ctx[0]); return; }

    for (int c = 0; c < 2; c++)
    {
        MGLsetCurrentContext(ctx[c]);
        mgl_target_create(&t[c], W, H, GL_RGBA8, 0);
        vao[c] = mgl_fullscreen_quad(&vbo[c]);
        if (c == 1)
        {
            glGenTextures(1, &tex);
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 4, 4);
            glBindImageTexture(1, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
        }
    }

    for (int round = 0; round < 3; round++)
        for (int c = 1; c >= 0; c--)
        {
            unsigned char px[4];

            MGLsetCurrentContext(ctx[c]);
            mgl_target_bind(&t[c]);
            glBindVertexArray(vao[c]);
            glUseProgram(prog);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            glFinish();
            centre(&t[c], px);
            // A (empty unit): green; B (texture bound): yellow
            CHECK_MSG(px[1] > 200 && (c ? px[0] > 200 : px[0] < 50),
                      "round %d, context %c: %d,%d,%d - want %s", round, c ? 'B' : 'A',
                      px[0], px[1], px[2], c ? "yellow" : "green");
        }

    for (int c = 1; c >= 0; c--)
    {
        MGLsetCurrentContext(ctx[c]);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glUseProgram(0);
        glDeleteVertexArrays(1, &vao[c]);
        glDeleteBuffers(1, &vbo[c]);
        mgl_target_destroy(&t[c]);
    }
    glDeleteTextures(1, &tex);
    glDeleteProgram(prog);
    destroyGLMContext(ctx[1]);
    MGLsetCurrentContext(ctx[0]);
}

// The alpha test needs a compatibility context, which a core-only build
// (make MGL_NO_COMPAT=1) cannot make.
#ifndef MGL_NO_COMPAT_PROFILE
// a compatibility context sharing with `share`, for the alpha test
static GLMContext newCompatContext(GLMContext share)
{
    GLMContext was = MGLgetCurrentContext();
    GLMContext c = createGLMContextProfile(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, GL_DEPTH_COMPONENT, GL_FLOAT,
                                           GL_STENCIL_INDEX8, GL_UNSIGNED_BYTE, share,
                                           GL_CONTEXT_COMPATIBILITY_PROFILE_BIT);

    if (c)
    {
        MGLsetCurrentContext(c);
        CppCreateMGLRendererHeadless(c);
    }

    MGLsetCurrentContext(was);
    return c;
}

extern void glAlphaFunc(GLenum func, GLfloat ref);

// draws prog over blue with the alpha test (GREATER 0.5, alpha 1) on or off
// and returns the centre colour
static void alphaDraw(GLuint prog, bool on, unsigned char out[4])
{
    MGLTestTarget t;

    memset(out, 0, 4);
    if (!mgl_target_create(&t, W, H, GL_RGBA8, 0))
        return;
    mgl_target_bind(&t);
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glAlphaFunc(GL_GREATER, 0.5f);
    if (on)
        glEnable(0x0BC0);
    else
        glDisable(0x0BC0);
    drawQuad(&t, prog);
    glDisable(0x0BC0);
    centre(&t, out);
    glUseProgram(0);
    mgl_target_destroy(&t);
}

// A program's coverage variant is compiled once per context and hangs on the
// plain fragment function it was made from (functionFor:macros:): a relink to
// the same source gets the same plain function back, and with it the variant,
// so nothing is compiled again; it goes when the plain function does, here
// when the program is deleted and the context that drew it goes away.
GPU_TEST(shared_contexts, a_coverage_variant_lives_as_long_as_its_plain_function)
{
    static const char *FS =
        "#version 460 core\n"
        "out vec4 variantLifetime;\n"
        "void main() { variantLifetime = vec4(1.0, 0.0, 0.0, 1.0); }\n";
    GLMContext main_ctx = MGLgetCurrentContext();
    GLMContext c = newCompatContext(NULL);
    GLuint live0 = 0, live = 0, made0 = 0, made = 0;
    GLint ok = GL_FALSE;
    unsigned char px[4];

    CHECK(c != NULL);
    if (!c)
        return;
    MGLsetCurrentContext(c);
    MGLget(NULL, MGL_STAT_FN_VARIANTS_LIVE, &live0);
    MGLget(NULL, MGL_STAT_FN_VARIANT_COMPILES, &made0);

    GLuint vs = glCreateShader(GL_VERTEX_SHADER), fs = glCreateShader(GL_FRAGMENT_SHADER);
    GLuint prog = glCreateProgram();

    glShaderSource(vs, 1, &VS, NULL);
    glCompileShader(vs);
    glShaderSource(fs, 1, &FS, NULL);
    glCompileShader(fs);
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_TRUE);

    alphaDraw(prog, true, px);
    CHECK_MSG(px[0] > 250 && px[2] < 5, "alpha-tested draw: %d,%d,%d", px[0], px[1], px[2]);
    MGLget(NULL, MGL_STAT_FN_VARIANTS_LIVE, &live);
    MGLget(NULL, MGL_STAT_FN_VARIANT_COMPILES, &made);
    CHECK_EQ_UINT(made - made0, 1);
    CHECK_EQ_UINT(live - live0, 1);

    // the same source again: the same plain function, the same variant
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_TRUE);
    alphaDraw(prog, true, px);
    CHECK_MSG(px[0] > 250 && px[2] < 5, "after the relink: %d,%d,%d", px[0], px[1], px[2]);
    MGLget(NULL, MGL_STAT_FN_VARIANTS_LIVE, &live);
    MGLget(NULL, MGL_STAT_FN_VARIANT_COMPILES, &made);
    CHECK_EQ_UINT(made - made0, 1);
    CHECK_EQ_UINT(live - live0, 1);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    MGLsetCurrentContext(main_ctx);
    destroyGLMContext(c);
    MGLsetCurrentContext(main_ctx);
    // the last reference may be dropped just after, by the context's
    // command buffers completing on Metal's thread: allowed 2 s
    for (int i = 0; i < 200; i++)
    {
        MGLget(NULL, MGL_STAT_FN_VARIANTS_LIVE, &live);
        if (live == live0)
            break;
        usleep(10000);
    }
    CHECK_EQ_UINT(live - live0, 0);
}

typedef struct {
    GLMContext ctx;
    GLuint prog;
    bool fail;
    volatile int started, done;
} VariantDraw;

// draws prog plainly, then with the alpha test, whose variant takes long
// to compile (with fail, it fails at once: MGL_TEST_FAIL_FN_VARIANTS does not
// compile)
static void *variantDraw(void *arg)
{
    VariantDraw *d = (VariantDraw *)arg;
    unsigned char c[4];

    MGLsetCurrentContext(d->ctx);
    alphaDraw(d->prog, false, c);
    MGLset(d->ctx, MGL_TEST_FAIL_FN_VARIANTS, d->fail);
    __atomic_store_n(&d->started, 1, __ATOMIC_RELEASE);
    alphaDraw(d->prog, true, c);
    MGLset(d->ctx, MGL_TEST_FAIL_FN_VARIANTS, 0);
    glFinish();
    MGLsetCurrentContext(NULL);
    __atomic_store_n(&d->done, 1, __ATOMIC_RELEASE);
    return NULL;
}

// a long fragment shader, new each call so no cache has it: green
static char *slowGreen(unsigned salt)
{
    char *slow = malloc(100000);
    unsigned seed = ((unsigned)time(NULL) * 2654435761u ^ (unsigned)clock()) + salt * 7919u;
    int n;

    if (!slow)
        return NULL;
    n = snprintf(slow, 100000, "#version 460 core\nout vec4 o;\n");
    for (int f = 0; f < 60; f++)
        n += snprintf(slow + n, 100000 - n,
                      "float f%d(float x) { for (int i = 0; i < 16; i++) { x = fract(sin(x * %u.0 + float(i)) * "
                      "43758.5453 + %d.0); x += cos(x * 1.%u); } return x; }\n",
                      f, (seed + f * 977u) % 100000u, f, (seed >> 3) % 1000u + f);
    n += snprintf(slow + n, 100000 - n, "void main() { float s = gl_FragCoord.x;\n");
    for (int f = 0; f < 60; f++)
        n += snprintf(slow + n, 100000 - n, " s += f%d(s);\n", f);
    snprintf(slow + n, 100000 - n, " o = vec4(0.0, 1.0, step(1e30, s), 1.0); }\n");
    return slow;
}

// The alpha test's variant of a program's fragment stage hangs on the plain
// function it was compiled from, per context (functionFor:macros:). One
// context compiling it while another relinks the program must leave the new
// link as if the compile had not happened: neither the old link's variant
// (every alpha-tested draw after would run the old shader) nor, when the old
// one failed, its failure (every alpha-tested draw after would be left out).
// The old shader is long and its source new each run, so no cache has it and
// its variant compiles while the relink runs (about 1 s here, against tens of
// milliseconds for the relink); a run where that did not happen is a skip.
// The failing round cannot race (the test switch fails without compiling) and
// checks only that a failure stays with the old function.
GPU_TEST(shared_contexts, a_relink_during_another_contexts_variant_compile_keeps_the_new_shader)
{
    static const char *FS_RED =
        "#version 460 core\n"
        "out vec4 o;\n"
        "void main() { o = vec4(1.0, 0.0, 0.0, 1.0); }\n";
    GLMContext main_ctx = MGLgetCurrentContext();
    GLMContext a = newCompatContext(main_ctx), b = newCompatContext(main_ctx);
    int unraced = 0;

    CHECK(a != NULL && b != NULL);
    if (!a || !b)
        return;

    for (int round = 0; round < 2; round++)
    {
        const char *what = round ? "after a failed old variant" : "after a compiled old variant";
        char *slow = slowGreen(round);
        const char *src = slow;
        GLuint vs, fs;
        GLint ok = GL_FALSE;
        VariantDraw d;
        pthread_t th;
        bool raced;
        unsigned char c[4];

        CHECK(slow != NULL);
        if (!slow)
            break;

        MGLsetCurrentContext(a);
        vs = glCreateShader(GL_VERTEX_SHADER);
        fs = glCreateShader(GL_FRAGMENT_SHADER);
        glShaderSource(vs, 1, &VS, NULL);
        glCompileShader(vs);
        glShaderSource(fs, 1, &src, NULL);
        glCompileShader(fs);
        memset(&d, 0, sizeof d);
        d.prog = glCreateProgram();
        glAttachShader(d.prog, vs);
        glAttachShader(d.prog, fs);
        glLinkProgram(d.prog);
        glGetProgramiv(d.prog, GL_LINK_STATUS, &ok);
        CHECK_EQ_INT(ok, GL_TRUE);
        glFinish();

        d.ctx = b;
        d.fail = round == 1;
        pthread_create(&th, NULL, variantDraw, &d);
        while (!__atomic_load_n(&d.started, __ATOMIC_ACQUIRE))
            usleep(100);
        usleep(10000);

        // the relink, and a plain draw that makes the new link's functions
        glShaderSource(fs, 1, &FS_RED, NULL);
        glCompileShader(fs);
        glLinkProgram(d.prog);
        glGetProgramiv(d.prog, GL_LINK_STATUS, &ok);
        CHECK_EQ_INT(ok, GL_TRUE);
        alphaDraw(d.prog, false, c);
        raced = !__atomic_load_n(&d.done, __ATOMIC_ACQUIRE);
        pthread_join(th, NULL);

        unraced += !raced && round == 0;
        CHECK_MSG(c[0] > 250 && c[1] < 5, "%s: plain draw after the relink: %d,%d,%d", what, c[0], c[1], c[2]);
        alphaDraw(d.prog, true, c);
        CHECK_MSG(c[0] > 250 && c[1] < 5, "%s: alpha-tested draw after the relink: %d,%d,%d, want red",
                  what, c[0], c[1], c[2]);
        MGLsetCurrentContext(b);
        alphaDraw(d.prog, true, c);
        CHECK_MSG(c[0] > 250 && c[1] < 5, "%s: in the other context: %d,%d,%d, want red", what, c[0], c[1], c[2]);
        MGLsetCurrentContext(a);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

        glDeleteProgram(d.prog);
        glDeleteShader(vs);
        glDeleteShader(fs);
        free(slow);
    }

    destroyGLMContext(b);
    MGLsetCurrentContext(main_ctx);
    destroyGLMContext(a);
    MGLsetCurrentContext(main_ctx);
    // the draws were still checked, but what they guard was not reached
    if (unraced)
        SKIP("a variant compile ended before the relink in another context");
}
#endif /* MGL_NO_COMPAT_PROFILE */

typedef struct {
    GLMContext ctx;
    GLuint buf;
    volatile int *go;
    unsigned char got[4];
} PackReader;

static void *readPackBuffer(void *arg)
{
    PackReader *r = (PackReader *)arg;

    MGLsetCurrentContext(r->ctx);
    while (!__atomic_load_n(r->go, __ATOMIC_ACQUIRE))
        ;
    glBindBuffer(GL_COPY_READ_BUFFER, r->buf);
    glGetBufferSubData(GL_COPY_READ_BUFFER, 0, sizeof r->got, r->got);
    glFinish();
    MGLsetCurrentContext(NULL);
    return NULL;
}

// A read into a pack buffer left for later while its context was alone, then
// read back by that context and by one that joined since, on two threads at
// once (GL allows it: neither changes the buffer). The read lands once, not
// once per context: two landings released the same handle twice, and each
// context reads the landed bytes, not the buffer from before they landed.
// Run under Guard Malloc, so a second use of a freed record faults; the 40
// contexts made and destroyed also catch a renderer outliving its context.
GPU_TEST(shared_contexts, a_pack_read_two_contexts_read_back_at_once_lands_once)
{
    static const char *const guard[] = { "DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib", NULL };
    GLMContext h = MGLgetCurrentContext();
    int wrong = 0, wrong_b = 0;

    if (!mgl_run_in_child("shared_contexts.a_pack_read_two_contexts_read_back_at_once_lands_once", guard))
        return;

    for (int i = 0; i < 40; i++)
    {
        GLMContext a = newContext(NULL), b;
        volatile int go = 0;
        PackReader ra, rb;
        MGLTestTarget t;
        pthread_t th;
        GLuint buf;

        CHECK(a);
        if (!a) break;

        MGLsetCurrentContext(a);
        mgl_target_create(&t, W, H, GL_RGBA8, 0);
        mgl_target_bind(&t);
        glClearColor(0, 1, 0, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glGenBuffers(1, &buf);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, buf);
        glBufferData(GL_PIXEL_PACK_BUFFER, 16, NULL, GL_STREAM_READ);
        glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, (void *)0);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        glFlush();

        b = newContext(a);
        CHECK(b);
        if (!b) { mgl_target_destroy(&t); MGLsetCurrentContext(h); destroyGLMContext(a); break; }

        memset(&ra, 0, sizeof ra);
        memset(&rb, 0, sizeof rb);
        ra.ctx = a; rb.ctx = b;
        ra.buf = rb.buf = buf;
        ra.go = rb.go = &go;

        MGLsetCurrentContext(NULL);
        pthread_create(&th, NULL, readPackBuffer, &rb);
        __atomic_store_n(&go, 1, __ATOMIC_RELEASE);
        readPackBuffer(&ra);
        pthread_join(th, NULL);

        wrong += !(ra.got[1] > 250 && ra.got[0] < 5);
        wrong_b += !(rb.got[1] > 250 && rb.got[0] < 5);
        MGLsetCurrentContext(a);
        CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
        glDeleteBuffers(1, &buf);
        mgl_target_destroy(&t);
        MGLsetCurrentContext(h);
        destroyGLMContext(b);
        destroyGLMContext(a);
        MGLsetCurrentContext(h);
    }

    CHECK_MSG(wrong == 0, "the context that made the read read it back wrong %d times of 40", wrong);
    CHECK_MSG(wrong_b == 0, "the context that joined read it back wrong %d times of 40", wrong_b);
}

static double msSince(const struct timespec *t0)
{
    struct timespec t1;

    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (t1.tv_sec - t0->tv_sec) * 1e3 + (t1.tv_nsec - t0->tv_nsec) / 1e6;
}

typedef struct {
    GLMContext ctx;
    GLuint buf;
    volatile int started, done;
    double longest;
} Looker;

static void *lookUpBuffers(void *arg)
{
    Looker *l = (Looker *)arg;

    MGLsetCurrentContext(l->ctx);
    while (!__atomic_load_n(&l->done, __ATOMIC_ACQUIRE))
    {
        struct timespec t0;
        double ms;

        clock_gettime(CLOCK_MONOTONIC, &t0);
        glIsBuffer(l->buf);
        ms = msSince(&t0);
        if (ms > l->longest)
            l->longest = ms;
        __atomic_add_fetch(&l->started, 1, __ATOMIC_RELEASE);
    }
    MGLsetCurrentContext(NULL);
    return NULL;
}

// Landing a pack read left for later waits for the GPU; another context's
// object lookups, which take the share group's lock, must not wait with it.
// A busy machine can stall the looking thread mid-lookup, which looks the
// same, so the landing is tried up to 3 times and fails only if all 3 miss.
GPU_TEST(shared_contexts, landing_a_deferred_pack_read_does_not_hold_up_another_context)
{
    GLMContext h = MGLgetCurrentContext(), a = newContext(NULL);
    MGLTestTarget t;
    GLuint buf, slow;
    char log[1024];
    double land = 0, longest = 0;
    int tries = 0, ok = 0, too_short = 0;

    CHECK(a);
    if (!a) return;
    MGLsetCurrentContext(a);
    slow = mgl_build_program(VS, FS_SLOW_GREEN, log, sizeof log);
    CHECK_MSG(slow, "%s", log);
    mgl_target_create(&t, 512, 512, GL_RGBA8, 0);

    for (int attempt = 0; attempt < 3 && !ok && !too_short; attempt++)
    {
        GLMContext b;
        Looker l;
        pthread_t th;
        struct timespec t0;
        unsigned char got[4] = { 0 };

        // a new buffer each time: one bound to another target is never
        // read into later again
        glGenBuffers(1, &buf);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, buf);
        glBufferData(GL_PIXEL_PACK_BUFFER, 16, NULL, GL_STREAM_READ);

        // alone in its group, so the read is left for later, behind slow work;
        // blended, so hidden-surface removal cannot drop all but the top layer
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
        for (int i = 0; i < 4; i++)
            drawQuad(&t, slow);
        glDisable(GL_BLEND);
        glReadPixels(256, 256, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, (void *)0);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);

        b = newContext(a);
        CHECK(b);
        if (!b)
        {
            glDeleteBuffers(1, &buf);
            break;
        }
        memset(&l, 0, sizeof l);
        l.ctx = b;
        l.buf = buf;
        pthread_create(&th, NULL, lookUpBuffers, &l);
        while (__atomic_load_n(&l.started, __ATOMIC_ACQUIRE) < 10)
            ;

        clock_gettime(CLOCK_MONOTONIC, &t0);
        glBindBuffer(GL_COPY_READ_BUFFER, buf);
        glGetBufferSubData(GL_COPY_READ_BUFFER, 0, sizeof got, got);
        land = msSince(&t0);

        __atomic_store_n(&l.done, 1, __ATOMIC_RELEASE);
        pthread_join(th, NULL);
        longest = l.longest;
        tries++;

        // the next try's read is left for later only with this context alone
        MGLsetCurrentContext(h);
        destroyGLMContext(b);
        MGLsetCurrentContext(a);

        glDeleteBuffers(1, &buf);

        CHECK_MSG(got[1] > 250, "the read landed %d %d %d %d, want green", got[0], got[1], got[2], got[3]);
        too_short = land < 40;
        ok = !too_short && longest < land / 2;
        // a miss the next try makes up for still shows in the log, so a
        // regression that only sometimes fails leaves a trace
        if (!ok && !too_short)
            printf("    note: try %d of 3: a lookup in the other context took %.1f ms while the read landed in %.1f\n",
                   attempt + 1, longest, land);
    }
    if (too_short)
        printf("    note: the landing took only %.1f ms, too short to tell\n", land);
    else if (tries)
        CHECK_MSG(ok, "%d of %d tries: a lookup in the other context took %.1f ms while the read landed in %.1f (the last)",
                  tries, tries, longest, land);

    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteProgram(slow);
    mgl_target_destroy(&t);
    MGLsetCurrentContext(h);
    destroyGLMContext(a);
    MGLsetCurrentContext(h);
}

// A command buffer the renderer finds already committed (here by the
// application, through MGLgetMetalCommandBuffer) is skipped, not committed,
// so no completion handler is owed for it: destroying the context then does
// not sit out contextGone's two-second wait for one.
GPU_TEST(shared_contexts, destroying_a_context_after_a_skipped_commit_does_not_wait)
{
    GLMContext h = MGLgetCurrentContext();
    GLMContext c = newContext(NULL);
    MGLTestTarget t;
    struct timespec t0, t1;
    double ms;

    CHECK(c);
    if (!c) return;

    MGLsetCurrentContext(c);
    if (mgl_target_create(&t, W, H, GL_RGBA8, 0))
    {
        for (int i = 0; i < 3; i++)
        {
            id cb;

            mgl_target_bind(&t);
            glClearColor(0, 1, 0, 1);
            glClear(GL_COLOR_BUFFER_BIT);
            cb = (id)MGLgetMetalCommandBuffer(c);
            if (cb)
                ((void (*)(id, SEL))objc_msgSend)(cb, sel_registerName("commit"));
            MGLswapBuffers(c);
        }
        mgl_target_destroy(&t);
    }
    mgl_drain_errors();
    MGLsetCurrentContext(h);

    clock_gettime(CLOCK_MONOTONIC, &t0);
    destroyGLMContext(c);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    CHECK_MSG(ms < 1000, "destroying the context took %.0f ms", ms);
}

// Buffer textures of separate share groups are separate, though their names
// match: another group's texture of the same name, given a buffer and then
// deleted, leaves this group's texture its buffer and its RGB32 copy made
// again after a barrier
GPU_TEST(shared_contexts, a_buffer_texture_named_as_one_in_another_group_is_left_alone)
{
    static const char *fs =
        "#version 460 core\n"
        "uniform samplerBuffer colours;\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(texelFetch(colours, 0).rgb, 1.0); }\n";
    static const char *cs =
        "#version 460 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer B { float v[]; };\n"
        "void main() { v[0] = 0.0; v[1] = 1.0; v[2] = 0.0; }\n";
    static const float red[3] = { 1, 0, 0 }, blue[3] = { 0, 0, 1 };
    GLMContext a = MGLgetCurrentContext(), lone = newContext(NULL);
    MGLTestTarget t;
    char log[1024];
    GLuint prog, comp, buf, tex, *other, obuf, same = 0;
    unsigned char px[4];

    CHECK(lone);
    if (!lone) return;

    prog = mgl_build_program(VS, fs, log, sizeof log);
    CHECK_MSG(prog, "%s", log);
    comp = mgl_build_compute_program(cs, log, sizeof log);
    CHECK_MSG(comp, "%s", log);
    mgl_target_create(&t, 8, 8, GL_RGBA8, 0);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_TEXTURE_BUFFER, buf);
    glBufferData(GL_TEXTURE_BUFFER, 4096, red, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glGenTextures(1, &tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, buf);

    // the other group's texture with the same name, over a buffer of its own
    MGLsetCurrentContext(lone);
    glGenBuffers(1, &obuf);
    glBindBuffer(GL_TEXTURE_BUFFER, obuf);
    glBufferData(GL_TEXTURE_BUFFER, 4096, blue, GL_DYNAMIC_DRAW);
    other = calloc(tex, sizeof *other);
    glGenTextures((GLsizei)tex, other);
    for (GLuint i = 0; i < tex; i++)
        if (other[i] == tex)
            same = other[i];
    CHECK_MSG(same, "the other group gave no texture named %u", tex);
    if (same)
    {
        glBindTexture(GL_TEXTURE_BUFFER, same);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGB32F, obuf);
    }
    glDeleteTextures((GLsizei)tex, other);
    free(other);
    glDeleteBuffers(1, &obuf);
    MGLsetCurrentContext(a);

    drawQuad(&t, prog);
    centre(&t, px);
    CHECK_MSG(px[0] > 200 && px[1] < 50 && px[2] < 50, "first draw gave %d,%d,%d, want red", px[0], px[1], px[2]);

    glUseProgram(comp);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    drawQuad(&t, prog);
    centre(&t, px);
    CHECK_MSG(px[1] > 200 && px[0] < 50 && px[2] < 50, "after the dispatch gave %d,%d,%d, want green", px[0], px[1],
              px[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(prog);
    glDeleteProgram(comp);
    mgl_target_destroy(&t);
    destroyGLMContext(lone);
    MGLsetCurrentContext(a);
}

typedef struct {
    GLMContext ctx;
    GLuint prog, vbo;
    GLint first;            // 0 draws the left half, 6 the right
    volatile int *go;
    int wrong, draws;
} CullDraw;

// Draws half the target with a culling program, over and over, from the
// first vertex given, and counts the draws that lit the wrong half.
static void *cullDraws(void *arg)
{
    CullDraw *d = (CullDraw *)arg;
    MGLTestTarget t;
    GLuint vao;

    MGLsetCurrentContext(d->ctx);
    while (!__atomic_load_n(d->go, __ATOMIC_ACQUIRE))
        ;

    if (mgl_target_create(&t, W, H, GL_RGBA8, 0))
    {
        mgl_target_bind(&t);
        glViewport(0, 0, W, H);
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, d->vbo);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
        glEnableVertexAttribArray(0);
        glUseProgram(d->prog);
        glClearColor(0, 0, 0, 1);

        for (int i = 0; i < 16; i++)
        {
            unsigned char *px, left[4] = { 0 }, right[4] = { 0 };

            glClear(GL_COLOR_BUFFER_BIT);
            glDrawArrays(GL_TRIANGLES, d->first, 6);
            px = mgl_read_rgba8(&t);
            if (px)
            {
                mgl_pixel_at(px, &t, W / 4, H / 2, left);
                mgl_pixel_at(px, &t, 3 * W / 4, H / 2, right);
            }
            free(px);
            d->draws++;
            d->wrong += d->first == 0 ? !(left[1] > 250 && right[1] < 5) : !(right[1] > 250 && left[1] < 5);
        }

        glUseProgram(0);
        glDeleteVertexArrays(1, &vao);
        mgl_target_destroy(&t);
    }

    glFinish();
    MGLsetCurrentContext(NULL);
    return NULL;
}

// Two contexts drawing one program with cull distances at the same time, each
// from vertices of its own. MGL draws such a program with a copy of it that it
// makes at the first draw and writes per draw: both contexts making it at once
// must not free the one the other is drawing with, and one context's draw
// must not take the other's first vertex. Run under Guard Malloc, so a use of
// a freed copy faults.
GPU_TEST(shared_contexts, two_contexts_drawing_one_culling_program_at_once)
{
    static const char *const guard[] = { "DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib", NULL };
    static const GLfloat halves[24] = {
        -1, -1, 0, -1, 0, 1,   -1, -1, 0, 1, -1, 1,
         0, -1, 1, -1, 1, 1,    0, -1, 1, 1,  0, 1,
    };
    GLMContext h = MGLgetCurrentContext(), b, c;
    int wrong[2] = { 0, 0 }, draws = 0;
    GLuint vbo;

    if (!mgl_run_in_child("shared_contexts.two_contexts_drawing_one_culling_program_at_once", guard))
        return;

    b = newContext(h);
    c = newContext(h);
    CHECK(b && c);
    if (!b || !c)
        return;

    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof halves, halves, GL_STATIC_DRAW);

    for (int i = 0; i < 8; i++)
    {
        char vs[512], log[1024] = "";
        volatile int go = 0;
        CullDraw d[2];
        pthread_t th[2];

        // a program of its own each time, so its copy is made again
        snprintf(vs, sizeof vs,
                 "#version 460 core\n"
                 "layout(location = 0) in vec2 pos;\n"
                 "uniform float k%d;\n"
                 "out float gl_CullDistance[1];\n"
                 "void main() { gl_Position = vec4(pos, 0.0, 1.0); gl_CullDistance[0] = 1.0 + k%d; }\n", i, i);
        GLuint prog = mgl_build_program(vs, FS_GREEN, log, sizeof log);

        CHECK_MSG(prog, "%s", log);
        if (!prog)
            break;
        glFinish();

        for (int k = 0; k < 2; k++)
        {
            memset(&d[k], 0, sizeof d[k]);
            d[k].ctx = k ? c : b;
            d[k].prog = prog;
            d[k].vbo = vbo;
            d[k].first = k ? 6 : 0;
            d[k].go = &go;
            pthread_create(&th[k], NULL, cullDraws, &d[k]);
        }

        __atomic_store_n(&go, 1, __ATOMIC_RELEASE);
        for (int k = 0; k < 2; k++)
        {
            pthread_join(th[k], NULL);
            wrong[k] += d[k].wrong;
            draws += d[k].draws;
        }

        MGLsetCurrentContext(h);
        glDeleteProgram(prog);
    }

    CHECK_MSG(draws == 2 * 8 * 16, "%d of %d draws were made", draws, 2 * 8 * 16);
    CHECK_MSG(wrong[0] == 0 && wrong[1] == 0, "draws that lit the wrong half: %d from the left, %d from the right",
              wrong[0], wrong[1]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteBuffers(1, &vbo);
    destroyGLMContext(b);
    destroyGLMContext(c);
    MGLsetCurrentContext(h);
}

typedef struct {
    GLMContext ctx;
    GLuint prog, vbo;
    GLint first;            // 0 draws the left half, 6 the right
    int want;               // the channel the drawn half lights: 0 red, 1 green
    int rebind;             // glUseProgram again before drawing
    volatile int *go;
    MGLTestTarget t;
    GLuint vao;
    int ready, wrong, draws;
    GLenum error;
} RelinkDraw;

// One phase of draws in d's context. The program stays current after it, so a
// relink between phases finds it in use; the target and vertex array are
// made at the first phase and kept for the next.
static void *relinkDraws(void *arg)
{
    RelinkDraw *d = (RelinkDraw *)arg;

    MGLsetCurrentContext(d->ctx);
    while (!__atomic_load_n(d->go, __ATOMIC_ACQUIRE))
        ;

    if (!d->ready && mgl_target_create(&d->t, W, H, GL_RGBA8, 0))
    {
        mgl_target_bind(&d->t);
        glViewport(0, 0, W, H);
        glGenVertexArrays(1, &d->vao);
        glBindVertexArray(d->vao);
        glBindBuffer(GL_ARRAY_BUFFER, d->vbo);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
        glEnableVertexAttribArray(0);
        glUseProgram(d->prog);
        glClearColor(0, 0, 0, 1);
        d->ready = 1;
    }
    else if (d->ready && d->rebind)
        glUseProgram(d->prog);

    for (int i = 0; d->ready && i < 8; i++)
    {
        unsigned char *px, mine[4] = { 0 }, other[4] = { 0 };

        glClear(GL_COLOR_BUFFER_BIT);
        glDrawArrays(GL_TRIANGLES, d->first, 6);
        px = mgl_read_rgba8(&d->t);
        if (px)
        {
            mgl_pixel_at(px, &d->t, d->first == 0 ? W / 4 : 3 * W / 4, H / 2, mine);
            mgl_pixel_at(px, &d->t, d->first == 0 ? 3 * W / 4 : W / 4, H / 2, other);
        }
        free(px);
        d->draws++;
        d->wrong += !(mine[d->want] > 250 && mine[1 - d->want] < 5 && mine[2] < 5 && other[0] < 5 && other[1] < 5);
    }

    d->error = mgl_drain_errors();
    glFinish();
    MGLsetCurrentContext(NULL);
    return NULL;
}

// A program with cull distances in use in two contexts, each drawing it
// through a copy of its own (above), linked again from one of them between
// their draws. A link that succeeds reaches both once they bind it again; one
// refused after glslang accepted it (a feedback varying no stage writes)
// leaves both drawing with the last good link (GL 4.6 7.3). Run under Guard
// Malloc, so a use of a copy freed with an old link faults.
GPU_TEST(shared_contexts, two_contexts_drawing_one_culling_program_see_its_relinks)
{
    static const char *const guard[] = { "DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib", NULL };
    static const GLfloat halves[24] = {
        -1, -1, 0, -1, 0, 1,   -1, -1, 0, 1, -1, 1,
         0, -1, 1, -1, 1, 1,    0, -1, 1, 1,  0, 1,
    };
    static const char *vs_cull =
        "#version 460 core\n"
        "layout(location = 0) in vec2 pos;\n"
        "uniform float k;\n"
        "out float gl_CullDistance[1];\n"
        "void main() { gl_Position = vec4(pos, 0.0, 1.0); gl_CullDistance[0] = 1.0 + k; }\n";
    static const char *fs_red =
        "#version 460 core\n"
        "layout(location = 0) out vec4 frag;\n"
        "void main() { frag = vec4(1, 0, 0, 1); }\n";
    static const char *misspelt[] = { "misspelt" };
    // what each phase draws, and whether it binds the program again first: a
    // program whose last link failed cannot be bound
    static const struct { int want, rebind; const char *what; } phase[3] = {
        { 1, 0, "the first link" }, { 0, 1, "after the relink" }, { 0, 0, "after the refused relink" },
    };
    GLMContext h = MGLgetCurrentContext(), b, c;
    GLuint vbo, vs, fs_g, fs_r, prog;
    GLint ok = 0;
    RelinkDraw d[2];

    if (!mgl_run_in_child("shared_contexts.two_contexts_drawing_one_culling_program_see_its_relinks", guard))
        return;

    b = newContext(h);
    c = newContext(h);
    CHECK(b && c);
    if (!b || !c)
        return;

    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof halves, halves, GL_STATIC_DRAW);

    vs = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vs, 1, &vs_cull, NULL);
    glCompileShader(vs);
    fs_g = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fs_g, 1, &FS_GREEN, NULL);
    glCompileShader(fs_g);
    fs_r = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fs_r, 1, &fs_red, NULL);
    glCompileShader(fs_r);
    prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs_g);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);
    if (!ok)
        return;
    glFinish();

    memset(d, 0, sizeof d);
    for (int k = 0; k < 2; k++)
    {
        d[k].ctx = k ? c : b;
        d[k].prog = prog;
        d[k].vbo = vbo;
        d[k].first = k ? 6 : 0;
    }

    for (int p = 0; p < 3; p++)
    {
        volatile int go = 0;
        pthread_t th[2];

        // the relinks are made from b on this thread, with neither context
        // drawing
        if (p > 0)
        {
            MGLsetCurrentContext(b);
            if (p == 1)
            {
                glDetachShader(prog, fs_g);
                glAttachShader(prog, fs_r);
            }
            else
                glTransformFeedbackVaryings(prog, 1, misspelt, GL_INTERLEAVED_ATTRIBS);
            glLinkProgram(prog);
            glGetProgramiv(prog, GL_LINK_STATUS, &ok);
            CHECK_MSG(ok == (p == 1 ? GL_TRUE : GL_FALSE), "%s: LINK_STATUS is %d", phase[p].what, ok);
            mgl_drain_errors();
            glFinish();
            MGLsetCurrentContext(h);
        }

        for (int k = 0; k < 2; k++)
        {
            d[k].want = phase[p].want;
            d[k].rebind = phase[p].rebind;
            d[k].go = &go;
            d[k].wrong = d[k].draws = 0;
            d[k].error = GL_NO_ERROR;
            pthread_create(&th[k], NULL, relinkDraws, &d[k]);
        }

        __atomic_store_n(&go, 1, __ATOMIC_RELEASE);
        for (int k = 0; k < 2; k++)
        {
            pthread_join(th[k], NULL);
            CHECK_MSG(d[k].draws == 8 && d[k].wrong == 0, "%s: context %d made %d of 8 draws, %d of the wrong colour",
                      phase[p].what, k, d[k].draws, d[k].wrong);
            CHECK_MSG(d[k].error == GL_NO_ERROR, "%s: context %d raised 0x%x", phase[p].what, k, d[k].error);
        }
    }

    for (int k = 0; k < 2; k++)
    {
        MGLsetCurrentContext(d[k].ctx);
        glUseProgram(0);
        if (d[k].ready)
        {
            glDeleteVertexArrays(1, &d[k].vao);
            mgl_target_destroy(&d[k].t);
        }
        glFinish();
    }

    MGLsetCurrentContext(h);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs_g);
    glDeleteShader(fs_r);
    glDeleteBuffers(1, &vbo);
    destroyGLMContext(b);
    destroyGLMContext(c);
    MGLsetCurrentContext(h);
}

enum { WATCHED_NAMES = 256 };

// a program whose shaders stay attached, so it can be linked again; 0 if it
// does not link
static GLuint keptStagesProgram(const char *vs, const char *fs)
{
    const char *src[2] = { vs, fs };
    const GLenum type[2] = { GL_VERTEX_SHADER, GL_FRAGMENT_SHADER };
    GLuint p = glCreateProgram();
    GLint ok = 0;

    for (int i = 0; i < 2; i++)
    {
        GLuint sh = glCreateShader(type[i]);

        glShaderSource(sh, 1, &src[i], NULL);
        glCompileShader(sh);
        glAttachShader(p, sh);
        glDeleteShader(sh);
    }
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok)
    {
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

typedef struct {
    GLMContext ctx;
    const GLboolean *was;   // the names that were programs or shaders before
    volatile int started, done;
    int seen;               // lookups that found a program or shader under another name
} NameWatch;

static void *watchNames(void *arg)
{
    NameWatch *w = (NameWatch *)arg;

    MGLsetCurrentContext(w->ctx);
    while (!__atomic_load_n(&w->done, __ATOMIC_ACQUIRE))
    {
        for (GLuint n = 1; n < WATCHED_NAMES; n++)
            if (!w->was[n] && (glIsProgram(n) || glIsShader(n)))
                w->seen++;
        __atomic_add_fetch(&w->started, 1, __ATOMIC_RELEASE);
    }
    MGLsetCurrentContext(NULL);
    return NULL;
}

// A program in use links again on a copy of itself, which keeps the old
// executable should the link fail. That copy is MGL's own: another context of
// the share group, looking up names while the link runs, finds no program or
// shader the application never made.
GPU_TEST(shared_contexts, a_relink_in_use_shows_another_context_no_new_name)
{
    static GLboolean was[WATCHED_NAMES];
    GLMContext h = MGLgetCurrentContext(), b = newContext(h);
    GLuint prog = keptStagesProgram(VS, FS_GREEN);
    NameWatch w;
    pthread_t th;

    CHECK(b != NULL);
    CHECK(prog != 0);
    if (!b || !prog)
        return;

    glUseProgram(prog);
    for (GLuint n = 1; n < WATCHED_NAMES; n++)
        was[n] = glIsProgram(n) || glIsShader(n);

    memset(&w, 0, sizeof w);
    w.ctx = b;
    w.was = was;
    pthread_create(&th, NULL, watchNames, &w);
    while (__atomic_load_n(&w.started, __ATOMIC_ACQUIRE) < 2)
        ;

    for (int i = 0; i < 20; i++)
    {
        GLint ok = 0;

        glLinkProgram(prog);
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        CHECK(ok);
    }

    __atomic_store_n(&w.done, 1, __ATOMIC_RELEASE);
    pthread_join(th, NULL);
    CHECK_MSG(w.seen == 0, "the other context found %d programs or shaders under names the application never made",
              w.seen);

    glUseProgram(0);
    glDeleteProgram(prog);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    destroyGLMContext(b);
    MGLsetCurrentContext(h);
}

// ---- a program relinked in one context while another draws with it ----
//
// GL 4.6 5.3.3: the relinking context draws with the new executable at once
// (rule 1); another context that has the program current may draw with the
// old one or the new one (rule 3) until it binds the program again, after
// which it must draw with the new one (rule 4; re-binding a pipeline
// re-attaches its stages, 5.3.2).

static const char *FS_RELINK_RED =
    "#version 460 core\n"
    "uniform vec4 colour = vec4(1, 0, 0, 1);\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = colour; }\n";
// a uniform of its own, so a query by name tells the two links apart
static const char *FS_RELINK_GREEN =
    "#version 460 core\n"
    "uniform vec4 colour = vec4(0, 1, 0, 1);\n"
    "uniform float second;\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = colour; frag.a += second * 0.0; }\n";

typedef struct {
    MGLTestTarget t;
    GLuint vao, vbo;
} RelinkKit;

// a target and a quad in the current context
static void relinkKit(RelinkKit *k)
{
    mgl_target_create(&k->t, W, H, GL_RGBA8, 0);
    k->vao = mgl_fullscreen_quad(&k->vbo);
}

static void relinkKitFree(RelinkKit *k)
{
    glDeleteVertexArrays(1, &k->vao);
    glDeleteBuffers(1, &k->vbo);
    mgl_target_destroy(&k->t);
}

// draws the quad with whatever is current and reads the centre back
static void relinkDraw(RelinkKit *k, unsigned char c[4])
{
    mgl_target_bind(&k->t);
    glViewport(0, 0, W, H);
    glBindVertexArray(k->vao);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    centre(&k->t, c);
}

static bool isColour(const unsigned char c[4], int r, int g, int b)
{
    return abs(c[0] - r) < 5 && abs(c[1] - g) < 5 && abs(c[2] - b) < 5;
}

static GLuint compiled(GLenum type, const char *src)
{
    GLuint sh = glCreateShader(type);

    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    return sh;
}

// a program of vs and a fragment shader from src, which stays attached (in
// *fs) so the program can be linked again with another; 0 if it does not link
static GLuint relinkable(GLuint vs, const char *src, GLuint *fs, bool separable)
{
    GLuint p = glCreateProgram();
    GLint ok = 0;

    *fs = compiled(GL_FRAGMENT_SHADER, src);
    if (separable)
        glProgramParameteri(p, GL_PROGRAM_SEPARABLE, GL_TRUE);
    if (vs)
        glAttachShader(p, vs);
    glAttachShader(p, *fs);
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    return ok ? p : 0;
}

// links p again with a fragment shader from src in place of *fs
static bool relinkTo(GLuint p, GLuint *fs, const char *src)
{
    GLint ok = 0;

    glDetachShader(p, *fs);
    glDeleteShader(*fs);
    *fs = compiled(GL_FRAGMENT_SHADER, src);
    glAttachShader(p, *fs);
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    return ok == GL_TRUE;
}

// Program current in a, relinked in b. What GL requires is checked as such;
// what it only allows (a drawing with the old executable until it binds the
// program again, which is what MooGL does: the link a context draws with is
// never changed under it) is checked as MooGL's choice. Before, the relink
// rewrote the program in place, so a drew green at once -- also allowed, but
// the rewrite is what freed storage a drawing thread was using.
GPU_TEST(shared_contexts, a_relink_elsewhere_reaches_a_context_when_it_binds_the_program_again)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vs, fs, prog;
    RelinkKit ka, kb;
    unsigned char c[4];

    CHECK(b != NULL);
    if (!b) return;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_RELINK_RED, &fs, false);
    CHECK(prog != 0);
    if (!prog) return;

    relinkKit(&ka);
    glUseProgram(prog);
    glUniform4f(glGetUniformLocation(prog, "colour"), 0, 0, 1, 1);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 0, 0, 255), "the first link with a's value drew %d,%d,%d, want blue", c[0], c[1], c[2]);
    glFinish();

    MGLsetCurrentContext(b);
    relinkKit(&kb);
    CHECK(relinkTo(prog, &fs, FS_RELINK_GREEN));
    glUseProgram(prog);
    relinkDraw(&kb, c);
    // required: the relinking context draws with the new executable
    CHECK_MSG(isColour(c, 0, 255, 0), "b after its relink drew %d,%d,%d, want green", c[0], c[1], c[2]);
    glFinish();

    MGLsetCurrentContext(a);
    relinkDraw(&ka, c);
    // MooGL's choice (rule 3 allows either): the executable a has, with its value
    CHECK_MSG(isColour(c, 0, 0, 255), "a before binding again drew %d,%d,%d, want its old executable's blue",
              c[0], c[1], c[2]);
    // required: a query by name answers for the program's last link
    CHECK_MSG(glGetUniformLocation(prog, "second") != -1, "a finds no uniform the new link has");

    // the same name again: required to reach the new executable, its uniforms
    // at their defaults (a link resets them)
    glUseProgram(prog);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 0, 255, 0), "a after binding again drew %d,%d,%d, want green", c[0], c[1], c[2]);
    GLint current = 0;
    glGetIntegerv(GL_CURRENT_PROGRAM, &current);
    CHECK_EQ_INT(current, (GLint)prog);

    // and a value set now is the new executable's
    glUniform4f(glGetUniformLocation(prog, "colour"), 1, 1, 0, 1);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 255, 0), "a's value after binding again drew %d,%d,%d, want yellow", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    relinkKitFree(&ka);
    MGLsetCurrentContext(b);
    glUseProgram(0);
    relinkKitFree(&kb);
    glFinish();
    MGLsetCurrentContext(a);
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// The same for a stage of a program pipeline: binding the pipeline again
// re-attaches its stages (GL 4.6 5.3.2), so its draws reach the new link.
GPU_TEST(shared_contexts, a_relink_elsewhere_reaches_a_pipeline_stage_when_the_pipeline_is_bound_again)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vsprog, fs, fsprog, pipe;
    RelinkKit ka;
    unsigned char c[4];

    CHECK(b != NULL);
    if (!b) return;

    vsprog = glCreateShaderProgramv(GL_VERTEX_SHADER, 1, &VS);
    fsprog = relinkable(0, FS_RELINK_RED, &fs, true);
    CHECK(vsprog != 0 && fsprog != 0);
    if (!vsprog || !fsprog) return;

    relinkKit(&ka);
    glGenProgramPipelines(1, &pipe);
    glUseProgramStages(pipe, GL_VERTEX_SHADER_BIT, vsprog);
    glUseProgramStages(pipe, GL_FRAGMENT_SHADER_BIT, fsprog);
    glBindProgramPipeline(pipe);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 0, 0), "the first link drew %d,%d,%d, want red", c[0], c[1], c[2]);
    glFinish();

    MGLsetCurrentContext(b);
    CHECK(relinkTo(fsprog, &fs, FS_RELINK_GREEN));
    glFinish();

    MGLsetCurrentContext(a);
    relinkDraw(&ka, c);
    // MooGL's choice (rule 3 allows either)
    CHECK_MSG(isColour(c, 255, 0, 0), "before binding the pipeline again drew %d,%d,%d, want the old red",
              c[0], c[1], c[2]);

    // required: the same pipeline bound again draws with the new link
    glBindProgramPipeline(pipe);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 0, 255, 0), "after binding the pipeline again drew %d,%d,%d, want green", c[0], c[1], c[2]);
    GLint stage = 0;
    glGetProgramPipelineiv(pipe, GL_FRAGMENT_SHADER, &stage);
    CHECK_EQ_INT(stage, (GLint)fsprog);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glBindProgramPipeline(0);
    glDeleteProgramPipelines(1, &pipe);
    relinkKitFree(&ka);
    glFinish();
    glDeleteProgram(vsprog);
    glDeleteProgram(fsprog);
    glDeleteShader(fs);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// An application that sets its program once and never binds it again, while
// another context relinks it (a shader reloaded from a loader thread), still
// gets the new shader: MooGL moves it over at its next glFlush, glFinish or
// swap, as binding it again would. Rule 3 allows either executable before
// that; this is MooGL's choice, so the old one is not kept for ever.
GPU_TEST(shared_contexts, a_context_that_never_binds_again_takes_a_relink_at_its_next_flush)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vs, fs, prog;
    RelinkKit ka;
    unsigned char c[4];

    CHECK(b != NULL);
    if (!b) return;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_RELINK_RED, &fs, false);
    CHECK(prog != 0);
    if (!prog) return;

    relinkKit(&ka);
    glUseProgram(prog);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 0, 0), "the first link drew %d,%d,%d, want red", c[0], c[1], c[2]);
    glFinish();

    MGLsetCurrentContext(b);
    CHECK(relinkTo(prog, &fs, FS_RELINK_GREEN));
    glFinish();

    MGLsetCurrentContext(a);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 0, 0), "before a flush drew %d,%d,%d, want the old red", c[0], c[1], c[2]);
    glFlush();
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 0, 255, 0), "after a flush drew %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    relinkKitFree(&ka);
    glFinish();
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// A program relinked and then deleted in another context is still in use
// while this context draws with it (GL 4.6 5.1.3): its name stays valid until
// this context lets go, then goes. A guard for the reference the old
// executable holds on the new one: without it the name went at the deletion.
GPU_TEST(shared_contexts, a_program_relinked_and_deleted_elsewhere_lives_while_a_context_draws_with_it)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vs, fs, prog;
    RelinkKit ka;
    unsigned char c[4];
    GLint deleted = 0;

    CHECK(b != NULL);
    if (!b) return;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_RELINK_RED, &fs, false);
    CHECK(prog != 0);
    if (!prog) return;

    relinkKit(&ka);
    glUseProgram(prog);
    relinkDraw(&ka, c);
    glFinish();

    MGLsetCurrentContext(b);
    CHECK(relinkTo(prog, &fs, FS_RELINK_GREEN));
    glDeleteProgram(prog);
    CHECK_MSG(glIsProgram(prog), "b: the name went while a still uses the program");
    glFinish();

    MGLsetCurrentContext(a);
    CHECK_MSG(glIsProgram(prog), "a: the name went while a still uses the program");
    glGetProgramiv(prog, GL_DELETE_STATUS, &deleted);
    CHECK_EQ_INT(deleted, GL_TRUE);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 0, 0) || isColour(c, 0, 255, 0), "a drew %d,%d,%d, want red or green",
              c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    CHECK_MSG(!glIsProgram(prog), "the name stayed once nothing used the program");

    relinkKitFree(&ka);
    glFinish();
    glDeleteShader(vs);
    glDeleteShader(fs);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

typedef struct {
    GLMContext ctx;
    GLuint prog, vbo;
    volatile int stop;
    int draws, wrong;
    GLenum error;
} RelinkDrawer;

static void *drawThroughRelinks(void *arg)
{
    RelinkDrawer *d = (RelinkDrawer *)arg;
    RelinkKit k;
    unsigned char c[4];

    MGLsetCurrentContext(d->ctx);
    relinkKit(&k);
    glUseProgram(d->prog);
    while (!__atomic_load_n(&d->stop, __ATOMIC_ACQUIRE))
    {
        relinkDraw(&k, c);
        d->draws++;
        d->wrong += !(isColour(c, 255, 0, 0) || isColour(c, 0, 255, 0));
    }
    d->error = mgl_drain_errors();
    glUseProgram(0);
    relinkKitFree(&k);
    glFinish();
    MGLsetCurrentContext(NULL);
    return NULL;
}

// Two contexts on two threads writing the same uniforms of one program at
// once, every write the first to that uniform's storage. The values are the
// application's race (GL 4.6 7.10: uniforms are program state; 5.3.3 rule 3),
// but neither write may crash: before, each made the storage lazily, so one
// copied into bytes the other was still allocating, or had replaced.
enum { FIRST_WRITE_PROGRAMS = 600, FIRST_WRITE_UNIFORMS = 128 };

typedef struct {
    GLMContext ctx;
    const GLuint *progs;
    const GLint (*locs)[FIRST_WRITE_UNIFORMS];
    volatile int *arrived;
    GLenum error;
} FirstWriter;

static void *firstWrites(void *arg)
{
    FirstWriter *w = (FirstWriter *)arg;

    MGLsetCurrentContext(w->ctx);
    for (int i = 0; i < FIRST_WRITE_PROGRAMS; i++)
    {
        // both threads start on program i together
        __atomic_add_fetch(w->arrived, 1, __ATOMIC_ACQ_REL);
        while (__atomic_load_n(w->arrived, __ATOMIC_ACQUIRE) < 2 * (i + 1))
            ;
        for (int u = 0; u < FIRST_WRITE_UNIFORMS; u++)
            glProgramUniform1f(w->progs[i], w->locs[i][u], (float)u);
    }
    w->error = mgl_drain_errors();
    glFinish();
    MGLsetCurrentContext(NULL);
    return NULL;
}

GPU_TEST(shared_contexts, two_contexts_writing_a_uniform_first_at_once_do_not_crash)
{
    GLMContext h = MGLgetCurrentContext(), b, c;
    static GLuint progs[FIRST_WRITE_PROGRAMS];
    static GLint locs[FIRST_WRITE_PROGRAMS][FIRST_WRITE_UNIFORMS];
    char *fs_src, name[16];
    GLuint vs, fs;
    FirstWriter w[2];
    pthread_t th[2];
    volatile int arrived = 0;
    int n = 0;

    if (!mgl_run_in_child("shared_contexts.two_contexts_writing_a_uniform_first_at_once_do_not_crash", NULL))
        return;

    b = newContext(h);
    c = newContext(h);
    CHECK(b && c);
    if (!b || !c)
        return;

    fs_src = (char *)malloc(16384);
    CHECK(fs_src != NULL);
    if (!fs_src)
        return;
    n = snprintf(fs_src, 16384, "#version 410\n");
    for (int u = 0; u < FIRST_WRITE_UNIFORMS; u++)
        n += snprintf(fs_src + n, 16384 - n, "uniform float u%d;\n", u);
    n += snprintf(fs_src + n, 16384 - n, "out vec4 o;\nvoid main() { o = vec4(0.0");
    for (int u = 0; u < FIRST_WRITE_UNIFORMS; u++)
        n += snprintf(fs_src + n, 16384 - n, " + u%d", u);
    snprintf(fs_src + n, 16384 - n, "); }\n");

    vs = compiled(GL_VERTEX_SHADER, VS);
    fs = compiled(GL_FRAGMENT_SHADER, fs_src);
    free(fs_src);
    for (int i = 0; i < FIRST_WRITE_PROGRAMS; i++)
    {
        progs[i] = glCreateProgram();
        glAttachShader(progs[i], vs);
        glAttachShader(progs[i], fs);
        glLinkProgram(progs[i]);
        for (int u = 0; u < FIRST_WRITE_UNIFORMS; u++)
        {
            snprintf(name, sizeof name, "u%d", u);
            locs[i][u] = glGetUniformLocation(progs[i], name);
        }
    }
    CHECK(locs[0][0] >= 0 && locs[FIRST_WRITE_PROGRAMS - 1][FIRST_WRITE_UNIFORMS - 1] >= 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glFinish();

    w[0] = (FirstWriter){ b, progs, locs, &arrived, 0 };
    w[1] = (FirstWriter){ c, progs, locs, &arrived, 0 };
    for (int t = 0; t < 2; t++)
        pthread_create(&th[t], NULL, firstWrites, &w[t]);
    for (int t = 0; t < 2; t++)
        pthread_join(th[t], NULL);
    CHECK_EQ_UINT(w[0].error, GL_NO_ERROR);
    CHECK_EQ_UINT(w[1].error, GL_NO_ERROR);

    MGLsetCurrentContext(h);
    for (int i = 0; i < FIRST_WRITE_PROGRAMS; i++)
        glDeleteProgram(progs[i]);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glFinish();
    destroyGLMContext(b);
    destroyGLMContext(c);
    MGLsetCurrentContext(h);
}

// One context draws a program on its own thread without binding it again
// while another relinks it, red and green in turn, as fast as it can. Before,
// each relink rewrote the program the drawing thread was reading and freed
// the old link under it; Guard Malloc faults on that within a second.
GPU_TEST(shared_contexts, a_relink_while_another_context_draws_frees_nothing_it_draws_with)
{
    static const char *const guard[] = { "DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib", NULL };
    GLMContext h = MGLgetCurrentContext(), b, d_ctx;
    GLuint vs, fs, prog;
    RelinkDrawer d;
    pthread_t th;
    int relinks = 0;
    struct timespec start, now;

    if (!mgl_run_in_child("shared_contexts.a_relink_while_another_context_draws_frees_nothing_it_draws_with", guard))
        return;

    b = newContext(h);
    d_ctx = newContext(h);
    CHECK(b && d_ctx);
    if (!b || !d_ctx)
        return;

    MGLsetCurrentContext(b);
    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_RELINK_RED, &fs, false);
    CHECK(prog != 0);
    if (!prog)
        return;
    glFinish();

    memset(&d, 0, sizeof d);
    d.ctx = d_ctx;
    d.prog = prog;
    pthread_create(&th, NULL, drawThroughRelinks, &d);

    clock_gettime(CLOCK_MONOTONIC, &start);
    do
    {
        CHECK(relinkTo(prog, &fs, relinks & 1 ? FS_RELINK_RED : FS_RELINK_GREEN));
        relinks++;
        clock_gettime(CLOCK_MONOTONIC, &now);
    } while ((now.tv_sec - start.tv_sec) * 1000 + (now.tv_nsec - start.tv_nsec) / 1000000 < 1500);

    __atomic_store_n(&d.stop, 1, __ATOMIC_RELEASE);
    pthread_join(th, NULL);
    CHECK_MSG(d.draws > 0 && d.wrong == 0, "%d relinks: the drawing context made %d draws, %d of neither colour",
              relinks, d.draws, d.wrong);
    CHECK_MSG(d.error == GL_NO_ERROR, "the drawing context raised 0x%x", d.error);

    MGLsetCurrentContext(b);
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glFinish();
    destroyGLMContext(d_ctx);
    destroyGLMContext(b);
    MGLsetCurrentContext(h);
}

// Every field of the Program struct says whether it is the program object's
// own (@program), what one link made (@link) or the struct's own bookkeeping
// (@struct): a relink made while other contexts draw (publishRelink,
// program.c) moves the first, keeps the second with the old struct, and a
// field with no mark would be missed by both.
GPU_TEST(shared_contexts, every_program_field_says_whose_it_is)
{
    char path[1024];
    const char *me = __FILE__, *cut = strstr(me, "tests/gpu/");
    FILE *f;
    char line[1024];
    int depth = 0, fields = 0, in = 0, block = 0, block_fields = 0;
    char *header = NULL;
    size_t header_len = 0;

    snprintf(path, sizeof path, "%.*sinclude/glm_context.h", cut ? (int)(cut - me) : 0, me);
    f = fopen(path, "r");
    CHECK_MSG(f != NULL, "cannot read %s (run the suite from the repository)", path);
    if (!f)
        return;

    // the whole header, for the per-draw block's assertions after the struct
    fseek(f, 0, SEEK_END);
    header_len = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    header = (char *)calloc(1, header_len + 1);
    CHECK(header && fread(header, 1, header_len, f) == header_len);
    fseek(f, 0, SEEK_SET);

    while (header && fgets(line, sizeof line, f))
    {
        if (!in)
        {
            in = strncmp(line, "typedef struct Program_t {", 26) == 0;
            depth = in;
            continue;
        }

        if (strncmp(line, "} Program;", 10) == 0)
            break;

        char code[1024];
        char *comment = strstr(line, "//");
        size_t n = comment ? (size_t)(comment - line) : strlen(line);

        memcpy(code, line, n);
        code[n] = 0;
        for (char *p = code; *p; p++)
            depth += (*p == '{') - (*p == '}');

        // the per-draw block is the struct's first fields; each one is held
        // after the one before it by an assertion after the struct
        if (strstr(line, "// THE PER-DRAW BLOCK"))
        {
            CHECK_MSG(fields == 0, "Program's per-draw block does not come first (%d fields before it)", fields);
            block = 1;
        }
        if (strstr(line, "END OF THE PER-DRAW BLOCK"))
            block = 0;

        if (depth == 1 && strchr(code, ';'))
        {
            fields++;
            CHECK_MSG(comment && (strstr(comment, "@program") || strstr(comment, "@link") || strstr(comment, "@struct")),
                      "Program field without @program, @link or @struct: %s", line);

            if (block)
            {
                // the field's name: the last word before ';' or its first '['
                char *stop = strchr(code, '[') ? strchr(code, '[') : strchr(code, ';');
                char *name = stop, held[160];

                while (name > code && (isalnum((unsigned char)name[-1]) || name[-1] == '_'))
                    name--;
                block_fields++;
                if (block_fields == 1)
                    snprintf(held, sizeof held, "offsetof(Program, %.*s) == 0", (int)(stop - name), name);
                else
                    snprintf(held, sizeof held, "MGL_PER_DRAW_FIELD(%.*s, ", (int)(stop - name), name);
                CHECK_MSG(strstr(header, held) != NULL,
                          "Program's per-draw block: no assertion holds %.*s in place (want \"%s\")",
                          (int)(stop - name), name, held);
            }
        }
    }
    fclose(f);
    free(header);
    CHECK_MSG(fields > 50, "found only %d Program fields in %s", fields, path);
    CHECK_MSG(block_fields > 20, "found only %d fields in Program's per-draw block", block_fields);
}

static const char *FS_STORAGE =
    "#version 460 core\n"
    "layout(std430, binding = 0) buffer Colour { vec4 colour; };\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = colour; }\n";

// Attaching or detaching a shader changes no executable (GL 4.6 7.3), and a
// block binding is read at draw time, so none of them makes the next context
// to draw with the program rebuild its Metal functions: that rebuild released
// the functions another context of the share group could be drawing with.
GPU_TEST(shared_contexts, attaching_detaching_or_rebinding_a_block_rebuilds_nothing_others_draw_with)
{
    static const float red[4] = { 1, 0, 0, 1 }, green[4] = { 0, 1, 0, 1 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vs, fs, extra, prog, ssbo[2];
    GLuint before = 0, after = 0;
    RelinkKit ka;
    unsigned char c[4];

    CHECK(b != NULL);
    if (!b) return;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_STORAGE, &fs, false);
    CHECK(prog != 0);
    if (!prog) return;

    glGenBuffers(2, ssbo);
    for (int i = 0; i < 2; i++)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo[i]);
        glBufferData(GL_SHADER_STORAGE_BUFFER, 16, i ? green : red, GL_STATIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, (GLuint)i, ssbo[i]);
    }

    relinkKit(&ka);
    glUseProgram(prog);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 0, 0), "binding 0 drew %d,%d,%d, want red", c[0], c[1], c[2]);
    glFinish();
    MGLget(NULL, MGL_STAT_PROGRAM_REBUILDS, &before);

    MGLsetCurrentContext(b);
    extra = compiled(GL_FRAGMENT_SHADER, FS_RELINK_GREEN);
    glAttachShader(prog, extra);
    glDetachShader(prog, extra);
    glDeleteShader(extra);
    glShaderStorageBlockBinding(prog, 0, 1);
    glFinish();

    // a context binding the program (again) is where the rebuild happened
    MGLsetCurrentContext(a);
    glUseProgram(0);
    glUseProgram(prog);
    relinkDraw(&ka, c);
    // the new binding is used, and the functions were not made again
    CHECK_MSG(isColour(c, 0, 255, 0), "binding 1 drew %d,%d,%d, want green", c[0], c[1], c[2]);
    MGLget(NULL, MGL_STAT_PROGRAM_REBUILDS, &after);
    CHECK_EQ_UINT(after - before, 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    relinkKitFree(&ka);
    glDeleteBuffers(2, ssbo);
    glFinish();
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// does not link: the output is never declared
static const char *FS_RELINK_BROKEN =
    "#version 460 core\n"
    "uniform vec4 colour = vec4(0, 0, 1, 1);\n"
    "void main() { frag = colour; }\n";

// GL 4.6 7.3: "If LinkProgram failed, any information about a previous link
// of that program object is lost." With a second context in the share group
// every link is made on a twin; a failed twin takes the place of a program
// nothing uses, so the old link goes at once. A guard: the queries below are
// all answered from the link status, so they also passed with the old link
// kept (knocked out, seen passing); they hold the failed link's answers.
GPU_TEST(shared_contexts, a_failed_link_of_a_program_nothing_uses_loses_the_previous_link)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vs, fs, prog;
    GLint uniforms = -1, status = -1;

    CHECK(b != NULL);
    if (!b) return;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_RELINK_RED, &fs, false);
    CHECK(prog != 0);
    if (!prog) return;
    CHECK(glGetUniformLocation(prog, "colour") != -1);

    CHECK(!relinkTo(prog, &fs, FS_RELINK_BROKEN));
    glGetProgramiv(prog, GL_LINK_STATUS, &status);
    CHECK_EQ_INT(status, GL_FALSE);
    glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &uniforms);
    CHECK_EQ_INT(uniforms, 0);
    CHECK_EQ_INT(glGetUniformLocation(prog, "colour"), -1);
    // the info log is the failed link's
    GLint log = 0;
    glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &log);
    CHECK(log > 1);
    // and it is not made current (7.3), with GL_INVALID_OPERATION
    glUseProgram(prog);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glFinish();
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// GL 4.6 7.3: a program in use relinked unsuccessfully keeps "any existing
// executables and associated state ... part of the current rendering state
// until a subsequent call to UseProgram ... removes them from use", and "may
// not be made part of the current rendering state by UseProgram ... until it
// is re-linked successfully". A guard: it passed before (a program in use was
// already linked on a twin), and holds the twin path to the rule now every
// link with company takes it.
GPU_TEST(shared_contexts, a_failed_relink_elsewhere_leaves_a_context_drawing_and_refuses_the_program)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vs, fs, prog;
    RelinkKit ka;
    GLint status = -1, current = 0;
    unsigned char c[4];

    CHECK(b != NULL);
    if (!b) return;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_RELINK_RED, &fs, false);
    CHECK(prog != 0);
    if (!prog) return;

    relinkKit(&ka);
    glUseProgram(prog);
    glUniform4f(glGetUniformLocation(prog, "colour"), 1, 1, 0, 1);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 255, 0), "before drew %d,%d,%d, want yellow", c[0], c[1], c[2]);
    glFinish();

    MGLsetCurrentContext(b);
    CHECK(!relinkTo(prog, &fs, FS_RELINK_BROKEN));
    glUseProgram(prog);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);
    glFinish();

    MGLsetCurrentContext(a);
    glGetProgramiv(prog, GL_LINK_STATUS, &status);
    CHECK_EQ_INT(status, GL_FALSE);
    // the executable and its uniform value stay, also past a flush
    glFlush();
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 255, 0), "a after the failed relink drew %d,%d,%d, want its yellow", c[0], c[1], c[2]);
    // binding it again is refused and changes nothing
    glUseProgram(prog);
    CHECK_EQ_UINT(glGetError(), GL_INVALID_OPERATION);
    glGetIntegerv(GL_CURRENT_PROGRAM, &current);
    CHECK_EQ_INT(current, (GLint)prog);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 255, 0), "a after a refused bind drew %d,%d,%d, want yellow", c[0], c[1], c[2]);
    // a successful relink in b then reaches a at its next bind
    MGLsetCurrentContext(b);
    CHECK(relinkTo(prog, &fs, FS_RELINK_GREEN));
    glFinish();
    MGLsetCurrentContext(a);
    glUseProgram(prog);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 0, 255, 0), "a after the good relink drew %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    relinkKitFree(&ka);
    glFinish();
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// a has the program current; b relinks it, then deletes it; a binds the name
// again before it flushes. glUseProgram let go of the old struct first, whose
// last reference held the new one (its successor), and then made the freed
// struct current (an abort plainly, a fault under Guard Malloc). The new
// reference is now taken first (moveProgramRef, program.c).
GPU_TEST(shared_contexts, a_program_relinked_and_deleted_elsewhere_can_be_bound_again)
{
    static const char *const guard[] = { "DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib", NULL };
    GLMContext a = MGLgetCurrentContext(), b;
    GLuint vs, fs, prog;
    RelinkKit ka;
    unsigned char c[4];

    if (!mgl_run_in_child("shared_contexts.a_program_relinked_and_deleted_elsewhere_can_be_bound_again", guard))
        return;

    b = newContext(a);
    CHECK(b != NULL);
    if (!b)
        return;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_RELINK_RED, &fs, false);
    CHECK(prog != 0);
    if (!prog)
        return;

    relinkKit(&ka);
    glUseProgram(prog);
    relinkDraw(&ka, c);
    glFinish();

    MGLsetCurrentContext(b);
    CHECK(relinkTo(prog, &fs, FS_RELINK_GREEN));
    glDeleteProgram(prog);
    glFinish();

    MGLsetCurrentContext(a);
    // flagged, and current in a: still a program (GL 4.6 7.3)
    CHECK(glIsProgram(prog));
    glUseProgram(prog);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 0, 255, 0), "a drew %d,%d,%d after binding the relinked program, want green", c[0], c[1], c[2]);
    glUseProgram(0);
    CHECK(!glIsProgram(prog));

    relinkKitFree(&ka);
    glFinish();
    glDeleteShader(vs);
    glDeleteShader(fs);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// GL 4.6 5.3.3 rule 1: the context that relinks draws with the new
// executable at once, while another context still has the old one current.
GPU_TEST(shared_contexts, the_relinking_context_draws_with_the_new_executable_at_once)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vs, fs, prog;
    RelinkKit ka, kb;
    unsigned char c[4];

    CHECK(b != NULL);
    if (!b)
        return;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_RELINK_RED, &fs, false);
    CHECK(prog != 0);
    if (!prog)
        return;

    relinkKit(&ka);
    glUseProgram(prog);
    relinkDraw(&ka, c);
    glFinish();

    MGLsetCurrentContext(b);
    relinkKit(&kb);
    glUseProgram(prog);
    relinkDraw(&kb, c);
    CHECK_MSG(isColour(c, 255, 0, 0), "b drew %d,%d,%d before the relink, want red", c[0], c[1], c[2]);
    CHECK(relinkTo(prog, &fs, FS_RELINK_GREEN));
    relinkDraw(&kb, c);
    CHECK_MSG(isColour(c, 0, 255, 0), "b drew %d,%d,%d right after its own relink, want green", c[0], c[1], c[2]);
    glUseProgram(0);
    relinkKitFree(&kb);
    glFinish();

    MGLsetCurrentContext(a);
    glUseProgram(0);
    relinkKitFree(&ka);
    glFinish();
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// a draws with the program; b relinks it; a lets go of it (glUseProgram(0)),
// which frees the old struct, b's twin having replaced it; a draws with no
// program. GL leaves that draw's results undefined (7.3), but it bound the
// buffers mapped for the freed struct with its Metal pipeline (a fault under
// Guard Malloc). Before the series only the application's own delete could
// free them; now another context's relink does. It draws nothing now.
GPU_TEST(shared_contexts, a_draw_with_no_program_after_letting_go_of_one_relinked_elsewhere_draws_nothing)
{
    static const char *const guard[] = { "DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib", NULL };
    GLMContext a = MGLgetCurrentContext(), b;
    GLuint vs, fs, prog;
    RelinkKit ka;
    unsigned char c[4];

    if (!mgl_run_in_child("shared_contexts.a_draw_with_no_program_after_letting_go_of_one_relinked_elsewhere_draws_nothing",
                          guard))
        return;

    b = newContext(a);
    CHECK(b != NULL);
    if (!b)
        return;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_RELINK_RED, &fs, false);
    CHECK(prog != 0);
    if (!prog)
        return;

    relinkKit(&ka);
    glUseProgram(prog);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 0, 0), "a drew %d,%d,%d, want red", c[0], c[1], c[2]);
    glFinish();

    MGLsetCurrentContext(b);
    CHECK(relinkTo(prog, &fs, FS_RELINK_GREEN));
    glFinish();

    MGLsetCurrentContext(a);
    glUseProgram(0);
    glFlush();
    // relinkDraw clears to black first
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 0, 0, 0), "a drew %d,%d,%d with no program, want the clear", c[0], c[1], c[2]);

    // and binding the name again draws b's link
    glUseProgram(prog);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 0, 255, 0), "a drew %d,%d,%d after binding again, want green", c[0], c[1], c[2]);
    glUseProgram(0);
    relinkKitFree(&ka);
    glFinish();
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// functionFor:macros: (MGLRenderer.m) compiles a function variant from the
// MSL and entry point of the Spirv it is given, read without copying. The
// Spirv is the drawing context's struct's, and a relink and deletion in
// another context leave that struct whole until this context lets go of it,
// which only its own thread does, never inside a draw (the debug callback a
// failed compile reports through may not call GL, 20.2). Here the old
// struct's first variant (the zero-to-one clip depth) is compiled only after
// b relinked and deleted the program. A guard: it passed when written; it
// fails (under Guard Malloc) if a relink or delete elsewhere frees what a
// context still draws with.
static const char *VS_OWN_VARIANT =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.375, 1.0); }\n";

GPU_TEST(shared_contexts, a_variant_of_an_old_executable_compiles_after_a_relink_and_delete_elsewhere)
{
    static const char *const guard[] = { "DYLD_INSERT_LIBRARIES=/usr/lib/libgmalloc.dylib", NULL };
    GLMContext a = MGLgetCurrentContext(), b;
    GLuint vs, fs, prog, before = 0, after = 0;
    RelinkKit ka;
    unsigned char c[4];

    if (!mgl_run_in_child("shared_contexts.a_variant_of_an_old_executable_compiles_after_a_relink_and_delete_elsewhere",
                          guard))
        return;

    b = newContext(a);
    CHECK(b != NULL);
    if (!b)
        return;

    vs = compiled(GL_VERTEX_SHADER, VS_OWN_VARIANT);
    prog = relinkable(vs, FS_RELINK_RED, &fs, false);
    CHECK(prog != 0);
    if (!prog)
        return;

    relinkKit(&ka);
    glUseProgram(prog);
    relinkDraw(&ka, c);
    glFinish();

    MGLsetCurrentContext(b);
    CHECK(relinkTo(prog, &fs, FS_RELINK_GREEN));
    glDeleteProgram(prog);
    glFinish();

    MGLsetCurrentContext(a);
    MGLget(NULL, MGL_STAT_FN_VARIANT_COMPILES, &before);
    glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
    relinkDraw(&ka, c);
    MGLget(NULL, MGL_STAT_FN_VARIANT_COMPILES, &after);
    CHECK_MSG(after - before >= 1, "%u variant compiles on the old executable, want one at least", after - before);
    CHECK_MSG(isColour(c, 255, 0, 0), "a drew %d,%d,%d with its old executable's variant, want red", c[0], c[1], c[2]);
    glClipControl(GL_LOWER_LEFT, GL_NEGATIVE_ONE_TO_ONE);

    glUseProgram(0);
    relinkKitFree(&ka);
    glFinish();
    CHECK(!glIsProgram(prog));
    glDeleteShader(vs);
    glDeleteShader(fs);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// GL 4.6 7.3: a program that is a pipeline's active program
// (glActiveShaderProgram) is only flagged when deleted, and goes when it is
// that no longer; and a context going away lets go of what its pipelines
// held (mglReleasePipelineStages), so a deletion then is immediate.
GPU_TEST(shared_contexts, a_pipelines_active_program_and_stages_hold_the_program_until_let_go)
{
    GLMContext a = MGLgetCurrentContext(), b;
    GLuint vs, fs, prog, pp;
    GLint deleted = 0;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_RELINK_RED, &fs, true);
    CHECK(prog != 0);
    if (!prog)
        return;

    glGenProgramPipelines(1, &pp);
    glActiveShaderProgram(pp, prog);
    glDeleteProgram(prog);
    CHECK_MSG(glIsProgram(prog), "the active program of a pipeline went at glDeleteProgram");
    glGetProgramiv(prog, GL_DELETE_STATUS, &deleted);
    CHECK(deleted == GL_TRUE);
    glActiveShaderProgram(pp, 0);
    CHECK_MSG(!glIsProgram(prog), "the deleted program outlived being the pipeline's active program");
    glDeleteProgramPipelines(1, &pp);
    glDeleteShader(fs);

    // a pipeline in a context that goes away, holding a stage and its active program
    prog = relinkable(vs, FS_RELINK_RED, &fs, true);
    CHECK(prog != 0);
    if (!prog)
        return;
    b = newContext(a);
    CHECK(b != NULL);
    if (!b)
        return;
    MGLsetCurrentContext(b);
    glGenProgramPipelines(1, &pp);
    glUseProgramStages(pp, GL_FRAGMENT_SHADER_BIT, prog);
    glActiveShaderProgram(pp, prog);
    glFinish();
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
    glDeleteProgram(prog);
    CHECK_MSG(!glIsProgram(prog), "a program a destroyed context's pipeline held outlived its deletion");

    glDeleteShader(vs);
    glDeleteShader(fs);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
}

// a has the program current and never flushes, swaps or binds again while b
// relinks it again and again. Each struct a relink replaced held the next,
// so every executable stayed alive until a moved (about 0.13 MB each). Now
// each needs only the newest (publishRelink), and what a still holds is
// two structs, whatever the count.
GPU_TEST(shared_contexts, relinks_while_another_context_never_moves_keep_two_executables_alive)
{
    enum { RELINKS = 200 };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vs, fs, prog;
    RelinkKit ka;
    unsigned char c[4];
    double before, after;

    CHECK(b != NULL);
    if (!b)
        return;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_RELINK_RED, &fs, false);
    CHECK(prog != 0);
    if (!prog)
        return;

    relinkKit(&ka);
    glUseProgram(prog);
    relinkDraw(&ka, c);
    glFinish();

    MGLsetCurrentContext(b);
    glUseProgram(prog);
    // warm the allocator and the shader cache with the two sources
    for (int i = 0; i < 20; i++)
        relinkTo(prog, &fs, (i & 1) ? FS_RELINK_RED : FS_RELINK_GREEN);
    glFinish();
    before = (double)footprintBytes();
    for (int i = 0; i < RELINKS; i++)
        relinkTo(prog, &fs, (i & 1) ? FS_RELINK_RED : FS_RELINK_GREEN);
    glFinish();
    after = (double)footprintBytes();
    CHECK_MSG(after - before < 8.0 * 1048576.0,
              "%d relinks while a held the program grew the footprint by %.1f MB (each executable kept alive?)",
              RELINKS, (after - before) / 1048576.0);
    glUseProgram(0);
    glFinish();

    MGLsetCurrentContext(a);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 0, 0) || isColour(c, 0, 255, 0), "a drew %d,%d,%d", c[0], c[1], c[2]);
    glUseProgram(0);
    relinkKitFree(&ka);
    glFinish();
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// a, drawing the old executable after b relinked the program, chooses a
// subroutine of its own link. The choice was written by the program's name,
// which finds b's link: dropped there (no such selector), so a went on drawing
// its first choice with no error. It is written into the struct a draws
// with (mglWriteSubroutineSelectors).
static const char *FS_SUBROUTINE_RED_BLUE =
    "#version 460 core\n"
    "subroutine vec4 colourFn();\n"
    "subroutine uniform colourFn pick;\n"
    "subroutine(colourFn) vec4 red() { return vec4(1, 0, 0, 1); }\n"
    "subroutine(colourFn) vec4 blue() { return vec4(0, 0, 1, 1); }\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = pick(); }\n";

GPU_TEST(shared_contexts, a_subroutine_choice_on_an_old_executable_reaches_it)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vs, fs, prog, red, blue;
    RelinkKit ka;
    unsigned char c[4];

    CHECK(b != NULL);
    if (!b)
        return;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_SUBROUTINE_RED_BLUE, &fs, false);
    CHECK(prog != 0);
    if (!prog)
        return;

    relinkKit(&ka);
    glUseProgram(prog);
    red = glGetSubroutineIndex(prog, GL_FRAGMENT_SHADER, "red");
    blue = glGetSubroutineIndex(prog, GL_FRAGMENT_SHADER, "blue");
    glUniformSubroutinesuiv(GL_FRAGMENT_SHADER, 1, &red);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 0, 0), "a drew %d,%d,%d with red chosen", c[0], c[1], c[2]);
    glFinish();

    MGLsetCurrentContext(b);
    CHECK(relinkTo(prog, &fs, FS_RELINK_GREEN));
    glFinish();

    MGLsetCurrentContext(a);
    glUniformSubroutinesuiv(GL_FRAGMENT_SHADER, 1, &blue);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    relinkDraw(&ka, c);
    // the old executable with a's choice, or the new one (5.3.3 rule 3)
    CHECK_MSG(isColour(c, 0, 0, 255) || isColour(c, 0, 255, 0),
              "a drew %d,%d,%d after choosing blue, want blue (its executable) or green (the new one)",
              c[0], c[1], c[2]);

    glUseProgram(0);
    relinkKitFree(&ka);
    glFinish();
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// GL 4.6 5.3.3 rule 4: binding at one point re-attaches at all of a
// context's: a with the program current binds a pipeline (unrelated), and
// draws with the new executable b's relink made, before any flush.
GPU_TEST(shared_contexts, binding_a_pipeline_moves_the_current_program_to_a_relink_too)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vs, fs, prog, pp;
    RelinkKit ka;
    unsigned char c[4];

    CHECK(b != NULL);
    if (!b)
        return;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_RELINK_RED, &fs, false);
    CHECK(prog != 0);
    if (!prog)
        return;

    relinkKit(&ka);
    glGenProgramPipelines(1, &pp);
    glUseProgram(prog);
    relinkDraw(&ka, c);
    glFinish();

    MGLsetCurrentContext(b);
    CHECK(relinkTo(prog, &fs, FS_RELINK_GREEN));
    glFinish();

    MGLsetCurrentContext(a);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 0, 0), "a drew %d,%d,%d before binding anything, want red (its executable)",
              c[0], c[1], c[2]);
    glBindProgramPipeline(pp);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 0, 255, 0), "a drew %d,%d,%d after binding a pipeline, want green", c[0], c[1], c[2]);

    glBindProgramPipeline(0);
    glDeleteProgramPipelines(1, &pp);
    glUseProgram(0);
    relinkKitFree(&ka);
    glFinish();
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// The other way round: a draws through a pipeline whose stages are a
// separable program b relinks; binding an unrelated program and then none
// with glUseProgram re-attaches the pipeline's stages too, so a draws with
// the new executable before any flush.
GPU_TEST(shared_contexts, binding_a_program_moves_a_bound_pipelines_stages_to_a_relink_too)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vs, fs, fs_other, prog, other, pp;
    RelinkKit ka;
    unsigned char c[4];

    CHECK(b != NULL);
    if (!b)
        return;

    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_RELINK_RED, &fs, true);
    other = relinkable(vs, FS_RELINK_RED, &fs_other, false);
    CHECK(prog != 0 && other != 0);
    if (!prog || !other)
        return;

    relinkKit(&ka);
    glGenProgramPipelines(1, &pp);
    glUseProgramStages(pp, GL_VERTEX_SHADER_BIT | GL_FRAGMENT_SHADER_BIT, prog);
    glBindProgramPipeline(pp);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 0, 0), "a drew %d,%d,%d through the pipeline, want red", c[0], c[1], c[2]);
    glFinish();

    MGLsetCurrentContext(b);
    CHECK(relinkTo(prog, &fs, FS_RELINK_GREEN));
    glFinish();

    MGLsetCurrentContext(a);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 0, 0), "a drew %d,%d,%d before binding anything, want red (its executable)",
              c[0], c[1], c[2]);
    glUseProgram(other);
    glUseProgram(0);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 0, 255, 0), "a drew %d,%d,%d through the pipeline after binding a program, want green",
              c[0], c[1], c[2]);

    glBindProgramPipeline(0);
    glDeleteProgramPipelines(1, &pp);
    relinkKitFree(&ka);
    glFinish();
    glDeleteProgram(prog);
    glDeleteProgram(other);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glDeleteShader(fs_other);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// a records with feedback, pauses, and b relinks the program with a vertex
// shader that records 2 rather than 1. A flush while paused moved a to the
// new executable, so the resumed recording was 1 1 1 | 2 2 2. Feedback that
// is active, paused or not, keeps its program (mglFollowRelinks); the
// relink itself is GL's error (13.3.2), raised by
// a_program_another_context_records_feedback_with_is_not_linked_again's fix.
// A guard since that fix: the relink is refused, so there is nothing to
// follow and the skip in mglFollowRelinks cannot be seen here. It failed
// (recorded 1 1 1 | 2 2 2) before both.
static const char *VS_RECORDS_ONE =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "out float rec;\n"
    "void main() { rec = 1.0; gl_Position = vec4(pos, 0.0, 1.0); }\n";
static const char *VS_RECORDS_TWO =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "out float rec;\n"
    "void main() { rec = 2.0; gl_Position = vec4(pos, 0.0, 1.0); }\n";

GPU_TEST(shared_contexts, paused_feedback_keeps_its_program_through_a_flush_after_a_relink_elsewhere)
{
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    const char *rec = "rec";
    GLuint vs, prog, tbo, vao, vbo;
    float out[6] = { 0 };
    GLint ok = 0;

    CHECK(b != NULL);
    if (!b)
        return;

    vs = compiled(GL_VERTEX_SHADER, VS_RECORDS_ONE);
    prog = glCreateProgram();
    glAttachShader(prog, vs);
    glTransformFeedbackVaryings(prog, 1, &rec, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);
    if (!ok)
        return;
    vao = mgl_fullscreen_quad(&vbo);
    glGenBuffers(1, &tbo);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, tbo);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, sizeof out, NULL, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, tbo);
    glUseProgram(prog);
    glEnable(GL_RASTERIZER_DISCARD);
    glBindVertexArray(vao);
    glBeginTransformFeedback(GL_TRIANGLES);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glPauseTransformFeedback();
    glFinish();

    MGLsetCurrentContext(b);
    glDetachShader(prog, vs);
    glDeleteShader(vs);
    vs = compiled(GL_VERTEX_SHADER, VS_RECORDS_TWO);
    glAttachShader(prog, vs);
    glLinkProgram(prog);
    mgl_drain_errors();
    glFinish();

    MGLsetCurrentContext(a);
    glFlush();
    glResumeTransformFeedback();
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glEndTransformFeedback();
    glDisable(GL_RASTERIZER_DISCARD);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, tbo);
    glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof out, out);
    for (int i = 0; i < 6; i++)
        CHECK_MSG(out[i] == 1.0f, "recorded %g %g %g | %g %g %g, want 1 throughout (the program feedback began with)",
                  out[0], out[1], out[2], out[3], out[4], out[5]);

    glUseProgram(0);
    glDeleteBuffers(1, &tbo);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(prog);
    glDeleteShader(vs);
    mgl_drain_errors();
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

// The class of bug f2b7803 and the subroutine selectors had: MGL calling a
// GL entry point that finds a program by name, with the name of a struct it
// holds, which after a relink in another context names the struct that
// replaced it. Internal code reaches a struct's uniforms and resources
// through the struct (mglUniformLocationOf, programUniformWrite, ...). The
// allowed callers pass programs no relink can replace: the driver's own
// fixed-function and pipeline programs.
GPU_TEST(shared_contexts, no_internal_call_finds_a_program_by_a_structs_name)
{
    static const char *const by_name[] = {
        "Uniform", "ProgramResource", "BlockBinding", "BlockIndex", "Subroutine", "ProgramInterface",
    };
    static const char *const allowed[] = {
        "compat_ff.c: ff->name",        // the fixed-function programs, the driver's own
        "pipeline_draw.c: merged->name", // a pipeline's merged program, the driver's own
    };
    char dir[1024];
    const char *me = __FILE__, *cut = strstr(me, "tests/gpu/");
    DIR *d;
    struct dirent *e;
    int files = 0;

    snprintf(dir, sizeof dir, "%.*ssrc", cut ? (int)(cut - me) : 0, me);
    d = opendir(dir);
    CHECK_MSG(d != NULL, "cannot read %s (run the suite from the repository)", dir);
    if (!d)
        return;

    while ((e = readdir(d)) != NULL)
    {
        size_t n = strlen(e->d_name);
        char path[1200], line[2048];
        FILE *f;
        int at = 0;

        if (n < 3 || (strcmp(e->d_name + n - 2, ".c") && strcmp(e->d_name + n - 2, ".m")))
            continue;
        snprintf(path, sizeof path, "%s/%s", dir, e->d_name);
        if ((f = fopen(path, "r")) == NULL)
            continue;
        files++;

        while (fgets(line, sizeof line, f))
        {
            at++;
            // mglXxx(ctx, something->name, ...
            for (char *p = strstr(line, "mgl"); p; p = strstr(p + 3, "mgl"))
            {
                char fn[128], arg[128], key[300];
                bool named = false, ok = false;

                if (sscanf(p, "%127[A-Za-z0-9_](ctx, %127[A-Za-z0-9_>.-]", fn, arg) != 2)
                    continue;
                n = strlen(arg);
                if (n < 6 || strcmp(arg + n - 6, "->name"))
                    continue;
                for (size_t k = 0; k < sizeof by_name / sizeof by_name[0]; k++)
                    named = named || strstr(fn, by_name[k]) != NULL;
                if (!named)
                    continue;
                snprintf(key, sizeof key, "%s: %s", e->d_name, arg);
                for (size_t k = 0; k < sizeof allowed / sizeof allowed[0]; k++)
                    ok = ok || !strcmp(allowed[k], key);
                CHECK_MSG(ok, "%s:%d finds a program by a struct's name: %s(ctx, %s, ...)", e->d_name, at, fn, arg);
            }
        }
        fclose(f);
    }
    closedir(d);
    CHECK_MSG(files > 20, "read only %d sources in %s", files, dir);
}

// GL 4.6 13.3.2: "An INVALID_OPERATION error is generated by ... LinkProgram
// or ProgramBinary if program is the name of a program being used by one or
// more transform feedback objects, even if the objects are not currently
// bound or are paused". A feedback object in one context records with the
// program; a link in another context is refused, and the capture goes on
// with the program as it was linked. Once it ends, the link goes ahead.
GPU_TEST(shared_contexts, a_program_another_context_records_feedback_with_is_not_linked_again)
{
    static const char *VS_REC =
        "#version 410\n"
        "out float v;\n"
        "void main() { v = 1.0; gl_Position = vec4(0.0, 0.0, 0.0, 1.0); }\n";
    static const char *FS_REC = "#version 410\nout vec4 o;\nvoid main() { o = vec4(1.0); }\n";
    static const char *names[] = { "v" };
    GLMContext a = MGLgetCurrentContext(), b = newContext(a);
    GLuint vs, fs, prog, buf, vao;
    GLfloat got[4] = { 0 }, zero[4] = { 0 };
    GLint ok = 0;

    CHECK(b != NULL);
    if (!b)
        return;

    vs = compiled(GL_VERTEX_SHADER, VS_REC);
    fs = compiled(GL_FRAGMENT_SHADER, FS_REC);
    prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glTransformFeedbackVaryings(prog, 1, names, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, buf);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, sizeof zero, zero, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, buf);
    glUseProgram(prog);
    glBeginTransformFeedback(GL_POINTS);
    glDrawArrays(GL_POINTS, 0, 1);
    glFlush();

    MGLsetCurrentContext(b);
    glLinkProgram(prog);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_INVALID_OPERATION);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);

    MGLsetCurrentContext(a);
    glDrawArrays(GL_POINTS, 0, 1);
    glEndTransformFeedback();
    glBindBuffer(GL_COPY_READ_BUFFER, buf);
    glGetBufferSubData(GL_COPY_READ_BUFFER, 0, sizeof got, got);
    CHECK_MSG(got[0] == 1.0f && got[1] == 1.0f && got[2] == 0.0f, "captured %g %g %g, want 1 1 0",
              got[0], got[1], got[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    MGLsetCurrentContext(b);
    glLinkProgram(prog);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glFinish();

    MGLsetCurrentContext(a);
    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    glDeleteBuffers(1, &buf);
    glDeleteVertexArrays(1, &vao);
    glFinish();
    destroyGLMContext(b);
    MGLsetCurrentContext(a);
}

#ifdef MGL_COMPAT_PROFILE
extern void glAlphaFunc(GLenum func, GLfloat ref);
#define MGL_ALPHA_TEST 0x0BC0

// newCompatContext is defined above, with the alpha-test tests

// The alpha test is each context's own state (GL 4.6 compatibility 17.3.4),
// reaching a program both contexts draw with as a uniform the driver writes.
// One thread alternates draws between a context passing alpha 0.75 (GREATER
// 0.5) and one failing it (LESS 0.5): each must apply its own function.
// A guard: on one thread every draw writes its context's value before it is
// encoded, so this passed before the driver's uniforms moved into each
// context; it holds the per-context storage to the same rule.
GPU_TEST(shared_contexts, two_contexts_drawing_one_program_each_apply_their_own_alpha_test)
{
    static const char *FS_ALPHA =
        "#version 410\n"
        "out vec4 o;\n"
        "void main() { o = vec4(1.0, 0.0, 0.0, 0.75); }\n";
    GLMContext was = MGLgetCurrentContext();
    GLMContext a = newCompatContext(NULL), b = a ? newCompatContext(a) : NULL;
    RelinkKit ka, kb;
    GLuint vs, fs, prog = 0;
    unsigned char c[4];

    CHECK(a != NULL && b != NULL);
    if (!a || !b)
        goto out;

    MGLsetCurrentContext(a);
    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_ALPHA, &fs, false);
    CHECK(prog != 0);
    if (!prog)
        goto out;

    relinkKit(&ka);
    glUseProgram(prog);
    glEnable(MGL_ALPHA_TEST);
    glAlphaFunc(GL_GREATER, 0.5f);

    MGLsetCurrentContext(b);
    relinkKit(&kb);
    glUseProgram(prog);
    glEnable(MGL_ALPHA_TEST);
    glAlphaFunc(GL_LESS, 0.5f);

    for (int round = 0; round < 4; round++)
    {
        MGLsetCurrentContext(a);
        relinkDraw(&ka, c);
        CHECK_MSG(isColour(c, 255, 0, 0), "round %d: a (GREATER 0.5) drew %d,%d,%d, want red", round, c[0], c[1], c[2]);

        MGLsetCurrentContext(b);
        relinkDraw(&kb, c);
        // the clear (black) survives a fragment the test discards
        CHECK_MSG(isColour(c, 0, 0, 0), "round %d: b (LESS 0.5) drew %d,%d,%d, want nothing drawn", round, c[0], c[1], c[2]);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    relinkKitFree(&kb);
    glFinish();
    MGLsetCurrentContext(a);
    glUseProgram(0);
    relinkKitFree(&ka);
    glFinish();
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);

out:
    if (b) destroyGLMContext(b);
    if (a) destroyGLMContext(a);
    MGLsetCurrentContext(was);
}
// One thread: a draws with the alpha test failing its fragments (LESS 0.5
// against alpha 0.75), b draws the same program with the test off, and a
// draws again with the test off, which must land. A guard: it passed with the
// driver's uniforms in the program too, where b's write of "off" also set the
// last value a's write is skipped against and b's send consumed the dirty
// bits, because the bind serial b's send moved still had a send its own copy.
// It keeps that true of the per-context last values (driverUniformWrite).
GPU_TEST(shared_contexts, a_driver_uniform_another_context_wrote_is_sent_again_by_this_one)
{
    static const char *FS_ALPHA =
        "#version 410\n"
        "out vec4 o;\n"
        "void main() { o = vec4(1.0, 0.0, 0.0, 0.75); }\n";
    GLMContext was = MGLgetCurrentContext();
    GLMContext a = newCompatContext(NULL), b = a ? newCompatContext(a) : NULL;
    RelinkKit ka, kb;
    GLuint vs, fs, prog = 0;
    unsigned char c[4], *all;

    CHECK(a != NULL && b != NULL);
    if (!a || !b)
        goto out;

    MGLsetCurrentContext(a);
    vs = compiled(GL_VERTEX_SHADER, VS);
    prog = relinkable(vs, FS_ALPHA, &fs, false);
    CHECK(prog != 0);
    if (!prog)
        goto out;

    MGLsetCurrentContext(b);
    relinkKit(&kb);
    glUseProgram(prog);
    glDisable(MGL_ALPHA_TEST);
    relinkDraw(&kb, c);
    CHECK_MSG(isColour(c, 255, 0, 0), "b at first drew %d,%d,%d, want red", c[0], c[1], c[2]);

    MGLsetCurrentContext(a);
    relinkKit(&ka);
    mgl_target_bind(&ka.t);
    glBindVertexArray(ka.vao);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prog);
    glEnable(MGL_ALPHA_TEST);
    glAlphaFunc(GL_LESS, 0.5f);
    glViewport(0, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);

    MGLsetCurrentContext(b);
    relinkDraw(&kb, c);
    CHECK_MSG(isColour(c, 255, 0, 0), "b between drew %d,%d,%d, want red", c[0], c[1], c[2]);

    MGLsetCurrentContext(a);
    glDisable(MGL_ALPHA_TEST);
    glViewport(W / 2, 0, W / 2, H);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    all = mgl_read_rgba8(&ka.t);
    CHECK(all != NULL);
    if (all)
    {
        mgl_pixel_at(all, &ka.t, W / 4, H / 2, c);
        CHECK_MSG(isColour(c, 0, 0, 0), "a's draw with LESS drew %d,%d,%d, want nothing", c[0], c[1], c[2]);
        mgl_pixel_at(all, &ka.t, 3 * W / 4, H / 2, c);
        CHECK_MSG(isColour(c, 255, 0, 0), "a's draw with the test off drew %d,%d,%d, want red", c[0], c[1], c[2]);
        free(all);
    }
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    glUseProgram(0);
    relinkKitFree(&ka);
    glFinish();
    MGLsetCurrentContext(b);
    glUseProgram(0);
    relinkKitFree(&kb);
    glFinish();
    MGLsetCurrentContext(a);
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);

out:
    if (b) destroyGLMContext(b);
    if (a) destroyGLMContext(a);
    MGLsetCurrentContext(was);
}

#endif

#ifdef MGL_COMPAT_PROFILE
// The compatibility built-ins (gl_ModelViewMatrix and the rest) are written
// at draw time into the program a context draws with. They were written by
// the program's name, which after a relink in another context names the new
// struct: a context still drawing the old executable (GL 4.6 5.3.3 rule 3)
// wrote its matrices into the new one, at the old link's locations, and drew
// with stale ones. They are written through the struct the context draws.
GPU_TEST(shared_contexts, a_context_drawing_an_old_executable_writes_its_matrices_into_it)
{
    static const char *VS_MV =
        "#version 120\n"
        "attribute vec2 pos;\n"
        "void main() { gl_Position = gl_ModelViewMatrix * vec4(pos, 0.0, 1.0); }\n";
    static const char *FS_RED_120 = "#version 120\nvoid main() { gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0); }\n";
    static const char *FS_GREEN_120 =
        "#version 120\n"
        "uniform vec4 extra;\n"
        "void main() { gl_FragColor = vec4(0.0, 1.0, 0.0, 1.0) + extra * 0.0; }\n";
    GLMContext was = MGLgetCurrentContext();
    GLMContext a = newCompatContext(NULL), b = a ? newCompatContext(a) : NULL;
    RelinkKit ka, kb;
    GLuint vs = 0, fs = 0, prog = 0;
    GLint ok = 0;
    unsigned char c[4];

    CHECK(a != NULL && b != NULL);
    if (!a || !b)
        goto out;

    MGLsetCurrentContext(a);
    vs = compiled(GL_VERTEX_SHADER, VS_MV);
    fs = compiled(GL_FRAGMENT_SHADER, FS_RED_120);
    prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glBindAttribLocation(prog, 0, "pos");
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok == GL_TRUE);
    if (!ok)
        goto out;

    relinkKit(&ka);
    glUseProgram(prog);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 255, 0, 0), "a at first drew %d,%d,%d, want red", c[0], c[1], c[2]);
    glFinish();

    MGLsetCurrentContext(b);
    relinkKit(&kb);
    CHECK(relinkTo(prog, &fs, FS_GREEN_120));
    glUseProgram(prog);
    relinkDraw(&kb, c);
    CHECK_MSG(isColour(c, 0, 255, 0), "b after its relink drew %d,%d,%d, want green", c[0], c[1], c[2]);
    glFinish();

    // a moves its quad away from the centre and draws the executable it has
    MGLsetCurrentContext(a);
    glTranslatef(4.0f, 0.0f, 0.0f);
    relinkDraw(&ka, c);
    CHECK_MSG(isColour(c, 0, 0, 0), "a's moved quad drew %d,%d,%d at the centre, want nothing", c[0], c[1], c[2]);
    glFinish();

    // and b's own matrix is untouched by it
    MGLsetCurrentContext(b);
    relinkDraw(&kb, c);
    CHECK_MSG(isColour(c, 0, 255, 0), "b afterwards drew %d,%d,%d, want green", c[0], c[1], c[2]);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUseProgram(0);
    relinkKitFree(&kb);
    glFinish();

    MGLsetCurrentContext(a);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);
    glUseProgram(0);
    relinkKitFree(&ka);
    glFinish();

out:
    if (a)
    {
        MGLsetCurrentContext(a);
        if (prog) glDeleteProgram(prog);
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
    }
    if (b) destroyGLMContext(b);
    if (a) destroyGLMContext(a);
    MGLsetCurrentContext(was);
}
#endif

/*
 * test_atomics.c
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
 * Two kinds of atomic operation, both counted across many compute invocations
 * running at once. A count that comes back short means the updates raced; one
 * that never comes back means the GPU hung.
 */

#include <stdlib.h>
#include <string.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <time.h>
#include <unistd.h>
#include <sys/wait.h>
#include <mach-o/dyld.h>

#include "mgl_test.h"
#include "harness.h"
#include "MGLContext.h"

#define INVOCATIONS 1024u

/* A scalar counter and an array after it, sharing one binding. SPIRV-Cross
   only declares a counter that lives in a buffer, so MGL has to move these. */
static const char *COUNTER_CS =
"#version 460 core\n"
"layout(local_size_x = 64) in;\n"
"layout(binding = 0, offset = 0) uniform atomic_uint total;\n"
"layout(binding = 0) uniform atomic_uint per[4];\n"
"void main() {\n"
"    atomicCounterIncrement(total);\n"
"    atomicCounterIncrement(per[gl_GlobalInvocationID.x % 4u]);\n"
"}\n";

/* Every invocation adds one to the same texel. */
static const char *IMAGE_CS =
"#version 310 es\n"
"#extension GL_OES_shader_image_atomic : require\n"
"layout(local_size_x = 64) in;\n"
"layout(r32ui, binding = 0) uniform highp uimage2D img;\n"
"void main() {\n"
"    imageAtomicAdd(img, ivec2(0, 0), 1u);\n"
"}\n";

GPU_TEST(atomics, counters_count_every_invocation)
{
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(COUNTER_CS, log, sizeof log);

    CHECK_MSG(prog != 0, "compute program did not build: %s", log);
    if (!prog)
        return;

    GLuint zero[5] = {0};
    GLuint buf = 0;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_ATOMIC_COUNTER_BUFFER, buf);
    glBufferData(GL_ATOMIC_COUNTER_BUFFER, sizeof zero, zero, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_ATOMIC_COUNTER_BUFFER, 0, buf);

    glUseProgram(prog);
    glDispatchCompute(INVOCATIONS / 64, 1, 1);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());
    glFinish();

    GLuint got[5] = {0};

    glBindBuffer(GL_ATOMIC_COUNTER_BUFFER, buf);
    glGetBufferSubData(GL_ATOMIC_COUNTER_BUFFER, 0, sizeof got, got);

    CHECK_EQ_UINT(INVOCATIONS, got[0]);

    for (int i = 0; i < 4; i++)
        CHECK_MSG(got[1 + i] == INVOCATIONS / 4, "per[%d] counted %u, expected %u",
                  i, got[1 + i], INVOCATIONS / 4);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteBuffers(1, &buf);
}

GPU_TEST(atomics, image_add_counts_every_invocation)
{
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(IMAGE_CS, log, sizeof log);

    CHECK_MSG(prog != 0, "compute program did not build: %s", log);
    if (!prog)
        return;

    GLuint tex = 0;
    GLuint start[4] = {0};

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 4, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 1, GL_RED_INTEGER, GL_UNSIGNED_INT, start);

    /* Read it once before it is ever an image, so the Metal texture already
       exists without write or atomic usage and has to be remade. */
    GLuint before[4] = {99, 99, 99, 99};
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, before);
    CHECK_EQ_UINT(0, before[0]);

    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);

    glUseProgram(prog);
    glDispatchCompute(INVOCATIONS / 64, 1, 1);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());
    glFinish();

    GLuint got[4] = {0};

    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, got);

    CHECK_EQ_UINT(INVOCATIONS, got[0]);
    CHECK_EQ_UINT(0, got[1]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(1, &tex);
}

/* imageAtomicAdd after a draw into the same texture, then a read with only
   the barrier §7.13.2 gives for it. Metal alone misses image atomics in work
   that only its hazard tracking orders after them: a blit out of the texture
   (every one of these reads, and the copies the driver makes for itself), and
   after a FRAGMENT shader's atomics even a shader read. The library orders
   such work after the atomics with an event on the GPU; without it a run lost
   the add in up to 35 of 40 rounds, and some runs in none, hence 40 rounds,
   each on a new texture. None of this waits on the CPU beyond what the read
   itself does: each test counts MGL_STAT_GPU_WAITS from the atomics to the
   read. */
#define ATOMIC_ROUNDS 40
typedef enum
{
    MAKE_COMPUTE,           /* a dispatch adds 100 at (4,4) */
    MAKE_COMPUTE_ON_SLICE,  /* the same on slice 0 of a 3D texture bound unlayered */
    MAKE_COMPUTE_ON_3D,     /* the same on a 3D texture bound layered, at (4,4,0) */
    MAKE_COMPUTE_ON_CLEARED, /* a dispatch adds it to the texture as cleared, no draw: 109 and 9 */
    MAKE_FRAGMENT_FLUSHED,  /* a draw into another framebuffer adds it, then glFlush */
    MAKE_FRAGMENT_FIRST_USE, /* the same, no flush, on a texture never used as an image before */
    MAKE_FRAGMENT_FLUSHED_FIRST_USE,
} AtomicMake;
typedef enum
{
    READ_GET_TEX_IMAGE, READ_PIXELS, READ_PACK_BUFFER, READ_COPY_IMAGE, READ_COPY_TEX_SUB_IMAGE,
    READ_BLIT_FRAMEBUFFER, READ_AFTER_LEVEL_1_IS_REDEFINED,
    READ_COMPUTE_SHADER, READ_FRAGMENT_SHADER, READ_VERTEX_SHADER,
    READ_TEXEL_FETCH_AFTER_A_DRAW, /* an unrelated draw, then a draw that texelFetches every texel */
} AtomicRead;

static const char *ATOMIC_VS =
"#version 450\n"
"layout(location = 0) in vec2 p;\n"
"void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
static const char *ATOMIC_FS_11 =
"#version 450\n"
"out uint c;\n"
"void main() { c = 11u; }\n";
static const char *ATOMIC_ADD_CS =
"#version 450\n"
"layout(local_size_x = 1) in;\n"
"layout(r32ui, binding = 0) uniform uimage2D im;\n"
"uniform uint n;\n"
"void main() { imageAtomicAdd(im, ivec2(4, 4), n); }\n";
static const char *ATOMIC_ADD_3D_CS =
"#version 450\n"
"layout(local_size_x = 1) in;\n"
"layout(r32ui, binding = 0) uniform uimage3D im;\n"
"uniform uint n;\n"
"void main() { imageAtomicAdd(im, ivec3(4, 4, 0), n); }\n";
static const char *ATOMIC_ADD_FS =
"#version 450\n"
"layout(r32ui, binding = 0) uniform uimage2D im;\n"
"uniform uint n;\n"
"out vec4 c;\n"
"void main() { if (ivec2(gl_FragCoord.xy) == ivec2(4, 4)) imageAtomicAdd(im, ivec2(4, 4), n); c = vec4(0.0); }\n";

/* the readers in shaders: texels (4,4) and (0,0) into a storage buffer */
static const char *ATOMIC_READ_CS =
"#version 450\n"
"layout(local_size_x = 1) in;\n"
"layout(r32ui, binding = 0) uniform readonly uimage2D im;\n"
"layout(std430, binding = 0) buffer O { uint o[2]; };\n"
"void main() { o[0] = imageLoad(im, ivec2(4, 4)).x; o[1] = imageLoad(im, ivec2(0, 0)).x; }\n";
static const char *ATOMIC_READ_FS =
"#version 450\n"
"layout(r32ui, binding = 0) uniform readonly uimage2D im;\n"
"layout(std430, binding = 0) buffer O { uint o[2]; };\n"
"out vec4 c;\n"
"void main() {\n"
"    if (ivec2(gl_FragCoord.xy) == ivec2(0, 0)) { o[0] = imageLoad(im, ivec2(4, 4)).x; o[1] = imageLoad(im, ivec2(0, 0)).x; }\n"
"    c = vec4(0.0);\n"
"}\n";
static const char *ATOMIC_READ_VS =
"#version 450\n"
"layout(location = 0) in vec2 p;\n"
"layout(r32ui, binding = 0) uniform readonly uimage2D im;\n"
"layout(std430, binding = 0) buffer O { uint o[2]; };\n"
"void main() {\n"
"    if (gl_VertexID == 0) { o[0] = imageLoad(im, ivec2(4, 4)).x; o[1] = imageLoad(im, ivec2(0, 0)).x; }\n"
"    gl_Position = vec4(p, 0.0, 1.0);\n"
"}\n";
static const char *ATOMIC_FETCH_FS =
"#version 450\n"
"layout(binding = 0) uniform usampler2D smp;\n"
"out uint c;\n"
"void main() { c = texelFetch(smp, ivec2(gl_FragCoord.xy), 0).x; }\n";
static const char *ATOMIC_PLAIN_FS =
"#version 450\n"
"out vec4 c;\n"
"void main() { c = vec4(0.0); }\n";

static GLuint gpuWaits(void)
{
    GLuint v = 0;

    MGLget(NULL, MGL_STAT_GPU_WAITS, &v);
    return v;
}

/* Some of these shapes lose the atomics rarely, or not at all, unless other
   work shares the GPU, and which work matters per shape (see the tests).
   startGpuLoad runs this binary again as a child whose one test,
   atomics.gpu_load_for_other_tests, keeps the GPU busy until it is stopped. */
#define ATOMIC_LOAD_TEST "atomics.gpu_load_for_other_tests"

typedef enum
{
    LOAD_NONE,
    LOAD_FRAGMENT, /* full-screen draws with a long fragment loop */
    LOAD_COMPUTE,  /* long dispatches */
} AtomicLoad;

static pid_t startGpuLoad(AtomicLoad kind)
{
    extern char **environ;
    char exe[4096], ready[64] = "";
    char *argv[] = { exe, "--filter", ATOMIC_LOAD_TEST, NULL };
    char *envp[512];
    uint32_t len = sizeof exe;
    int n = 0, fds[2];
    posix_spawn_file_actions_t fa;
    pid_t pid = 0;

    if (kind == LOAD_NONE || getenv("MGL_IN_CHILD") || _NSGetExecutablePath(exe, &len) != 0 || pipe(fds) != 0)
        return 0;
    for (char **e = environ; *e && n < 500; e++)
        envp[n++] = *e;
    envp[n++] = "MGL_IN_CHILD=1";
    envp[n++] = kind == LOAD_COMPUTE ? "MGL_ATOMIC_GPU_LOAD=compute" : "MGL_ATOMIC_GPU_LOAD=fragment";
    envp[n] = NULL;

    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fds[1], 1);
    if (posix_spawn(&pid, exe, &fa, NULL, argv, envp) != 0)
        pid = 0;
    posix_spawn_file_actions_destroy(&fa);
    close(fds[1]);

    /* it says "load" on a line of its own once it draws; the harness's
       lines come before it. A child that ends, or says nothing for 60 s, is
       no load: it is stopped and 0 returned, which the caller fails on. It
       starts in well under a second, but a machine busy with other work has
       taken over 10 s. */
    bool loading = false;
    time_t until = time(NULL) + 60;

    for (size_t at = 0; pid && !loading; )
    {
        struct pollfd pfd = { fds[0], POLLIN, 0 };
        int left = (int)(until - time(NULL));
        char c;

        if (left <= 0 || poll(&pfd, 1, left * 1000) <= 0 || read(fds[0], &c, 1) != 1)
            break;
        if (c != '\n' && at < sizeof ready - 1)
        {
            ready[at++] = c;
            continue;
        }
        ready[at] = 0;
        loading = strcmp(ready, "load") == 0;
        at = 0;
    }
    close(fds[0]);
    if (pid && !loading)
    {
        kill(pid, SIGKILL);
        waitpid(pid, NULL, 0);
        pid = 0;
    }
    return pid;
}

static void stopGpuLoad(pid_t pid)
{
    if (pid > 0)
    {
        kill(pid, SIGKILL);
        waitpid(pid, NULL, 0);
    }
}

/* The load itself, the kind MGL_ATOMIC_GPU_LOAD names, sent as it goes, for
   at most 20 s. Started any other way it does nothing. */
GPU_TEST(atomics, gpu_load_for_other_tests)
{
    static const char *busy_fs =
    "#version 450\n"
    "out vec4 c;\n"
    "void main() {\n"
    "    vec2 p = gl_FragCoord.xy;\n"
    "    for (int i = 0; i < 256; i++) p = fract(p * 1.0001 + vec2(0.37, 0.61));\n"
    "    c = vec4(p, 0.0, 1.0);\n"
    "}\n";
    static const char *busy_cs =
    "#version 450\n"
    "layout(local_size_x = 64) in;\n"
    "layout(std430, binding = 3) buffer B { float v[]; };\n"
    "void main() {\n"
    "    float p = float(gl_GlobalInvocationID.x);\n"
    "    for (int i = 0; i < 4096; i++) p = fract(p * 1.0001 + 0.37);\n"
    "    v[gl_GlobalInvocationID.x] = p;\n"
    "}\n";
    const char *kind = getenv("MGL_ATOMIC_GPU_LOAD");

    if (!kind)
        return;

    bool compute = strcmp(kind, "compute") == 0;
    char log[1024] = "";
    GLuint prog, vbo = 0, vao = 0, tex = 0, fbo = 0, buf = 0;

    if (compute)
    {
        prog = mgl_build_compute_program(busy_cs, log, sizeof log);
        glGenBuffers(1, &buf);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
        glBufferData(GL_SHADER_STORAGE_BUFFER, 65536 * sizeof(float), NULL, GL_DYNAMIC_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, buf);
    }
    else
    {
        prog = mgl_build_program(ATOMIC_VS, busy_fs, log, sizeof log);
        vao = mgl_fullscreen_quad(&vbo);
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1024, 1024);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        glViewport(0, 0, 1024, 1024);
        glBindVertexArray(vao);
    }
    glUseProgram(prog);

    time_t until = time(NULL) + 20;

    for (int i = 0; time(NULL) < until; i++)
    {
        if (compute)
            glDispatchCompute(1024, 1, 1);
        else
            glDrawArrays(GL_TRIANGLES, 0, 6);
        glFlush();
        if (i == 0)
        {
            write(1, "load\n", 5);
        }
        if (i % 8 == 7)
            glFinish();
    }
}

typedef struct
{
    GLuint draw, add, fragmentAdd, reader;
    GLuint vao, vbo;
    GLuint other, otherFbo;   /* an RGBA8 target for the draws that only run shaders */
    GLuint plain;             /* draws nothing of note, into otherFbo */
    GLuint fetched, fetchFbo; /* an R32UI target a texelFetch draw copies the texture into */
} AtomicKit;

/* The texture tex (target), attached to the bound framebuffer fbo, read back
   by how into got; texels (4,4) and (0,0) of slice 0 end up in got[36] and
   got[0]. Returns the GPU waits the read made, not counting those that only
   fetch a copy's result afterwards. */
static GLuint readAtomicTarget(AtomicRead how, const AtomicKit *k, GLenum target, GLuint tex, GLuint fbo,
                               GLuint got[128])
{
    GLuint dst = 0, pbo = 0, dfbo = 0, ssbo = 0;
    GLuint waits = gpuWaits();

    if (how == READ_COPY_IMAGE || how == READ_COPY_TEX_SUB_IMAGE || how == READ_BLIT_FRAMEBUFFER)
    {
        glGenTextures(1, &dst);
        glBindTexture(GL_TEXTURE_2D, dst);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 8, 8);
    }
    /* the shader readers write what they see to a buffer; the texelFetch
       draw writes it to k->fetched */
    if (how >= READ_COMPUTE_SHADER && how != READ_TEXEL_FETCH_AFTER_A_DRAW)
    {
        static const GLuint zero[2] = { 0, 0 };

        glGenBuffers(1, &ssbo);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof zero, zero, GL_DYNAMIC_READ);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
        glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32UI);
    }
    waits = gpuWaits();

    switch (how)
    {
    case READ_GET_TEX_IMAGE:
        glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
        glBindTexture(target, tex);
        glGetTexImage(target, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, got);
        break;
    case READ_PIXELS:
        /* a read through a framebuffer attachment */
        glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT);
        glReadPixels(0, 0, 8, 8, GL_RED_INTEGER, GL_UNSIGNED_INT, got);
        break;
    case READ_PACK_BUFFER:
        glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_PIXEL_BUFFER_BARRIER_BIT);
        glGenBuffers(1, &pbo);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo);
        glBufferData(GL_PIXEL_PACK_BUFFER, 64 * sizeof(GLuint), NULL, GL_STREAM_READ);
        glReadPixels(0, 0, 8, 8, GL_RED_INTEGER, GL_UNSIGNED_INT, NULL);
        waits = gpuWaits() - waits;
        glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 0, 64 * sizeof(GLuint), got);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        glDeleteBuffers(1, &pbo);
        return waits;
    case READ_COPY_IMAGE:
        /* no bit names glCopyImageSubData */
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        glCopyImageSubData(tex, target, 0, 0, 0, 0, dst, GL_TEXTURE_2D, 0, 0, 0, 0, 8, 8, 1);
        break;
    case READ_COPY_TEX_SUB_IMAGE:
        glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT | GL_TEXTURE_UPDATE_BARRIER_BIT);
        glBindTexture(GL_TEXTURE_2D, dst);
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 8, 8);
        break;
    case READ_BLIT_FRAMEBUFFER:
        glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT);
        glGenFramebuffers(1, &dfbo);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, dfbo);
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dst, 0);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
        glBlitFramebuffer(0, 0, 8, 8, 0, 0, 8, 8, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        break;
    case READ_AFTER_LEVEL_1_IS_REDEFINED:
        /* a level the texture did not have: Metal's texture is made again,
           and level 0 copied across into it */
        glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 1, GL_R32UI, 4, 4, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, NULL);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, got);
        break;
    case READ_COMPUTE_SHADER:
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        glUseProgram(k->reader);
        glDispatchCompute(1, 1, 1);
        break;
    case READ_TEXEL_FETCH_AFTER_A_DRAW:
        /* the image unit made read-only, as a reader would; Metal misses the
           atomics more often after it (16 to 18 of 400 rounds without the
           ordering, against 1 of 400 without this step) */
        glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32UI);
        /* the draw before the barrier is the encoder the barrier sees open */
        glBindFramebuffer(GL_FRAMEBUFFER, k->otherFbo);
        glUseProgram(k->plain);
        glBindVertexArray(k->vao);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
        glBindFramebuffer(GL_FRAMEBUFFER, k->fetchFbo);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex);
        glUseProgram(k->reader);
        glUniform1i(glGetUniformLocation(k->reader, "smp"), 0);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glBindTexture(GL_TEXTURE_2D, 0);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        waits = gpuWaits() - waits;
        /* fetch what the draw copied */
        glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
        glBindTexture(GL_TEXTURE_2D, k->fetched);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, got);
        return waits;
    case READ_FRAGMENT_SHADER:
    case READ_VERTEX_SHADER:
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        glBindFramebuffer(GL_FRAMEBUFFER, k->otherFbo);
        glUseProgram(k->reader);
        glBindVertexArray(k->vao);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        break;
    }
    waits = gpuWaits() - waits;

    if (dst)
    {
        /* the copy was the read under test; this only fetches its result */
        glFinish();
        glBindTexture(GL_TEXTURE_2D, dst);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, got);
        if (dfbo)
            glDeleteFramebuffers(1, &dfbo);
        glDeleteTextures(1, &dst);
    }
    if (ssbo)
    {
        GLuint o[2] = { 0, 0 };

        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof o, o);
        got[4 * 8 + 4] = o[0];
        got[0] = o[1];
        glDeleteBuffers(1, &ssbo);
    }
    return waits;
}

static void checkAtomicReadBack(AtomicMake make, AtomicRead how, const char *what, AtomicLoad load)
{
    char log[2048] = "";
    AtomicKit k = {0};

    k.draw = mgl_build_program(ATOMIC_VS, ATOMIC_FS_11, log, sizeof log);
    k.add = mgl_build_compute_program(ATOMIC_ADD_CS, log, sizeof log);
    k.fragmentAdd = mgl_build_program(ATOMIC_VS, ATOMIC_ADD_FS, log, sizeof log);
    k.reader = how == READ_COMPUTE_SHADER ? mgl_build_compute_program(ATOMIC_READ_CS, log, sizeof log) :
               how == READ_FRAGMENT_SHADER ? mgl_build_program(ATOMIC_VS, ATOMIC_READ_FS, log, sizeof log) :
               how == READ_VERTEX_SHADER ? mgl_build_program(ATOMIC_READ_VS, ATOMIC_PLAIN_FS, log, sizeof log) :
               how == READ_TEXEL_FETCH_AFTER_A_DRAW ? mgl_build_program(ATOMIC_VS, ATOMIC_FETCH_FS, log, sizeof log) : 1;
    k.plain = mgl_build_program(ATOMIC_VS, ATOMIC_PLAIN_FS, log, sizeof log);

    CHECK_MSG(k.draw && k.add && k.fragmentAdd && k.reader && k.plain, "%s: programs did not build: %s", what, log);
    if (!k.draw || !k.add || !k.fragmentAdd || !k.reader || !k.plain)
        return;

    k.vao = mgl_fullscreen_quad(&k.vbo);
    glGenTextures(1, &k.other);
    glBindTexture(GL_TEXTURE_2D, k.other);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
    glGenFramebuffers(1, &k.otherFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, k.otherFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, k.other, 0);
    glGenTextures(1, &k.fetched);
    glBindTexture(GL_TEXTURE_2D, k.fetched);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 8, 8);
    glGenFramebuffers(1, &k.fetchFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, k.fetchFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, k.fetched, 0);

    GLenum target = make == MAKE_COMPUTE_ON_SLICE || make == MAKE_COMPUTE_ON_3D ? GL_TEXTURE_3D : GL_TEXTURE_2D;
    /* a synchronous read into client memory waits for its own copy: once,
       or once a slice for the two slices of a 3D texture */
    GLuint ownWaits = how == READ_GET_TEX_IMAGE || how == READ_PIXELS || how == READ_AFTER_LEVEL_1_IS_REDEFINED;

    if (ownWaits && target == GL_TEXTURE_3D)
        ownWaits = 2;
    /* making a texture again for atomics, on its first use as an image, waits
       twice (remake:atomic:formatViews:, older than this ordering) */
    if (make == MAKE_FRAGMENT_FIRST_USE || make == MAKE_FRAGMENT_FLUSHED_FIRST_USE)
        ownWaits += 2;
    GLuint add = make == MAKE_COMPUTE_ON_3D ? mgl_build_compute_program(ATOMIC_ADD_3D_CS, log, sizeof log) : k.add;

    CHECK_MSG(add != 0, "%s: the 3D add did not build: %s", what, log);

    bool firstUse = make == MAKE_FRAGMENT_FIRST_USE || make == MAKE_FRAGMENT_FLUSHED_FIRST_USE;
    bool fragment = firstUse || make == MAKE_FRAGMENT_FLUSHED;
    GLuint base = make == MAKE_COMPUTE_ON_CLEARED ? 9u : 11u;
    pid_t loader = startGpuLoad(load);

    CHECK_MSG(load == LOAD_NONE || loader > 0, "%s: the GPU load did not start", what);
    /* a loaded shape can lose as few as 1 round in 40 without its fix */
    int rounds = load ? 3 * ATOMIC_ROUNDS : ATOMIC_ROUNDS;
    /* a render read after compute atomics, with a draw in between, is the
       rarest loss: 9 to 34 of 300 rounds without the fix, under load */
    if (how == READ_TEXEL_FETCH_AFTER_A_DRAW)
        rounds = 300;
    int lost = 0, waited = 0;

    for (int round = 0; round < rounds; round++)
    {
        static const GLuint nine[4] = { 9, 0, 0, 0 };
        GLuint tex = 0, fbo = 0, got[128] = {0};

        glGenTextures(1, &tex);
        glBindTexture(target, tex);
        glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        if (target == GL_TEXTURE_3D)
            glTexStorage3D(GL_TEXTURE_3D, 1, GL_R32UI, 8, 8, 2);
        else if (how == READ_AFTER_LEVEL_1_IS_REDEFINED)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_R32UI, 8, 8, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, NULL);
        else
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 8, 8);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        if (target == GL_TEXTURE_3D)
            glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex, 0, 0);
        else
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        glViewport(0, 0, 8, 8);

        /* one dispatch first, so the texture is already made for image
           writes and atomics, and nothing is left queued; on first use the
           texture's first use as an image is the draw that adds */
        glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
        if (!firstUse)
        {
            glUseProgram(k.add);
            glUniform1ui(glGetUniformLocation(k.add, "n"), 0u);
            glDispatchCompute(1, 1, 1);
        }
        glFinish();

        GLuint before = gpuWaits();

        glClearBufferuiv(GL_COLOR, 0, nine);
        glBindVertexArray(k.vao);
        if (make != MAKE_COMPUTE_ON_CLEARED)
        {
            glUseProgram(k.draw);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }

        if (fragment)
        {
            glBindFramebuffer(GL_FRAMEBUFFER, k.otherFbo);
            glUseProgram(k.fragmentAdd);
            glUniform1ui(glGetUniformLocation(k.fragmentAdd, "n"), 100u);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            /* the pass ends and is sent before the barrier */
            if (make != MAKE_FRAGMENT_FIRST_USE)
                glFlush();
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        }
        else
        {
            if (make == MAKE_COMPUTE_ON_3D)
                glBindImageTexture(0, tex, 0, GL_TRUE, 0, GL_READ_WRITE, GL_R32UI);
            glUseProgram(add);
            glUniform1ui(glGetUniformLocation(add, "n"), 100u);
            glDispatchCompute(1, 1, 1);
        }

        GLuint waits = gpuWaits() - before + readAtomicTarget(how, &k, target, tex, fbo, got);

        if (waits > ownWaits && !waited++)
            CHECK_MSG(0, "%s, round %d: %u GPU waits, expected %u", what, round, waits, ownWaits);

        if (got[4 * 8 + 4] != base + 100u || got[0] != base)
        {
            if (!lost)
                CHECK_MSG(0, "%s, round %d: texel (4,4) %u and (0,0) %u, expected %u and %u",
                          what, round, got[4 * 8 + 4], got[0], base + 100u, base);
            lost++;
        }

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &tex);
    }
    stopGpuLoad(loader);
    CHECK_MSG(lost == 0, "%s: %d of %d rounds read back without the atomic add", what, lost, rounds);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glUseProgram(0);
    glDeleteFramebuffers(1, &k.otherFbo);
    glDeleteTextures(1, &k.other);
    glDeleteFramebuffers(1, &k.fetchFbo);
    glDeleteTextures(1, &k.fetched);
    glDeleteProgram(k.plain);
    glDeleteVertexArrays(1, &k.vao);
    glDeleteBuffers(1, &k.vbo);
    glDeleteProgram(k.draw);
    glDeleteProgram(k.add);
    glDeleteProgram(k.fragmentAdd);
    if (k.reader != 1)
        glDeleteProgram(k.reader);
    if (add != k.add)
        glDeleteProgram(add);
}

GPU_TEST(atomics, image_add_is_read_back_after_a_barrier_alone)
{
    checkAtomicReadBack(MAKE_COMPUTE, READ_GET_TEX_IMAGE, "glGetTexImage", LOAD_NONE);
}

GPU_TEST(atomics, image_add_is_seen_by_read_pixels)
{
    checkAtomicReadBack(MAKE_COMPUTE, READ_PIXELS, "glReadPixels", LOAD_NONE);
}

GPU_TEST(atomics, image_add_is_seen_by_a_pack_buffer_read)
{
    checkAtomicReadBack(MAKE_COMPUTE, READ_PACK_BUFFER, "glReadPixels into a pack buffer", LOAD_NONE);
}

GPU_TEST(atomics, image_add_is_seen_by_copy_image_sub_data)
{
    checkAtomicReadBack(MAKE_COMPUTE, READ_COPY_IMAGE, "glCopyImageSubData", LOAD_NONE);
}

GPU_TEST(atomics, image_add_is_seen_by_copy_tex_sub_image)
{
    checkAtomicReadBack(MAKE_COMPUTE, READ_COPY_TEX_SUB_IMAGE, "glCopyTexSubImage2D", LOAD_NONE);
}

GPU_TEST(atomics, image_add_is_seen_by_blit_framebuffer)
{
    checkAtomicReadBack(MAKE_COMPUTE, READ_BLIT_FRAMEBUFFER, "glBlitFramebuffer", LOAD_NONE);
}

/* the driver's own copy, when the texture is made again for a new level */
GPU_TEST(atomics, image_add_is_kept_when_another_level_is_defined)
{
    checkAtomicReadBack(MAKE_COMPUTE, READ_AFTER_LEVEL_1_IS_REDEFINED, "a level defined after the add", LOAD_NONE);
}

/* an unlayered binding of one slice of a 3D texture works on a 2D copy of the
   slice, which the driver copies back into the texture */
GPU_TEST(atomics, image_add_on_one_slice_of_a_3d_texture_is_kept)
{
    checkAtomicReadBack(MAKE_COMPUTE_ON_SLICE, READ_GET_TEX_IMAGE, "one slice of a 3D texture", LOAD_NONE);
}

/* the other way round: atomics on the whole 3D texture, then a read through
   an unlayered binding of slice 0, which copies the slice into its 2D copy */
GPU_TEST(atomics, image_add_on_a_3d_texture_is_seen_through_one_slice)
{
    checkAtomicReadBack(MAKE_COMPUTE_ON_3D, READ_COMPUTE_SHADER, "a 3D texture read through one slice", LOAD_NONE);
}

/* A fragment shader's atomics, its pass sent (glFlush) before the barrier:
   Metal misses them even in a shader read in the next command buffer */
GPU_TEST(atomics, fragment_image_add_is_seen_by_a_compute_read_after_a_flush)
{
    checkAtomicReadBack(MAKE_FRAGMENT_FLUSHED, READ_COMPUTE_SHADER, "fragment add, flush, compute read", LOAD_FRAGMENT);
}

/* A guard: with the barrier's ordering removed this one still passed, alone
   and under either load (14 of 14 runs), but it holds the ordering to a
   draw's fragment reads as well. */
GPU_TEST(atomics, fragment_image_add_is_seen_by_a_fragment_read_after_a_flush)
{
    checkAtomicReadBack(MAKE_FRAGMENT_FLUSHED, READ_FRAGMENT_SHADER, "fragment add, flush, fragment read", LOAD_FRAGMENT);
}

/* Not a guard: without the barrier's ordering a vertex read lost 3 to 7 of 40
   rounds alone and 77 to 95 of 120 under fragment load. An earlier set of
   three runs alone lost none: the rate depends on what else the GPU is
   doing, hence the load. */
GPU_TEST(atomics, fragment_image_add_is_seen_by_a_vertex_read_after_a_flush)
{
    checkAtomicReadBack(MAKE_FRAGMENT_FLUSHED, READ_VERTEX_SHADER, "fragment add, flush, vertex read", LOAD_FRAGMENT);
}

/* A compute shader's atomics, then a render pass reading the texture: Metal
   misses them (2968 of 3000 across a commit). The draw in between is what the
   barrier sees open, so its fence does not cover the dispatch. Without the
   barrier keying on compute atomics: 19 to 300 of 300 rounds lost under
   compute load (5 of 5 runs); 2 to 13 of 300 under fragment load, and 0 of 40
   in some runs alone. */
GPU_TEST(atomics, image_add_is_seen_by_a_texel_fetch_after_a_barrier)
{
    checkAtomicReadBack(MAKE_COMPUTE_ON_CLEARED, READ_TEXEL_FETCH_AFTER_A_DRAW, "compute add, draw, barrier, texelFetch",
                        LOAD_COMPUTE);
}

/* First use as an image: the draw's own setup makes the texture again for
   atomics and commits, after the draw was stamped, so that commit's
   completion must not count for the draw's atomics. Without the restamp at
   the commit, 116 to 120 of 120 rounds lost in both (5 of 5 runs); without
   its gpu_epoch++, 113 to 120 in the first (the second's barrier orders
   it anyway). */
GPU_TEST(atomics, fragment_image_add_on_first_use_is_read_back)
{
    checkAtomicReadBack(MAKE_FRAGMENT_FIRST_USE, READ_GET_TEX_IMAGE, "fragment add on first use, glGetTexImage", LOAD_FRAGMENT);
}

GPU_TEST(atomics, fragment_image_add_on_first_use_is_seen_by_a_compute_read_after_a_flush)
{
    checkAtomicReadBack(MAKE_FRAGMENT_FLUSHED_FIRST_USE, READ_COMPUTE_SHADER,
                        "fragment add on first use, flush, compute read", LOAD_FRAGMENT);
}

/* Deterministic twins of the loaded tests: they count the orderings the
   library inserts (MGL_STAT_ATOMIC_ORDERINGS) instead of looking for lost
   data, so they need no load. The loaded tests remain the evidence that an
   ordering protects the data. */
static const char *ATOMIC_STORE_CS =
"#version 450\n"
"layout(local_size_x = 1) in;\n"
"layout(r32ui, binding = 0) uniform uimage2D im;\n"
"void main() { imageStore(im, ivec2(4, 4), uvec4(7u)); }\n";

static GLuint atomicOrderings(void)
{
    GLuint v = 0;

    MGLget(NULL, MGL_STAT_ATOMIC_ORDERINGS, &v);
    return v;
}

typedef enum { WORK_DISPATCH_ADD, WORK_DISPATCH_STORE, WORK_DRAW_ADD, WORK_DRAW_PLAIN } AtomicWork;

/* the work, then a barrier: the orderings the barrier inserted, after
   checking the work itself inserted none and a second barrier adds none */
static GLuint orderingsAtBarrier(AtomicWork work, GLuint tex, GLuint prog, const char *what)
{
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glUseProgram(prog);
    glFinish();

    GLuint before = atomicOrderings();

    if (work == WORK_DISPATCH_ADD || work == WORK_DISPATCH_STORE)
        glDispatchCompute(1, 1, 1);
    else
        glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_MSG(atomicOrderings() == before, "%s: the work itself ordered", what);

    GLuint mid = atomicOrderings();

    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    GLuint ordered = atomicOrderings() - mid;

    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    CHECK_MSG(atomicOrderings() - mid == ordered, "%s: a second barrier ordered again", what);
    glFinish();
    return ordered;
}

/* Twin of image_add_is_seen_by_a_texel_fetch_after_a_barrier and of the
   fragment-atomics reads after a flush: a barrier orders once after a
   dispatch or a draw with image atomics, never after one without, and a
   second barrier does not order again. With the barrier keyed on draws only
   the dispatch case orders 0 times; with the restamp at every ordering point
   (af8a895) every second barrier ordered again. */
GPU_TEST(atomics, a_barrier_orders_once_after_image_atomics_and_only_then)
{
    char log[2048] = "";
    GLuint add = mgl_build_compute_program(ATOMIC_ADD_CS, log, sizeof log);
    GLuint store = mgl_build_compute_program(ATOMIC_STORE_CS, log, sizeof log);
    GLuint fadd = mgl_build_program(ATOMIC_VS, ATOMIC_ADD_FS, log, sizeof log);
    GLuint plain = mgl_build_program(ATOMIC_VS, ATOMIC_PLAIN_FS, log, sizeof log);
    GLuint vbo = 0, vao = mgl_fullscreen_quad(&vbo), tex = 0, target = 0, fbo = 0;

    CHECK_MSG(add && store && fadd && plain, "programs: %s", log);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 8, 8);
    glGenTextures(1, &target);
    glBindTexture(GL_TEXTURE_2D, target);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
    glBindTexture(GL_TEXTURE_2D, 0);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target, 0);
    glViewport(0, 0, 8, 8);
    glBindVertexArray(vao);

    /* made for image atomics once, so no case pays for a first use */
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glUseProgram(add);
    glUniform1ui(glGetUniformLocation(add, "n"), 1u);
    glDispatchCompute(1, 1, 1);
    glUseProgram(fadd);
    glUniform1ui(glGetUniformLocation(fadd, "n"), 1u);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();

    CHECK_EQ_UINT(orderingsAtBarrier(WORK_DISPATCH_ADD, tex, add, "a dispatch with image atomics"), 1);
    CHECK_EQ_UINT(orderingsAtBarrier(WORK_DISPATCH_STORE, tex, store, "a dispatch with an image store"), 0);
    CHECK_EQ_UINT(orderingsAtBarrier(WORK_DRAW_ADD, tex, fadd, "a draw with image atomics"), 1);
    CHECK_EQ_UINT(orderingsAtBarrier(WORK_DRAW_PLAIN, tex, plain, "a draw without images"), 0);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &target);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(add);
    glDeleteProgram(store);
    glDeleteProgram(fadd);
    glDeleteProgram(plain);
}

/* Twin of the first-use tests: the draw's setup makes the texture again for
   atomics and commits after the draw was stamped. Once that commit has
   completed (the 100 ms sleep; it is short work), a barrier must still
   order, the draw's atomics being on the live buffer. Without the restamp at
   the commit, or without its gpu_epoch++, 5 of 5 barriers did not order (3
   of 3 runs). */
GPU_TEST(atomics, a_barrier_orders_after_fragment_atomics_on_first_use)
{
    static const GLuint nine[4] = { 9, 0, 0, 0 };
    char log[2048] = "";
    GLuint fadd = mgl_build_program(ATOMIC_VS, ATOMIC_ADD_FS, log, sizeof log);
    GLuint draw = mgl_build_program(ATOMIC_VS, ATOMIC_FS_11, log, sizeof log);
    GLuint vbo = 0, vao = mgl_fullscreen_quad(&vbo), other = 0, otherFbo = 0;
    int unordered = 0;

    CHECK_MSG(fadd && draw, "programs: %s", log);
    glGenTextures(1, &other);
    glBindTexture(GL_TEXTURE_2D, other);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8);
    glBindTexture(GL_TEXTURE_2D, 0);
    glGenFramebuffers(1, &otherFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, otherFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, other, 0);
    glViewport(0, 0, 8, 8);
    glBindVertexArray(vao);

    for (int round = 0; round < 5; round++)
    {
        GLuint tex = 0, fbo = 0, before = 0;

        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 8, 8);
        glBindTexture(GL_TEXTURE_2D, 0);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
        glFinish();

        /* drawn into, then its first use as an image */
        glClearBufferuiv(GL_COLOR, 0, nine);
        glUseProgram(draw);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glBindFramebuffer(GL_FRAMEBUFFER, otherFbo);
        glUseProgram(fadd);
        glUniform1ui(glGetUniformLocation(fadd, "n"), 1u);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        usleep(100 * 1000);

        before = atomicOrderings();
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
        unordered += atomicOrderings() == before;
        glFinish();
        glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &tex);
    }
    CHECK_MSG(unordered == 0, "%d of 5 barriers after first-use atomics did not order", unordered);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &otherFbo);
    glDeleteTextures(1, &other);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(fadd);
    glDeleteProgram(draw);
}

/* The atomics' signal on a command buffer that fails. A later read orders
   after it with a wait on the GPU (settleAtomicsOf:), which only the signal
   releases. Reported ignored (code 4) the buffer's signals are left out, as
   Metal never runs an ignored buffer, and only the raise from the CPU at its
   completion (signal:value:'s promise) releases the wait: without it the
   read held the queue until the system killed the waiting buffer (5 s).
   Reported failed after a hang (code 0) the GPU did run the signal: a guard.
   The read must return in well under a second, the wait be made at most once
   (MGL_STAT_ATOMIC_ORDERINGS; none if the buffer is already done, which is
   then noted), and no GL error be raised: a lost buffer is
   reported on stderr and in MGL_STAT_QUEUE_RESETS, not to GL (GL 4.6 core
   section 2.3.2, NO_RESET_NOTIFICATION). The data is not checked: a failed
   buffer's work is undefined. */
static void checkAtomicsOnAFailedBuffer(unsigned code)
{
    static const char *busy_cs =
    "#version 450\n"
    "layout(local_size_x = 64) in;\n"
    "layout(std430, binding = 3) buffer B { float v[]; };\n"
    "void main() {\n"
    "    float p = float(gl_GlobalInvocationID.x);\n"
    "    for (int i = 0; i < 4096; i++) p = fract(p * 1.0001 + 0.37);\n"
    "    v[gl_GlobalInvocationID.x] = p;\n"
    "}\n";
    char log[2048] = "";
    GLuint add = mgl_build_compute_program(ATOMIC_ADD_CS, log, sizeof log);
    GLuint busy = mgl_build_compute_program(busy_cs, log, sizeof log);
    GLuint tex = 0, buf = 0, got[64], before = 0, after = 0;
    struct timespec t0, t1;

    CHECK_MSG(add && busy, "programs: %s", log);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 8, 8);
    glGenBuffers(1, &buf);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, 65536 * sizeof(float), NULL, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, buf);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glUseProgram(add);
    glUniform1ui(glGetUniformLocation(add, "n"), 1u);
    glDispatchCompute(1, 1, 1);
    glFinish();

    /* the atomics, then long work, so the buffer is still running when the
       read is recorded; no program with atomics is current at its commit,
       so nothing is stamped again after it */
    MGLset(NULL, MGL_TEST_FAIL_COMPLETION_CODE, code);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETIONS, 1);
    glDispatchCompute(1, 1, 1);
    glUseProgram(busy);
    glDispatchCompute(1024, 1, 1);
    glUseProgram(0);
    glFlush();
    MGLset(NULL, MGL_TEST_FAIL_COMPLETIONS, 0);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETION_CODE, 0);

    MGLget(NULL, MGL_STAT_ATOMIC_ORDERINGS, &before);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, got);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    MGLget(NULL, MGL_STAT_ATOMIC_ORDERINGS, &after);

    double secs = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) / 1e9;

    // a bound: the busy dispatch only makes it likely that the buffer is still
    // running at the read; if it is done the read needs no ordering, and so
    // this run cannot tell whether the lost signal would have been raised
    CHECK_MSG(after - before <= 1, "code %u: %u orderings before the read, want at most 1", code, after - before);
    if (after == before)
        printf("    note: code %u: the buffer finished before the read, too soon to tell\n", code);
    CHECK_MSG(secs < 1.0, "code %u: the read took %.2f s: the lost signal was not raised", code, secs);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glBindTexture(GL_TEXTURE_2D, 0);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(1, &buf);
    glDeleteProgram(add);
    glDeleteProgram(busy);
}

GPU_TEST(atomics, a_read_after_atomics_on_an_ignored_buffer_does_not_hang)
{
    checkAtomicsOnAFailedBuffer(4);
}

GPU_TEST(atomics, a_read_after_atomics_on_a_failed_buffer_does_not_hang)
{
    checkAtomicsOnAFailedBuffer(0);
}

/* Under the switch's code 4 the buffer is reported ignored but really runs.
   A barrier after atomics signals and waits in that same buffer
   (orderAfterAtomics); the signal is left out as an ignored buffer's are, so
   the wait must be too, or the buffer waits on itself until the system kills
   it after 5 s. A real ignored buffer never runs, so never waits. */
GPU_TEST(atomics, a_barrier_after_atomics_on_an_ignored_buffer_does_not_wait_on_itself)
{
    char log[2048] = "";
    GLuint add = mgl_build_compute_program(ATOMIC_ADD_CS, log, sizeof log);
    GLuint tex = 0, before = 0, after = 0;
    struct timespec t0, t1;

    CHECK_MSG(add != 0, "program: %s", log);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 8, 8);
    glBindTexture(GL_TEXTURE_2D, 0);
    glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glUseProgram(add);
    glUniform1ui(glGetUniformLocation(add, "n"), 1u);
    glDispatchCompute(1, 1, 1);
    glFinish();

    MGLget(NULL, MGL_STAT_ATOMIC_ORDERINGS, &before);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETION_CODE, 4);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETIONS, 1);
    glDispatchCompute(1, 1, 1);
    glUseProgram(0);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    glFlush();
    MGLset(NULL, MGL_TEST_FAIL_COMPLETIONS, 0);
    MGLset(NULL, MGL_TEST_FAIL_COMPLETION_CODE, 0);
    glFinish();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    MGLget(NULL, MGL_STAT_ATOMIC_ORDERINGS, &after);

    double secs = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) / 1e9;

    CHECK_MSG(after - before == 1, "%u orderings at the barrier, want 1 (the shape is gone)", after - before);
    CHECK_MSG(secs < 1.0, "the ignored buffer took %.2f s: it waited on its own signal", secs);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glDeleteTextures(1, &tex);
    glDeleteProgram(add);
}

/* Guard: a pack-buffer read of an R32UI attachment drawn by a program with no
   atomics -- an object-id picking buffer -- must not wait for the GPU. It
   failed against a CPU wait keyed on the R32 formats; with the ordering on
   the GPU it guards against a CPU wait coming back. */
GPU_TEST(atomics, a_pack_buffer_read_of_r32ui_without_atomics_does_not_wait)
{
    char log[2048] = "";
    GLuint draw = mgl_build_program(ATOMIC_VS, ATOMIC_FS_11, log, sizeof log);

    CHECK_MSG(draw != 0, "program did not build: %s", log);
    if (!draw)
        return;

    GLuint vbo = 0, tex = 0, fbo = 0, pbo = 0;
    GLuint vao = mgl_fullscreen_quad(&vbo);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 8, 8);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    glViewport(0, 0, 8, 8);
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_PACK_BUFFER, 64 * sizeof(GLuint), NULL, GL_STREAM_READ);
    glFinish();

    GLuint waits = 0, after = 0;

    glUseProgram(draw);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    MGLget(NULL, MGL_STAT_GPU_WAITS, &waits);
    glReadPixels(0, 0, 8, 8, GL_RED_INTEGER, GL_UNSIGNED_INT, NULL);
    MGLget(NULL, MGL_STAT_GPU_WAITS, &after);

    CHECK_MSG(after == waits, "glReadPixels into a pack buffer waited for the GPU %u time(s)", after - waits);

    GLuint got[64] = {0};

    glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 0, sizeof got, got);
    CHECK_EQ_UINT(11u, got[4 * 8 + 4]);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());

    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glUseProgram(0);
    glDeleteBuffers(1, &pbo);
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &tex);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(draw);
}

// The CTS "all targets" shape: every atomic operation on one texel of a 3D
// and an array image. A hang here is the compare-and-swap loop.
static const char *ALL_TARGETS_CS =
"#version 310 es\n"
"#extension GL_OES_shader_image_atomic : require\n"
"layout(local_size_x = 4) in;\n"

"layout(r32i, binding = 2) uniform highp iimage3D vol;\n"
"layout(r32i, binding = 3) uniform highp iimage2DArray arr;\n"
"layout(std430, binding = 0) buffer Out { ivec4 ok[4]; };\n"
"int run(int which, ivec3 c) {\n"
"  int bad = 0;\n"
"  if (which == 1) {\n"
"    imageAtomicExchange(vol, c, 0);\n"
"    if (imageAtomicAdd(vol, c, 2) != 0) bad = 1;\n"
"    if (imageAtomicCompSwap(vol, c, 2, 6) != 2) bad = 2;\n"
"    if (imageAtomicExchange(vol, c, 0) != 6) bad = 3;\n"
"  } else {\n"
"    imageAtomicExchange(arr, c, 0);\n"
"    if (imageAtomicAdd(arr, c, 2) != 0) bad = 1;\n"
"    if (imageAtomicCompSwap(arr, c, 2, 6) != 2) bad = 2;\n"
"    if (imageAtomicExchange(arr, c, 0) != 6) bad = 3;\n"
"  }\n"
"  return bad;\n"
"}\n"
"void main() {\n"
"  int i = int(gl_GlobalInvocationID.x);\n"
"  ivec3 c = ivec3(i, 0, 1);\n"
"  ok[i] = ivec4(0, run(1, c), run(2, c), 7);\n"
"}\n";

GPU_TEST(atomics, image_ops_on_3d_and_array)
{
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(ALL_TARGETS_CS, log, sizeof log);

    CHECK_MSG(prog != 0, "compute program did not build: %s", log);
    if (!prog)
        return;

    GLenum targets[3] = { GL_TEXTURE_CUBE_MAP, GL_TEXTURE_3D, GL_TEXTURE_2D_ARRAY };
    GLuint units[3] = { 0, 2, 3 };
    GLuint tex[3];

    glGenTextures(3, tex);

    for (int t = 0; t < 3; t++)
    {
        glBindTexture(targets[t], tex[t]);
        glTexParameteri(targets[t], GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(targets[t], GL_TEXTURE_MAG_FILTER, GL_NEAREST);

        if (targets[t] == GL_TEXTURE_CUBE_MAP)
            glTexStorage2D(targets[t], 1, GL_R32I, 4, 4);
        else
            glTexStorage3D(targets[t], 1, GL_R32I, 4, 1, 2);

        glBindImageTexture(units[t], tex[t], 0, GL_TRUE, 0, GL_READ_WRITE, GL_R32I);
    }

    GLint zero[16] = {0};
    GLuint buf = 0;

    glGenBuffers(1, &buf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof zero, zero, GL_DYNAMIC_DRAW);

    glUseProgram(prog);
    glDispatchCompute(1, 1, 1);
    CHECK_EQ_UINT(GL_NO_ERROR, glGetError());
    glFinish();

    GLint got[16] = {0};

    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof got, got);

    for (int i = 0; i < 4; i++)
        CHECK_MSG(got[i * 4] == 0 && got[i * 4 + 1] == 0 && got[i * 4 + 2] == 0 && got[i * 4 + 3] == 7,
                  "texel %d: cube %d, 3D %d, array %d (0 is right), marker %d",
                  i, got[i * 4], got[i * 4 + 1], got[i * 4 + 2], got[i * 4 + 3]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteTextures(3, tex);
    glDeleteBuffers(1, &buf);
}

// Two counters on two bindings, counted up and down across many work groups:
// every invocation gets its own number from each.
GPU_TEST(atomics, counters_on_two_bindings_hand_out_unique_numbers)
{
    static const char *CS =
        "#version 460\n"
        "layout(local_size_x = 4, local_size_y = 3, local_size_z = 2) in;\n"
        "layout(std430, binding = 0) buffer Output { uint inc_data[576]; uint dec_data[576]; };\n"
        "layout(binding = 0, offset = 0) uniform atomic_uint g_inc_counter;\n"
        "layout(binding = 1, offset = 0) uniform atomic_uint g_dec_counter;\n"
        "void main() {\n"
        "  const uint index = atomicCounterIncrement(g_inc_counter);\n"
        "  inc_data[index] = index;\n"
        "  dec_data[index] = atomicCounterDecrement(g_dec_counter);\n"
        "}\n";
    char log[1024] = { 0 };
    GLuint prog = mgl_build_compute_program(CS, log, sizeof log);
    GLuint out, counters[2], start[2] = { 0, 576 }, value[2] = { 0, 0 };
    GLuint *data;
    int wrong = 0;

    CHECK_MSG(prog != 0, "link: %s", log);
    if (!prog) return;

    glGenBuffers(1, &out);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, out);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(GLuint) * 576 * 2, NULL, GL_DYNAMIC_DRAW);

    glGenBuffers(2, counters);
    for (int i = 0; i < 2; i++)
    {
        glBindBufferBase(GL_ATOMIC_COUNTER_BUFFER, (GLuint)i, counters[i]);
        glBufferData(GL_ATOMIC_COUNTER_BUFFER, sizeof(GLuint), &start[i], GL_STREAM_DRAW);
    }

    glUseProgram(prog);
    glDispatchCompute(2, 3, 4);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);

    data = (GLuint *)malloc(sizeof(GLuint) * 576 * 2);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, out);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(GLuint) * 576 * 2, data);

    for (GLuint i = 0; i < 576 && data; i++)
        if (data[i] != i && wrong++ == 0)
            CHECK_MSG(0, "inc_data[%u] = %u", i, data[i]);

    for (int i = 0; i < 2; i++)
    {
        glBindBuffer(GL_ATOMIC_COUNTER_BUFFER, counters[i]);
        glGetBufferSubData(GL_ATOMIC_COUNTER_BUFFER, 0, sizeof(GLuint), &value[i]);
    }
    CHECK_EQ_UINT(value[0], 576);
    CHECK_EQ_UINT(value[1], 0);
    CHECK_EQ_UINT(mgl_drain_errors(), GL_NO_ERROR);

    free(data);
    glUseProgram(0);
    glDeleteBuffers(1, &out);
    glDeleteBuffers(2, counters);
    glDeleteProgram(prog);
}

// Counters are active uniforms of their own, each tied to its buffer, and the
// program counts the buffers.
GPU_TEST(atomics, counters_are_listed_as_uniforms)
{
    static const char *vs = "#version 420 core\nvoid main() { gl_Position = vec4(0.0); }\n";
    static const char *fs =
        "#version 420 core\n"
        "layout(location = 0) out vec4 o;\n"
        "layout(binding = 0, offset = 4) uniform atomic_uint a;\n"
        "layout(binding = 0) uniform atomic_uint b[2];\n"
        "void main() { o = vec4(float(atomicCounterIncrement(a) + atomicCounterIncrement(b[1]))); }\n";
    char log[1024] = "";
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);
    GLint n = -1, buffers = -1;

    CHECK_MSG(prog != 0, "program did not build: %s", log);

    glGetProgramiv(prog, GL_ACTIVE_ATOMIC_COUNTER_BUFFERS, &buffers);
    CHECK_EQ_INT(buffers, 1);
    glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &n);
    CHECK_EQ_INT(n, 2);

    const GLchar *names[2] = { "a", "b[0]" };
    GLuint idx[2] = { GL_INVALID_INDEX, GL_INVALID_INDEX };

    glGetUniformIndices(prog, 2, names, idx);
    CHECK(idx[0] != GL_INVALID_INDEX && idx[1] != GL_INVALID_INDEX);

    GLint type[2] = {0}, offset[2] = {-1, -1}, stride[2] = {-1, -1}, buffer[2] = {-1, -1};

    glGetActiveUniformsiv(prog, 2, idx, GL_UNIFORM_TYPE, type);
    glGetActiveUniformsiv(prog, 2, idx, GL_UNIFORM_OFFSET, offset);
    glGetActiveUniformsiv(prog, 2, idx, GL_UNIFORM_ARRAY_STRIDE, stride);
    glGetActiveUniformsiv(prog, 2, idx, GL_UNIFORM_ATOMIC_COUNTER_BUFFER_INDEX, buffer);
    CHECK_EQ_INT(type[0], GL_UNSIGNED_INT_ATOMIC_COUNTER);
    CHECK_EQ_INT(offset[0], 4);
    CHECK_EQ_INT(offset[1], 8);
    CHECK_EQ_INT(stride[1], 4);
    CHECK_EQ_INT(buffer[0], 0);
    CHECK_EQ_INT(buffer[1], 0);
    CHECK_EQ_UINT(glGetError(), GL_NO_ERROR);

    glDeleteProgram(prog);
}

// GL_BUFFER_ACCESS follows the mapping: read-write when unmapped, write-only
// for a range mapped for writing.
GPU_TEST(atomics, buffer_access_follows_the_mapping)
{
    GLuint buf;
    GLint access = 0, flags = -1;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_ATOMIC_COUNTER_BUFFER, buf);
    glBufferData(GL_ATOMIC_COUNTER_BUFFER, 64, NULL, GL_DYNAMIC_DRAW);
    glGetBufferParameteriv(GL_ATOMIC_COUNTER_BUFFER, GL_BUFFER_ACCESS, &access);
    CHECK_EQ_INT(access, GL_READ_WRITE);

    glMapBufferRange(GL_ATOMIC_COUNTER_BUFFER, 0, 16, GL_MAP_WRITE_BIT);
    glGetBufferParameteriv(GL_ATOMIC_COUNTER_BUFFER, GL_BUFFER_ACCESS, &access);
    CHECK_EQ_INT(access, GL_WRITE_ONLY);
    glUnmapBuffer(GL_ATOMIC_COUNTER_BUFFER);

    glMapBuffer(GL_ATOMIC_COUNTER_BUFFER, GL_READ_ONLY);
    glGetBufferParameteriv(GL_ATOMIC_COUNTER_BUFFER, GL_BUFFER_ACCESS_FLAGS, &flags);
    CHECK_EQ_INT(flags, GL_MAP_READ_BIT);
    glUnmapBuffer(GL_ATOMIC_COUNTER_BUFFER);

    glGetBufferParameteriv(GL_ATOMIC_COUNTER_BUFFER, GL_BUFFER_ACCESS, &access);
    CHECK_EQ_INT(access, GL_READ_WRITE);

    glBindBuffer(GL_ATOMIC_COUNTER_BUFFER, 0);
    glDeleteBuffers(1, &buf);
}

// A counter placed past the largest buffer GL allows does not compile.
GPU_TEST(atomics, an_offset_past_the_buffer_limit_does_not_compile)
{
    GLint max = 0, ok = 1;
    char src[512];

    glGetIntegerv(GL_MAX_ATOMIC_COUNTER_BUFFER_SIZE, &max);
    snprintf(src, sizeof src,
             "#version 420 core\n"
             "layout(location = 0) out uvec4 o;\n"
             "layout(binding = 0, offset = %d) uniform atomic_uint c;\n"
             "void main() { o = uvec4(atomicCounterIncrement(c)); }\n", max);

    const char *p = src;
    GLuint sh = glCreateShader(GL_FRAGMENT_SHADER);

    glShaderSource(sh, 1, &p, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    CHECK_EQ_INT(ok, GL_FALSE);
    glDeleteShader(sh);
}

// An evaluation stage with no control stage, recorded by feedback, counts
// once per vertex. Metal can run a shared vertex twice.
GPU_TEST(atomics, an_evaluation_stage_counts_each_vertex_once)
{
    static const char *vs = "#version 420 core\nvoid main() { gl_Position = vec4(0.0); }\n";
    static const char *tes =
        "#version 420 core\n"
        "layout(triangles, equal_spacing, ccw) in;\n"
        "out uint got;\n"
        "layout(binding = 0) uniform atomic_uint c;\n"
        "void main() { got = atomicCounterIncrement(c); }\n";
    static const char *varyings[] = { "got" };
    GLuint prog = glCreateProgram(), v, e, counter, xfb, vao;
    GLuint start = 100, seen[3] = {0}, final = 0;
    GLint ok = 0;

    v = glCreateShader(GL_VERTEX_SHADER);
    e = glCreateShader(GL_TESS_EVALUATION_SHADER);
    glShaderSource(v, 1, &vs, NULL);
    glShaderSource(e, 1, &tes, NULL);
    glCompileShader(v);
    glCompileShader(e);
    glAttachShader(prog, v);
    glAttachShader(prog, e);
    glTransformFeedbackVaryings(prog, 1, varyings, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    CHECK(ok);

    glGenBuffers(1, &counter);
    glBindBuffer(GL_ATOMIC_COUNTER_BUFFER, counter);
    glBufferData(GL_ATOMIC_COUNTER_BUFFER, 4, &start, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_ATOMIC_COUNTER_BUFFER, 0, counter);

    glGenBuffers(1, &xfb);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, xfb);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 64, NULL, GL_STREAM_COPY);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, xfb);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(prog);
    glEnable(GL_RASTERIZER_DISCARD);
    glPatchParameteri(GL_PATCH_VERTICES, 3);
    glBeginTransformFeedback(GL_TRIANGLES);
    glDrawArrays(GL_PATCHES, 0, 3);
    glEndTransformFeedback();
    glDisable(GL_RASTERIZER_DISCARD);

    glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof seen, seen);
    glGetBufferSubData(GL_ATOMIC_COUNTER_BUFFER, 0, 4, &final);
    CHECK_EQ_UINT(final, 103);
    CHECK_MSG(seen[0] + seen[1] + seen[2] == 100 + 101 + 102,
              "recorded %u %u %u, want 100 101 102 in some order", seen[0], seen[1], seen[2]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteShader(v);
    glDeleteShader(e);
    glDeleteBuffers(1, &counter);
    glDeleteBuffers(1, &xfb);
    glDeleteVertexArrays(1, &vao);
}

static GLint fragmentCompiles(const char *decl)
{
    char src[1024];
    const char *p = src;
    GLuint sh = glCreateShader(GL_FRAGMENT_SHADER);
    GLint ok = 0;

    snprintf(src, sizeof src,
             "#version 460\n%s\nlayout(location = 0) out uvec4 o;\n"
             "void main() { o = uvec4(atomicCounter(a)); }\n", decl);
    glShaderSource(sh, 1, &p, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    glDeleteShader(sh);

    return ok;
}

// The atomic counter layout examples of GLSL 4.60 section 4.4.6.3.
GPU_TEST(atomics, counter_layouts_follow_the_rules)
{
    // a counter needs a binding, even with a default offset for one
    CHECK_EQ_INT(fragmentCompiles("layout(binding = 2, offset = 4) uniform atomic_uint;\n"
                                  "layout(offset = 8) uniform atomic_uint a;"), GL_FALSE);
    CHECK_EQ_INT(fragmentCompiles("layout(offset = 4) uniform atomic_uint a;"), GL_FALSE);

    // two in one place, and one between places
    CHECK_EQ_INT(fragmentCompiles("layout(binding = 1, offset = 0) uniform atomic_uint a;\n"
                                  "layout(binding = 1, offset = 0) uniform atomic_uint b;"), GL_FALSE);
    CHECK_EQ_INT(fragmentCompiles("layout(binding = 1, offset = 2) uniform atomic_uint a;"), GL_FALSE);
    CHECK_EQ_INT(fragmentCompiles("layout(binding = 1, offset = 0) uniform atomic_uint b[2];\n"
                                  "layout(binding = 1, offset = 4) uniform atomic_uint a;"), GL_FALSE);

    // and what is fine
    CHECK_EQ_INT(fragmentCompiles("layout(binding = 1, offset = 0) uniform atomic_uint a;\n"
                                  "layout(binding = 2, offset = 0) uniform atomic_uint b;"), GL_TRUE);
    CHECK_EQ_INT(fragmentCompiles("layout(binding = 2, offset = 4) uniform atomic_uint;\n"
                                  "layout(binding = 2) uniform atomic_uint a;\n"
                                  "layout(binding = 2) uniform atomic_uint b;"), GL_TRUE);
}

// An array of arrays of counters counts every element against the stage limit
GPU_TEST(atomics, an_array_of_arrays_counts_every_counter)
{
    static const char *VS =
        "#version 430 core\n"
        "void main() { gl_Position = vec4(0.0); }\n";
    GLint max = 0;
    char fs[512], log[1024];

    glGetIntegerv(GL_MAX_FRAGMENT_ATOMIC_COUNTERS, &max);
    CHECK(max >= 2);

    for (int over = 0; over < 2; over++)
    {
        snprintf(fs, sizeof fs,
                 "#version 430 core\n"
                 "layout(location = 0) out uvec4 o;\n"
                 "layout(binding = 0) uniform atomic_uint a[2][%d];\n"
                 "void main() {\n"
                 "  for (int i = 0; i < 2; i++) for (int j = 0; j < %d; j++) o.x += atomicCounterIncrement(a[i][j]);\n"
                 "}\n", max / 2 + over, max / 2 + over);

        GLuint p = mgl_build_program(VS, fs, log, sizeof log);

        CHECK_MSG(over ? p == 0 : p != 0, "%d counters %s, limit %d", 2 * (max / 2 + over),
                  p ? "built" : "did not build", max);
        if (p) glDeleteProgram(p);
    }
    mgl_drain_errors();
}

// counters handed to functions are the counters themselves, not copies
GPU_TEST(atomics, counters_passed_to_functions_count)
{
    static const char *CS =
        "#version 430 core\n"
        "layout(local_size_x = 1) in;\n"
        "layout(binding = 0) uniform atomic_uint c[2][2][2];\n"
        "void bump1(in atomic_uint arr[2]);\n"
        "void bump1(in atomic_uint arr[2]) {\n"
        "  atomicCounterIncrement(arr[0]); // first\n"
        "  atomicCounterIncrement(arr[1]);\n"
        "}\n"
        "void bump2(in atomic_uint arr[2][2]) {\n"
        "  bump1(arr[1]);\n"
        "  for (int i = 0; i < 2; i++)\n"
        "    atomicCounterIncrement(arr[0][i]);\n"
        "}\n"
        "void main() {\n"
        "  bump2(c[0]);\n"
        "  for (int i = 0; i < 2; i++) bump1(c[1][i]);\n"
        "}\n";
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(CS, log, sizeof log), buf = 0;
    GLuint zero[8] = {0}, got[8] = {0};

    CHECK_MSG(prog != 0, "compute program did not build: %s", log);
    if (!prog)
        return;

    glGenBuffers(1, &buf);
    glBindBuffer(GL_ATOMIC_COUNTER_BUFFER, buf);
    glBufferData(GL_ATOMIC_COUNTER_BUFFER, sizeof zero, zero, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_ATOMIC_COUNTER_BUFFER, 0, buf);

    glUseProgram(prog);
    glDispatchCompute(3, 1, 1);
    glFinish();

    glGetBufferSubData(GL_ATOMIC_COUNTER_BUFFER, 0, sizeof got, got);

    for (int i = 0; i < 8; i++)
        CHECK_MSG(got[i] == 3, "c[%d][%d][%d] counted %u", i / 4, i / 2 % 2, i % 2, got[i]);

    glUseProgram(0);
    glDeleteProgram(prog);
    glDeleteBuffers(1, &buf);
}

GPU_TEST(atomics, atomic_uint_is_not_a_parameter_name)
{
    static const char *CS =
        "#version 430 core\n"
        "layout(local_size_x = 1) in;\n"
        "void test(in vec4 atomic_uint) {\n"
        "}\n"
        "void main() {\n"
        "}\n";
    char log[2048] = "";
    GLuint prog = mgl_build_compute_program(CS, log, sizeof log);

    CHECK_MSG(prog == 0, "a parameter named atomic_uint was accepted");
    if (prog)
        glDeleteProgram(prog);
}

// GL 4.6 §7.7: an atomic counter buffer binding with nothing bound gives
// undefined counter values (§6.4), not an error; the draw still happens
GPU_TEST(atomics, a_draw_whose_counter_binding_is_empty_still_draws)
{
    static const char *vs =
        "#version 460 core\n"
        "layout(location = 0) in vec2 p;\n"
        "void main() { gl_Position = vec4(p, 0.0, 1.0); }\n";
    static const char *fs =
        "#version 460 core\n"
        "layout(binding = 2, offset = 4) uniform atomic_uint hits;\n"
        "out vec4 o;\n"
        "void main() { o = vec4(0.0, 1.0, 0.0, 1.0) + 0.0 * float(atomicCounterIncrement(hits)); }\n";
    static const unsigned char green[4] = { 0, 255, 0, 255 };
    char log[2048] = "", why[512];
    GLuint prog = mgl_build_program(vs, fs, log, sizeof log);

    CHECK_MSG(prog != 0, "program did not build: %s", log);
    glBindBufferBase(GL_ATOMIC_COUNTER_BUFFER, 2, 0);
    CHECK_MSG(mgl_draw_three_ways(prog, green, why, sizeof why) == 0, "unbound counters: %s", why);
    glDeleteProgram(prog);
}

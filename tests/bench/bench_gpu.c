/*
 * Copyright (C) The MooGL Project
 *
 * bench_gpu.c
 * MGL
 *
 * Scenarios whose cost is on the GPU, read through gpu_ms.
 *
 * gpu_fill_2560_x{1,4,16,64}: a calibration of gpu_ms. One render pass a
 * frame into a 2560x1600 RGBA8 FBO: a clear, then N full-screen textured
 * quads blended additively, so hidden-surface removal cannot drop any layer
 * and each one costs a full-screen fragment pass. gpu_ms should grow about
 * linearly in N, from an intercept of one clear and one store.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"
#include "MGLContext.h"

/* ---------- gpu_fill_2560 ---------- */

#define FILL_W 2560
#define FILL_H 1600
#define FILL_STEP 2     // each layer adds 2/255 to every channel

typedef struct {
    BenchTarget t;
    GLuint prog, tex, vao, vbo;
    int layers;
} Fill;

static void *fill_setup(const void *param)
{
    Fill *s = calloc(1, sizeof *s);
    static const unsigned char white[4] = { 255, 255, 255, 255 };
    const unsigned char c = FILL_STEP;
    // pos, uv (four repeats of the texture across the screen), colour
    const BenchVertex v[4] = {
        { -1, -1, 0, 0, { c, c, c, c } }, { 1, -1, 4, 0, { c, c, c, c } },
        { 1, 1, 4, 4, { c, c, c, c } },   { -1, 1, 0, 4, { c, c, c, c } },
    };

    s->layers = *(const int *)param;
    if (!bench_target(&s->t, FILL_W, FILL_H, 0)) goto fail;
    if (!(s->prog = bench_program(BENCH_VS, BENCH_FS_TEX_COL, "tex_col"))) goto fail;

    // a real texture fetch per fragment: 256x256, linear, repeating
    s->tex = bench_solid_texture(256, white);
    glBindTexture(GL_TEXTURE_2D, s->tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);

    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(1, &s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(BenchVertex), (void *)offsetof(BenchVertex, x));
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(BenchVertex), (void *)offsetof(BenchVertex, u));
    glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(BenchVertex), (void *)offsetof(BenchVertex, c));
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glEnableVertexAttribArray(2);

    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "t0"), 0);
    return s;

fail:
    free(s);
    return NULL;
}

static void fill_frame(void *st, int frame)
{
    Fill *s = st;

    (void)frame;
    bench_bind_target(&s->t);
    glViewport(0, 0, FILL_W, FILL_H);
    glDisable(GL_DEPTH_TEST);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);

    glUseProgram(s->prog);
    glBindVertexArray(s->vao);
    bench_bind_tex(0, s->tex, 0);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    for (int i = 0; i < s->layers; i++)
        glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    glDisable(GL_BLEND);
}

static int fill_verify(void *st, char *msg, size_t n)
{
    Fill *s = st;
    unsigned char got[4], want[4];

    memset(want, s->layers * FILL_STEP, 4);
    bench_read(&s->t, FILL_W / 3, FILL_H / 3, got);
    if (!bench_near(got, want, 1))
    {
        snprintf(msg, n, "after %d layers the target is %d,%d,%d,%d, expected %d each",
                 s->layers, got[0], got[1], got[2], got[3], want[0]);
        return 0;
    }
    return 1;
}

static void fill_teardown(void *st)
{
    free(st);
}

static const int kFill1 = 1, kFill4 = 4, kFill16 = 16, kFill64 = 64;

#define FILL_SCENARIO(N)                                                                  \
    const BenchScenario bench_gpu_fill_2560_x##N = {                                      \
        "gpu_fill_2560_x" #N,                                                             \
        "calibration of gpu_ms: a clear and " #N " full-screen textured quads blended "   \
        "additively into a 2560x1600 RGBA8 FBO, one pass",                                \
        fill_setup, fill_frame, fill_verify, fill_teardown, &kFill##N, NULL,              \
    }

FILL_SCENARIO(1);
FILL_SCENARIO(4);
FILL_SCENARIO(16);
FILL_SCENARIO(64);

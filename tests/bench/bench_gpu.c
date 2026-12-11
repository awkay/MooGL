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

/* ---------- gpu_image_{compute,fragment}_2560 ----------
 *
 * Storage image loads and stores, the work the sparse-page checks sit in.
 * A 2560x1600 RGBA8 image A holds one colour everywhere; each frame runs
 * IMAGE_PASSES passes, each reading a 5x5 neighbourhood of every texel of one
 * image through imageLoad and writing its mean to the other through
 * imageStore, A to B and back. The mean of equal texels is the texel, so the
 * images keep their colour and the frame is the same every time.
 *   gpu_image_compute_2560: the passes are compute dispatches.
 *   gpu_image_fragment_2560: the passes are full-screen draws whose fragment
 *   stage does the same, into a 2560x1600 target whose colour is the mean.
 * Both units hold plain textures, so no check is needed. */

#define IMAGE_W 2560
#define IMAGE_H 1600
#define IMAGE_PASSES 4

static const unsigned char kImageColour[4] = { 64, 128, 192, 255 };

#define IMAGE_TAPS                                                                    \
    "    vec4 sum = vec4(0.0);\n"                                                     \
    "    for (int y = -2; y <= 2; y++)\n"                                             \
    "        for (int x = -2; x <= 2; x++)\n"                                         \
    "            sum += imageLoad(src, clamp(p + ivec2(x, y), ivec2(0), size - 1));\n" \
    "    vec4 m = sum / 25.0;\n"                                                      \
    "    imageStore(dst, p, m);\n"

static const char *IMAGE_CS =
    "#version 450 core\n"
    "layout(local_size_x = 8, local_size_y = 8) in;\n"
    "layout(rgba8, binding = 0) readonly uniform image2D src;\n"
    "layout(rgba8, binding = 1) writeonly uniform image2D dst;\n"
    "void main() {\n"
    "    ivec2 p = ivec2(gl_GlobalInvocationID.xy), size = imageSize(src);\n"
    "    if (any(greaterThanEqual(p, size))) return;\n"
    IMAGE_TAPS
    "}\n";

static const char *IMAGE_VS =
    "#version 450 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *IMAGE_FS =
    "#version 450 core\n"
    "layout(rgba8, binding = 0) readonly uniform image2D src;\n"
    "layout(rgba8, binding = 1) writeonly uniform image2D dst;\n"
    "out vec4 colour;\n"
    "void main() {\n"
    "    ivec2 p = ivec2(gl_FragCoord.xy), size = imageSize(src);\n"
    IMAGE_TAPS
    "    colour = m;\n"
    "}\n";

typedef struct {
    BenchTarget t;
    GLuint prog, img[2], vao, vbo;
    int fragment;
} ImagePass;

static void *image_setup(const void *param)
{
    ImagePass *s = calloc(1, sizeof *s);
    static const float quad[8] = { -1, -1, 1, -1, -1, 1, 1, 1 };
    unsigned char *px;

    s->fragment = *(const int *)param;
    if (s->fragment)
    {
        if (!bench_target(&s->t, IMAGE_W, IMAGE_H, 0)) goto fail;
        if (!(s->prog = bench_program(IMAGE_VS, IMAGE_FS, "image_fragment"))) goto fail;
        glGenVertexArrays(1, &s->vao);
        glBindVertexArray(s->vao);
        glGenBuffers(1, &s->vbo);
        glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
        glEnableVertexAttribArray(0);
    }
    else if (!(s->prog = bench_compute(IMAGE_CS, "image_compute")))
        goto fail;

    px = malloc((size_t)IMAGE_W * IMAGE_H * 4);
    for (size_t i = 0; i < (size_t)IMAGE_W * IMAGE_H; i++)
        memcpy(px + i * 4, kImageColour, 4);
    glGenTextures(2, s->img);
    for (int i = 0; i < 2; i++)
    {
        glBindTexture(GL_TEXTURE_2D, s->img[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, IMAGE_W, IMAGE_H);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, IMAGE_W, IMAGE_H, GL_RGBA, GL_UNSIGNED_BYTE, px);
    }
    glBindTexture(GL_TEXTURE_2D, 0);
    free(px);
    return s;

fail:
    free(s);
    return NULL;
}

static void image_frame(void *st, int frame)
{
    ImagePass *s = st;

    (void)frame;
    glUseProgram(s->prog);
    if (s->fragment)
    {
        bench_bind_target(&s->t);
        glViewport(0, 0, IMAGE_W, IMAGE_H);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        glBindVertexArray(s->vao);
    }

    for (int i = 0; i < IMAGE_PASSES; i++)
    {
        glBindImageTexture(0, s->img[i & 1], 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
        glBindImageTexture(1, s->img[(i + 1) & 1], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
        if (s->fragment)
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        else
            glDispatchCompute((IMAGE_W + 7) / 8, (IMAGE_H + 7) / 8, 1);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    }
}

static int image_verify(void *st, char *msg, size_t n)
{
    ImagePass *s = st;
    unsigned char got[4] = { 0 };

    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glGetTextureSubImage(s->img[IMAGE_PASSES & 1], 0, IMAGE_W / 3, IMAGE_H / 3, 0, 1, 1, 1,
                         GL_RGBA, GL_UNSIGNED_BYTE, sizeof got, got);
    if (!bench_near(got, kImageColour, 1))
    {
        snprintf(msg, n, "the image holds %d,%d,%d,%d, expected %d,%d,%d,%d", got[0], got[1], got[2], got[3],
                 kImageColour[0], kImageColour[1], kImageColour[2], kImageColour[3]);
        return 0;
    }
    if (s->fragment)
    {
        bench_read(&s->t, IMAGE_W / 3, IMAGE_H / 3, got);
        if (!bench_near(got, kImageColour, 1))
        {
            snprintf(msg, n, "the target holds %d,%d,%d,%d", got[0], got[1], got[2], got[3]);
            return 0;
        }
    }
    return 1;
}

static void image_teardown(void *st)
{
    free(st);
}

static const int kImageCompute = 0, kImageFragment = 1;

const BenchScenario bench_gpu_image_compute_2560 = {
    "gpu_image_compute_2560",
    "4 compute dispatches a frame over a 2560x1600 RGBA8 image, each texel a 5x5 mean through "
    "imageLoad, written to a second image through imageStore",
    image_setup, image_frame, image_verify, image_teardown, &kImageCompute, NULL,
};

const BenchScenario bench_gpu_image_fragment_2560 = {
    "gpu_image_fragment_2560",
    "4 full-screen draws a frame into a 2560x1600 target, each fragment a 5x5 mean through "
    "imageLoad, written to a second image through imageStore",
    image_setup, image_frame, image_verify, image_teardown, &kImageFragment, NULL,
};

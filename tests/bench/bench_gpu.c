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

#include <math.h>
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

/* =====================================================================
 * fill_overdraw_2560*: 16 full-screen depth-tested quads at 2560x1600 into
 * RGBA8 + D24S8, a 4-tap texture fragment shader, drawn back to front (each
 * layer hides the one before) or front to back (the depth test rejects all
 * but the first). Apple's hidden-surface removal shades only the visible
 * layer of the back-to-front frame when the fragment function is opaque: no
 * discard, no [[sample_mask]] output. Fill-bound; read gpu_ms. The 16
 * layers are drawn FO_REPEAT times a frame, the depth cleared between, so
 * the frame keeps the GPU busy long enough to time steadily.
 * ===================================================================== */

#define FO_LAYERS 16
#define FO_REPEAT 8
#define FO_W 2560
#define FO_H 1600
#define FO_TEX 256

static const char *FO_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "uniform float z;\n"
    "out vec2 v_uv;\n"
    "void main() { v_uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, z, 1.0); }\n";

static const char *FO_FS =
    "#version 460 core\n"
    "uniform sampler2D t0;\n"
    "uniform vec4 tint;\n"
    "in vec2 v_uv;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() {\n"
    "    const float d = 1.0 / 256.0;\n"
    "    vec4 c = texture(t0, v_uv) + texture(t0, v_uv + vec2(d, 0.0))\n"
    "           + texture(t0, v_uv + vec2(0.0, d)) + texture(t0, v_uv + vec2(d, d));\n"
    "    o = c * 0.25 * tint;\n"
    "}\n";

typedef struct {
    int front_to_back;
    GLuint fbo, color, depth, prog, tex, vao, vbo;
    GLint z_loc, tint_loc;
} FillOverdraw;

// layer k sits at z = -0.9 + 0.1k (0 nearest), tinted from this table
static void fo_tint(int k, float out[4])
{
    out[0] = (float)((k * 37) % 16) / 15.0f;
    out[1] = (float)((k * 11 + 5) % 16) / 15.0f;
    out[2] = (float)((k * 7 + 3) % 16) / 15.0f;
    out[3] = 1.0f;
}

static void *fo_setup(const void *param)
{
    static const float quad[12] = { -1, -1,  1, -1,  1, 1,  -1, -1,  1, 1,  -1, 1 };
    FillOverdraw *s = calloc(1, sizeof *s);
    unsigned char *px = malloc((size_t)FO_TEX * FO_TEX * 4);
    uint32_t r = 2560;
    GLenum status;

    s->front_to_back = param != NULL;

    // white in rgb, noise in alpha: the shaded colour is the tint, while the
    // four taps still read varied texels
    for (int i = 0; i < FO_TEX * FO_TEX; i++)
    {
        px[i * 4 + 0] = px[i * 4 + 1] = px[i * 4 + 2] = 255;
        px[i * 4 + 3] = (unsigned char)bench_randi(&r, 256);
    }
    glGenTextures(1, &s->tex);
    glBindTexture(GL_TEXTURE_2D, s->tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, FO_TEX, FO_TEX, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    free(px);

    glGenTextures(1, &s->color);
    glBindTexture(GL_TEXTURE_2D, s->color);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, FO_W, FO_H, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenRenderbuffers(1, &s->depth);
    glBindRenderbuffer(GL_RENDERBUFFER, s->depth);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, FO_W, FO_H);
    glGenFramebuffers(1, &s->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s->color, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, s->depth);
    status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE)
    {
        bench_fail("framebuffer %dx%d incomplete: 0x%x", FO_W, FO_H, status);
        goto fail;
    }

    s->prog = bench_program(FO_VS, FO_FS, "fill_overdraw");
    if (!s->prog) goto fail;
    s->z_loc = glGetUniformLocation(s->prog, "z");
    s->tint_loc = glGetUniformLocation(s->prog, "tint");
    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "t0"), 0);

    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(1, &s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    return s;
fail:
    free(s);
    return NULL;
}

static void fo_frame(void *st, int frame)
{
    FillOverdraw *s = st;

    (void)frame;
    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo);
    glViewport(0, 0, FO_W, FO_H);
    glClearColor(0, 0, 0, 1);
    glClearDepth(1.0);
    glDepthMask(GL_TRUE);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glUseProgram(s->prog);
    glBindVertexArray(s->vao);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, s->tex);

    for (int r = 0; r < FO_REPEAT; r++)
    {
        if (r > 0)
            glClear(GL_DEPTH_BUFFER_BIT);

        for (int i = 0; i < FO_LAYERS; i++)
        {
            int k = s->front_to_back ? i : FO_LAYERS - 1 - i;
            float tint[4];

            fo_tint(k, tint);
            glUniform1f(s->z_loc, -0.9f + 0.1f * (float)k);
            glUniform4fv(s->tint_loc, 1, tint);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
    }
    glDisable(GL_DEPTH_TEST);
}

static int fo_verify(void *st, char *msg, size_t n)
{
    FillOverdraw *s = st;
    static const int at[3][2] = { { 7, 5 }, { FO_W / 2, FO_H / 2 }, { FO_W - 9, FO_H - 3 } };
    unsigned char e[4], got[4];
    float tint[4];
    BenchTarget t = { s->fbo, s->color, 0, FO_W, FO_H };

    glFinish();
    fo_tint(0, tint);
    for (int c = 0; c < 4; c++)
        e[c] = (unsigned char)lroundf(tint[c] * 255.0f);
    e[3] = 0;    // alpha is the noise average, not checked

    for (int i = 0; i < 3; i++)
    {
        bench_read(&t, at[i][0], at[i][1], got);
        got[3] = 0;
        if (!bench_near(got, e, 2))
        {
            snprintf(msg, n, "pixel %d,%d is %d,%d,%d, expected the nearest layer's %d,%d,%d",
                     at[i][0], at[i][1], got[0], got[1], got[2], e[0], e[1], e[2]);
            return 0;
        }
    }
    return 1;
}

static void fo_teardown(void *st)
{
    free(st);
}

static const int FRONT_TO_BACK = 1;

const BenchScenario bench_fill_overdraw_2560 = {
    "fill_overdraw_2560",
    "8 x 16 full-screen depth-tested 4-tap textured quads at 2560x1600 (RGBA8 + D24S8), back to front",
    fo_setup, fo_frame, fo_verify, fo_teardown, NULL
};

const BenchScenario bench_fill_overdraw_2560_front_to_back = {
    "fill_overdraw_2560_front_to_back",
    "fill_overdraw_2560 drawn front to back: the depth test rejects all but the first layer",
    fo_setup, fo_frame, fo_verify, fo_teardown, &FRONT_TO_BACK
};

/* =====================================================================
 * alu_heavy_2560: one full-screen quad at 2560x1600 whose fragment shader
 * is arithmetic: transcendental functions, a normalised light vector, pow,
 * mix and smoothstep in a loop, as lighting and post-processing shaders are.
 * Bound by the shader's ALU, so it shows what the compiler's math mode buys.
 * Drawn AH_REPEAT times a frame, blended additively so hidden-surface removal
 * shades every one. Read gpu_ms.
 * ===================================================================== */

#define AH_W 2560
#define AH_H 1600
#define AH_REPEAT 6

static const char *AH_FS =
    "#version 460 core\n"
    "uniform float t;\n"
    "in vec2 v_uv;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() {\n"
    "    vec3 n = normalize(vec3(v_uv * 2.0 - 1.0, 1.0));\n"
    "    vec3 acc = vec3(0.0);\n"
    "    for (int i = 0; i < 24; i++) {\n"
    "        float fi = float(i);\n"
    "        vec3 l = normalize(vec3(sin(t + fi * 0.7), cos(t * 0.5 + fi), 0.8));\n"
    "        vec3 h = normalize(l + vec3(0.0, 0.0, 1.0));\n"
    "        float d = max(dot(n, l), 0.0);\n"
    "        float s = pow(max(dot(n, h), 0.0), 16.0 + fi);\n"
    "        float a = exp(-fi * 0.1) * inversesqrt(1.0 + fi * fi * 0.01);\n"
    "        acc += mix(vec3(d), vec3(s), smoothstep(0.0, 1.0, v_uv.x)) * a;\n"
    "    }\n"
    "    o = vec4(clamp(acc * 0.25, 0.0, 1.0), 1.0);\n"
    "}\n";

typedef struct {
    GLuint fbo, color, prog, vao, vbo;
    GLint t_loc;
} AluHeavy;

static void *ah_setup(const void *param)
{
    static const float quad[12] = { -1, -1,  1, -1,  1, 1,  -1, -1,  1, 1,  -1, 1 };
    AluHeavy *s = calloc(1, sizeof *s);
    GLenum status;

    (void)param;
    glGenTextures(1, &s->color);
    glBindTexture(GL_TEXTURE_2D, s->color);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, AH_W, AH_H, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glGenFramebuffers(1, &s->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s->color, 0);
    status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE)
    {
        bench_fail("framebuffer %dx%d incomplete: 0x%x", AH_W, AH_H, status);
        goto fail;
    }

    // FO_VS puts the quad at z, which stays 0 here
    s->prog = bench_program(FO_VS, AH_FS, "alu_heavy");
    if (!s->prog) goto fail;
    s->t_loc = glGetUniformLocation(s->prog, "t");

    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(1, &s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    return s;
fail:
    free(s);
    return NULL;
}

static void ah_frame(void *st, int frame)
{
    AluHeavy *s = st;

    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo);
    glViewport(0, 0, AH_W, AH_H);
    glUseProgram(s->prog);
    glBindVertexArray(s->vao);
    glUniform1f(s->t_loc, (float)(frame % 64) * 0.1f);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    for (int r = 0; r < AH_REPEAT; r++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_BLEND);
}

// The shader's own sum, on the CPU, at one pixel; within a few steps of 255
static int ah_verify(void *st, char *msg, size_t n)
{
    AluHeavy *s = st;
    BenchTarget tg = { s->fbo, s->color, 0, AH_W, AH_H };
    const int px = AH_W / 3, py = AH_H / 4;
    float u = ((float)px + 0.5f) / AH_W, v = ((float)py + 0.5f) / AH_H, t = 0;
    float nx = u * 2 - 1, ny = v * 2 - 1, nz = 1, len = sqrtf(nx * nx + ny * ny + nz * nz);
    float acc = 0, sx = u <= 0 ? 0 : u >= 1 ? 1 : u * u * (3 - 2 * u);
    unsigned char got[4];

    nx /= len; ny /= len; nz /= len;

    // one unblended draw at t = 0 over what the frames left
    glUseProgram(s->prog);
    glUniform1f(s->t_loc, 0.0f);
    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo);
    glViewport(0, 0, AH_W, AH_H);
    glBindVertexArray(s->vao);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glFinish();

    for (int i = 0; i < 24; i++)
    {
        float fi = (float)i;
        float lx = sinf(t + fi * 0.7f), ly = cosf(t * 0.5f + fi), lz = 0.8f;
        float ll = sqrtf(lx * lx + ly * ly + lz * lz);
        float hx, hy, hz, hl, d, sp, a;

        lx /= ll; ly /= ll; lz /= ll;
        hx = lx; hy = ly; hz = lz + 1; hl = sqrtf(hx * hx + hy * hy + hz * hz);
        hx /= hl; hy /= hl; hz /= hl;
        d = fmaxf(nx * lx + ny * ly + nz * lz, 0);
        sp = powf(fmaxf(nx * hx + ny * hy + nz * hz, 0), 16 + fi);
        a = expf(-fi * 0.1f) / sqrtf(1 + fi * fi * 0.01f);
        acc += (d + (sp - d) * sx) * a;
    }
    acc *= 0.25f;
    acc = acc < 0 ? 0 : acc > 1 ? 1 : acc;

    bench_read(&tg, px, py, got);
    unsigned char e[4] = { (unsigned char)lroundf(acc * 255), (unsigned char)lroundf(acc * 255),
                           (unsigned char)lroundf(acc * 255), 255 };
    if (!bench_near(got, e, 3))
    {
        snprintf(msg, n, "pixel %d,%d is %d,%d,%d, expected about %d", px, py, got[0], got[1], got[2], e[0]);
        return 0;
    }
    return 1;
}

static void ah_teardown(void *st)
{
    free(st);
}

const BenchScenario bench_alu_heavy_2560 = {
    "alu_heavy_2560",
    "6 additive full-screen quads at 2560x1600, a lighting-style fragment shader of 24 loops of sin/cos/pow/exp",
    ah_setup, ah_frame, ah_verify, ah_teardown, NULL
};

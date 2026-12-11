/*
 * Copyright (C) The MooGL Project
 *
 * bench_viewpoint.c
 * MGL
 *
 * viewpoint_like_2560: one frame shaped like a real frame of Project Zomboid
 * with the Viewpoint mod, at 2560x1600, for the GPU time of a whole frame.
 *
 * Taken from the GL call trace (MGL_DEBUG_FRAMES) of frame 1762 of the game at
 * 1920x1200, with its "... N times" lines expanded (N is the total count, the
 * printed line included): 1,379 draws, 25 clears, one blit, a swap. Per
 * framebuffer, in frame order, the trace and what is done here:
 *
 *  fbo  trace                                          here
 *  7    clear C+Z, clear S; 127 draws, all blended     the same counts and order,
 *       SRC_ALPHA/1-SRC_ALPHA, no depth test: 47,      12 of the 119 plain sprites
 *       then 1 alpha-tested with colour mask 0000,     untextured; the masked draw
 *       then 3 alpha-tested, clear Z+S, 17, the same   writes stencil and the 3
 *       1 + 3 again, clear Z+S, 55                     after it test it (a guess)
 *  2    scissored clear C+Z+S                          the same
 *  36   1 draw                                         a 4-tap post draw
 *  103  clear C; 1 blended ONE/1-SRC_ALPHA, 1 not      the same
 *  106  clear C; 4 blended ONE/1-SRC_ALPHA             the same
 *  44   1 depth-tested draw, 2048x2048                 the same, depth only
 *  112  clear Z; 372 depth-tested draws, 256x256       the same, depth only
 *  77   clear C+Z+S; 301 depth-tested draws            floor + 300 quads, 4 MRT + D24S8
 *  114  1 depth-tested draw at 0,448 32x32, then 11    a 32x512 target (a guess), the
 *       scissored colour clears                        same draw and clears
 *  115  clear C; 1 blended draw, 1024x1024             the same
 *  116  clear Z; 1 depth-tested draw, 384x384          the same
 *  77   6 more draws                                   the same
 *  117  1 draw, 128x72                                 the same
 *  77   22 more draws                                  the same
 *  118  1 depth-tested draw, 1x1                       the same
 *  142  1 draw; then the blit of 78 to 140 (the        the same: the blit copies the
 *       previous frame's composite, before 78 draws)   previous frame's 78
 *  132-139, 141  1 draw each                           the depth pyramid, then 141
 *  42 41 37 39 40 38, 89, 87  1 draw each              sky tables, clouds
 *  79   2 draws                                        sky, then lighting
 *  83   clear Z+S; 1 draw with colour mask 0000 and    its own colour and D24S8; the
 *       no depth test reading the main depth, then     masked draw marks stencil where
 *       79 depth-tested opaque draws (14, 46, 19),     the main depth is not sky and the
 *       1 depth-tested ONE/ONE draw                    14 test it (a guess)
 *  82   232 depth-tested ONE/ONE draws, no clear: 229  the lit image (79's) and the
 *       with the G-buffer's vertex layout, 2           main depth: the G-buffer's own
 *       attributeless, 1 model                         229 quads again, 2 full-screen,
 *                                                      1 quad; a light shader of 8 taps
 *  78   1 draw blended 1-SRC_ALPHA/SRC_ALPHA           the same
 *  97-101, 100-97  1 draw each; going up ONE/ONE       the same
 *  144, 90, 92  1 draw each                            the same
 *  2    1 draw, then 1 scissored ONE/CONSTANT_COLOR    the same
 *  0    1 draw (the 2048x2048 scene), 2 scissored      the same; the last draw a small
 *       clears, 188 blended scissored draws, 1         quad (a guess)
 *       blended ONE/1-SRC_ALPHA draw
 *
 * Also from the trace: the formats of the G-buffer's images, read from the
 * textures later passes sample (uAlbedo RGBA8, uNormal RGB10_A2, uEngineLight
 * RGBA8, uVelocity RGBA16F, uMainDepth DEPTH24_STENCIL8), and of the other
 * targets the same way (uColor R11F_G11F_B10F, the bloom chain
 * R11F_G11F_B10F, the depth pyramid R32F, the lamp shadow DEPTH16, the
 * cascades DEPTH24); a target never sampled is RGBA8. Screen-sized targets are
 * scaled from 1920x1200 to 2560x1600 (x4/3), the fixed-size ones are not.
 *
 * Not in the trace, so chosen (guesses): what each draw covers (the trace has
 * no vertex positions), stencil and depth-write state, the shaders (the
 * game's are heavier: Viewpoint's light pass 82 samples 13 textures, here 8;
 * post passes take 4-8 taps), and the textures' contents. Coverage: the 2D
 * sprites on 7 about 1/12 of the screen each (10x the screen in all); the
 * G-buffer a full-screen floor and 300 quads covering about 4x the screen;
 * the 83 draws about 1/20 each; UI quads small.
 *
 * Known pixels, checked by verify: a 32-pixel strip down the left edge of
 * every screen-sized target is kept clear of the random quads.
 *   - 7: an alpha-tested sprite whose left texel has alpha 0.25 and right 1.0:
 *     the left half is discarded (0,0,0,0), the right one is 255,128,0,255;
 *   - 7: a red masked draw marks stencil on a cell, a green stencil-tested
 *     draw covers it and the cell above: the marked cell stays 0,0,0,0, the
 *     other is green;
 *   - 79/82: the lighting draw writes (0.25, 0.25, 0.25) in the strip's
 *     bottom 32x32, and each of 82's two full-screen draws adds (0.125, 0.25,
 *     0.0625) there: 0.5, 0.75, 0.375 once the additive pass is done;
 *   - 2: the composite drew over all of it (alpha not 0).
 *
 * The frame ends in MGLswapBuffers on a 2560x1600 headless default
 * framebuffer, then the runner's glFlush and glFinish.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"
#include "MGLContext.h"

#define VW 2560
#define VH 1600
#define SC(x) ((x) * 4 / 3)         // a 1920x1200 size at 2560x1600
#define STRIP (-0.95f)              // random quads start right of this NDC x

typedef struct {
    float x, y, z, u, v;
    unsigned char c[4];
} VPVertex;

typedef struct {
    GLuint fbo, color[4], depth;
    int w, h, ncolor;
} VPTarget;

// quads in one vertex buffer, 6 vertices each; a run is [first, first + n)
typedef struct { int first, n; } VPRun;

enum {
    RUN_SPRITES7,       // 119 blended sprites on the 2D target
    RUN_ALPHA7,         // 2 random alpha-tested sprites, one per stencil group
    RUN_PROBE7,         // the alpha-test sprite, the red stencil mark, the green cover
    RUN_SMALL,          // one full-target quad, reused by every one-draw pass
    RUN_ATLAS112,       // 372 small depth-tested quads at 256x256
    RUN_GBUF1,          // 301 G-buffer draws: the floor, then 300 quads
    RUN_GBUF2,          // 6 more after the first interruption
    RUN_GBUF3,          // 22 more after the second
    RUN_OPAQUE83,       // 80 depth-tested quads on 83 (14 + 46 + 19, then 1 additive)
    RUN_NEAR,           // a full-screen quad in front of the floor, for 82
    RUN_MODEL82,        // 82's one model draw
    RUN_UI,             // 188 blended UI quads on the window
    RUN_TOP,            // the window's last draw
    RUN_COUNT
};

typedef struct {
    // targets, named after the trace's framebuffers; t82 draws on light79's
    // colour and gbuf77's depth
    VPTarget scene7, scene2, t36, t103, t106, shadow44, lamp112, gbuf77,
             t114, t115, t116, t117, t118, pyr[10], t141, lut[6], t89, t87,
             light79, t83, t82, t78, t140, bloom[5], t144, t90, t92;
    GLuint p_sprite, p_gbuf, p_post, p_depth, p_mark, p_light;
    GLint post_taps, post_texel, post_probe, light_texel;
    GLuint tex1024, light_atlas, scene2048, white, probe;
    GLuint vao, vbo;
    VPRun run[RUN_COUNT];
} Viewpoint;

// the strip's known values, see the top of the file
static const float LIT[3] = { 0.25f, 0.25f, 0.25f };
static const float LIGHT[3] = { 0.125f, 0.25f, 0.0625f };

static const char *VP_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec3 pos;\n"
    "layout(location = 1) in vec2 uv;\n"
    "layout(location = 2) in vec4 col;\n"
    "out vec2 v_uv;\n"
    "out vec4 v_col;\n"
    "void main() { v_uv = uv; v_col = col; gl_Position = vec4(pos, 1.0); }\n";

// the G-buffer: albedo, normal, engine light, velocity
static const char *VP_FS_GBUF =
    "#version 460 core\n"
    "uniform sampler2D uTexture;\n"
    "uniform sampler2D uLight;\n"
    "in vec2 v_uv;\n"
    "in vec4 v_col;\n"
    "layout(location = 0) out vec4 albedo;\n"
    "layout(location = 1) out vec4 normal;\n"
    "layout(location = 2) out vec4 light;\n"
    "layout(location = 3) out vec4 velocity;\n"
    "void main()\n"
    "{\n"
    "    vec4 t = texture(uTexture, v_uv);\n"
    "    vec4 l = texture(uLight, v_uv * vec2(0.25, 0.8) + v_col.xy * 0.1);\n"
    "    albedo = t * v_col;\n"
    "    normal = vec4(normalize(vec3(t.xy * 2.0 - 1.0, 1.0)) * 0.5 + 0.5, 1.0);\n"
    "    light = l * t.a;\n"
    "    velocity = vec4(v_uv * 0.01, t.b, 1.0);\n"
    "}\n";

// a post pass: taps samples spread over up to four inputs; probe.a > 0 writes
// probe.rgb in the bottom-left 32x32 instead
static const char *VP_FS_POST =
    "#version 460 core\n"
    "uniform sampler2D t0;\n"
    "uniform sampler2D t1;\n"
    "uniform sampler2D t2;\n"
    "uniform sampler2D t3;\n"
    "uniform int taps;\n"
    "uniform vec2 texel;\n"
    "uniform vec4 probe;\n"
    "in vec2 v_uv;\n"
    "in vec4 v_col;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main()\n"
    "{\n"
    "    vec4 c = vec4(0.0);\n"
    "    for (int i = 0; i < taps; i++)\n"
    "    {\n"
    "        vec2 uv = v_uv + vec2(float(i % 3) - 1.0, float(i / 3) - 1.0) * texel * (1.0 + float(i));\n"
    "        int k = i & 3;\n"
    "        c += k == 0 ? texture(t0, uv) : k == 1 ? texture(t1, uv) : k == 2 ? texture(t2, uv) : texture(t3, uv);\n"
    "    }\n"
    "    o = c / float(max(taps, 1)) * v_col + vec4(0.0, 0.0, 0.0, 1.0 / 255.0);\n"
    "    if (probe.a > 0.0 && gl_FragCoord.x < 32.0 && gl_FragCoord.y < 32.0)\n"
    "        o = vec4(probe.rgb, 1.0);\n"
    "}\n";

// depth-only passes (shadows) still run a fragment shader that writes nothing
static const char *VP_FS_DEPTH =
    "#version 460 core\n"
    "in vec2 v_uv;\n"
    "in vec4 v_col;\n"
    "void main() { }\n";

// 83's stencil mark: everything the main depth says is not sky
static const char *VP_FS_MARK =
    "#version 460 core\n"
    "uniform sampler2D t0;\n"
    "in vec2 v_uv;\n"
    "in vec4 v_col;\n"
    "void main() { if (texture(t0, v_uv).r >= 1.0) discard; }\n";

// 82's lights, added onto the lit image: the G-buffer, the light atlas, the
// shadow cascade and lamp shadows, and four more inputs; a known value in the
// bottom-left 32x32
static const char *VP_FS_LIGHT =
    "#version 460 core\n"
    "uniform sampler2D uAlbedo;\n"
    "uniform sampler2D uNormal;\n"
    "uniform sampler2D uLight;\n"
    "uniform sampler2D uCascade;\n"
    "uniform sampler2D uLamp;\n"
    "uniform sampler2D uFields;\n"
    "uniform sampler2D uWater;\n"
    "uniform sampler2D uCloud;\n"
    "uniform vec2 texel;\n"
    "in vec2 v_uv;\n"
    "in vec4 v_col;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main()\n"
    "{\n"
    "    vec2 s = gl_FragCoord.xy * texel;\n"
    "    vec4 a = texture(uAlbedo, s);\n"
    "    vec4 n = texture(uNormal, s);\n"
    "    vec4 l = texture(uLight, v_uv * vec2(0.25, 0.8));\n"
    "    float c = texture(uCascade, v_uv).r;\n"
    "    float p = texture(uLamp, v_uv * 2.0).r;\n"
    "    vec4 f = texture(uFields, v_uv);\n"
    "    vec4 w = texture(uWater, v_uv * 3.0);\n"
    "    vec4 k = texture(uCloud, s);\n"
    "    float sh = step(c, 0.99) * 0.5 + 0.5 * step(p, 0.99);\n"
    "    o = a * l * (n.z * sh) * 0.05 + (f + w) * k * 0.01;\n"
    "    if (gl_FragCoord.x < 32.0 && gl_FragCoord.y < 32.0)\n"
    "        o = vec4(0.125, 0.25, 0.0625, 1.0);\n"
    "}\n";

/* ---------- targets ---------- */

// colour formats in fmt (0 ends), depth one of 0, GL_DEPTH_COMPONENT16,
// GL_DEPTH_COMPONENT24, GL_DEPTH24_STENCIL8
static int vp_target(VPTarget *t, int w, int h, const GLenum *fmt, GLenum depth)
{
    GLenum bufs[4];

    memset(t, 0, sizeof *t);
    t->w = w;
    t->h = h;
    glGenFramebuffers(1, &t->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
    for (int i = 0; fmt && fmt[i] && i < 4; i++)
    {
        glGenTextures(1, &t->color[i]);
        glBindTexture(GL_TEXTURE_2D, t->color[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, fmt[i], w, h);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, t->color[i], 0);
        bufs[i] = GL_COLOR_ATTACHMENT0 + i;
        t->ncolor++;
    }
    if (depth)
    {
        glGenTextures(1, &t->depth);
        glBindTexture(GL_TEXTURE_2D, t->depth);
        glTexStorage2D(GL_TEXTURE_2D, 1, depth, w, h);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glFramebufferTexture2D(GL_FRAMEBUFFER, depth == GL_DEPTH24_STENCIL8 ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT,
                               GL_TEXTURE_2D, t->depth, 0);
    }
    if (t->ncolor)
        glDrawBuffers(t->ncolor, bufs);
    else
    {
        glDrawBuffer(GL_NONE);
        glReadBuffer(GL_NONE);
    }
    glBindTexture(GL_TEXTURE_2D, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
    {
        bench_fail("a %dx%d target is incomplete", w, h);
        return 0;
    }
    return 1;
}

static const GLenum F_RGBA8[] = { GL_RGBA8, 0 };
static const GLenum F_R11[] = { GL_R11F_G11F_B10F, 0 };
static const GLenum F_RGBA16F[] = { GL_RGBA16F, 0 };
static const GLenum F_R32F[] = { GL_R32F, 0 };
static const GLenum F_GBUF[] = { GL_RGBA8, GL_RGB10_A2, GL_RGBA8, GL_RGBA16F, 0 };

static void vp_bind(const VPTarget *t)
{
    glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
    glViewport(0, 0, t->w, t->h);
}

/* ---------- geometry ---------- */

static void quad_uv(VPVertex *v, float x0, float y0, float x1, float y1, float z,
                    float u0, float v0, float u1, float v1, const unsigned char c[4])
{
    const float p[6][2] = { { 0, 0 }, { 1, 0 }, { 1, 1 }, { 0, 0 }, { 1, 1 }, { 0, 1 } };

    for (int i = 0; i < 6; i++)
    {
        v[i].x = x0 + (x1 - x0) * p[i][0];
        v[i].y = y0 + (y1 - y0) * p[i][1];
        v[i].z = z;
        v[i].u = u0 + (u1 - u0) * p[i][0];
        v[i].v = v0 + (v1 - v0) * p[i][1];
        memcpy(v[i].c, c, 4);
    }
}

// texture coordinates from the position, us repeats across the target
static void quad(VPVertex *v, float x0, float y0, float x1, float y1, float z, float us, const unsigned char c[4])
{
    quad_uv(v, x0, y0, x1, y1, z, (x0 * 0.5f + 0.5f) * us, (y0 * 0.5f + 0.5f) * us,
            (x1 * 0.5f + 0.5f) * us, (y1 * 0.5f + 0.5f) * us, c);
}

// n quads of side in NDC units at random places right of the strip; z in [z0, z1)
static void quads(VPVertex *v, int n, float side, float z0, float z1, unsigned char alpha, uint32_t *rng)
{
    for (int i = 0; i < n; i++)
    {
        float x = STRIP + bench_randf(rng) * (1.0f - STRIP - side), y = bench_randf(rng) * (2.0f - side) - 1.0f;
        unsigned char c[4] = { (unsigned char)(128 + bench_randi(rng, 128)), (unsigned char)(128 + bench_randi(rng, 128)),
                               (unsigned char)(128 + bench_randi(rng, 128)), alpha };

        quad(v + 6 * i, x, y, x + side, y + side, z0 + (z1 - z0) * bench_randf(rng), 4.0f, c);
    }
}

// the NDC of pixel px of the 2560x1600 targets
static float ndc_x(int px) { return (float)px * 2.0f / VW - 1.0f; }
static float ndc_y(int px) { return (float)px * 2.0f / VH - 1.0f; }

static GLuint noise_texture(int w, int h, uint32_t seed)
{
    unsigned char *px = malloc((size_t)w * h * 4);
    uint32_t rng = seed;
    GLuint tex;

    for (size_t i = 0; i < (size_t)w * h; i++)
    {
        uint32_t r = bench_rand(&rng);

        px[4 * i + 0] = (unsigned char)r;
        px[4 * i + 1] = (unsigned char)(r >> 8);
        px[4 * i + 2] = (unsigned char)(r >> 16);
        px[4 * i + 3] = (unsigned char)(160 + (r >> 24) % 96);
    }
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glBindTexture(GL_TEXTURE_2D, 0);
    free(px);
    return tex;
}

// 2x1, nearest: the left texel's alpha is 0.25, the right one's 1.0
static GLuint probe_texture(void)
{
    static const unsigned char px[8] = { 255, 128, 0, 64, 255, 128, 0, 255 };
    GLuint tex;

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

/* ---------- setup ---------- */

static void *vp_setup(const void *param)
{
    Viewpoint *s = calloc(1, sizeof *s);
    static const unsigned char white[4] = { 255, 255, 255, 255 };
    static const unsigned char red[4] = { 255, 0, 0, 255 }, green[4] = { 0, 255, 0, 255 };
    static const int run_n[RUN_COUNT] = { 119, 2, 3, 1, 372, 301, 6, 22, 80, 1, 1, 188, 1 };
    VPVertex *v;
    uint32_t rng = 1762;
    int total = 0, at;

    (void)param;
    for (int r = 0; r < RUN_COUNT; r++)
    {
        s->run[r].first = total;
        s->run[r].n = run_n[r];
        total += run_n[r];
    }
    v = calloc((size_t)total * 6, sizeof *v);

    quads(v + 6 * s->run[RUN_SPRITES7].first, 119, 0.58f, 0.0f, 0.0f, 200, &rng);  // ~1/12 screen each
    quads(v + 6 * s->run[RUN_ALPHA7].first, 2, 0.58f, 0.0f, 0.0f, 255, &rng);
    at = s->run[RUN_PROBE7].first;
    // pixels 0-15 x 0-15: the alpha-test sprite, u 0-1 over its two texels
    quad_uv(v + 6 * at, ndc_x(0), ndc_y(0), ndc_x(16), ndc_y(16), 0.0f, 0, 0, 1, 1, white);
    // pixels 0-15 x 32-47 marked, 0-15 x 32-63 covered
    quad_uv(v + 6 * (at + 1), ndc_x(0), ndc_y(32), ndc_x(16), ndc_y(48), 0.0f, 0, 0, 1, 1, red);
    quad_uv(v + 6 * (at + 2), ndc_x(0), ndc_y(32), ndc_x(16), ndc_y(64), 0.0f, 0, 0, 1, 1, green);
    quad(v + 6 * s->run[RUN_SMALL].first, -1, -1, 1, 1, 0.0f, 1.0f, white);
    quads(v + 6 * s->run[RUN_ATLAS112].first, 372, 0.15f, -0.9f, 0.9f, 255, &rng);
    at = s->run[RUN_GBUF1].first;
    quad(v + 6 * at, -1, -1, 1, 1, 0.95f, 6.0f, white);                             // the floor, far
    quads(v + 6 * (at + 1), 300, 0.23f, -0.9f, 0.9f, 255, &rng);                    // ~4x the screen in all
    quads(v + 6 * s->run[RUN_GBUF2].first, 6, 0.3f, -0.9f, 0.9f, 255, &rng);
    quads(v + 6 * s->run[RUN_GBUF3].first, 22, 0.23f, -0.9f, 0.9f, 255, &rng);
    quads(v + 6 * s->run[RUN_OPAQUE83].first, 80, 0.45f, -0.5f, 0.5f, 255, &rng);   // ~1/20 screen each
    quad(v + 6 * s->run[RUN_NEAR].first, -1, -1, 1, 1, 0.9f, 1.0f, white);
    quads(v + 6 * s->run[RUN_MODEL82].first, 1, 0.23f, -0.9f, 0.9f, 255, &rng);
    {
        VPVertex *ui = v + 6 * s->run[RUN_UI].first;

        quads(ui, 10, 0.37f, 0.0f, 0.0f, 192, &rng);           // panels, ~1/30 screen each
        quads(ui + 60, 178, 0.1f, 0.0f, 0.0f, 230, &rng);      // icons and text, ~1/400 each
    }
    quads(v + 6 * s->run[RUN_TOP].first, 1, 0.1f, 0.0f, 0.0f, 255, &rng);

    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(1, &s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)total * 6 * sizeof *v, v, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof *v, (void *)offsetof(VPVertex, x));
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof *v, (void *)offsetof(VPVertex, u));
    glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof *v, (void *)offsetof(VPVertex, c));
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glEnableVertexAttribArray(2);
    free(v);

    if (!(s->p_sprite = bench_program(VP_VS, BENCH_FS_TEX_COL, "sprite"))) goto fail;
    if (!(s->p_gbuf = bench_program(VP_VS, VP_FS_GBUF, "gbuffer"))) goto fail;
    if (!(s->p_post = bench_program(VP_VS, VP_FS_POST, "post"))) goto fail;
    if (!(s->p_depth = bench_program(VP_VS, VP_FS_DEPTH, "depth"))) goto fail;
    if (!(s->p_mark = bench_program(VP_VS, VP_FS_MARK, "mark"))) goto fail;
    if (!(s->p_light = bench_program(VP_VS, VP_FS_LIGHT, "light"))) goto fail;
    glUseProgram(s->p_sprite);
    glUniform1i(glGetUniformLocation(s->p_sprite, "t0"), 0);
    glUseProgram(s->p_mark);
    glUniform1i(glGetUniformLocation(s->p_mark, "t0"), 0);
    glUseProgram(s->p_gbuf);
    glUniform1i(glGetUniformLocation(s->p_gbuf, "uTexture"), 0);
    glUniform1i(glGetUniformLocation(s->p_gbuf, "uLight"), 1);
    glUseProgram(s->p_post);
    s->post_taps = glGetUniformLocation(s->p_post, "taps");
    s->post_texel = glGetUniformLocation(s->p_post, "texel");
    s->post_probe = glGetUniformLocation(s->p_post, "probe");
    for (int i = 0; i < 4; i++)
    {
        char nm[4] = { 't', (char)('0' + i), 0, 0 };

        glUniform1i(glGetUniformLocation(s->p_post, nm), i);
    }
    glUseProgram(s->p_light);
    {
        static const char *const in[8] = { "uAlbedo", "uNormal", "uLight", "uCascade", "uLamp", "uFields", "uWater", "uCloud" };

        for (int i = 0; i < 8; i++)
            glUniform1i(glGetUniformLocation(s->p_light, in[i]), i);
    }
    s->light_texel = glGetUniformLocation(s->p_light, "texel");
    glUniform2f(s->light_texel, 1.0f / VW, 1.0f / VH);

    s->tex1024 = noise_texture(1024, 1024, 77);
    s->light_atlas = noise_texture(4080, 1280, 5);
    s->scene2048 = noise_texture(2048, 2048, 634);
    s->white = bench_solid_texture(16, white);
    s->probe = probe_texture();

    // targets, in the order the frame uses them
    if (!vp_target(&s->scene7, VW, VH, F_RGBA8, GL_DEPTH24_STENCIL8)) goto fail;
    if (!vp_target(&s->scene2, VW, VH, F_RGBA8, GL_DEPTH24_STENCIL8)) goto fail;
    if (!vp_target(&s->t36, 672, 504, F_RGBA8, 0)) goto fail;
    if (!vp_target(&s->t103, 160, 160, F_RGBA8, 0)) goto fail;
    if (!vp_target(&s->t106, 66, 66, F_RGBA8, 0)) goto fail;
    if (!vp_target(&s->shadow44, 2048, 2048, NULL, GL_DEPTH_COMPONENT24)) goto fail;
    if (!vp_target(&s->lamp112, 256, 256, NULL, GL_DEPTH_COMPONENT16)) goto fail;
    if (!vp_target(&s->gbuf77, VW, VH, F_GBUF, GL_DEPTH24_STENCIL8)) goto fail;
    if (!vp_target(&s->t114, 32, 512, F_RGBA8, GL_DEPTH_COMPONENT24)) goto fail;
    if (!vp_target(&s->t115, 1024, 1024, F_RGBA8, 0)) goto fail;
    if (!vp_target(&s->t116, 384, 384, NULL, GL_DEPTH_COMPONENT24)) goto fail;
    if (!vp_target(&s->t117, 128, 72, F_RGBA8, 0)) goto fail;
    if (!vp_target(&s->t118, 1, 1, F_RGBA8, GL_DEPTH_COMPONENT24)) goto fail;
    {
        // the depth pyramid: 142 at 240x150, then 132-139 from 480x300 down to 3x2
        static const int pw[10] = { SC(240), SC(480), SC(240), SC(120), SC(60), SC(30), SC(15), SC(7), SC(3), 0 };
        static const int ph[10] = { SC(150), SC(300), SC(150), SC(75), SC(37), SC(18), SC(9), SC(4), SC(2), 0 };

        for (int i = 0; i < 9; i++)
            if (!vp_target(&s->pyr[i], pw[i], ph[i], F_R32F, 0)) goto fail;
    }
    if (!vp_target(&s->t141, SC(480), SC(300), F_RGBA16F, 0)) goto fail;
    {
        // sky tables, fixed sizes: 42, 41, 37, 39, 40, 38
        static const int lw[6] = { 512, 512, 192, 32, 10, 10 }, lh[6] = { 512, 512, 108, 16, 16, 1 };

        for (int i = 0; i < 6; i++)
            if (!vp_target(&s->lut[i], lw[i], lh[i], F_RGBA16F, 0)) goto fail;
    }
    if (!vp_target(&s->t89, SC(240), SC(150), F_RGBA16F, 0)) goto fail;
    if (!vp_target(&s->t87, SC(960), SC(600), F_RGBA16F, 0)) goto fail;
    if (!vp_target(&s->light79, VW, VH, F_R11, 0)) goto fail;
    if (!vp_target(&s->t83, VW, VH, F_RGBA16F, GL_DEPTH24_STENCIL8)) goto fail;
    if (!vp_target(&s->t90, VW, VH, F_RGBA16F, 0)) goto fail;
    if (!vp_target(&s->t92, VW, VH, F_RGBA16F, 0)) goto fail;
    if (!vp_target(&s->t78, VW, VH, F_RGBA16F, 0)) goto fail;
    if (!vp_target(&s->t140, SC(480), SC(300), F_RGBA16F, 0)) goto fail;
    if (!vp_target(&s->t144, 128, 72, F_RGBA8, 0)) goto fail;
    {
        // bloom: 97-101, 960x600 down to 60x37
        static const int bw[5] = { SC(960), SC(480), SC(240), SC(120), SC(60) };
        static const int bh[5] = { SC(600), SC(300), SC(150), SC(75), SC(37) };

        for (int i = 0; i < 5; i++)
            if (!vp_target(&s->bloom[i], bw[i], bh[i], F_R11, 0)) goto fail;
    }
    // 82 has no clear: it adds lights onto the lit image 79 wrote, tested
    // against the G-buffer's depth
    memset(&s->t82, 0, sizeof s->t82);
    s->t82.w = VW;
    s->t82.h = VH;
    glGenFramebuffers(1, &s->t82.fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, s->t82.fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s->light79.color[0], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, s->gbuf77.depth, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
    {
        bench_fail("the light target on the main depth is incomplete");
        goto fail;
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindVertexArray(s->vao);
    return s;

fail:
    free(s);
    return NULL;
}

/* ---------- frame ---------- */

static void draw_run(const Viewpoint *s, int run, int from, int n)
{
    glDrawArrays(GL_TRIANGLES, 6 * (s->run[run].first + from), 6 * n);
}

static void draw_each(const Viewpoint *s, int run, int from, int n)
{
    for (int i = 0; i < n; i++)
        draw_run(s, run, from + i, 1);
}

static void tex(int unit, GLuint t)
{
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(GL_TEXTURE_2D, t);
}

// one full-target post draw of taps samples over up to four inputs
static void post(const Viewpoint *s, const VPTarget *dst, int taps, GLuint a, GLuint b, GLuint c, GLuint d)
{
    vp_bind(dst);
    glUseProgram(s->p_post);
    glUniform1i(s->post_taps, taps);
    glUniform2f(s->post_texel, 1.0f / dst->w, 1.0f / dst->h);
    tex(0, a);
    tex(1, b ? b : a);
    tex(2, c ? c : a);
    tex(3, d ? d : a);
    draw_run(s, RUN_SMALL, 0, 1);
}

static void depth_on(int write)
{
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glDepthMask(write ? GL_TRUE : GL_FALSE);
}

static void depth_off(void)
{
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
}

// on: the blend factors; off with src 0
static void blend(GLenum src, GLenum dst)
{
    if (src)
    {
        glEnable(GL_BLEND);
        glBlendFunc(src, dst);
    }
    else
        glDisable(GL_BLEND);
}

#define ALPHA GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA
#define PREMUL GL_ONE, GL_ONE_MINUS_SRC_ALPHA
#define ADD GL_ONE, GL_ONE
#define OFF 0, 0

// 7: plain sprites [from, from + n), every tenth untextured
static void sprites7(const Viewpoint *s, int from, int n)
{
    for (int i = from; i < from + n; i++)
    {
        tex(0, i % 10 ? s->tex1024 : s->white);
        draw_run(s, RUN_SPRITES7, i, 1);
    }
}

// 7: an alpha-tested draw with colour off that marks stencil, then three
// alpha-tested draws that test it: the alpha probe, the green cover, sprite k
static void stencil7(const Viewpoint *s, int k)
{
    glEnable(GL_ALPHA_TEST);
    glAlphaFunc(GL_GREATER, 0.5f);
    glEnable(GL_STENCIL_TEST);
    glStencilMask(0xFF);
    glStencilFunc(GL_ALWAYS, 1, 0xFF);
    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    tex(0, s->white);
    draw_run(s, RUN_PROBE7, 1, 1);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glStencilFunc(GL_NOTEQUAL, 1, 0xFF);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    tex(0, s->probe);
    draw_run(s, RUN_PROBE7, 0, 1);
    tex(0, s->white);
    draw_run(s, RUN_PROBE7, 2, 1);
    tex(0, s->tex1024);
    draw_run(s, RUN_ALPHA7, k, 1);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_ALPHA_TEST);
}

static void vp_frame(void *st, int frame)
{
    Viewpoint *s = st;
    GLuint *g = s->gbuf77.color;

    (void)frame;
    glBindVertexArray(s->vao);
    depth_off();
    blend(OFF);

    // 7: the 2D target: clear colour+depth, then stencil; 127 blended draws
    // in three groups split by depth+stencil clears
    vp_bind(&s->scene7);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glClear(GL_STENCIL_BUFFER_BIT);
    glUseProgram(s->p_sprite);
    blend(ALPHA);
    sprites7(s, 0, 47);
    stencil7(s, 0);
    glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    sprites7(s, 47, 17);
    stencil7(s, 1);
    glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    sprites7(s, 64, 55);
    blend(OFF);

    // 2: a scissored clear of everything, nothing drawn yet
    vp_bind(&s->scene2);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, VW, VH);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);

    // 36, 103, 106: small passes
    post(s, &s->t36, 4, s->tex1024, 0, 0, 0);
    vp_bind(&s->t103);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(s->p_sprite);
    tex(0, s->tex1024);
    blend(PREMUL);
    draw_run(s, RUN_SMALL, 0, 1);
    blend(OFF);
    draw_run(s, RUN_SMALL, 0, 1);
    vp_bind(&s->t106);
    glClear(GL_COLOR_BUFFER_BIT);
    blend(PREMUL);
    for (int i = 0; i < 4; i++)
        draw_run(s, RUN_SMALL, 0, 1);
    blend(OFF);

    // 44: one depth draw into the 2048x2048 cascade
    vp_bind(&s->shadow44);
    glUseProgram(s->p_depth);
    depth_on(1);
    draw_run(s, RUN_SMALL, 0, 1);

    // 112: the lamp shadow atlas, depth cleared, 372 depth draws
    vp_bind(&s->lamp112);
    glClear(GL_DEPTH_BUFFER_BIT);
    draw_each(s, RUN_ATLAS112, 0, 372);

    // 77: the G-buffer, cleared, 301 depth-tested textured draws
    vp_bind(&s->gbuf77);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glUseProgram(s->p_gbuf);
    tex(0, s->tex1024);
    tex(1, s->light_atlas);
    draw_each(s, RUN_GBUF1, 0, 301);

    // 114: one depth-tested draw into a 32x32 cell, then 11 scissored clears
    // of other cells
    vp_bind(&s->t114);
    glViewport(0, 448, 32, 32);
    glUseProgram(s->p_sprite);
    tex(0, s->white);
    draw_run(s, RUN_SMALL, 0, 1);
    depth_off();
    glEnable(GL_SCISSOR_TEST);
    for (int i = 0; i < 11; i++)
    {
        glScissor(0, 32 * i, 32, 32);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    glDisable(GL_SCISSOR_TEST);

    // 115 (blended), 116 (depth), then 77 again
    vp_bind(&s->t115);
    glClear(GL_COLOR_BUFFER_BIT);
    blend(ALPHA);
    tex(0, s->tex1024);
    draw_run(s, RUN_SMALL, 0, 1);
    blend(OFF);
    vp_bind(&s->t116);
    glClear(GL_DEPTH_BUFFER_BIT);
    glUseProgram(s->p_depth);
    depth_on(1);
    draw_run(s, RUN_SMALL, 0, 1);

    vp_bind(&s->gbuf77);
    glUseProgram(s->p_gbuf);
    tex(0, s->tex1024);
    tex(1, s->light_atlas);
    draw_each(s, RUN_GBUF2, 0, 6);

    // 117 (128x72), then 77 a third time, then 118 (1x1, depth-tested)
    depth_off();
    post(s, &s->t117, 4, s->tex1024, 0, 0, 0);
    vp_bind(&s->gbuf77);
    glUseProgram(s->p_gbuf);
    tex(0, s->tex1024);
    tex(1, s->light_atlas);
    depth_on(1);
    draw_each(s, RUN_GBUF3, 0, 22);
    vp_bind(&s->t118);
    glUseProgram(s->p_sprite);
    tex(0, s->white);
    draw_run(s, RUN_SMALL, 0, 1);
    depth_off();

    // 142, then the history copy (last frame's 78 to a quarter-size target),
    // 132-139: the depth pyramid, 141
    post(s, &s->pyr[0], 4, s->gbuf77.depth, 0, 0, 0);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s->t78.fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s->t140.fbo);
    glBlitFramebuffer(0, 0, VW, VH, 0, 0, s->t140.w, s->t140.h, GL_COLOR_BUFFER_BIT, GL_LINEAR);
    post(s, &s->pyr[1], 4, s->gbuf77.depth, 0, 0, 0);
    for (int i = 2; i < 9; i++)
        post(s, &s->pyr[i], 4, s->pyr[i - 1].color[0], 0, 0, 0);
    post(s, &s->t141, 8, g[0], g[1], g[2], s->pyr[1].color[0]);

    // sky tables 42, 41, 37, 39, 40, 38, then clouds 89, 87
    for (int i = 0; i < 6; i++)
        post(s, &s->lut[i], 4, s->tex1024, 0, 0, 0);
    post(s, &s->t89, 6, s->lut[0].color[0], s->lut[2].color[0], 0, 0);
    post(s, &s->t87, 6, s->t89.color[0], s->lut[1].color[0], 0, 0);

    // 79: sky, then lighting from the G-buffer, with the known value
    post(s, &s->light79, 6, s->lut[2].color[0], s->t87.color[0], s->lut[0].color[0], 0);
    glUniform4f(s->post_probe, LIT[0], LIT[1], LIT[2], 1.0f);
    post(s, &s->light79, 8, g[0], g[1], g[2], s->gbuf77.depth);
    glUniform4f(s->post_probe, 0, 0, 0, 0);

    // 83: its own depth and stencil cleared; a colourless draw marks stencil
    // where the main depth is not sky; 14 opaque depth-tested draws inside
    // the mark, 46 and 19 more, then one additive
    vp_bind(&s->t83);
    glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_ALWAYS, 1, 0xFF);
    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glUseProgram(s->p_mark);
    tex(0, s->gbuf77.depth);
    draw_run(s, RUN_SMALL, 0, 1);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glStencilFunc(GL_EQUAL, 1, 0xFF);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    depth_on(1);
    glUseProgram(s->p_gbuf);
    tex(0, s->tex1024);
    tex(1, s->light_atlas);
    draw_each(s, RUN_OPAQUE83, 0, 14);
    glDisable(GL_STENCIL_TEST);
    draw_each(s, RUN_OPAQUE83, 14, 65);
    blend(ADD);
    draw_run(s, RUN_OPAQUE83, 79, 1);

    // 82: 232 additive depth-tested lights on the lit image: the G-buffer's
    // quads again (each passes where it is in front), two full-screen, a model
    vp_bind(&s->t82);
    depth_on(0);
    glUseProgram(s->p_light);
    tex(0, g[0]);
    tex(1, g[1]);
    tex(2, s->light_atlas);
    tex(3, s->shadow44.depth);
    tex(4, s->lamp112.depth);
    tex(5, s->t36.color[0]);
    tex(6, s->tex1024);
    tex(7, s->lut[0].color[0]);
    draw_each(s, RUN_GBUF1, 1, 229);
    draw_run(s, RUN_NEAR, 0, 1);
    draw_run(s, RUN_NEAR, 0, 1);
    draw_run(s, RUN_MODEL82, 0, 1);
    for (int i = 7; i > 0; i--)
        tex(i, 0);
    depth_off();

    // 78: one full-screen composite blended 1-SRC_ALPHA/SRC_ALPHA
    blend(GL_ONE_MINUS_SRC_ALPHA, GL_SRC_ALPHA);
    post(s, &s->t78, 6, s->light79.color[0], s->t83.color[0], g[3], 0);
    blend(OFF);

    // bloom 97-101 down, then 100-97 up, added
    post(s, &s->bloom[0], 4, s->light79.color[0], 0, 0, 0);
    for (int i = 1; i < 5; i++)
        post(s, &s->bloom[i], 4, s->bloom[i - 1].color[0], 0, 0, 0);
    blend(ADD);
    for (int i = 3; i >= 0; i--)
        post(s, &s->bloom[i], 4, s->bloom[i + 1].color[0], 0, 0, 0);
    blend(OFF);

    // 144, then 90 (composite), 92 (temporal), 2 (to the scene target, then
    // a scissored ONE/CONSTANT_COLOR draw)
    post(s, &s->t144, 4, s->light79.color[0], 0, 0, 0);
    post(s, &s->t90, 8, s->light79.color[0], s->bloom[0].color[0], s->t78.color[0], s->t83.color[0]);
    post(s, &s->t92, 5, s->t90.color[0], s->t140.color[0], g[3], 0);   // history: the quarter-size copy
    post(s, &s->scene2, 4, s->t92.color[0], 0, 0, 0);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, VW, VH);
    glBlendColor(0.5f, 0.5f, 0.5f, 0.5f);
    blend(GL_ONE, GL_CONSTANT_COLOR);
    post(s, &s->scene2, 4, s->t144.color[0], 0, 0, 0);
    blend(OFF);
    glDisable(GL_SCISSOR_TEST);

    // 0: the window: the scene texture over the whole window, two scissored
    // clears, 188 blended scissored UI quads, one premultiplied, the swap
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, VW, VH);
    glUseProgram(s->p_sprite);
    tex(0, s->scene2048);
    draw_run(s, RUN_SMALL, 0, 1);
    glEnable(GL_SCISSOR_TEST);
    glScissor(40, 40, 400, 120);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glScissor(44, 44, 392, 112);
    glClearColor(1, 1, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glScissor(0, 0, VW, VH);
    blend(ALPHA);
    tex(0, s->tex1024);
    draw_each(s, RUN_UI, 0, 188);
    glDisable(GL_SCISSOR_TEST);
    blend(PREMUL);
    tex(0, s->scene2048);
    draw_run(s, RUN_TOP, 0, 1);
    blend(OFF);
    tex(0, 0);
    glActiveTexture(GL_TEXTURE0);

    MGLswapBuffers(NULL);
}

static int rgba_is(const unsigned char *px, int r, int g, int b, int a)
{
    return abs(px[0] - r) <= 1 && abs(px[1] - g) <= 1 && abs(px[2] - b) <= 1 && abs(px[3] - a) <= 1;
}

static int vp_verify(void *st, char *msg, size_t n)
{
    Viewpoint *s = st;
    static const struct { int x, y, r, g, b, a; const char *what; } k7[4] = {
        { 4, 8, 0, 0, 0, 0, "the alpha test's discarded half" },
        { 12, 8, 255, 128, 0, 255, "the alpha test's kept half" },
        { 8, 40, 0, 0, 0, 0, "the stencil-marked cell (red: colour mask ignored; green: stencil ignored)" },
        { 8, 56, 0, 255, 0, 255, "the cell beside the stencil mark" },
    };
    unsigned char px[4] = { 0, 0, 0, 0 };
    float lit[4] = { 0, 0, 0, 0 }, want[3];

    glFinish();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s->scene7.fbo);
    for (int i = 0; i < 4; i++)
    {
        glReadPixels(k7[i].x, k7[i].y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
        if (!rgba_is(px, k7[i].r, k7[i].g, k7[i].b, k7[i].a))
        {
            snprintf(msg, n, "7 at %d,%d (%s) is %d,%d,%d,%d, want %d,%d,%d,%d", k7[i].x, k7[i].y, k7[i].what,
                     px[0], px[1], px[2], px[3], k7[i].r, k7[i].g, k7[i].b, k7[i].a);
            return 0;
        }
    }

    // the lit image: the lighting draw's value plus two full-screen lights
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s->light79.fbo);
    glReadPixels(16, 16, 1, 1, GL_RGBA, GL_FLOAT, lit);
    for (int i = 0; i < 3; i++)
        want[i] = LIT[i] + 2 * LIGHT[i];
    if (fabsf(lit[0] - want[0]) > 0.01f || fabsf(lit[1] - want[1]) > 0.01f || fabsf(lit[2] - want[2]) > 0.01f)
    {
        snprintf(msg, n, "the lit image at 16,16 is %.4f,%.4f,%.4f, want %.4f,%.4f,%.4f (lighting + 2 additive lights)",
                 lit[0], lit[1], lit[2], want[0], want[1], want[2]);
        return 0;
    }

    // the last pass into the scene target drew over all of it
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s->scene2.fbo);
    glReadPixels(VW / 2, VH / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    if (px[3] == 0)
    {
        snprintf(msg, n, "the composite target's centre is %d,%d,%d,%d: nothing drawn", px[0], px[1], px[2], px[3]);
        return 0;
    }
    return 1;
}

static void vp_teardown(void *st)
{
    free(st);
}

const BenchScenario bench_viewpoint_like_2560 = {
    "viewpoint_like_2560",
    "a whole frame shaped like Project Zomboid + Viewpoint at 2560x1600: 1,379 draws in the trace's "
    "order, a 4-MRT + D24S8 G-buffer of 329 draws entered 3 times, 232 additive lights, post passes, "
    "bloom, 190 UI draws, swap",
    vp_setup, vp_frame, vp_verify, vp_teardown, NULL, NULL,
    VW, VH,
    // the game's alpha test (glAlphaFunc)
    .needs_compat = 1,
};

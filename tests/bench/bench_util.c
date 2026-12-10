/*
 * Copyright (C) The MooGL Project
 *
 * bench_util.c
 * MGL
 *
 * Helpers the mgl_bench scenarios share.
 */

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"

static char g_fail[2048];

void bench_fail(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vsnprintf(g_fail, sizeof g_fail, fmt, ap);
    va_end(ap);
}

const char *bench_fail_message(void)
{
    return g_fail[0] ? g_fail : "setup failed";
}

uint32_t bench_rand(uint32_t *s)
{
    uint32_t x = *s ? *s : 0x9e3779b9u;

    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return *s = x;
}

float bench_randf(uint32_t *s)
{
    return (float)(bench_rand(s) >> 8) * (1.0f / 16777216.0f);
}

int bench_randi(uint32_t *s, int n)
{
    return (int)(bench_rand(s) % (uint32_t)n);
}

GLuint bench_program(const char *vs, const char *fs, const char *what)
{
    char log[4096];
    GLuint p = mgl_build_program(vs, fs, log, sizeof log);

    if (!p)
        bench_fail("program %s failed to build: %s", what, log);
    return p;
}

GLuint bench_compute(const char *cs, const char *what)
{
    char log[4096];
    GLuint p = mgl_build_compute_program(cs, log, sizeof log);

    if (!p)
        bench_fail("compute program %s failed to build: %s", what, log);
    return p;
}

int bench_target(BenchTarget *t, int w, int h, int with_depth)
{
    GLenum status;

    memset(t, 0, sizeof *t);
    t->w = w;
    t->h = h;

    glGenTextures(1, &t->color);
    glBindTexture(GL_TEXTURE_2D, t->color);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    if (with_depth)
    {
        glGenTextures(1, &t->depth);
        glBindTexture(GL_TEXTURE_2D, t->depth);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, w, h, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, NULL);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }

    glBindTexture(GL_TEXTURE_2D, 0);

    glGenFramebuffers(1, &t->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t->color, 0);
    if (with_depth)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, t->depth, 0);

    status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE)
    {
        bench_fail("framebuffer %dx%d incomplete: 0x%x", w, h, status);
        return 0;
    }

    glViewport(0, 0, w, h);
    return 1;
}

void bench_bind_target(const BenchTarget *t)
{
    glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
    glViewport(0, 0, t->w, t->h);
}

void bench_read(const BenchTarget *t, int x, int y, unsigned char out[4])
{
    memset(out, 0, 4);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, t->fbo);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, out);
}

GLuint bench_solid_texture(int size, const unsigned char rgba[4])
{
    size_t n = (size_t)size * (size_t)size;
    unsigned char *px = malloc(n * 4);
    GLuint tex;

    for (size_t i = 0; i < n; i++)
        memcpy(px + i * 4, rgba, 4);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);
    free(px);
    return tex;
}

int bench_tex_pool(BenchTexPool *p, int n, int size, uint32_t seed)
{
    uint32_t r = seed;

    p->n = n;
    p->size = size;
    p->tex = calloc((size_t)n, sizeof *p->tex);
    p->rgba = calloc((size_t)n, sizeof *p->rgba);

    for (int i = 0; i < n; i++)
    {
        p->rgba[i][0] = (unsigned char)(32 + bench_randi(&r, 192));
        p->rgba[i][1] = (unsigned char)(32 + bench_randi(&r, 192));
        p->rgba[i][2] = (unsigned char)(32 + bench_randi(&r, 192));
        p->rgba[i][3] = 255;
        p->tex[i] = bench_solid_texture(size, p->rgba[i]);
    }
    return 1;
}

void bench_tex_pool_free(BenchTexPool *p)
{
    free(p->tex);
    free(p->rgba);
    memset(p, 0, sizeof *p);
}

void bench_bind_tex(int unit, GLuint tex, int nparams)
{
    glActiveTexture(GL_TEXTURE0 + (GLenum)unit);
    glBindTexture(GL_TEXTURE_2D, tex);
    if (nparams > 0) glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    if (nparams > 1) glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    if (nparams > 2) glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    if (nparams > 3) glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

void bench_tile_ndc(const BenchGrid *g, int tile, float *x0, float *y0, float *x1, float *y1)
{
    int col = tile % g->cols, row = tile / g->cols;

    *x0 = -1.0f + 2.0f * ((float)col + 0.1f) / (float)g->cols;
    *x1 = -1.0f + 2.0f * ((float)col + 0.9f) / (float)g->cols;
    *y0 = -1.0f + 2.0f * ((float)row + 0.1f) / (float)g->rows;
    *y1 = -1.0f + 2.0f * ((float)row + 0.9f) / (float)g->rows;
}

void bench_tile_centre(const BenchGrid *g, int tile, int w, int h, int *x, int *y)
{
    int col = tile % g->cols, row = tile / g->cols;

    *x = (int)(((float)col + 0.5f) * (float)w / (float)g->cols);
    *y = (int)(((float)row + 0.5f) * (float)h / (float)g->rows);
}

int bench_grid(BenchGrid *g, int cols, int rows, uint32_t seed, int alpha_low_every)
{
    uint32_t r = seed;

    memset(g, 0, sizeof *g);
    g->cols = cols;
    g->rows = rows;
    g->tiles = cols * rows;

    if (g->tiles * 4 > 65536)
    {
        bench_fail("grid %dx%d too big for 16-bit indices", cols, rows);
        return 0;
    }

    g->verts = calloc((size_t)g->tiles * 4, sizeof *g->verts);
    g->idx = calloc((size_t)g->tiles * 6, sizeof *g->idx);
    g->rgba = calloc((size_t)g->tiles, sizeof *g->rgba);

    for (int t = 0; t < g->tiles; t++)
    {
        float x0, y0, x1, y1;
        BenchVertex *v = g->verts + t * 4;
        GLushort *ix = g->idx + t * 6;
        unsigned char *c = g->rgba[t];

        bench_tile_ndc(g, t, &x0, &y0, &x1, &y1);
        c[0] = (unsigned char)(32 + bench_randi(&r, 224));
        c[1] = (unsigned char)(32 + bench_randi(&r, 224));
        c[2] = (unsigned char)(32 + bench_randi(&r, 224));
        c[3] = (alpha_low_every > 0 && bench_randi(&r, alpha_low_every) == 0) ? 64 : 255;

        v[0] = (BenchVertex){ x0, y0, 0.0f, 0.0f, { c[0], c[1], c[2], c[3] } };
        v[1] = (BenchVertex){ x1, y0, 1.0f, 0.0f, { c[0], c[1], c[2], c[3] } };
        v[2] = (BenchVertex){ x1, y1, 1.0f, 1.0f, { c[0], c[1], c[2], c[3] } };
        v[3] = (BenchVertex){ x0, y1, 0.0f, 1.0f, { c[0], c[1], c[2], c[3] } };

        ix[0] = (GLushort)(t * 4 + 0); ix[1] = (GLushort)(t * 4 + 1); ix[2] = (GLushort)(t * 4 + 2);
        ix[3] = (GLushort)(t * 4 + 0); ix[4] = (GLushort)(t * 4 + 2); ix[5] = (GLushort)(t * 4 + 3);
    }

    glGenVertexArrays(1, &g->vao);
    glBindVertexArray(g->vao);

    glGenBuffers(1, &g->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, g->vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)((size_t)g->tiles * 4 * sizeof *g->verts), g->verts, GL_STATIC_DRAW);

    glGenBuffers(1, &g->ibo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, g->ibo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)((size_t)g->tiles * 6 * sizeof *g->idx), g->idx, GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(BenchVertex), (const void *)offsetof(BenchVertex, x));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(BenchVertex), (const void *)offsetof(BenchVertex, u));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(BenchVertex), (const void *)offsetof(BenchVertex, c));

    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    return 1;
}

void bench_grid_free(BenchGrid *g)
{
    free(g->verts);
    free(g->idx);
    free(g->rgba);
    memset(g, 0, sizeof *g);
}

int bench_near(const unsigned char a[4], const unsigned char b[4], int tol)
{
    for (int i = 0; i < 4; i++)
        if (abs((int)a[i] - (int)b[i]) > tol)
            return 0;
    return 1;
}

unsigned char bench_mul8(unsigned char a, unsigned char b)
{
    return (unsigned char)(((int)a * (int)b + 127) / 255);
}

const char *BENCH_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "layout(location = 1) in vec2 uv;\n"
    "layout(location = 2) in vec4 col;\n"
    "out vec2 v_uv;\n"
    "out vec4 v_col;\n"
    "void main() { v_uv = uv; v_col = col; gl_Position = vec4(pos, 0.0, 1.0); }\n";

const char *BENCH_FS_TEX_COL =
    "#version 460 core\n"
    "uniform sampler2D t0;\n"
    "in vec2 v_uv;\n"
    "in vec4 v_col;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() { o = texture(t0, v_uv) * v_col; }\n";

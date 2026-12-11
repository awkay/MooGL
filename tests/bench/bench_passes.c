/*
 * Copyright (C) The MooGL Project
 *
 * bench_passes.c
 * MGL
 *
 * Framebuffer switching, compatibility-profile client-array draws with the
 * fixed-function alpha test, and glMultiDrawElementsIndirect.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"
#include "MGLContext.h"

#define GRID_COLS 40
#define GRID_ROWS 38

static int check_px(const BenchTarget *t, const BenchGrid *g, int tile, const unsigned char e[4], int tol,
                    const char *what, char *msg, size_t n)
{
    unsigned char got[4];
    int x, y;

    bench_tile_centre(g, tile, t->w, t->h, &x, &y);
    bench_read(t, x, y, got);
    if (!bench_near(got, e, tol))
    {
        snprintf(msg, n, "%s: tile %d at (%d,%d) of a %dx%d target is %d,%d,%d,%d, expected %d,%d,%d,%d",
                 what, tile, x, y, t->w, t->h, got[0], got[1], got[2], got[3], e[0], e[1], e[2], e[3]);
        return 0;
    }
    return 1;
}

/* =====================================================================
 * pass_switch: 42 FBO switches per frame over 36 FBOs, a clear on every
 * third, 10 draws each.
 * ===================================================================== */

#define PS_FBOS 36
#define PS_PASSES 42
#define PS_DRAWS_PER_PASS 10

typedef struct {
    BenchTarget fbo[PS_FBOS];
    BenchGrid g;
    GLuint prog, white;
    int seq[PS_PASSES];
    int last_frame;
} PassSwitch;

// 4 at the game's 1920x1200, then 1024, 512 and 256 square, all colour + depth
static void ps_size(int i, int *w, int *h)
{
    if (i < 4)       { *w = 1920; *h = 1200; }
    else if (i < 12) { *w = *h = 1024; }
    else if (i < 24) { *w = *h = 512; }
    else             { *w = *h = 256; }
}

// passes 0..35 visit every FBO once, 36..41 go back to six of them
static void ps_sequence(int seq[PS_PASSES])
{
    static const int back[6] = { 6, 12, 18, 24, 30, 0 };

    for (int p = 0; p < PS_PASSES; p++)
        seq[p] = p < PS_FBOS ? p : back[p - PS_FBOS];
}

static void *ps_setup(const void *param)
{
    PassSwitch *s = calloc(1, sizeof *s);
    static const unsigned char w[4] = { 255, 255, 255, 255 };

    (void)param;
    for (int i = 0; i < PS_FBOS; i++)
    {
        int fw, fh;

        ps_size(i, &fw, &fh);
        if (!bench_target(&s->fbo[i], fw, fh, 1)) goto fail;
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    }
    if (!bench_grid(&s->g, GRID_COLS, GRID_ROWS, 42, 0)) goto fail;
    if (!(s->prog = bench_program(BENCH_VS, BENCH_FS_TEX_COL, "tex_col"))) goto fail;
    s->white = bench_solid_texture(16, w);
    ps_sequence(s->seq);

    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "t0"), 0);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    return s;

fail:
    free(s);
    return NULL;
}

static void ps_frame(void *st, int frame)
{
    PassSwitch *s = st;

    s->last_frame = frame;
    glUseProgram(s->prog);
    glBindVertexArray(s->g.vao);
    bench_bind_tex(0, s->white, 0);

    for (int p = 0; p < PS_PASSES; p++)
    {
        bench_bind_target(&s->fbo[s->seq[p]]);
        if (p % 3 == 0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        for (int d = 0; d < PS_DRAWS_PER_PASS; d++)
        {
            // the tiles move every frame, so a pass that is never cleared still
            // shows whether this frame's draws landed
            int tile = (p * PS_DRAWS_PER_PASS + d + frame * 7) % s->g.tiles;

            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(tile));
        }
    }
}

static int ps_verify(void *st, char *msg, size_t n)
{
    PassSwitch *s = st;
    // the last pass (FBO 0, not cleared then), a cleared small one, an uncleared big one
    static const int passes[] = { PS_PASSES - 1, 33, 1 };

    glFinish();
    for (int i = 0; i < 3; i++)
    {
        int p = passes[i];
        int tile = (p * PS_DRAWS_PER_PASS + PS_DRAWS_PER_PASS - 1 + s->last_frame * 7) % s->g.tiles;
        char what[64];

        snprintf(what, sizeof what, "pass %d (fbo %d)", p, s->seq[p]);
        if (!check_px(&s->fbo[s->seq[p]], &s->g, tile, s->g.rgba[tile], 1, what, msg, n))
            return 0;
    }
    return 1;
}

static void ps_teardown(void *st)
{
    PassSwitch *s = st;

    bench_grid_free(&s->g);
    free(s);
}

const BenchScenario bench_pass_switch = {
    "pass_switch",
    "42 FBO switches over 36 colour+depth FBOs (4 at 1920x1200), clear on every third, 10 draws each",
    ps_setup, ps_frame, ps_verify, ps_teardown, NULL
};

/* =====================================================================
 * client_arrays_*: compatibility-profile draws from VAO 0, fixed-function
 * texturing (GL_MODULATE) and alpha test, half from client memory and half
 * from a VBO, pointers respecified per draw as a sprite batcher does.
 * ===================================================================== */

#define CA_DRAWS 100
#define CA_QUADS_PER_DRAW 8
#define CA_TEX_POOL 32

typedef struct {
    int range, toggle;
    BenchTarget t;
    BenchGrid g;
    BenchTexPool pool;
    int pick[CA_DRAWS];
} ClientArrays;

static void *ca_setup(const void *param)
{
    ClientArrays *s = calloc(1, sizeof *s);
    uint32_t r = 31;

    // param: CA_RANGE and CA_TOGGLE bits
    s->range = param && (*(const int *)param & 1);
    s->toggle = param && (*(const int *)param & 2);
    if (!bench_target(&s->t, 1920, 1200, 1)) goto fail;
    // a quarter of the tiles get alpha 64, which the alpha test discards
    if (!bench_grid(&s->g, GRID_COLS, GRID_ROWS, 77, 4)) goto fail;
    bench_tex_pool(&s->pool, CA_TEX_POOL, 64, 9);
    for (int d = 0; d < CA_DRAWS; d++)
        s->pick[d] = bench_randi(&r, CA_TEX_POOL);

    // the grid's VAO is not used: these draws come from VAO 0
    glBindVertexArray(0);
    glUseProgram(0);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glActiveTexture(GL_TEXTURE0);
    glEnable(GL_TEXTURE_2D);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
    glEnable(GL_ALPHA_TEST);
    glAlphaFunc(GL_GREATER, 0.5f);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_TEXTURE_COORD_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);
    glClearColor(16 / 255.0f, 32 / 255.0f, 48 / 255.0f, 1.0f);
    return s;

fail:
    free(s);
    return NULL;
}

// The toggling variant switches the alpha test on every draw and the kind
// of draw (client pointers or VBO) every second one, so each kind gets both
static int caTested(const ClientArrays *s, int d)
{
    return !s->toggle || (d & 1) == 0;
}

static int caVbo(const ClientArrays *s, int d)
{
    return s->toggle ? (d >> 1) & 1 : d & 1;
}

static void ca_frame(void *st, int frame)
{
    ClientArrays *s = st;
    const size_t stride = sizeof(BenchVertex);

    (void)frame;
    bench_bind_target(&s->t);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glBindVertexArray(0);
    glUseProgram(0);

    for (int d = 0; d < CA_DRAWS; d++)
    {
        int first = d * CA_QUADS_PER_DRAW;
        GLsizei count = CA_QUADS_PER_DRAW * 6;
        GLuint lo = (GLuint)first * 4, hi = (GLuint)(first + CA_QUADS_PER_DRAW) * 4 - 1;

        bench_bind_tex(0, s->pool.tex[s->pick[d]], 2);

        if (s->toggle)
        {
            if (caTested(s, d))
                glEnable(GL_ALPHA_TEST);
            else
                glDisable(GL_ALPHA_TEST);
        }

        if (caVbo(s, d))
        {
            // VBO-backed: offsets into the grid's buffers
            glBindBuffer(GL_ARRAY_BUFFER, s->g.vbo);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s->g.ibo);
            glVertexPointer(2, GL_FLOAT, (GLsizei)stride, (const void *)offsetof(BenchVertex, x));
            glTexCoordPointer(2, GL_FLOAT, (GLsizei)stride, (const void *)offsetof(BenchVertex, u));
            glColorPointer(4, GL_UNSIGNED_BYTE, (GLsizei)stride, (const void *)offsetof(BenchVertex, c));
            if (s->range)
                glDrawRangeElements(GL_TRIANGLES, lo, hi, count, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(first));
            else
                glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(first));
            glBindBuffer(GL_ARRAY_BUFFER, 0);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
        }
        else
        {
            // true client pointers, client-memory indices
            const BenchVertex *v = s->g.verts;

            glVertexPointer(2, GL_FLOAT, (GLsizei)stride, &v->x);
            glTexCoordPointer(2, GL_FLOAT, (GLsizei)stride, &v->u);
            glColorPointer(4, GL_UNSIGNED_BYTE, (GLsizei)stride, v->c);
            if (s->range)
                glDrawRangeElements(GL_TRIANGLES, lo, hi, count, GL_UNSIGNED_SHORT, s->g.idx + first * 6);
            else
                glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_SHORT, s->g.idx + first * 6);
        }
    }
}

static int ca_verify(void *st, char *msg, size_t n)
{
    ClientArrays *s = st;
    static const unsigned char clear[4] = { 16, 32, 48, 255 };
    int seen_kept[2] = { 0, 0 }, seen_dropped[2] = { 0, 0 };

    glFinish();

    // the first kept and first discarded tile of a client-pointer draw (0) and a VBO draw (1),
    // from the last draws of the frame
    for (int d = CA_DRAWS - 1; d >= 0; d--)
    {
        int kind = caVbo(s, d);
        const unsigned char *tc = s->pool.rgba[s->pick[d]];

        for (int q = 0; q < CA_QUADS_PER_DRAW; q++)
        {
            int tile = d * CA_QUADS_PER_DRAW + q;
            const unsigned char *vc = s->g.rgba[tile];
            unsigned char e[4];
            char what[64];

            snprintf(what, sizeof what, "%s draw %d", kind ? "VBO" : "client-pointer", d);

            if (vc[3] < 128 && !caTested(s, d))
            {
                // drawn with the test off: kept, its alpha the product
                if (!seen_kept[kind] || !seen_dropped[kind])
                {
                    e[0] = bench_mul8(tc[0], vc[0]);
                    e[1] = bench_mul8(tc[1], vc[1]);
                    e[2] = bench_mul8(tc[2], vc[2]);
                    e[3] = bench_mul8(tc[3], vc[3]);
                    if (!check_px(&s->t, &s->g, tile, e, 2, what, msg, n)) return 0;
                }
            }
            else if (vc[3] < 128 && !seen_dropped[kind])
            {
                if (!check_px(&s->t, &s->g, tile, clear, 1, what, msg, n)) return 0;
                seen_dropped[kind] = 1;
            }
            else if (vc[3] >= 128 && !seen_kept[kind])
            {
                e[0] = bench_mul8(tc[0], vc[0]);
                e[1] = bench_mul8(tc[1], vc[1]);
                e[2] = bench_mul8(tc[2], vc[2]);
                e[3] = 255;
                if (!check_px(&s->t, &s->g, tile, e, 2, what, msg, n)) return 0;
                seen_kept[kind] = 1;
            }
        }
    }
    if (!seen_kept[0] || !seen_kept[1] || !seen_dropped[0] || !seen_dropped[1])
    {
        snprintf(msg, n, "grid did not give both kept and discarded tiles to check");
        return 0;
    }
    return 1;
}

static void ca_teardown(void *st)
{
    ClientArrays *s = st;

    bench_grid_free(&s->g);
    bench_tex_pool_free(&s->pool);
    free(s);
}

static const int RANGE = 1, TOGGLE = 2;

const BenchScenario bench_client_arrays_alpha_test = {
    "client_arrays_alpha_test",
    "100 VAO-0 glDrawElements of 8 quads, client pointers / VBO alternately, fixed-function texture + alpha test",
    ca_setup, ca_frame, ca_verify, ca_teardown, NULL, .needs_compat = 1
};

const BenchScenario bench_client_arrays_range_elements = {
    "client_arrays_range_elements",
    "client_arrays_alpha_test drawn with glDrawRangeElements",
    ca_setup, ca_frame, ca_verify, ca_teardown, &RANGE, .needs_compat = 1
};

const BenchScenario bench_client_arrays_alpha_toggle = {
    "client_arrays_alpha_toggle",
    "client_arrays_alpha_test with the alpha test switched on and off every draw, as compat games do",
    ca_setup, ca_frame, ca_verify, ca_teardown, &TOGGLE, .needs_compat = 1
};

/* =====================================================================
 * multi_draw_indirect: one glMultiDrawElementsIndirect of 500 sub-draws
 * (baseVertex per quad); the variant rewrites the indirect buffer with
 * glBufferSubData every frame, alternating between two orders.
 * ===================================================================== */

#define MDI_SUB 500

typedef struct {
    GLuint count, instanceCount, firstIndex;
    GLint baseVertex;
    GLuint baseInstance;
} DrawElementsCmd;

typedef struct {
    int rewrite;
    BenchTarget t;
    BenchGrid g;
    GLuint prog, white, indirect;
    DrawElementsCmd cmds[2][MDI_SUB];
} Mdi;

static void *mdi_setup(const void *param)
{
    Mdi *s = calloc(1, sizeof *s);
    static const unsigned char w[4] = { 255, 255, 255, 255 };

    s->rewrite = param != NULL;
    if (!bench_target(&s->t, 1920, 1200, 1)) goto fail;
    if (!bench_grid(&s->g, GRID_COLS, GRID_ROWS, 42, 0)) goto fail;
    if (!(s->prog = bench_program(BENCH_VS, BENCH_FS_TEX_COL, "tex_col"))) goto fail;
    s->white = bench_solid_texture(16, w);

    for (int i = 0; i < MDI_SUB; i++)
    {
        int rev = MDI_SUB - 1 - i;

        s->cmds[0][i] = (DrawElementsCmd){ 6, 1, 0, i * 4, 0 };
        s->cmds[1][i] = (DrawElementsCmd){ 6, 1, 0, rev * 4, 0 };
    }

    glGenBuffers(1, &s->indirect);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, s->indirect);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof s->cmds[0], s->cmds[0], GL_DYNAMIC_DRAW);

    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "t0"), 0);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    return s;

fail:
    free(s);
    return NULL;
}

static void mdi_frame(void *st, int frame)
{
    Mdi *s = st;

    bench_bind_target(&s->t);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(s->prog);
    glBindVertexArray(s->g.vao);
    bench_bind_tex(0, s->white, 0);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, s->indirect);
    if (s->rewrite)
        glBufferSubData(GL_DRAW_INDIRECT_BUFFER, 0, sizeof s->cmds[0], s->cmds[frame & 1]);
    glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, NULL, MDI_SUB, 0);
}

static int mdi_verify(void *st, char *msg, size_t n)
{
    Mdi *s = st;
    static const int tiles[] = { 0, 1, 250, MDI_SUB - 1 };
    static const unsigned char black[4] = { 0, 0, 0, 255 };

    glFinish();
    for (int i = 0; i < 4; i++)
        if (!check_px(&s->t, &s->g, tiles[i], s->g.rgba[tiles[i]], 1, "sub-draw", msg, n))
            return 0;
    // nothing past the 500th sub-draw
    return check_px(&s->t, &s->g, MDI_SUB, black, 1, "beyond the last sub-draw", msg, n);
}

static void mdi_teardown(void *st)
{
    Mdi *s = st;

    bench_grid_free(&s->g);
    free(s);
}

static const int REWRITE = 1;

const BenchScenario bench_multi_draw_indirect = {
    "multi_draw_indirect",
    "one glMultiDrawElementsIndirect of 500 sub-draws (baseVertex per quad) from a static indirect buffer",
    mdi_setup, mdi_frame, mdi_verify, mdi_teardown, NULL
};

const BenchScenario bench_multi_draw_indirect_rewrite = {
    "multi_draw_indirect_rewrite",
    "multi_draw_indirect with the indirect buffer rewritten by glBufferSubData each frame",
    mdi_setup, mdi_frame, mdi_verify, mdi_teardown, &REWRITE
};

/* =====================================================================
 * clear_mid_pass: on a 1920x1200 target, a scissored, a masked, a
 * glClearBuffer and a whole depth clear each between runs of 50 draws, then
 * a scissored clear of a second target with no draws after it (the game's
 * FBO 7 "clear 500" and FBO 2).
 * ===================================================================== */

#define CMP_RUNS 5
#define CMP_DRAWS_PER_RUN 50

typedef struct {
    BenchTarget a, b;
    BenchGrid g;
    GLuint prog, white;
    int last_frame;
} ClearMidPass;

static void *cmp_setup(const void *param)
{
    ClearMidPass *s = calloc(1, sizeof *s);
    static const unsigned char w[4] = { 255, 255, 255, 255 };

    (void)param;
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    if (!bench_target(&s->a, 1920, 1200, 1)) goto fail;
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (!bench_target(&s->b, 512, 512, 1)) goto fail;
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (!bench_grid(&s->g, GRID_COLS, GRID_ROWS, 57, 0)) goto fail;
    if (!(s->prog = bench_program(BENCH_VS, BENCH_FS_TEX_COL, "tex_col"))) goto fail;
    s->white = bench_solid_texture(16, w);

    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "t0"), 0);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    return s;

fail:
    free(s);
    return NULL;
}

// the tiles move every frame, so stale content shows
static int cmp_tile(const ClearMidPass *s, int k, int frame)
{
    return (k + frame * 7) % s->g.tiles;
}

static void cmp_draws(ClearMidPass *s, int run, int frame)
{
    for (int d = 0; d < CMP_DRAWS_PER_RUN; d++)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT,
                       BENCH_TILE_OFFSET(cmp_tile(s, run * CMP_DRAWS_PER_RUN + d, frame)));
}

static void cmp_frame(void *st, int frame)
{
    ClearMidPass *s = st;
    static const GLfloat green[4] = { 0.0f, 0.2f, 0.0f, 1.0f };

    s->last_frame = frame;
    glUseProgram(s->prog);
    glBindVertexArray(s->g.vao);
    bench_bind_tex(0, s->white, 0);

    bench_bind_target(&s->a);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    cmp_draws(s, 0, frame);

    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 960, 600);
    glClearColor(0.2f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    cmp_draws(s, 1, frame);

    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_FALSE);
    glClear(GL_COLOR_BUFFER_BIT);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    cmp_draws(s, 2, frame);

    glClearBufferfv(GL_COLOR, 0, green);
    cmp_draws(s, 3, frame);

    glClear(GL_DEPTH_BUFFER_BIT);
    cmp_draws(s, 4, frame);

    // a scissored clear with nothing drawn after it
    bench_bind_target(&s->b);
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, 256, 256);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
}

static int cmp_verify(void *st, char *msg, size_t n)
{
    ClearMidPass *s = st;
    static const unsigned char cleared_a[4] = { 0, 51, 0, 255 };
    static const unsigned char cleared_b[4] = { 51, 0, 0, 255 };
    static const unsigned char black[4] = { 0, 0, 0, 255 };
    int last = cmp_tile(s, CMP_RUNS * CMP_DRAWS_PER_RUN - 1, s->last_frame);
    unsigned char got[4];

    glFinish();
    if (!check_px(&s->a, &s->g, last, s->g.rgba[last], 1, "A, the last draw", msg, n))
        return 0;

    // the tile nearest the top-right corner that no draw after the
    // glClearBufferfv covered holds its colour
    for (int t = s->g.tiles - 1; t >= 0; t--)
    {
        int drawn = 0;

        for (int k = 3 * CMP_DRAWS_PER_RUN; k < CMP_RUNS * CMP_DRAWS_PER_RUN; k++)
            drawn |= cmp_tile(s, k, s->last_frame) == t;
        if (!drawn)
        {
            if (!check_px(&s->a, &s->g, t, cleared_a, 1, "A, under the glClearBufferfv", msg, n))
                return 0;
            break;
        }
    }

    bench_read(&s->b, 100, 100, got);
    if (!bench_near(got, cleared_b, 1))
    {
        snprintf(msg, n, "B (100,100), inside the scissored clear, is %d,%d,%d,%d, expected 51,0,0,255",
                 got[0], got[1], got[2], got[3]);
        return 0;
    }
    bench_read(&s->b, 400, 400, got);
    if (!bench_near(got, black, 1))
    {
        snprintf(msg, n, "B (400,400), outside the scissored clear, is %d,%d,%d,%d, expected 0,0,0,255",
                 got[0], got[1], got[2], got[3]);
        return 0;
    }
    return 1;
}

static void cmp_teardown(void *st)
{
    ClearMidPass *s = st;

    bench_grid_free(&s->g);
    free(s);
}

const BenchScenario bench_clear_mid_pass = {
    "clear_mid_pass",
    "mid-pass scissored, masked, glClearBuffer and depth clears on a 1920x1200 target, then a scissored clear with no draws",
    cmp_setup, cmp_frame, cmp_verify, cmp_teardown, NULL
};

/* =====================================================================
 * pass_restart_flush: one RGBA8 + depth FBO, one program; every frame
 * 50 x (glFlush + 30 same-state draws), so each glFlush ends the pass and
 * the next draw opens a new one on the same target.
 * ===================================================================== */

#define PRF_PASSES 50
#define PRF_DRAWS_PER_PASS 30

typedef struct {
    BenchTarget t;
    BenchGrid g;
    GLuint prog, white;
    int last_frame;
} PassRestartFlush;

static void *prf_setup(const void *param)
{
    PassRestartFlush *s = calloc(1, sizeof *s);
    static const unsigned char w[4] = { 255, 255, 255, 255 };

    (void)param;
    if (!bench_target(&s->t, 1024, 1024, 1)) goto fail;
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (!bench_grid(&s->g, GRID_COLS, GRID_ROWS, 50, 0)) goto fail;
    if (!(s->prog = bench_program(BENCH_VS, BENCH_FS_TEX_COL, "tex_col"))) goto fail;
    s->white = bench_solid_texture(16, w);

    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "t0"), 0);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    return s;

fail:
    free(s);
    return NULL;
}

static void prf_frame(void *st, int frame)
{
    PassRestartFlush *s = st;

    s->last_frame = frame;
    glUseProgram(s->prog);
    glBindVertexArray(s->g.vao);
    bench_bind_tex(0, s->white, 0);
    bench_bind_target(&s->t);

    for (int p = 0; p < PRF_PASSES; p++)
    {
        glFlush();

        for (int d = 0; d < PRF_DRAWS_PER_PASS; d++)
        {
            int tile = (p * PRF_DRAWS_PER_PASS + d + frame * 7) % s->g.tiles;

            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(tile));
        }
    }
}

static int prf_verify(void *st, char *msg, size_t n)
{
    PassRestartFlush *s = st;
    GLuint p0 = 0, p1 = 0;
    int frame = s->last_frame + 1;
    int tile = ((PRF_PASSES - 1) * PRF_DRAWS_PER_PASS + PRF_DRAWS_PER_PASS - 1 + frame * 7) % s->g.tiles;

    // one more frame, counted: every glFlush has to end the pass
    glFinish();
    MGLget(NULL, MGL_STAT_RENDER_PASSES, &p0);
    prf_frame(s, frame);
    glFinish();
    MGLget(NULL, MGL_STAT_RENDER_PASSES, &p1);
    if (p1 - p0 != PRF_PASSES)
    {
        snprintf(msg, n, "%u render passes in a frame, expected %d: glFlush did not end the pass",
                 p1 - p0, PRF_PASSES);
        return 0;
    }

    return check_px(&s->t, &s->g, tile, s->g.rgba[tile], 1, "last draw", msg, n);
}

static void prf_teardown(void *st)
{
    PassRestartFlush *s = st;

    bench_grid_free(&s->g);
    free(s);
}

const BenchScenario bench_pass_restart_flush = {
    "pass_restart_flush",
    "50 x (glFlush + 30 same-state draws) into one 1024x1024 RGBA8+depth FBO, one program",
    prf_setup, prf_frame, prf_verify, prf_teardown, NULL
};

/* =====================================================================
 * present_vsync: a 640x400 window at swap interval 1, 300 full-window
 * draws with a deliberately slow fragment shader so that the GPU needs
 * several ms a frame. What counts is how many frames reach the screen and
 * how long the swap call blocks. Opens a window, so it only runs when
 * --filter names it. MGL_BENCH_PRESENT_ITERS sets the shader's loop count,
 * MGL_BENCH_PRESENT_INTERVAL the swap interval (1 when unset).
 * ===================================================================== */

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <time.h>

#define PV_W     640
#define PV_H     400
#define PV_DRAWS 300

typedef struct {
    GLFWwindow *win;
    GLuint prog, vao;
    GLint tint, iters;
    int n, w, h;
} PvState;

static const char *pv_vs =
    "#version 330 core\n"
    "void main() {\n"
    "    vec2 p = vec2((gl_VertexID & 1) * 4.0 - 1.0, (gl_VertexID & 2) * 2.0 - 1.0);\n"
    "    gl_Position = vec4(p, 0.0, 1.0);\n"
    "}\n";

// the loop result is scaled to nothing, but the compiler cannot know that
static const char *pv_fs =
    "#version 330 core\n"
    "uniform vec4 tint;\n"
    "uniform int iters;\n"
    "out vec4 color;\n"
    "void main() {\n"
    "    vec2 p = gl_FragCoord.xy * 0.013;\n"
    "    float a = 0.0;\n"
    "    for (int i = 0; i < iters; i++)\n"
    "        a += sin(p.x + a) * cos(p.y - a * 0.5);\n"
    "    color = tint + vec4(a * 1e-9);\n"
    "}\n";

static void pv_frame(void *vst, int frame)
{
    PvState *st = vst;

    (void)frame;
    glViewport(0, 0, st->w, st->h);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(st->prog);
    glBindVertexArray(st->vao);
    glUniform1i(st->iters, st->n);
    for (int i = 0; i < PV_DRAWS; i++)
    {
        // the last draw is green
        float k = (float)(PV_DRAWS - 1 - i) / PV_DRAWS;
        glUniform4f(st->tint, k, 1.0f - k, 0.0f, 1.0f);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
}

static void pv_present(void *vst)
{
    glfwSwapBuffers(((PvState *)vst)->win);
    glfwPollEvents();
}

static void *pv_setup(const void *param)
{
    PvState *st = calloc(1, sizeof *st);
    const char *it = getenv("MGL_BENCH_PRESENT_ITERS");
    (void)param;
    st->n = it ? atoi(it) : 3;

    if (!glfwInit())
    {
        bench_fail("glfwInit failed");
        free(st);
        return NULL;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
    st->win = glfwCreateWindow(PV_W, PV_H, "mgl_bench present_vsync", NULL, NULL);
    if (!st->win)
    {
        bench_fail("no window");
        glfwTerminate();
        free(st);
        return NULL;
    }
    glfwMakeContextCurrent(st->win);
    const char *iv = getenv("MGL_BENCH_PRESENT_INTERVAL");

    glfwSwapInterval(iv ? atoi(iv) : 1);
    glfwGetFramebufferSize(st->win, &st->w, &st->h);

    st->prog = bench_program(pv_vs, pv_fs, "present_vsync");
    if (!st->prog)
    {
        glfwDestroyWindow(st->win);
        glfwTerminate();
        free(st);
        return NULL;
    }
    st->tint = glGetUniformLocation(st->prog, "tint");
    st->iters = glGetUniformLocation(st->prog, "iters");
    glGenVertexArrays(1, &st->vao);

    // what the GPU spends on one frame, with nothing else in flight
    {
        struct timespec a, b;

        pv_frame(st, 0);
        glFinish();
        clock_gettime(CLOCK_MONOTONIC, &a);
        pv_frame(st, 0);
        glFinish();
        clock_gettime(CLOCK_MONOTONIC, &b);
        fprintf(stderr, "present_vsync: framebuffer %dx%d, %d iterations, one frame drawn and finished in %.2f ms\n",
                st->w, st->h, st->n, (b.tv_sec - a.tv_sec) * 1e3 + (b.tv_nsec - a.tv_nsec) * 1e-6);
    }
    return st;
}

static int pv_verify(void *vst, char *msg, size_t n)
{
    unsigned char got[4];
    const unsigned char e[4] = { 0, 255, 0, 255 };

    PvState *st = vst;

    memset(got, 0, sizeof got);
    glReadPixels(st->w / 2, st->h / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, got);
    if (!bench_near(got, e, 2))
    {
        snprintf(msg, n, "window centre is %d,%d,%d,%d, expected 0,255,0,255", got[0], got[1], got[2], got[3]);
        return 0;
    }
    return 1;
}

static void pv_teardown(void *vst)
{
    PvState *st = vst;

    glfwDestroyWindow(st->win);
    glfwTerminate();
    free(st);
}

const BenchScenario bench_present_vsync = {
    "present_vsync",
    "640x400 window, swap interval 1, 300 full-window draws of a slow fragment shader (only with --filter)",
    pv_setup, pv_frame, pv_verify, pv_teardown, NULL, pv_present
};

/* =====================================================================
 * upscale_*: MGL_RENDER_SCALE in a 1280x800-point window (2560x1600 pixels
 * on a Retina display) at swap interval 0 (vsync off). gpu_ms is the GPU
 * time of the whole timed loop per frame (mgl_bench's windowed runs): the
 * scaler, on the frame's command buffer, and the present queue's copies into
 * the drawable. Open windows, so they run only when --filter names them.
 *   upscale_fill_sNNN: one full-window draw of a slow fragment shader
 *     (MGL_BENCH_UPSCALE_ITERS, default 224) at render scale 1.00, 0.75,
 *     0.67 and 0.50: what a fill-bound program gains. Each frame ends in
 *     glFinish, so frame_ms is the GPU-bound frame too; at 0.5 a frame is
 *     still over 4 ms of GPU, where GPU time repeats well.
 *   upscale_present_*: a clear only, so the frame is little more than the
 *     present: the scaler's cost against the plain present, with MetalFX
 *     (s050) and bilinear (lin050). No glFinish: frames queue back to back
 *     and keep the GPU busy, since a GPU only partly busy times unsteadily.
 * ===================================================================== */

#define UP_W 1280
#define UP_H 800

typedef struct {
    const char *scale, *filter;
    int draws;
} UpParam;

typedef struct {
    GLFWwindow *win;
    GLuint prog, vao;
    GLint iters;
    int n, w, h, draws;
} UpState;

static void up_frame(void *vst, int frame)
{
    UpState *st = vst;

    (void)frame;
    glViewport(0, 0, st->w, st->h);
    glClearColor(1, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    if (st->draws)
    {
        glUseProgram(st->prog);
        glBindVertexArray(st->vao);
        glUniform1i(st->iters, st->n);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
}

static void up_present(void *vst)
{
    glfwSwapBuffers(((UpState *)vst)->win);
    if (((UpState *)vst)->draws)
        glFinish();
    glfwPollEvents();
}

static void *up_setup(const void *param)
{
    const UpParam *p = param;
    UpState *st = calloc(1, sizeof *st);
    const char *it = getenv("MGL_BENCH_UPSCALE_ITERS");
    const char *was = getenv("MGL_RENDER_SCALE"), *wasf = getenv("MGL_RENDER_SCALE_FILTER");
    char *saved = was ? strdup(was) : NULL, *savedf = wasf ? strdup(wasf) : NULL;

    st->n = it ? atoi(it) : 224;
    st->draws = p->draws;

    if (!glfwInit())
    {
        bench_fail("glfwInit failed");
        free(st);
        return NULL;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 1);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
    // the library reads these as the window's context is made
    setenv("MGL_RENDER_SCALE", p->scale, 1);
    if (p->filter)
        setenv("MGL_RENDER_SCALE_FILTER", p->filter, 1);
    else
        unsetenv("MGL_RENDER_SCALE_FILTER");
    st->win = glfwCreateWindow(UP_W, UP_H, "mgl_bench upscale", NULL, NULL);
    if (saved) setenv("MGL_RENDER_SCALE", saved, 1); else unsetenv("MGL_RENDER_SCALE");
    if (savedf) setenv("MGL_RENDER_SCALE_FILTER", savedf, 1); else unsetenv("MGL_RENDER_SCALE_FILTER");
    free(saved);
    free(savedf);
    if (!st->win)
    {
        bench_fail("no window");
        glfwTerminate();
        free(st);
        return NULL;
    }
    glfwMakeContextCurrent(st->win);
    glfwSwapInterval(0);
    glfwGetFramebufferSize(st->win, &st->w, &st->h);

    st->prog = bench_program(pv_vs, pv_fs, "upscale");
    if (!st->prog)
    {
        glfwDestroyWindow(st->win);
        glfwTerminate();
        free(st);
        return NULL;
    }
    st->iters = glGetUniformLocation(st->prog, "iters");
    glUseProgram(st->prog);
    glUniform4f(glGetUniformLocation(st->prog, "tint"), 0, 1, 0, 1);
    glGenVertexArrays(1, &st->vao);
    {
        int ww, wh;
        float xs, ys;

        glfwGetWindowSize(st->win, &ww, &wh);
        glfwGetWindowContentScale(st->win, &xs, &ys);
        fprintf(stderr, "upscale: window %dx%d pixels, framebuffer %dx%d, scale %s%s, %d iterations\n",
                (int)(ww * xs), (int)(wh * ys), st->w, st->h, p->scale, p->filter ? " (linear)" : "", st->n);
    }
    return st;
}

static int up_verify(void *vst, char *msg, size_t n)
{
    UpState *st = vst;
    unsigned char got[4] = { 0 };
    const unsigned char green[4] = { 0, 255, 0, 255 }, red[4] = { 255, 0, 0, 255 };

    glReadPixels(st->w / 2, st->h / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, got);
    if (!bench_near(got, st->draws ? green : red, 2))
    {
        snprintf(msg, n, "window centre is %d,%d,%d,%d", got[0], got[1], got[2], got[3]);
        return 0;
    }
    return 1;
}

static const UpParam up_fill_100 = { "1", NULL, 1 }, up_fill_075 = { "0.75", NULL, 1 },
                     up_fill_067 = { "0.67", NULL, 1 }, up_fill_050 = { "0.5", NULL, 1 },
                     up_present_100 = { "1", NULL, 0 }, up_present_050 = { "0.5", NULL, 0 },
                     up_present_lin050 = { "0.5", "linear", 0 };

#define UP_SCENARIO(id, param, text) \
    const BenchScenario bench_##id = { #id, text, up_setup, up_frame, up_verify, pv_teardown_up, &param, up_present };

static void pv_teardown_up(void *vst)
{
    UpState *st = vst;

    glfwDestroyWindow(st->win);
    glfwTerminate();
    free(st);
}

UP_SCENARIO(upscale_fill_s100, up_fill_100, "2560x1600 window, render scale 1: one full-window slow-shader draw, swap, finish (only with --filter)")
UP_SCENARIO(upscale_fill_s075, up_fill_075, "the same at MGL_RENDER_SCALE=0.75 (only with --filter)")
UP_SCENARIO(upscale_fill_s067, up_fill_067, "the same at MGL_RENDER_SCALE=0.67 (only with --filter)")
UP_SCENARIO(upscale_fill_s050, up_fill_050, "the same at MGL_RENDER_SCALE=0.5 (only with --filter)")
UP_SCENARIO(upscale_present_s100, up_present_100, "2560x1600 window, a clear and a swap, frames back to back: the plain present (only with --filter)")
UP_SCENARIO(upscale_present_s050, up_present_050, "the same at MGL_RENDER_SCALE=0.5: MetalFX's scaler (only with --filter)")
UP_SCENARIO(upscale_present_lin050, up_present_lin050, "the same at 0.5 with MGL_RENDER_SCALE_FILTER=linear (only with --filter)")

/* =====================================================================
 * swap_full_redraw: a 2560x1600 window (headless; its buffers turn at a swap
 * as a window's do) redrawn whole every frame, as the game draws its
 * window: a full-screen unblended quad sampling a 2048x2048 texture, then
 * 190 blended quads, then a swap; SFR_SWAPS of those per timed frame, so the
 * frame keeps the GPU busy for several milliseconds (a shorter one times
 * unsteadily: the GPU's clock does not settle). Nothing clears the window,
 * so after each swap the back buffer owes the frame shown
 * (MGL_STAT_BACK_BUFFER_RESTORES, SFR_SWAPS per frame).
 *   swap_full_redraw            as an application that says nothing
 *   swap_full_redraw_undefined  MGL_SWAP_UNDEFINED on: no copy, no load
 *   swap_full_redraw_clear      the frame starts with a glClear of the whole
 *                               window: the bound (no copy, a clear load)
 *   swap_full_redraw_invalidate the frame starts with glInvalidateFramebuffer
 *                               of the window's COLOR (GL 4.6 17.4.4)
 *   swap_full_redraw_blit       the texture reaches the window by a
 *                               glBlitFramebuffer over all of it instead of a
 *                               quad (GL 4.6 18.3.1: every pixel is written)
 * ===================================================================== */

#define SFR_W 2560
#define SFR_H 1600
#define SFR_TEX 2048
#define SFR_BLOCK 64
#define SFR_QUADS 190
#define SFR_SWAPS 32

enum { SFR_PLAIN, SFR_UNDEFINED, SFR_CLEAR, SFR_INVALIDATE, SFR_BLIT };

static const int SFR_MODES[5] = { SFR_PLAIN, SFR_UNDEFINED, SFR_CLEAR, SFR_INVALIDATE, SFR_BLIT };

typedef struct {
    int mode;
    BenchGrid full, g;
    GLuint prog, scene, white, read;
} SwapFullRedraw;

static void sfr_texel(int tx, int ty, unsigned char out[4])
{
    int bx = tx / SFR_BLOCK, by = ty / SFR_BLOCK;

    out[0] = (unsigned char)(bx * 8);
    out[1] = (unsigned char)(by * 8);
    out[2] = (unsigned char)(((bx ^ by) & 1) ? 200 : 40);
    out[3] = 255;
}

static void *sfr_setup(const void *param)
{
    SwapFullRedraw *s = calloc(1, sizeof *s);
    static const unsigned char w[4] = { 255, 255, 255, 255 };
    unsigned char *pix = malloc((size_t)SFR_TEX * SFR_TEX * 4);

    s->mode = *(const int *)param;
    if (!bench_grid(&s->full, 1, 1, 3, 0)) goto fail;
    if (!bench_grid(&s->g, GRID_COLS, GRID_ROWS, 91, 1)) goto fail;
    if (!(s->prog = bench_program(BENCH_VS, BENCH_FS_TEX_COL, "tex_col"))) goto fail;
    s->white = bench_solid_texture(16, w);

    for (int y = 0; y < SFR_TEX; y++)
        for (int x = 0; x < SFR_TEX; x++)
            sfr_texel(x, y, pix + ((size_t)y * SFR_TEX + x) * 4);
    glGenTextures(1, &s->scene);
    glBindTexture(GL_TEXTURE_2D, s->scene);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, SFR_TEX, SFR_TEX, 0, GL_RGBA, GL_UNSIGNED_BYTE, pix);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    free(pix);
    pix = NULL;

    // the one tile, which is inset, made to cover the window, and drawn white
    // so it shows the texture as it is
    for (int i = 0; i < 4; i++)
    {
        s->full.verts[i].x = s->full.verts[i].u * 2.0f - 1.0f;
        s->full.verts[i].y = s->full.verts[i].v * 2.0f - 1.0f;
        memset(s->full.verts[i].c, 255, 4);
    }
    glBindBuffer(GL_ARRAY_BUFFER, s->full.vbo);
    glBufferSubData(GL_ARRAY_BUFFER, 0, 4 * sizeof *s->full.verts, s->full.verts);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    if (s->mode == SFR_UNDEFINED)
        MGLset(NULL, MGL_SWAP_UNDEFINED, 1);

    // the texture as a framebuffer to blit from
    if (s->mode == SFR_BLIT)
    {
        glGenFramebuffers(1, &s->read);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, s->read);
        glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s->scene, 0);
        if (glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        {
            bench_fail("swap_full_redraw: the texture is not a complete framebuffer");
            free(s);
            return NULL;
        }
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, SFR_W, SFR_H);
    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "t0"), 0);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    return s;

fail:
    free(pix);
    free(s);
    return NULL;
}

static void sfr_frame(void *st, int frame)
{
    SwapFullRedraw *s = st;

    (void)frame;
    for (int k = 0; k < SFR_SWAPS; k++)
    {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        if (s->mode == SFR_CLEAR)
        {
            glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
        }
        if (s->mode == SFR_INVALIDATE)
        {
            static const GLenum colour = GL_COLOR;

            glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &colour);
        }

        glUseProgram(s->prog);
        glDisable(GL_BLEND);
        if (s->mode == SFR_BLIT)
        {
            glBindFramebuffer(GL_READ_FRAMEBUFFER, s->read);
            glBlitFramebuffer(0, 0, SFR_TEX, SFR_TEX, 0, 0, SFR_W, SFR_H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        }
        else
        {
            glBindVertexArray(s->full.vao);
            bench_bind_tex(0, s->scene, 0);
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(0));
        }

        glEnable(GL_BLEND);
        glBindVertexArray(s->g.vao);
        bench_bind_tex(0, s->white, 0);
        glDrawElements(GL_TRIANGLES, 6 * SFR_QUADS, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(0));
        glDisable(GL_BLEND);

        MGLswapBuffers(NULL);
    }
}

static int sfr_check(int x, int y, const unsigned char e[4], const char *what, char *msg, size_t n)
{
    unsigned char got[4];

    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, got);
    if (!bench_near(got, e, 2))
    {
        snprintf(msg, n, "%s at (%d,%d) of the frame shown is %d,%d,%d,%d, expected %d,%d,%d,%d",
                 what, x, y, got[0], got[1], got[2], got[3], e[0], e[1], e[2], e[3]);
        return 0;
    }
    return 1;
}

// the frame last shown, read from GL_FRONT
static int sfr_verify(void *st, char *msg, size_t n)
{
    SwapFullRedraw *s = st;
    unsigned char tex[4], e[4];
    int ok = 1, x, y;

    glFinish();
    glReadBuffer(GL_FRONT);

    // a blended quad over the texture
    bench_tile_centre(&s->g, SFR_QUADS - 1, SFR_W, SFR_H, &x, &y);
    sfr_texel((int)((x + 0.5) * SFR_TEX / SFR_W), (int)((y + 0.5) * SFR_TEX / SFR_H), tex);
    for (int i = 0; i < 3; i++)
        e[i] = (unsigned char)((s->g.rgba[SFR_QUADS - 1][i] * 64 + tex[i] * 191 + 127) / 255);
    e[3] = (unsigned char)((64 * 64 + 255 * 191 + 127) / 255);
    ok = sfr_check(x, y, e, "a blended quad", msg, n);

    // the texture where no quad is, up to the window's corner
    bench_tile_centre(&s->g, s->g.tiles - 1, SFR_W, SFR_H, &x, &y);
    sfr_texel((int)((x + 0.5) * SFR_TEX / SFR_W), (int)((y + 0.5) * SFR_TEX / SFR_H), tex);
    ok = ok && sfr_check(x, y, tex, "the full-screen texture", msg, n);
    sfr_texel((int)((SFR_W - 0.5) * SFR_TEX / SFR_W), (int)((SFR_H - 0.5) * SFR_TEX / SFR_H), tex);
    ok = ok && sfr_check(SFR_W - 1, SFR_H - 1, tex, "the window's top right corner", msg, n);

    glReadBuffer(GL_BACK);
    return ok;
}

static void sfr_teardown(void *st)
{
    SwapFullRedraw *s = st;

    bench_grid_free(&s->full);
    bench_grid_free(&s->g);
    free(s);
}

const BenchScenario bench_swap_full_redraw = {
    "swap_full_redraw",
    "2560x1600 window redrawn whole (full-screen textured quad, 190 blended quads), then a swap; no clear",
    sfr_setup, sfr_frame, sfr_verify, sfr_teardown, &SFR_MODES[SFR_PLAIN], NULL, SFR_W, SFR_H
};

const BenchScenario bench_swap_full_redraw_undefined = {
    "swap_full_redraw_undefined",
    "swap_full_redraw with MGL_SWAP_UNDEFINED: the back buffer is not kept across the swap",
    sfr_setup, sfr_frame, sfr_verify, sfr_teardown, &SFR_MODES[SFR_UNDEFINED], NULL, SFR_W, SFR_H
};

const BenchScenario bench_swap_full_redraw_invalidate = {
    "swap_full_redraw_invalidate",
    "swap_full_redraw starting each frame with glInvalidateFramebuffer of the window's colour",
    sfr_setup, sfr_frame, sfr_verify, sfr_teardown, &SFR_MODES[SFR_INVALIDATE], NULL, SFR_W, SFR_H
};

const BenchScenario bench_swap_full_redraw_blit = {
    "swap_full_redraw_blit",
    "swap_full_redraw with the texture blitted over the whole window instead of drawn",
    sfr_setup, sfr_frame, sfr_verify, sfr_teardown, &SFR_MODES[SFR_BLIT], NULL, SFR_W, SFR_H
};

const BenchScenario bench_swap_full_redraw_clear = {
    "swap_full_redraw_clear",
    "swap_full_redraw starting each frame with a glClear of the window (the bound: no copy, a clear load)",
    sfr_setup, sfr_frame, sfr_verify, sfr_teardown, &SFR_MODES[SFR_CLEAR], NULL, SFR_W, SFR_H
};

/* =====================================================================
 * post_chain_depth_attached: 8 full-screen post-processing passes, run twice
 * a frame, at 2560x1600, each sampling the last one's colour (five taps) into the next
 * of 8 RGBA8 targets, with the depth test off. Each target also keeps a
 * D24S8 depth-stencil texture attached, filled once as a scene would, as
 * engines do that reuse one FBO for a scene and its post passes, so every
 * pass loads and stores depth and stencil it never touches. post_chain_no_depth
 * is the same chain on targets with no depth-stencil attachment at all: the
 * bound on what skipping those loads and stores could save. On M1 Pro the two
 * run alike (docs/ai/design/g1-store-actions.md).
 * ===================================================================== */

#define PC_PASSES 8
#define PC_W 2560
#define PC_H 1600

static const char *PC_VS =
    "#version 330 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "out vec2 uv;\n"
    "void main() { uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *PC_FS =
    "#version 330 core\n"
    "uniform sampler2D src;\n"
    "uniform vec2 texel;\n"
    "in vec2 uv;\n"
    "out vec4 o;\n"
    "void main() {\n"
    "    vec4 c = texture(src, uv) + texture(src, uv + vec2(texel.x, 0.0)) + texture(src, uv - vec2(texel.x, 0.0))\n"
    "           + texture(src, uv + vec2(0.0, texel.y)) + texture(src, uv - vec2(0.0, texel.y));\n"
    "    o = c * 0.2;\n"
    "}\n";

// Fills depth with a per-pixel hash and stencil with 1, as a scene would
// leave them, so the depth-stencil images hold content framebuffer compression
// cannot shrink to nothing
static const char *PC_FS_SEED =
    "#version 330 core\n"
    "in vec2 uv;\n"
    "out vec4 o;\n"
    "void main() {\n"
    "    gl_FragDepth = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);\n"
    "    o = vec4(0.0, 0.0, 0.0, 1.0);\n"
    "}\n";

typedef struct {
    GLuint fbo[PC_PASSES], color[PC_PASSES], ds[PC_PASSES];
    GLuint src, prog, vao, vbo;
} PostChain;

static void *pc_setup(const void *param)
{
    PostChain *s = calloc(1, sizeof *s);
    int with_depth = param != NULL;
    static const unsigned char grey[4] = { 96, 160, 64, 255 };

    for (int i = 0; i < PC_PASSES; i++)
    {
        glGenTextures(1, &s->color[i]);
        glBindTexture(GL_TEXTURE_2D, s->color[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, PC_W, PC_H);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glGenFramebuffers(1, &s->fbo[i]);
        glBindFramebuffer(GL_FRAMEBUFFER, s->fbo[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s->color[i], 0);
        if (with_depth)
        {
            glGenTextures(1, &s->ds[i]);
            glBindTexture(GL_TEXTURE_2D, s->ds[i]);
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH24_STENCIL8, PC_W, PC_H);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, s->ds[i], 0);
        }
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        {
            bench_fail("post chain target %d incomplete", i);
            free(s);
            return NULL;
        }
        glClearColor(0, 0, 0, 1);
        glClearDepth(1.0);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    }

    s->src = bench_solid_texture(64, grey);
    if (!(s->prog = bench_program(PC_VS, PC_FS, "post chain")))
    {
        free(s);
        return NULL;
    }
    s->vao = mgl_fullscreen_quad(&s->vbo);

    if (with_depth)
    {
        // the scene would have filled them once
        GLuint seed = bench_program(PC_VS, PC_FS_SEED, "post chain seed");

        if (!seed)
        {
            free(s);
            return NULL;
        }
        glUseProgram(seed);
        glBindVertexArray(s->vao);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_ALWAYS);
        glEnable(GL_STENCIL_TEST);
        glStencilFunc(GL_ALWAYS, 1, 0xFF);
        glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
        for (int i = 0; i < PC_PASSES; i++)
        {
            glBindFramebuffer(GL_FRAMEBUFFER, s->fbo[i]);
            glViewport(0, 0, PC_W, PC_H);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
        glDepthFunc(GL_LESS);
        glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
        glUseProgram(0);
        glDeleteProgram(seed);
    }
    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "src"), 0);
    glUniform2f(glGetUniformLocation(s->prog, "texel"), 1.0f / PC_W, 1.0f / PC_H);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glFinish();
    return s;
}

static void pc_frame(void *st, int frame)
{
    PostChain *s = st;

    (void)frame;
    glUseProgram(s->prog);
    glBindVertexArray(s->vao);
    glActiveTexture(GL_TEXTURE0);
    // the chain twice: enough GPU work (about 4.7 ms) for gpu_ms to be steady
    for (int round = 0; round < 2; round++)
        for (int i = 0; i < PC_PASSES; i++)
        {
            glBindFramebuffer(GL_FRAMEBUFFER, s->fbo[i]);
            glViewport(0, 0, PC_W, PC_H);
            glBindTexture(GL_TEXTURE_2D, i ? s->color[i - 1] : s->src);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

static int pc_verify(void *st, char *msg, size_t n)
{
    PostChain *s = st;
    static const unsigned char grey[4] = { 96, 160, 64, 255 };
    unsigned char got[4];

    glFinish();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s->fbo[PC_PASSES - 1]);
    glReadPixels(PC_W / 2, PC_H / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, got);
    if (!bench_near(got, grey, 2))
    {
        snprintf(msg, n, "the last pass's centre is %d,%d,%d,%d, expected 96,160,64,255",
                 got[0], got[1], got[2], got[3]);
        return 0;
    }
    return 1;
}

static void pc_teardown(void *st)
{
    free(st);
}

const BenchScenario bench_post_chain_depth_attached = {
    "post_chain_depth_attached",
    "2x8 full-screen 5-tap post passes at 2560x1600 on RGBA8 targets that keep a D24S8 attachment, depth test off",
    pc_setup, pc_frame, pc_verify, pc_teardown, (const void *)1
};

const BenchScenario bench_post_chain_no_depth = {
    "post_chain_no_depth",
    "post_chain_depth_attached on targets with no depth-stencil attachment: the bound on its gain",
    pc_setup, pc_frame, pc_verify, pc_teardown, NULL
};

/* =====================================================================
 * invalidate_depth_then_switch: a 2560x1600 RGBA8 + D24S8 target is cleared
 * and drawn with three depth-tested full-screen layers, then its depth and
 * stencil are invalidated while its pass is open, as GL programs do before
 * moving on, and a full-screen pass into a second target samples its colour.
 * Measured what a DontCare store of an invalidated depth-stencil saves:
 * nothing beyond noise on M1 Pro (docs/ai/design/g1-store-actions.md).
 * ===================================================================== */

static const char *IDS_VS =
    "#version 330 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "uniform float z;\n"
    "out vec2 uv;\n"
    "void main() { uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, z, 1.0); }\n";

static const char *IDS_FS_COLOUR =
    "#version 330 core\n"
    "uniform vec4 c;\n"
    "in vec2 uv;\n"
    "out vec4 o;\n"
    "void main() { o = c * (0.75 + 0.25 * sin(uv.x * 40.0) * sin(uv.y * 25.0)); }\n";

typedef struct {
    GLuint fbo[2], color[2], ds;
    GLuint scene, post, vao, vbo;
    GLint z, c;
} InvalidateDepth;

static void *ids_setup(const void *param)
{
    InvalidateDepth *s = calloc(1, sizeof *s);

    (void)param;
    for (int i = 0; i < 2; i++)
    {
        glGenTextures(1, &s->color[i]);
        glBindTexture(GL_TEXTURE_2D, s->color[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, PC_W, PC_H);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glGenFramebuffers(1, &s->fbo[i]);
        glBindFramebuffer(GL_FRAMEBUFFER, s->fbo[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s->color[i], 0);
        if (i == 0)
        {
            glGenTextures(1, &s->ds);
            glBindTexture(GL_TEXTURE_2D, s->ds);
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH24_STENCIL8, PC_W, PC_H);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, s->ds, 0);
        }
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        {
            bench_fail("invalidate target %d incomplete", i);
            free(s);
            return NULL;
        }
    }

    if (!(s->scene = bench_program(IDS_VS, IDS_FS_COLOUR, "invalidate scene")) ||
        !(s->post = bench_program(PC_VS, PC_FS, "invalidate post")))
    {
        free(s);
        return NULL;
    }
    s->z = glGetUniformLocation(s->scene, "z");
    s->c = glGetUniformLocation(s->scene, "c");
    s->vao = mgl_fullscreen_quad(&s->vbo);
    glUseProgram(s->post);
    glUniform1i(glGetUniformLocation(s->post, "src"), 0);
    glUniform2f(glGetUniformLocation(s->post, "texel"), 1.0f / PC_W, 1.0f / PC_H);
    glFinish();
    return s;
}

static void ids_once(InvalidateDepth *s)
{
    static const GLenum ds = GL_DEPTH_STENCIL_ATTACHMENT;

    glBindVertexArray(s->vao);
    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo[0]);
    glViewport(0, 0, PC_W, PC_H);
    glClearColor(0, 0, 0, 1);
    glClearDepth(1.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glUseProgram(s->scene);
    for (int layer = 0; layer < 3; layer++)
    {
        glUniform1f(s->z, 0.5f - 0.4f * (float)layer);
        glUniform4f(s->c, layer == 2 ? 0.2f : 0.9f, layer == 1 ? 0.9f : 0.3f, 0.6f, 1.0f);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    glDisable(GL_DEPTH_TEST);
    glInvalidateFramebuffer(GL_FRAMEBUFFER, 1, &ds);

    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo[1]);
    glUseProgram(s->post);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, s->color[0]);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

// ten times a frame: enough GPU work (about 5 ms) for gpu_ms to be steady
static void ids_frame(void *st, int frame)
{
    (void)frame;
    for (int i = 0; i < 10; i++)
        ids_once(st);
}

static int ids_verify(void *st, char *msg, size_t n)
{
    InvalidateDepth *s = st;
    unsigned char got[4];

    glFinish();
    // the nearest layer (blue-ish 0.2, 0.3, 0.6 scaled) won everywhere
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s->fbo[1]);
    glReadPixels(PC_W / 2, PC_H / 2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, got);
    if (got[2] <= got[0] || got[2] <= got[1])
    {
        snprintf(msg, n, "the post pass's centre is %d,%d,%d,%d, expected the nearest (blue) layer",
                 got[0], got[1], got[2], got[3]);
        return 0;
    }
    return 1;
}

const BenchScenario bench_invalidate_depth_then_switch = {
    "invalidate_depth_then_switch",
    "10x (2560x1600 RGBA8+D24S8: clear, 3 depth-tested full-screen layers, invalidate depth-stencil, a post pass elsewhere)",
    ids_setup, ids_frame, ids_verify, pc_teardown, NULL
};


/* =====================================================================
 * gbuffer_reentry: a deferred renderer's G-buffer (2560x1600, 4 colour
 * targets RGBA8, RGBA16F, RGBA8, RG16F plus a DEPTH24_STENCIL8 texture),
 * 300 depth-tested draws covering it once, interrupted by small passes on
 * other framebuffers that neither read nor write anything of it: a 512x512
 * atlas update (11 scissored clears and a 32x32 draw) and a 1024x1024
 * blended draw, then later a 128x72 draw. The game's FBO 77 is entered three
 * times a frame this way (77, 114-116, 77, 117, 77). Each re-entry stores
 * every attachment of the G-buffer and loads it again.
 *
 * Three orders of the same work, so the difference in gpu_ms is what
 * keeping the G-buffer's pass open could save at most:
 * - gbuffer_reentry:         G 0-99, side 1+2, G 100-199, side 3, G 200-299
 * - gbuffer_reentry_once:    side 3 first; G 0-149, side 1+2, G 150-299
 *                            (the game: its second interruption reads the
 *                            G-buffer's depth, so only the first can go)
 * - gbuffer_reentry_hoisted: side 1+2+3 first, then the G-buffer in one pass
 * The same three orders with 60 draws (one commit each, _60) and after
 * unrelated full-screen work (_warm), and gbuffer_commits_{2,3,6}: the _60
 * frame split into more command buffers. docs/ai/design/
 * g3-keep-the-gbuffer-pass-open.md has the results.
 * ===================================================================== */

#define GBR_W 2560
#define GBR_H 1600
#define GBR_COLS 20
#define GBR_ROWS 15
#define GBR_SIDE_CLEARS 11

typedef struct {
    GLuint fbo, color[4], depth;
    BenchTarget atlas, art, small, warm;
    BenchGrid g, quad;
    GLuint gprog, sprog, white, art_tex;
    int mode, flush_mask, warm_layers, last_frame;
} GBufferReentry;

enum { GBR_TWICE = 0, GBR_ONCE = 1, GBR_HOISTED = 2 };

// order, and the grid of the G-buffer's draws
// flush_mask (the three-entry order only): glFlush after the pass a bit names,
// 1 G-buffer part 1, 2 atlas, 4 art, 8 G-buffer part 2, 16 small pass; the
// passes stay the same, only the command buffers they are split into change
// warm_layers: that many unrelated full-screen blended layers into a target of
// its own before the G-buffer, so the GPU is busy (and clocked up) as in a
// GPU-bound game frame rather than idle between short frames
typedef struct { int mode, cols, rows, flush_mask, warm_layers; } GBufferReentryParam;

static const char *gbr_fs =
    "#version 460 core\n"
    "uniform sampler2D t0;\n"
    "in vec2 v_uv;\n"
    "in vec4 v_col;\n"
    "layout(location = 0) out vec4 albedo;\n"
    "layout(location = 1) out vec4 normal;\n"
    "layout(location = 2) out vec4 light;\n"
    "layout(location = 3) out vec2 velocity;\n"
    "void main()\n"
    "{\n"
    "    vec4 t = texture(t0, v_uv);\n"
    "    albedo = t * v_col;\n"
    "    normal = vec4(normalize(vec3(v_uv * 2.0 - 1.0, 1.0)), 1.0);\n"
    "    light = vec4(v_col.rgb * 0.5 + t.rgb * 0.25, 1.0);\n"
    "    velocity = v_uv - vec2(0.5);\n"
    "}\n";

static GLuint gbr_tex(GLenum internal, GLenum format, GLenum type)
{
    GLuint t;

    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, internal, GBR_W, GBR_H, 0, format, type, NULL);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glBindTexture(GL_TEXTURE_2D, 0);
    return t;
}

static void *gbr_setup(const void *param)
{
    GBufferReentry *s = calloc(1, sizeof *s);
    static const unsigned char w[4] = { 255, 255, 255, 255 };
    static const unsigned char art[4] = { 40, 160, 220, 128 };
    static const GLenum bufs[4] = { GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1,
                                    GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT3 };
    GLenum status;

    const GBufferReentryParam *prm = param;

    s->mode = prm->mode;
    s->flush_mask = prm->flush_mask;
    s->warm_layers = prm->warm_layers;

    s->color[0] = gbr_tex(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
    s->color[1] = gbr_tex(GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT);
    s->color[2] = gbr_tex(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
    s->color[3] = gbr_tex(GL_RG16F, GL_RG, GL_HALF_FLOAT);
    s->depth = gbr_tex(GL_DEPTH24_STENCIL8, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8);

    glGenFramebuffers(1, &s->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo);
    for (int i = 0; i < 4; i++)
        glFramebufferTexture2D(GL_FRAMEBUFFER, bufs[i], GL_TEXTURE_2D, s->color[i], 0);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_TEXTURE_2D, s->depth, 0);
    glDrawBuffers(4, bufs);
    status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE)
    {
        bench_fail("G-buffer incomplete: 0x%x", status);
        goto fail;
    }

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    if (!bench_target(&s->atlas, 512, 512, 1)) goto fail;
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (!bench_target(&s->art, 1024, 1024, 0)) goto fail;
    glClear(GL_COLOR_BUFFER_BIT);
    if (!bench_target(&s->small, 128, 72, 0)) goto fail;
    glClear(GL_COLOR_BUFFER_BIT);
    if (s->warm_layers && !bench_target(&s->warm, GBR_W, GBR_H, 0)) goto fail;

    if (!bench_grid(&s->g, prm->cols, prm->rows, 77, 0)) goto fail;
    if (!bench_grid(&s->quad, 1, 1, 114, 0)) goto fail;
    if (!(s->gprog = bench_program(BENCH_VS, gbr_fs, "gbuffer"))) goto fail;
    if (!(s->sprog = bench_program(BENCH_VS, BENCH_FS_TEX_COL, "tex_col"))) goto fail;
    s->white = bench_solid_texture(64, w);
    s->art_tex = bench_solid_texture(256, art);

    glUseProgram(s->gprog);
    glUniform1i(glGetUniformLocation(s->gprog, "t0"), 0);
    glUseProgram(s->sprog);
    glUniform1i(glGetUniformLocation(s->sprog, "t0"), 0);
    glDepthFunc(GL_LEQUAL);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    return s;

fail:
    free(s);
    return NULL;
}

// the tiles move every frame, so stale content shows
static int gbr_tile(const GBufferReentry *s, int k, int frame)
{
    return (k + frame * 7) % s->g.tiles;
}

static void gbr_gbuffer(GBufferReentry *s, int from, int to, int frame)
{
    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo);
    glViewport(0, 0, GBR_W, GBR_H);
    if (from == 0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);

    glUseProgram(s->gprog);
    glBindVertexArray(s->g.vao);
    bench_bind_tex(0, s->white, 0);
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);

    for (int k = from; k < to; k++)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(gbr_tile(s, k, frame)));
}

// the 32x32 cell of the 16x16 atlas a frame's side draw goes to
static void gbr_cell(int frame, int *x, int *y)
{
    *x = (frame * 5 % 16) * 32;
    *y = (frame * 3 % 16) * 32;
}

static void gbr_flush_after(GBufferReentry *s, int bit)
{
    if (s->flush_mask & bit)
        glFlush();
}

// the game's 114 and 115: an atlas cell update, then a blended art pass
static void gbr_side_12(GBufferReentry *s, int frame)
{
    int cx, cy;

    glUseProgram(s->sprog);
    glBindVertexArray(s->quad.vao);

    bench_bind_target(&s->atlas);
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    gbr_cell(frame, &cx, &cy);
    glViewport(cx, cy, 32, 32);
    bench_bind_tex(0, s->art_tex, 0);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(0));
    glEnable(GL_SCISSOR_TEST);
    for (int i = 0; i < GBR_SIDE_CLEARS; i++)
    {
        int x, y;

        gbr_cell(frame + 1 + i, &x, &y);
        if (x == cx && y == cy)
            continue;
        glScissor(x, y, 32, 32);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    glDisable(GL_SCISSOR_TEST);
    gbr_flush_after(s, 2);

    bench_bind_target(&s->art);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(0));
    glDisable(GL_BLEND);
}

// the game's 117, here not reading the G-buffer
static void gbr_side_3(GBufferReentry *s)
{
    glUseProgram(s->sprog);
    glBindVertexArray(s->quad.vao);
    bench_bind_target(&s->small);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    bench_bind_tex(0, s->white, 0);
    glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(0));
}

static void gbr_once(GBufferReentry *s, int frame)
{
    int n = s->g.tiles;

    switch (s->mode)
    {
    case GBR_TWICE:
        gbr_gbuffer(s, 0, n / 3, frame);
        gbr_flush_after(s, 1);
        gbr_side_12(s, frame);
        gbr_flush_after(s, 4);
        gbr_gbuffer(s, n / 3, 2 * n / 3, frame);
        gbr_flush_after(s, 8);
        gbr_side_3(s);
        gbr_flush_after(s, 16);
        gbr_gbuffer(s, 2 * n / 3, n, frame);
        break;
    case GBR_ONCE:
        gbr_side_3(s);
        gbr_gbuffer(s, 0, n / 2, frame);
        gbr_side_12(s, frame);
        gbr_gbuffer(s, n / 2, n, frame);
        break;
    default:
        gbr_side_12(s, frame);
        gbr_side_3(s);
        gbr_gbuffer(s, 0, n, frame);
        break;
    }
}

static void gbr_frame(void *st, int frame)
{
    GBufferReentry *s = st;

    s->last_frame = frame;
    if (s->warm_layers)
    {
        glUseProgram(s->sprog);
        glBindVertexArray(s->quad.vao);
        bench_bind_target(&s->warm);
        glDisable(GL_DEPTH_TEST);
        glClear(GL_COLOR_BUFFER_BIT);
        bench_bind_tex(0, s->white, 0);
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
        for (int i = 0; i < s->warm_layers; i++)
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(0));
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glDisable(GL_BLEND);
    }
    gbr_once(s, frame);
}

static int gbr_px(const BenchTarget *t, int x, int y, const unsigned char e[4], int tol,
                  const char *what, char *msg, size_t n)
{
    unsigned char got[4];

    bench_read(t, x, y, got);
    if (!bench_near(got, e, tol))
    {
        snprintf(msg, n, "%s: (%d,%d) is %d,%d,%d,%d, expected %d,%d,%d,%d", what, x, y,
                 got[0], got[1], got[2], got[3], e[0], e[1], e[2], e[3]);
        return 0;
    }
    return 1;
}

static int gbr_verify(void *st, char *msg, size_t n)
{
    GBufferReentry *s = st;
    BenchTarget gb = { s->fbo, s->color[0], s->depth, GBR_W, GBR_H };
    static const unsigned char art[4] = { 40, 160, 220, 128 };
    static const unsigned char cleared[4] = { 0, 0, 0, 255 };
    unsigned char tile_px[4], blended[4], small[4];
    int cx, cy, kx, ky;

    glFinish();

    // the G-buffer holds this frame's draws: the first, the last, and the
    // ones on each side of an interruption
    for (int k = 0; k < s->g.tiles; k += s->g.tiles / 6 - 1)
    {
        int tile = gbr_tile(s, k, s->last_frame);

        if (!check_px(&gb, &s->g, tile, s->g.rgba[tile], 1, "G-buffer albedo", msg, n))
            return 0;
    }

    // the atlas cell drawn this frame (opaque), and one it cleared
    for (int c = 0; c < 4; c++)
    {
        tile_px[c] = bench_mul8(s->quad.rgba[0][c], art[c]);
        small[c] = s->quad.rgba[0][c];
    }
    gbr_cell(s->last_frame, &cx, &cy);
    if (!gbr_px(&s->atlas, cx + 16, cy + 16, tile_px, 2, "atlas cell drawn", msg, n))
        return 0;
    gbr_cell(s->last_frame + 1, &kx, &ky);
    if ((kx != cx || ky != cy) && !gbr_px(&s->atlas, kx + 16, ky + 16, cleared, 0, "atlas cell cleared", msg, n))
        return 0;

    // blended over the clear (0,0,0,1): rgb = src * a, alpha = a * a + (1 - a)
    for (int c = 0; c < 3; c++)
        blended[c] = bench_mul8(tile_px[c], tile_px[3]);
    blended[3] = (unsigned char)(bench_mul8(tile_px[3], tile_px[3]) + 255 - tile_px[3]);
    if (!gbr_px(&s->art, 512, 512, blended, 2, "art pass", msg, n))
        return 0;

    return gbr_px(&s->small, 64, 36, small, 1, "small pass", msg, n);
}

static void gbr_teardown(void *st)
{
    GBufferReentry *s = st;

    bench_grid_free(&s->g);
    bench_grid_free(&s->quad);
    free(s);
}

// 300 draws (20x15) as the game's G-buffer: a framebuffer switch after 100 or
// 150 of them commits (MGL_COMMIT_WORK_BUDGET), so the three orders commit 3,
// 2 and 1 times. The _60 forms draw 60 larger tiles (10x6), under the budget,
// so every order commits once and only the passes differ. The _warm forms run
// that after unrelated full-screen work, so the GPU is busy as in a GPU-bound
// frame; gbuffer_commits_N splits the _60 frame into N command buffers.
static const GBufferReentryParam GBR_P_TWICE = { GBR_TWICE, GBR_COLS, GBR_ROWS };
static const GBufferReentryParam GBR_P_ONCE = { GBR_ONCE, GBR_COLS, GBR_ROWS };
static const GBufferReentryParam GBR_P_HOISTED = { GBR_HOISTED, GBR_COLS, GBR_ROWS };
static const GBufferReentryParam GBR_P_TWICE_60 = { GBR_TWICE, 10, 6 };
static const GBufferReentryParam GBR_P_ONCE_60 = { GBR_ONCE, 10, 6 };
static const GBufferReentryParam GBR_P_HOISTED_60 = { GBR_HOISTED, 10, 6 };
static const GBufferReentryParam GBR_P_COMMITS_2 = { GBR_TWICE, 10, 6, 1 };
static const GBufferReentryParam GBR_P_COMMITS_3 = { GBR_TWICE, 10, 6, 1 | 8 };
static const GBufferReentryParam GBR_P_COMMITS_6 = { GBR_TWICE, 10, 6, 1 | 2 | 4 | 8 | 16 };
static const GBufferReentryParam GBR_P_TWICE_WARM = { GBR_TWICE, 10, 6, 0, 16 };
static const GBufferReentryParam GBR_P_ONCE_WARM = { GBR_ONCE, 10, 6, 0, 16 };
static const GBufferReentryParam GBR_P_HOISTED_WARM = { GBR_HOISTED, 10, 6, 0, 16 };

const BenchScenario bench_gbuffer_reentry = {
    "gbuffer_reentry",
    "2560x1600 G-buffer (4 MRT + D24S8), 300 draws, entered three times around small unrelated passes",
    gbr_setup, gbr_frame, gbr_verify, gbr_teardown, &GBR_P_TWICE
};

const BenchScenario bench_gbuffer_reentry_once = {
    "gbuffer_reentry_once",
    "the same, entered twice: one interruption moved before the G-buffer",
    gbr_setup, gbr_frame, gbr_verify, gbr_teardown, &GBR_P_ONCE
};

const BenchScenario bench_gbuffer_reentry_hoisted = {
    "gbuffer_reentry_hoisted",
    "the same, entered once: every small pass moved before the G-buffer (the upper bound of keeping it open)",
    gbr_setup, gbr_frame, gbr_verify, gbr_teardown, &GBR_P_HOISTED
};

const BenchScenario bench_gbuffer_reentry_60 = {
    "gbuffer_reentry_60",
    "gbuffer_reentry with 60 larger draws, under the commit budget: one commit in every order",
    gbr_setup, gbr_frame, gbr_verify, gbr_teardown, &GBR_P_TWICE_60
};

const BenchScenario bench_gbuffer_reentry_once_60 = {
    "gbuffer_reentry_once_60",
    "gbuffer_reentry_once with 60 larger draws, one commit",
    gbr_setup, gbr_frame, gbr_verify, gbr_teardown, &GBR_P_ONCE_60
};

const BenchScenario bench_gbuffer_reentry_hoisted_60 = {
    "gbuffer_reentry_hoisted_60",
    "gbuffer_reentry_hoisted with 60 larger draws, one commit",
    gbr_setup, gbr_frame, gbr_verify, gbr_teardown, &GBR_P_HOISTED_60
};

const BenchScenario bench_gbuffer_commits_2 = {
    "gbuffer_commits_2",
    "gbuffer_reentry_60's six passes split into 2 command buffers by a glFlush",
    gbr_setup, gbr_frame, gbr_verify, gbr_teardown, &GBR_P_COMMITS_2
};

const BenchScenario bench_gbuffer_commits_3 = {
    "gbuffer_commits_3",
    "gbuffer_reentry_60's six passes split into 3 command buffers by glFlush",
    gbr_setup, gbr_frame, gbr_verify, gbr_teardown, &GBR_P_COMMITS_3
};

const BenchScenario bench_gbuffer_commits_6 = {
    "gbuffer_commits_6",
    "gbuffer_reentry_60's six passes, one command buffer each (glFlush after every pass)",
    gbr_setup, gbr_frame, gbr_verify, gbr_teardown, &GBR_P_COMMITS_6
};

const BenchScenario bench_gbuffer_reentry_warm = {
    "gbuffer_reentry_warm",
    "gbuffer_reentry_60 after 16 unrelated full-screen 2560x1600 layers, so the GPU is busy as in a GPU-bound frame",
    gbr_setup, gbr_frame, gbr_verify, gbr_teardown, &GBR_P_TWICE_WARM
};

const BenchScenario bench_gbuffer_reentry_once_warm = {
    "gbuffer_reentry_once_warm",
    "gbuffer_reentry_once_60 after the same 16 layers",
    gbr_setup, gbr_frame, gbr_verify, gbr_teardown, &GBR_P_ONCE_WARM
};

const BenchScenario bench_gbuffer_reentry_hoisted_warm = {
    "gbuffer_reentry_hoisted_warm",
    "gbuffer_reentry_hoisted_60 after the same 16 layers",
    gbr_setup, gbr_frame, gbr_verify, gbr_teardown, &GBR_P_HOISTED_WARM
};




/*
 * Copyright (C) The MooGL Project
 *
 * bench_draws.c
 * MGL
 *
 * The per-draw path: texture switching, the no-change floor, uniforms,
 * program switching, redundant state, uniform-location lookups and the
 * alpha test switched between draws.
 * All draw into one 1920x1200 colour + depth FBO, depth test on (LEQUAL),
 * small quads from a 40x38 grid in one VAO/VBO/IBO.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"

#define TW 1920
#define TH 1200
#define GRID_COLS 40
#define GRID_ROWS 38
#define DRAWS 1500
#define TEX_UNITS 4
#define TEX_POOL 300
// Pool textures are 256x256 rather than the game's 1024x1024: binding cost
// does not depend on size and 300 x 4 MB would be 1.2 GB.
#define TEX_SIZE 256
#define TEXPARAMS_PER_BIND 2
// more than 8 plain uniforms and more than 16 in all: the plain table
#define TABLE_UNIFORMS 17

static const char *FS_TEX4 =
    "#version 460 core\n"
    "uniform sampler2D t0;\n"
    "uniform sampler2D t1;\n"
    "uniform sampler2D t2;\n"
    "uniform sampler2D t3;\n"
    "in vec2 v_uv;\n"
    "in vec4 v_col;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() {\n"
    "  o = (texture(t0, v_uv) + texture(t1, v_uv) + texture(t2, v_uv) + texture(t3, v_uv)) * 0.25;\n"
    "}\n";

typedef struct {
    int mode;
    int reps;
    BenchTarget t;
    BenchGrid g;
    BenchTexPool pool;
    GLuint prog;
    GLuint white;
    int pick[DRAWS][TEX_UNITS];

    // draws_uniforms
    GLint loc_m, loc_tint, loc_f, loc_i;
    float mat[DRAWS][16];
    float tint[DRAWS][4];
    float f[DRAWS];
    int ival[DRAWS];

    // program_switch; alpha_toggle_* (switch_every is then the pattern)
    int nprogs, switch_every;
    GLuint progs[40];
    unsigned char prog_rgb[40][3];

    // uniform_location_lookup
    GLuint lprog[10];
    GLint lookups_failed;
    GLint gets_wrong;

    // draws_uniform_table
    GLint loc_u[TABLE_UNIFORMS];

    // vao_switch_same_program
    BenchGrid g2;

    // layouts_cycling_*: VAOs over g's buffers, each with its own layout
    GLuint lvao[6];
} Draws;

enum { M_TEXSWITCH, M_SAME, M_UNIFORMS, M_PROGSWITCH, M_REDUNDANT, M_LOOKUP, M_TABLE, M_VAOSWITCH, M_ALPHA, M_LAYOUTS };

// alpha_toggle_*: which program a draw uses and whether the alpha test is on
enum { A_ONE, A_TEN, A_FORTY, A_STATES };

// layouts_cycling_*: the alpha test left off, or switched every draw
enum { L_PLAIN, L_ALPHA };
#define LAYOUTS 6

// reps: the frame repeats its draws this many times (0 means once), to lift a
// sub-millisecond frame into the band where GPU time is stable
typedef struct { int mode; int switch_every; int reps; } DrawsParam;

static void set_samplers(GLuint prog, int n)
{
    char name[8];

    glUseProgram(prog);
    for (int u = 0; u < n; u++)
    {
        snprintf(name, sizeof name, "t%d", u);
        glUniform1i(glGetUniformLocation(prog, name), u);
    }
    glUseProgram(0);
}

static int common_setup(Draws *s)
{
    uint32_t r = 1234;

    if (!bench_target(&s->t, TW, TH, 1)) return 0;
    if (!bench_grid(&s->g, GRID_COLS, GRID_ROWS, 42, 0)) return 0;
    bench_tex_pool(&s->pool, TEX_POOL, TEX_SIZE, 7);

    {
        static const unsigned char w[4] = { 255, 255, 255, 255 };
        s->white = bench_solid_texture(16, w);
    }

    for (int d = 0; d < DRAWS; d++)
        for (int u = 0; u < TEX_UNITS; u++)
            s->pick[d][u] = bench_randi(&r, TEX_POOL);

    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    return 1;
}

/* ---------- uniform values for draws_uniforms ---------- */

static void make_uniforms(Draws *s)
{
    uint32_t r = 99;
    float ax0, ay0, ax1, ay1;

    bench_tile_ndc(&s->g, 0, &ax0, &ay0, &ax1, &ay1);

    for (int d = 0; d < DRAWS; d++)
    {
        float x0, y0, x1, y1;
        float *m = s->mat[d];

        // translate tile 0 onto tile d (column-major)
        bench_tile_ndc(&s->g, d, &x0, &y0, &x1, &y1);
        memset(m, 0, 16 * sizeof *m);
        m[0] = m[5] = m[10] = m[15] = 1.0f;
        m[12] = x0 - ax0;
        m[13] = y0 - ay0;

        s->tint[d][0] = bench_randf(&r);
        s->tint[d][1] = bench_randf(&r);
        s->tint[d][2] = 0.7f * bench_randf(&r);
        s->tint[d][3] = 1.0f;
        s->f[d] = 0.5f + 0.5f * bench_randf(&r);
        s->ival[d] = bench_randi(&r, 64);
    }
}

static const char *VS_UNIFORMS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "layout(location = 1) in vec2 uv;\n"
    "uniform mat4 u_m;\n"
    "out vec2 v_uv;\n"
    "void main() { v_uv = uv; gl_Position = u_m * vec4(pos, 0.0, 1.0); }\n";

static const char *FS_UNIFORMS =
    "#version 460 core\n"
    "uniform sampler2D t0;\n"
    "uniform vec4 u_tint;\n"
    "uniform float u_f;\n"
    "uniform int u_i;\n"
    "in vec2 v_uv;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() { o = texture(t0, v_uv) * u_tint * u_f + vec4(0.0, 0.0, float(u_i) / 255.0, 0.0); }\n";

/* ---------- uniform_location_lookup ---------- */

#define LOOKUP_PROGS 10
#define LOOKUP_UNIFORMS 30
#define LOOKUP_DRAWS 200
#define LOOKUPS_PER_DRAW 10

static char g_unames[LOOKUP_UNIFORMS][16];

static GLuint lookup_program(int p)
{
    char fs[8192];
    size_t len = 0;

    len += (size_t)snprintf(fs + len, sizeof fs - len,
                            "#version 460 core\nuniform sampler2D t0;\nin vec2 v_uv;\n"
                            "layout(location = 0) out vec4 o;\n");
    for (int i = 0; i < LOOKUP_UNIFORMS; i++)
        len += (size_t)snprintf(fs + len, sizeof fs - len, "uniform vec4 %s;\n", g_unames[i]);
    len += (size_t)snprintf(fs + len, sizeof fs - len, "void main() {\n  vec4 s = vec4(0.0)");
    for (int i = 0; i < LOOKUP_UNIFORMS; i++)
        len += (size_t)snprintf(fs + len, sizeof fs - len, " + %s", g_unames[i]);
    // p keeps the ten programs distinct without changing the result
    len += (size_t)snprintf(fs + len, sizeof fs - len,
                            ";\n  o = texture(t0, v_uv) * s * %d.0 / %d.0;\n}\n", p + 1, p + 1);
    return bench_program(BENCH_VS, fs, "lookup");
}

/* ---------- draws_uniform_table ---------- */

static GLuint table_program(void)
{
    char fs[4096];
    size_t len = 0;

    len += (size_t)snprintf(fs + len, sizeof fs - len,
                            "#version 460 core\nin vec2 v_uv;\nin vec4 v_col;\nlayout(location = 0) out vec4 o;\n");
    for (int i = 0; i < TABLE_UNIFORMS; i++)
        len += (size_t)snprintf(fs + len, sizeof fs - len, "uniform float u%d;\n", i);
    len += (size_t)snprintf(fs + len, sizeof fs - len, "void main() {\n  float s = 0.0");
    for (int i = 0; i < TABLE_UNIFORMS; i++)
        len += (size_t)snprintf(fs + len, sizeof fs - len, " + u%d", i);
    len += (size_t)snprintf(fs + len, sizeof fs - len, ";\n  o = vec4(s / %d.0, 0.0, 0.0, 1.0);\n}\n", TABLE_UNIFORMS);
    return bench_program(BENCH_VS, fs, "uniform_table");
}

// the value draw d writes into uniform d % TABLE_UNIFORMS
static float table_value(int d)
{
    return (float)((d * 37) % 101) / 100.0f;
}

// the red channel of tile d (d >= TABLE_UNIFORMS - 1: every uniform was set
// by this frame's draws d - 16 .. d)
static float table_sum(int d)
{
    float sum = 0.0f;

    for (int j = d - (TABLE_UNIFORMS - 1); j <= d; j++)
        sum += table_value(j);
    return sum / TABLE_UNIFORMS;
}

/* ---------- vao_switch_same_program ---------- */

static const char *FS_VAO4 =
    "#version 460 core\n"
    "uniform vec4 u_a;\n"
    "uniform float u_b;\n"
    "uniform vec4 u_c;\n"
    "uniform float u_d;\n"
    "in vec2 v_uv;\n"
    "in vec4 v_col;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() { o = v_col * u_a * u_b + u_c * u_d; }\n";

/* ---------- setup ---------- */

static void *draws_setup(const void *param)
{
    const DrawsParam *pa = param;
    Draws *s = calloc(1, sizeof *s);

    s->mode = pa->mode;
    s->reps = pa->reps > 0 ? pa->reps : 1;
    if (!common_setup(s))
        goto fail;

    switch (s->mode)
    {
    case M_TEXSWITCH:
    case M_SAME:
    case M_REDUNDANT:
        if (!(s->prog = bench_program(BENCH_VS, FS_TEX4, "tex4"))) goto fail;
        set_samplers(s->prog, 4);
        // the identical draws all cover tile 0: with LESS the first one wins and
        // early depth rejects the rest, so frame_ms is not 1500x overdraw
        if (s->mode != M_TEXSWITCH)
            glDepthFunc(GL_LESS);
        break;

    case M_UNIFORMS:
        if (!(s->prog = bench_program(VS_UNIFORMS, FS_UNIFORMS, "uniforms"))) goto fail;
        set_samplers(s->prog, 1);
        s->loc_m = glGetUniformLocation(s->prog, "u_m");
        s->loc_tint = glGetUniformLocation(s->prog, "u_tint");
        s->loc_f = glGetUniformLocation(s->prog, "u_f");
        s->loc_i = glGetUniformLocation(s->prog, "u_i");
        if (s->loc_m < 0 || s->loc_tint < 0 || s->loc_f < 0 || s->loc_i < 0)
        {
            bench_fail("uniform locations: m %d tint %d f %d i %d", s->loc_m, s->loc_tint, s->loc_f, s->loc_i);
            goto fail;
        }
        make_uniforms(s);
        break;

    case M_PROGSWITCH:
    case M_ALPHA:
    {
        uint32_t r = 555;

        s->nprogs = s->mode == M_ALPHA ? (pa->switch_every == A_ONE || pa->switch_every == A_STATES ? 1 :
                                          pa->switch_every == A_TEN ? 10 : 40) : 40;
        s->switch_every = pa->switch_every;
        for (int p = 0; p < s->nprogs; p++)
        {
            char fs[1024];

            s->prog_rgb[p][0] = (unsigned char)(40 + bench_randi(&r, 200));
            s->prog_rgb[p][1] = (unsigned char)(40 + bench_randi(&r, 200));
            s->prog_rgb[p][2] = (unsigned char)(40 + bench_randi(&r, 200));
            snprintf(fs, sizeof fs,
                     "#version 460 core\nuniform sampler2D t0;\nin vec2 v_uv;\nin vec4 v_col;\n"
                     "layout(location = 0) out vec4 o;\n"
                     "void main() { o = texture(t0, v_uv) * vec4(%d.0 / 255.0, %d.0 / 255.0, %d.0 / 255.0, %s); }\n",
                     s->prog_rgb[p][0], s->prog_rgb[p][1], s->prog_rgb[p][2],
                     // under the alpha test (GREATER 0.5) every fragment is discarded
                     s->mode == M_ALPHA ? "0.25" : "1.0");
            if (!(s->progs[p] = bench_program(BENCH_VS, fs, "switch"))) goto fail;
        }
        if (s->mode == M_ALPHA)
            glAlphaFunc(GL_GREATER, 0.5f);
        break;
    }

    case M_TABLE:
        if (!(s->prog = table_program())) goto fail;
        glUseProgram(s->prog);
        for (int i = 0; i < TABLE_UNIFORMS; i++)
        {
            char name[8];

            snprintf(name, sizeof name, "u%d", i);
            if ((s->loc_u[i] = glGetUniformLocation(s->prog, name)) < 0)
            {
                bench_fail("uniform %s has no location", name);
                goto fail;
            }
            glUniform1f(s->loc_u[i], 0.0f);
        }
        glUseProgram(0);
        break;

    case M_LAYOUTS:
    {
        // location 1 (uv) is unused by FS_VAO4: each VAO reads it with its
        // own size and offset, a vertex layout of its own that draws alike
        static const struct { int size, offset; } uv[LAYOUTS] = {
            { 2, 8 }, { 1, 8 }, { 2, 0 }, { 1, 4 }, { 2, 4 }, { 1, 12 },
        };

        if (!(s->prog = bench_program(BENCH_VS, FS_VAO4, "layouts"))) goto fail;
        glUseProgram(s->prog);
        glUniform4f(glGetUniformLocation(s->prog, "u_a"), 1.0f, 1.0f, 1.0f, 1.0f);
        glUniform1f(glGetUniformLocation(s->prog, "u_b"), 1.0f);
        glUniform4f(glGetUniformLocation(s->prog, "u_c"), 0.0f, 0.0f, 0.0f, 0.0f);
        glUniform1f(glGetUniformLocation(s->prog, "u_d"), 0.5f);
        glUseProgram(0);
        glGenVertexArrays(LAYOUTS, s->lvao);
        for (int l = 0; l < LAYOUTS; l++)
        {
            glBindVertexArray(s->lvao[l]);
            glBindBuffer(GL_ARRAY_BUFFER, s->g.vbo);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s->g.ibo);
            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(BenchVertex), (const void *)offsetof(BenchVertex, x));
            glEnableVertexAttribArray(1);
            glVertexAttribPointer(1, uv[l].size, GL_FLOAT, GL_FALSE, sizeof(BenchVertex), (const void *)(uintptr_t)uv[l].offset);
            glEnableVertexAttribArray(2);
            glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(BenchVertex), (const void *)offsetof(BenchVertex, c));
        }
        glBindVertexArray(0);
        s->switch_every = pa->switch_every;
        if (s->switch_every == L_ALPHA)
            glAlphaFunc(GL_GREATER, 0.5f);
        break;
    }

    case M_VAOSWITCH:
        if (!bench_grid(&s->g2, GRID_COLS, GRID_ROWS, 4242, 0)) goto fail;
        if (!(s->prog = bench_program(BENCH_VS, FS_VAO4, "vao_switch"))) goto fail;
        glUseProgram(s->prog);
        glUniform4f(glGetUniformLocation(s->prog, "u_a"), 1.0f, 1.0f, 1.0f, 1.0f);
        glUniform1f(glGetUniformLocation(s->prog, "u_b"), 1.0f);
        glUniform4f(glGetUniformLocation(s->prog, "u_c"), 0.0f, 0.0f, 0.0f, 0.0f);
        glUniform1f(glGetUniformLocation(s->prog, "u_d"), 0.5f);
        glUseProgram(0);
        break;

    case M_LOOKUP:
        for (int i = 0; i < LOOKUP_UNIFORMS; i++)
            snprintf(g_unames[i], sizeof g_unames[i], "u_param%02d", i);
        for (int p = 0; p < LOOKUP_PROGS; p++)
        {
            if (!(s->lprog[p] = lookup_program(p))) goto fail;
            glUseProgram(s->lprog[p]);
            for (int i = 0; i < LOOKUP_UNIFORMS; i++)
                glUniform4f(glGetUniformLocation(s->lprog[p], g_unames[i]), 0.0f, 0.0f, 0.0f, 0.0f);
        }
        glUseProgram(0);
        break;
    }

    // the unchanged state the no-change scenarios draw with
    glBindVertexArray(s->g.vao);
    glUseProgram(s->prog);
    for (int u = 0; u < TEX_UNITS; u++)
        bench_bind_tex(u, s->pool.tex[s->pick[0][u]], 0);
    glActiveTexture(GL_TEXTURE0);
    return s;

fail:
    free(s);
    return NULL;
}

/* ---------- frames ---------- */

static void begin(Draws *s)
{
    bench_bind_target(&s->t);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glBindVertexArray(s->g.vao);
}

static void frame_texswitch(void *st, int frame)
{
    Draws *s = st;

    (void)frame;
    begin(s);
    glUseProgram(s->prog);

    for (int r = 0; r < s->reps; r++)
        for (int d = 0; d < DRAWS; d++)
        {
            for (int u = 0; u < TEX_UNITS; u++)
                bench_bind_tex(u, s->pool.tex[s->pick[d][u]], TEXPARAMS_PER_BIND);
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(d));
        }
}

static void frame_same(void *st, int frame)
{
    Draws *s = st;

    (void)frame;
    begin(s);
    glUseProgram(s->prog);

    for (int d = 0; d < DRAWS * s->reps; d++)
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(0));
}

static void frame_uniforms(void *st, int frame)
{
    Draws *s = st;

    (void)frame;
    begin(s);
    glUseProgram(s->prog);
    bench_bind_tex(0, s->white, 0);

    for (int d = 0; d < DRAWS; d++)
    {
        glUniformMatrix4fv(s->loc_m, 1, GL_FALSE, s->mat[d]);
        glUniform4fv(s->loc_tint, 1, s->tint[d]);
        glUniform1f(s->loc_f, s->f[d]);
        glUniform1i(s->loc_i, s->ival[d]);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(0));
    }
}

static int prog_for_draw(const Draws *s, int d)
{
    return (d / s->switch_every) % s->nprogs;
}

static void frame_progswitch(void *st, int frame)
{
    Draws *s = st;
    int cur = -1;

    (void)frame;
    begin(s);
    bench_bind_tex(0, s->white, 0);

    for (int d = 0; d < DRAWS; d++)
    {
        int p = prog_for_draw(s, d);

        if (p != cur)
        {
            glUseProgram(s->progs[p]);
            cur = p;
        }
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(d));
    }
}

// alpha_toggle_*: one program; ten, each drawn with the test off then on;
// forty in rotation, each drawn with the test on one round and off the next;
// one program in eight pipeline states that draw alike but for the alpha test
static int alpha_prog(const Draws *s, int d)
{
    return s->switch_every == A_ONE || s->switch_every == A_STATES ? 0 :
           s->switch_every == A_TEN ? (d / 2) % 10 : d % 40;
}

// alpha_toggle_8_states: state b of four, each drawing the source colour:
// blending ONE over ZERO on or off, and the stencil test, which passes
// everything with its first settings (ALWAYS, KEEP), on or off. Both are state the
// memo keys on; blend factors are not used, as a change of them is new
// state to the memo even when it goes back to the old factors.
static void alpha_states(int b)
{
    if (b & 1)
        glEnable(GL_BLEND);
    else
        glDisable(GL_BLEND);
    if (b & 2)
        glEnable(GL_STENCIL_TEST);
    else
        glDisable(GL_STENCIL_TEST);
}

static int alpha_on(const Draws *s, int d)
{
    return s->switch_every == A_FORTY ? (d + d / 40) & 1 : d & 1;
}

static void frame_alpha(void *st, int frame)
{
    Draws *s = st;
    int cur = -1, on = -1, blend = -1;

    (void)frame;
    begin(s);
    bench_bind_tex(0, s->white, 0);
    glBlendFunc(GL_ONE, GL_ZERO);

    for (int d = 0; d < DRAWS; d++)
    {
        int p = alpha_prog(s, d), a = alpha_on(s, d);

        if (p != cur)
        {
            glUseProgram(s->progs[p]);
            cur = p;
        }
        if (a != on)
        {
            if (a)
                glEnable(GL_ALPHA_TEST);
            else
                glDisable(GL_ALPHA_TEST);
            on = a;
        }
        if (s->switch_every == A_STATES && (d / 2) % 4 != blend)
        {
            blend = (d / 2) % 4;
            alpha_states(blend);
        }
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(d));
    }
    glDisable(GL_ALPHA_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_STENCIL_TEST);
}

// Each draw is preceded by calls that set exactly what is already set.
static void frame_redundant(void *st, int frame)
{
    Draws *s = st;

    (void)frame;
    begin(s);
    glUseProgram(s->prog);
    for (int u = 0; u < TEX_UNITS; u++)
        bench_bind_tex(u, s->pool.tex[s->pick[0][u]], 0);

    for (int d = 0; d < DRAWS; d++)
    {
        glBindFramebuffer(GL_FRAMEBUFFER, s->t.fbo);
        glViewport(0, 0, s->t.w, s->t.h);
        glUseProgram(s->prog);
        glBindVertexArray(s->g.vao);
        glBindBuffer(GL_ARRAY_BUFFER, s->g.vbo);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, s->pool.tex[s->pick[0][0]]);
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
        glDepthMask(GL_TRUE);
        glDisable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ZERO);
        glDisable(GL_CULL_FACE);
        glDisable(GL_SCISSOR_TEST);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(0));
    }
}

static void frame_lookup(void *st, int frame)
{
    Draws *s = st;
    int cur = -1;

    (void)frame;
    begin(s);
    bench_bind_tex(0, s->white, 0);

    for (int d = 0; d < LOOKUP_DRAWS; d++)
    {
        int p = (d / 20) % LOOKUP_PROGS;
        GLint loc = -1, v[4];

        if (p != cur)
        {
            glUseProgram(s->lprog[p]);
            cur = p;
        }

        for (int j = 0; j < LOOKUPS_PER_DRAW; j++)
        {
            int u = j == 0 ? 0 : (d * 7 + j * 3) % LOOKUP_UNIFORMS;
            GLint l = glGetUniformLocation(s->lprog[p], g_unames[u]);

            if (l < 0) s->lookups_failed++;
            if (j == 0) loc = l;
        }

        if (glGetError() != GL_NO_ERROR) s->gets_wrong++;
        glGetIntegerv(GL_CURRENT_PROGRAM, v);
        if ((GLuint)v[0] != s->lprog[p]) s->gets_wrong++;
        glGetIntegerv(GL_VIEWPORT, v);
        glGetIntegerv(GL_ACTIVE_TEXTURE, v);

        glUniform4f(loc, s->g.rgba[d][0] / 255.0f, s->g.rgba[d][1] / 255.0f, s->g.rgba[d][2] / 255.0f, 1.0f);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(d));
    }
}

static void frame_table(void *st, int frame)
{
    Draws *s = st;

    (void)frame;
    begin(s);
    glUseProgram(s->prog);

    for (int d = 0; d < DRAWS; d++)
    {
        glUniform1f(s->loc_u[d % TABLE_UNIFORMS], table_value(d));
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(d));
    }
}

static void frame_vaoswitch(void *st, int frame)
{
    Draws *s = st;

    (void)frame;
    begin(s);
    glUseProgram(s->prog);

    for (int d = 0; d < DRAWS; d++)
    {
        glBindVertexArray((d & 1) ? s->g2.vao : s->g.vao);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(d));
    }
}

// layouts_cycling_*: a vertex layout of its own each draw, more than the
// pipeline memo keeps, so every draw looks its pipeline up
static void frame_layouts(void *st, int frame)
{
    Draws *s = st;

    (void)frame;
    begin(s);
    glUseProgram(s->prog);

    for (int d = 0; d < DRAWS; d++)
    {
        glBindVertexArray(s->lvao[d % LAYOUTS]);
        if (s->switch_every == L_ALPHA)
        {
            if (d & 1)
                glEnable(GL_ALPHA_TEST);
            else
                glDisable(GL_ALPHA_TEST);
        }
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(d));
    }
    // only the alpha variant touches the alpha test, so the plain one also
    // runs in a core-only build
    if (s->switch_every == L_ALPHA)
        glDisable(GL_ALPHA_TEST);
}

/* ---------- verification ---------- */

static void tex4_expect(const Draws *s, int d, unsigned char e[4])
{
    for (int c = 0; c < 4; c++)
    {
        int sum = 0;

        for (int u = 0; u < TEX_UNITS; u++)
            sum += s->pool.rgba[s->pick[d][u]][c];
        e[c] = (unsigned char)((sum + 2) / 4);
    }
}

static int check_tile(const Draws *s, int tile, const unsigned char e[4], int tol, char *msg, size_t n)
{
    unsigned char got[4];
    int x, y;

    bench_tile_centre(&s->g, tile, s->t.w, s->t.h, &x, &y);
    bench_read(&s->t, x, y, got);
    if (!bench_near(got, e, tol))
    {
        snprintf(msg, n, "tile %d at (%d,%d) is %d,%d,%d,%d, expected %d,%d,%d,%d",
                 tile, x, y, got[0], got[1], got[2], got[3], e[0], e[1], e[2], e[3]);
        return 0;
    }
    return 1;
}

static int check_clear(const Draws *s, char *msg, size_t n)
{
    static const unsigned char black[4] = { 0, 0, 0, 255 };
    unsigned char got[4];

    // the gap between tiles 0 and 1 is never drawn
    bench_read(&s->t, s->t.w / GRID_COLS, 2, got);
    if (!bench_near(got, black, 1))
    {
        snprintf(msg, n, "undrawn pixel is %d,%d,%d,%d, expected the clear colour", got[0], got[1], got[2], got[3]);
        return 0;
    }
    return 1;
}

static int draws_verify(void *st, char *msg, size_t n)
{
    Draws *s = st;
    unsigned char e[4];
    static const int tiles[] = { 0, 777, DRAWS - 1 };

    glFinish();
    if (!check_clear(s, msg, n))
        return 0;

    switch (s->mode)
    {
    case M_TEXSWITCH:
        for (int i = 0; i < 3; i++)
        {
            tex4_expect(s, tiles[i], e);
            if (!check_tile(s, tiles[i], e, 2, msg, n)) return 0;
        }
        return 1;

    case M_SAME:
    case M_REDUNDANT:
        tex4_expect(s, 0, e);
        if (!check_tile(s, 0, e, 2, msg, n)) return 0;
        // nothing but tile 0 was drawn
        e[0] = e[1] = e[2] = 0; e[3] = 255;
        return check_tile(s, 1, e, 1, msg, n);

    case M_UNIFORMS:
        for (int i = 0; i < 3; i++)
        {
            int d = tiles[i];
            float b = s->tint[d][2] * s->f[d] + (float)s->ival[d] / 255.0f;

            e[0] = (unsigned char)(s->tint[d][0] * s->f[d] * 255.0f + 0.5f);
            e[1] = (unsigned char)(s->tint[d][1] * s->f[d] * 255.0f + 0.5f);
            e[2] = (unsigned char)(b * 255.0f + 0.5f);
            e[3] = (unsigned char)(s->f[d] * 255.0f + 0.5f);
            if (!check_tile(s, d, e, 2, msg, n)) return 0;
        }
        return 1;

    case M_PROGSWITCH:
        for (int i = 0; i < 3; i++)
        {
            int p = prog_for_draw(s, tiles[i]);

            e[0] = s->prog_rgb[p][0]; e[1] = s->prog_rgb[p][1]; e[2] = s->prog_rgb[p][2]; e[3] = 255;
            if (!check_tile(s, tiles[i], e, 1, msg, n)) return 0;
        }
        return 1;

    case M_ALPHA:
    {
        static const int ta[] = { 0, 1, 40, 41, 777, 778, DRAWS - 2, DRAWS - 1 };

        // a tile drawn with the test on stays the clear colour
        for (int i = 0; i < 8; i++)
        {
            int d = ta[i], p = alpha_prog(s, d);

            if (alpha_on(s, d))
            {
                e[0] = e[1] = e[2] = 0; e[3] = 255;
            }
            else
            {
                e[0] = s->prog_rgb[p][0]; e[1] = s->prog_rgb[p][1]; e[2] = s->prog_rgb[p][2]; e[3] = 64;
            }
            if (!check_tile(s, d, e, 1, msg, n)) return 0;
        }
        return 1;
    }

    case M_TABLE:
    {
        static const int tt[] = { TABLE_UNIFORMS - 1, 777, DRAWS - 1 };

        for (int i = 0; i < 3; i++)
        {
            e[0] = (unsigned char)(table_sum(tt[i]) * 255.0f + 0.5f);
            e[1] = 0; e[2] = 0; e[3] = 255;
            if (!check_tile(s, tt[i], e, 2, msg, n)) return 0;
        }
        return 1;
    }

    case M_LAYOUTS:
    {
        // every tile its colour: alpha 1 passes the test (GREATER 0.5)
        static const int tl[] = { 0, 1, 5, 777, 1000, DRAWS - 1 };

        for (int i = 0; i < 6; i++)
        {
            memcpy(e, s->g.rgba[tl[i]], 4);
            if (!check_tile(s, tl[i], e, 1, msg, n)) return 0;
        }
        return 1;
    }

    case M_VAOSWITCH:
    {
        static const int tv[] = { 0, 777, 1000, DRAWS - 1 };

        for (int i = 0; i < 4; i++)
        {
            const BenchGrid *g = (tv[i] & 1) ? &s->g2 : &s->g;

            memcpy(e, g->rgba[tv[i]], 4);
            if (!check_tile(s, tv[i], e, 1, msg, n)) return 0;
        }
        return 1;
    }

    case M_LOOKUP:
        if (s->lookups_failed || s->gets_wrong)
        {
            snprintf(msg, n, "%d uniform lookups returned -1, %d glGetError/glGetIntegerv results were wrong",
                     s->lookups_failed, s->gets_wrong);
            return 0;
        }
        for (int i = 0; i < 3; i++)
        {
            int d = i == 0 ? 0 : i == 1 ? 117 : LOOKUP_DRAWS - 1;

            e[0] = s->g.rgba[d][0]; e[1] = s->g.rgba[d][1]; e[2] = s->g.rgba[d][2]; e[3] = 255;
            if (!check_tile(s, d, e, 1, msg, n)) return 0;
        }
        return 1;
    }
    return 0;
}

static void draws_teardown(void *st)
{
    Draws *s = st;

    bench_grid_free(&s->g);
    if (s->mode == M_VAOSWITCH)
        bench_grid_free(&s->g2);
    if (s->mode == M_LAYOUTS)
        glDeleteVertexArrays(LAYOUTS, s->lvao);
    bench_tex_pool_free(&s->pool);
    free(s);
}

/* ---------- registrations ---------- */

static const DrawsParam P_TEX = { M_TEXSWITCH, 0 };
static const DrawsParam P_SAME = { M_SAME, 0 };
static const DrawsParam P_UNI = { M_UNIFORMS, 0 };
static const DrawsParam P_PS30 = { M_PROGSWITCH, 30 };
static const DrawsParam P_PS1 = { M_PROGSWITCH, 1 };
static const DrawsParam P_RED = { M_REDUNDANT, 0 };
static const DrawsParam P_LOOK = { M_LOOKUP, 0 };
static const DrawsParam P_TABLE = { M_TABLE, 0 };
static const DrawsParam P_VAO = { M_VAOSWITCH, 0 };
static const DrawsParam P_TEX_LONG = { M_TEXSWITCH, 0, 2 };
static const DrawsParam P_SAME_LONG = { M_SAME, 0, 20 };
static const DrawsParam P_L6 = { M_LAYOUTS, L_PLAIN };
static const DrawsParam P_L6A = { M_LAYOUTS, L_ALPHA };
static const DrawsParam P_A1 = { M_ALPHA, A_ONE };
static const DrawsParam P_A10 = { M_ALPHA, A_TEN };
static const DrawsParam P_A40 = { M_ALPHA, A_FORTY };
static const DrawsParam P_A8S = { M_ALPHA, A_STATES };

const BenchScenario bench_draws_texture_switch = {
    "draws_texture_switch",
    "1500 glDrawElements, each binding 4 textures from a pool of 300 (+2 redundant glTexParameteri per bind)",
    draws_setup, frame_texswitch, draws_verify, draws_teardown, &P_TEX
};

const BenchScenario bench_draws_same_state = {
    "draws_same_state",
    "1500 identical glDrawElements with nothing changed between them (per-draw floor)",
    draws_setup, frame_same, draws_verify, draws_teardown, &P_SAME
};

const BenchScenario bench_draws_texture_switch_long = {
    "draws_texture_switch_long",
    "draws_texture_switch twice per frame (3000 draws), so GPU time is out of the sub-4 ms band",
    draws_setup, frame_texswitch, draws_verify, draws_teardown, &P_TEX_LONG
};

const BenchScenario bench_draws_same_state_long = {
    "draws_same_state_long",
    "draws_same_state 20 times per frame (30000 identical draws), so GPU time is out of the sub-4 ms band",
    draws_setup, frame_same, draws_verify, draws_teardown, &P_SAME_LONG
};

const BenchScenario bench_draws_uniforms = {
    "draws_uniforms",
    "1500 draws, each after glUniformMatrix4fv + glUniform4fv + glUniform1f + glUniform1i",
    draws_setup, frame_uniforms, draws_verify, draws_teardown, &P_UNI
};

const BenchScenario bench_program_switch_30 = {
    "program_switch_30",
    "1500 draws cycling 40 programs, switching every 30 draws (50 switches)",
    draws_setup, frame_progswitch, draws_verify, draws_teardown, &P_PS30
};

const BenchScenario bench_program_switch_every = {
    "program_switch_every",
    "1500 draws cycling 40 programs, switching on every draw",
    draws_setup, frame_progswitch, draws_verify, draws_teardown, &P_PS1
};

const BenchScenario bench_redundant_state = {
    "redundant_state",
    "draws_same_state plus 14 calls per draw that set what is already set",
    draws_setup, frame_redundant, draws_verify, draws_teardown, &P_RED
};

const BenchScenario bench_uniform_location_lookup = {
    "uniform_location_lookup",
    "200 draws over 10 programs of 30 uniforms: 10 glGetUniformLocation, glGetError, 3 glGetIntegerv each",
    draws_setup, frame_lookup, draws_verify, draws_teardown, &P_LOOK
};

const BenchScenario bench_draws_uniform_table = {
    "draws_uniform_table",
    "1500 draws, fragment shader with 17 plain float uniforms (plain table), one uniform changed per draw",
    draws_setup, frame_table, draws_verify, draws_teardown, &P_TABLE
};

const BenchScenario bench_vao_switch_same_program = {
    "vao_switch_same_program",
    "1500 draws alternating 2 VAOs (separate VBOs) with one program and 4 plain uniforms unchanged",
    draws_setup, frame_vaoswitch, draws_verify, draws_teardown, &P_VAO
};

/* ---------- draws_image_units ---------- */

// The per-draw CPU cost of a program with an image uniform: which stages take
// their sparse-page checks is worked out only when the program, a texture or
// an image unit changes, never per draw. One storage image (plain, bound once),
// one uniform changed per draw, and a sampled texture rebound every 10th draw.
typedef struct {
    BenchTarget t;
    BenchGrid g;
    GLuint prog, img, tex[2];
    GLint loc_u;
} ImageDraws;

static const unsigned char IMG_RGBA[4] = { 200, 120, 60, 255 };

static const char *FS_IMAGE_UNIT =
    "#version 460 core\n"
    "layout(rgba8, binding = 0) readonly uniform image2D img;\n"
    "uniform sampler2D t0;\n"
    "uniform float u;\n"
    "in vec2 v_uv;\n"
    "in vec4 v_col;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() { o = vec4(imageLoad(img, ivec2(0)).rgb * texture(t0, v_uv).rgb * u, 1.0); }\n";

static float image_unit_value(int d)
{
    return 0.5f + (float)(d % 5) * 0.1f;
}

static void *image_units_setup(const void *param)
{
    static const unsigned char white[4] = { 255, 255, 255, 255 };
    ImageDraws *s = calloc(1, sizeof *s);

    (void)param;
    if (!bench_target(&s->t, TW, TH, 0) || !bench_grid(&s->g, GRID_COLS, GRID_ROWS, 42, 0))
        goto fail;
    if (!(s->prog = bench_program(BENCH_VS, FS_IMAGE_UNIT, "image_unit")))
        goto fail;
    s->loc_u = glGetUniformLocation(s->prog, "u");
    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "t0"), 0);

    glGenTextures(1, &s->img);
    glBindTexture(GL_TEXTURE_2D, s->img);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, IMG_RGBA);
    glBindImageTexture(0, s->img, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
    s->tex[0] = bench_solid_texture(16, white);
    s->tex[1] = bench_solid_texture(16, white);

    glDisable(GL_DEPTH_TEST);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    return s;

fail:
    bench_grid_free(&s->g);
    free(s);
    return NULL;
}

static void image_units_frame(void *st, int frame)
{
    ImageDraws *s = st;

    (void)frame;
    bench_bind_target(&s->t);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindVertexArray(s->g.vao);
    glUseProgram(s->prog);

    for (int d = 0; d < DRAWS; d++)
    {
        if (d % 10 == 0)
        {
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, s->tex[(d / 10) & 1]);
        }
        glUniform1f(s->loc_u, image_unit_value(d));
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(d));
    }
}

static int image_units_verify(void *st, char *msg, size_t n)
{
    ImageDraws *s = st;
    static const int tiles[] = { 0, 777, DRAWS - 1 };

    glFinish();
    for (int i = 0; i < 3; i++)
    {
        int d = tiles[i], x, y;
        float u = image_unit_value(d);
        unsigned char got[4], e[4] = { 0, 0, 0, 255 };

        for (int c = 0; c < 3; c++)
            e[c] = (unsigned char)(IMG_RGBA[c] * u + 0.5f);
        bench_tile_centre(&s->g, d, TW, TH, &x, &y);
        bench_read(&s->t, x, y, got);
        if (!bench_near(got, e, 2))
        {
            snprintf(msg, n, "tile %d: %d,%d,%d,%d, want %d,%d,%d,%d", d,
                     got[0], got[1], got[2], got[3], e[0], e[1], e[2], e[3]);
            return 0;
        }
    }
    return 1;
}

static void image_units_teardown(void *st)
{
    ImageDraws *s = st;

    bench_grid_free(&s->g);
    free(s);
}

const BenchScenario bench_draws_image_units = {
    "draws_image_units",
    "1500 draws, fragment shader reading a bound (plain) storage image, one uniform changed per draw, a sampled texture rebound every 10th",
    image_units_setup, image_units_frame, image_units_verify, image_units_teardown, NULL
};

/* ---------- draws_geometry, draws_geometry_images ---------- */

// The per-draw CPU cost of the geometry-shader emulation, with and without a
// storage image in the geometry stage: the emulation picks its stages'
// functions (page checks or not) from the selection cached on the dirty
// bits, never by scanning the image units per draw. The same frame as
// draws_image_units, with fewer draws: a uniform changed per draw and a
// sampled texture rebound every 10th.
#define GS_DRAWS 300

typedef struct {
    BenchTarget t;
    BenchGrid g;
    GLuint prog, img, tex[2];
    GLint loc_u;
    int images;
} GeometryDraws;

static const char *GS_PLAIN =
    "#version 460 core\n"
    "layout(triangles) in;\n"
    "layout(triangle_strip, max_vertices = 3) out;\n"
    "in vec2 v_uv[];\n"
    "out vec2 g_uv;\n"
    "out vec4 g_col;\n"
    "void main() {\n"
    "    for (int i = 0; i < 3; i++) { g_uv = v_uv[i]; g_col = vec4(1.0); gl_Position = gl_in[i].gl_Position; EmitVertex(); }\n"
    "    EndPrimitive();\n"
    "}\n";

static const char *GS_IMAGE =
    "#version 460 core\n"
    "layout(triangles) in;\n"
    "layout(triangle_strip, max_vertices = 3) out;\n"
    "layout(rgba8, binding = 0) readonly uniform image2D img;\n"
    "in vec2 v_uv[];\n"
    "out vec2 g_uv;\n"
    "out vec4 g_col;\n"
    "void main() {\n"
    "    vec4 c = imageLoad(img, ivec2(0));\n"
    "    for (int i = 0; i < 3; i++) { g_uv = v_uv[i]; g_col = c; gl_Position = gl_in[i].gl_Position; EmitVertex(); }\n"
    "    EndPrimitive();\n"
    "}\n";

static const char *FS_GEOMETRY =
    "#version 460 core\n"
    "uniform sampler2D t0;\n"
    "uniform float u;\n"
    "in vec2 g_uv;\n"
    "in vec4 g_col;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() { o = vec4(g_col.rgb * texture(t0, g_uv).rgb * u, 1.0); }\n";

static GLuint geometry_program(const char *gs_src)
{
    const char *src[3] = { BENCH_VS, gs_src, FS_GEOMETRY };
    const GLenum type[3] = { GL_VERTEX_SHADER, GL_GEOMETRY_SHADER, GL_FRAGMENT_SHADER };
    GLuint p = glCreateProgram();
    GLint ok = 0;
    char log[4096];

    for (int i = 0; i < 3; i++)
    {
        GLuint sh = glCreateShader(type[i]);

        glShaderSource(sh, 1, &src[i], NULL);
        glCompileShader(sh);
        glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        if (!ok)
        {
            glGetShaderInfoLog(sh, sizeof log, NULL, log);
            bench_fail("geometry shader %d failed to compile: %s", i, log);
            glDeleteShader(sh);
            glDeleteProgram(p);
            return 0;
        }
        glAttachShader(p, sh);
        glDeleteShader(sh);
    }
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok)
    {
        glGetProgramInfoLog(p, sizeof log, NULL, log);
        bench_fail("geometry program failed to link: %s", log);
        glDeleteProgram(p);
        return 0;
    }
    return p;
}

static void *geometry_setup(const void *param)
{
    static const unsigned char white[4] = { 255, 255, 255, 255 };
    GeometryDraws *s = calloc(1, sizeof *s);

    s->images = param != NULL;
    if (!bench_target(&s->t, TW, TH, 0) || !bench_grid(&s->g, GRID_COLS, GRID_ROWS, 42, 0))
        goto fail;
    if (!(s->prog = geometry_program(s->images ? GS_IMAGE : GS_PLAIN)))
        goto fail;
    s->loc_u = glGetUniformLocation(s->prog, "u");
    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "t0"), 0);

    if (s->images)
    {
        glGenTextures(1, &s->img);
        glBindTexture(GL_TEXTURE_2D, s->img);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, IMG_RGBA);
        glBindImageTexture(0, s->img, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA8);
    }
    s->tex[0] = bench_solid_texture(16, white);
    s->tex[1] = bench_solid_texture(16, white);

    glDisable(GL_DEPTH_TEST);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    return s;

fail:
    bench_grid_free(&s->g);
    free(s);
    return NULL;
}

static void geometry_frame(void *st, int frame)
{
    GeometryDraws *s = st;

    (void)frame;
    bench_bind_target(&s->t);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindVertexArray(s->g.vao);
    glUseProgram(s->prog);

    for (int d = 0; d < GS_DRAWS; d++)
    {
        if (d % 10 == 0)
        {
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, s->tex[(d / 10) & 1]);
        }
        glUniform1f(s->loc_u, image_unit_value(d));
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(d));
    }
}

static int geometry_verify(void *st, char *msg, size_t n)
{
    GeometryDraws *s = st;
    static const int tiles[] = { 0, 177, GS_DRAWS - 1 };

    glFinish();
    for (int i = 0; i < 3; i++)
    {
        int d = tiles[i], x, y;
        float u = image_unit_value(d);
        unsigned char got[4], e[4] = { 0, 0, 0, 255 };

        for (int c = 0; c < 3; c++)
            e[c] = (unsigned char)((s->images ? IMG_RGBA[c] : 255) * u + 0.5f);
        bench_tile_centre(&s->g, d, TW, TH, &x, &y);
        bench_read(&s->t, x, y, got);
        if (!bench_near(got, e, 2))
        {
            snprintf(msg, n, "tile %d: %d,%d,%d,%d, want %d,%d,%d,%d", d,
                     got[0], got[1], got[2], got[3], e[0], e[1], e[2], e[3]);
            return 0;
        }
    }
    return 1;
}

static void geometry_teardown(void *st)
{
    GeometryDraws *s = st;

    bench_grid_free(&s->g);
    free(s);
}

static const int GEOMETRY_WITH_IMAGES = 1;

const BenchScenario bench_draws_geometry = {
    "draws_geometry",
    "300 draws through the geometry-shader emulation, no storage image, one uniform changed per draw, a sampled texture rebound every 10th",
    geometry_setup, geometry_frame, geometry_verify, geometry_teardown, NULL
};

const BenchScenario bench_draws_geometry_images = {
    "draws_geometry_images",
    "draws_geometry with the geometry stage reading a bound (plain) storage image",
    geometry_setup, geometry_frame, geometry_verify, geometry_teardown, &GEOMETRY_WITH_IMAGES
};

/* ---------- multidraw_* ---------- */

// One ordinary program drawing n tiles, as n single draws or as one
// multi-draw (direct or indirect, indexed or not), nothing changed between
// draws. In a compatibility context a multi-draw reaches the backend whole
// when the compatibility layer has nothing to emulate for it.
enum { MD_ELEMENTS, MD_MULTI_ELEMENTS, MD_ELEMENTS_INDIRECT, MD_ARRAYS, MD_MULTI_ARRAYS, MD_ARRAYS_INDIRECT };

typedef struct {
    int form, n;
} MultiDrawParam;

typedef struct {
    MultiDrawParam p;
    BenchTarget t;
    BenchGrid g;
    GLuint prog, white, arrays_vao, arrays_vbo, indirect;
    GLsizei *count;
    GLint *first;
    const void **indices;
} MultiDraws;

static void *multidraw_setup(const void *param)
{
    static const unsigned char white[4] = { 255, 255, 255, 255 };
    MultiDraws *s = calloc(1, sizeof *s);
    int n;

    s->p = *(const MultiDrawParam *)param;
    n = s->p.n;
    if (!bench_target(&s->t, TW, TH, 0) || !bench_grid(&s->g, GRID_COLS, GRID_ROWS, 42, 0))
        goto fail;
    if (!(s->prog = bench_program(BENCH_VS, BENCH_FS_TEX_COL, "multidraw")))
        goto fail;
    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "t0"), 0);
    s->white = bench_solid_texture(16, white);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, s->white);

    // the grid without its indices: six vertices a tile
    {
        BenchVertex *v = malloc((size_t)s->g.tiles * 6 * sizeof *v);

        for (int i = 0; i < s->g.tiles * 6; i++)
            v[i] = s->g.verts[s->g.idx[i]];
        glGenVertexArrays(1, &s->arrays_vao);
        glBindVertexArray(s->arrays_vao);
        glGenBuffers(1, &s->arrays_vbo);
        glBindBuffer(GL_ARRAY_BUFFER, s->arrays_vbo);
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)((size_t)s->g.tiles * 6 * sizeof *v), v, GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(BenchVertex), (const void *)offsetof(BenchVertex, x));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(BenchVertex), (const void *)offsetof(BenchVertex, u));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(BenchVertex), (const void *)offsetof(BenchVertex, c));
        glBindVertexArray(0);
        free(v);
    }

    s->count = malloc((size_t)n * sizeof *s->count);
    s->first = malloc((size_t)n * sizeof *s->first);
    s->indices = malloc((size_t)n * sizeof *s->indices);
    for (int d = 0; d < n; d++)
    {
        int tile = d % s->g.tiles;

        s->count[d] = 6;
        s->first[d] = tile * 6;
        s->indices[d] = BENCH_TILE_OFFSET(tile);
    }

    if (s->p.form == MD_ELEMENTS_INDIRECT || s->p.form == MD_ARRAYS_INDIRECT)
    {
        GLuint *cmd = calloc((size_t)n * 5, sizeof *cmd);

        for (int d = 0; d < n; d++)
        {
            GLuint *c = cmd + (size_t)d * 5;

            c[0] = 6;
            c[1] = 1;
            c[2] = (GLuint)s->first[d];     // first index or first vertex: six a tile either way
        }
        glGenBuffers(1, &s->indirect);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, s->indirect);
        glBufferData(GL_DRAW_INDIRECT_BUFFER, (GLsizeiptr)((size_t)n * 5 * sizeof *cmd), cmd, GL_STATIC_DRAW);
        free(cmd);
    }

    glDisable(GL_DEPTH_TEST);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    return s;

fail:
    bench_grid_free(&s->g);
    free(s);
    return NULL;
}

static void multidraw_frame(void *st, int frame)
{
    MultiDraws *s = st;
    int n = s->p.n;
    bool arrays = s->p.form >= MD_ARRAYS;

    (void)frame;
    bench_bind_target(&s->t);
    glClear(GL_COLOR_BUFFER_BIT);
    glBindVertexArray(arrays ? s->arrays_vao : s->g.vao);
    glUseProgram(s->prog);

    switch (s->p.form)
    {
        case MD_ELEMENTS:
            for (int d = 0; d < n; d++)
                glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, s->indices[d]);
            break;
        case MD_MULTI_ELEMENTS:
            glMultiDrawElements(GL_TRIANGLES, s->count, GL_UNSIGNED_SHORT, s->indices, n);
            break;
        case MD_ELEMENTS_INDIRECT:
            glBindBuffer(GL_DRAW_INDIRECT_BUFFER, s->indirect);
            glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, NULL, n, 0);
            break;
        case MD_ARRAYS:
            for (int d = 0; d < n; d++)
                glDrawArrays(GL_TRIANGLES, s->first[d], 6);
            break;
        case MD_MULTI_ARRAYS:
            glMultiDrawArrays(GL_TRIANGLES, s->first, s->count, n);
            break;
        case MD_ARRAYS_INDIRECT:
            glBindBuffer(GL_DRAW_INDIRECT_BUFFER, s->indirect);
            glMultiDrawArraysIndirect(GL_TRIANGLES, NULL, n, 5 * sizeof(GLuint));
            break;
    }
}

static int multidraw_verify(void *st, char *msg, size_t n)
{
    MultiDraws *s = st;
    int last = (s->p.n < s->g.tiles ? s->p.n : s->g.tiles) - 1;
    int tiles[] = { 0, last / 2, last };

    glFinish();
    for (int i = 0; i < 3; i++)
    {
        int x, y;
        unsigned char got[4];

        bench_tile_centre(&s->g, tiles[i], TW, TH, &x, &y);
        bench_read(&s->t, x, y, got);
        if (!bench_near(got, s->g.rgba[tiles[i]], 2))
        {
            snprintf(msg, n, "tile %d: %d,%d,%d,%d, want %d,%d,%d,%d", tiles[i], got[0], got[1], got[2], got[3],
                     s->g.rgba[tiles[i]][0], s->g.rgba[tiles[i]][1], s->g.rgba[tiles[i]][2], s->g.rgba[tiles[i]][3]);
            return 0;
        }
    }
    return 1;
}

static void multidraw_teardown(void *st)
{
    MultiDraws *s = st;

    glDeleteBuffers(1, &s->indirect);
    glDeleteBuffers(1, &s->arrays_vbo);
    glDeleteVertexArrays(1, &s->arrays_vao);
    bench_grid_free(&s->g);
    free(s->count);
    free(s->first);
    free(s->indices);
    free(s);
}

#define MULTIDRAW(name, form, n, desc)                                                  \
    static const MultiDrawParam name##_param = { form, n };                            \
    const BenchScenario bench_##name = { #name, desc, multidraw_setup, multidraw_frame, \
                                         multidraw_verify, multidraw_teardown, &name##_param };

MULTIDRAW(multidraw_elements_300, MD_ELEMENTS, 300, "300 glDrawElements of one tile each, nothing changed between them")
MULTIDRAW(multidraw_multi_elements_300, MD_MULTI_ELEMENTS, 300, "multidraw_elements_300 as one glMultiDrawElements")
MULTIDRAW(multidraw_elements_indirect_300, MD_ELEMENTS_INDIRECT, 300, "multidraw_elements_300 as one glMultiDrawElementsIndirect")
MULTIDRAW(multidraw_arrays_300, MD_ARRAYS, 300, "300 glDrawArrays of one tile each, nothing changed between them")
MULTIDRAW(multidraw_multi_arrays_300, MD_MULTI_ARRAYS, 300, "multidraw_arrays_300 as one glMultiDrawArrays")
MULTIDRAW(multidraw_arrays_indirect_300, MD_ARRAYS_INDIRECT, 300, "multidraw_arrays_300 as one glMultiDrawArraysIndirect")
MULTIDRAW(multidraw_elements_3000, MD_ELEMENTS, 3000, "3000 glDrawElements of one tile each, nothing changed between them")
MULTIDRAW(multidraw_multi_elements_3000, MD_MULTI_ELEMENTS, 3000, "multidraw_elements_3000 as one glMultiDrawElements")
MULTIDRAW(multidraw_elements_indirect_3000, MD_ELEMENTS_INDIRECT, 3000, "multidraw_elements_3000 as one glMultiDrawElementsIndirect")
MULTIDRAW(multidraw_arrays_3000, MD_ARRAYS, 3000, "3000 glDrawArrays of one tile each, nothing changed between them")
MULTIDRAW(multidraw_multi_arrays_3000, MD_MULTI_ARRAYS, 3000, "multidraw_arrays_3000 as one glMultiDrawArrays")
MULTIDRAW(multidraw_arrays_indirect_3000, MD_ARRAYS_INDIRECT, 3000, "multidraw_arrays_3000 as one glMultiDrawArraysIndirect")

/* ---------- the texture wrapper chosen per draw ---------- */

// 1,200 draws rotating through 12 programs, more pipeline states than the
// pipeline memo holds, each sampling one texture through a sampler object.
// Steady: the sampler never needs the texture wrapper. Toggle: each program
// alternates, from one turn of the rotation to the next, between a sampler
// with a LOD bias (the wrapped function) and one without (the plain one), so
// 24 pipeline states rotate and the choice changes on every draw.
#define WRAP_PROGS 12
#define WRAP_COLS 40
#define WRAP_ROWS 30

typedef struct {
    BenchTarget t;
    BenchGrid g;
    GLuint prog[WRAP_PROGS];
    GLuint tex, smp[2];
    int toggle;
} WrapRot;

static void *wrap_setup(const void *param)
{
    WrapRot *s = calloc(1, sizeof *s);
    static const unsigned char white[4] = { 255, 255, 255, 255 };

    if (s == NULL)
        return NULL;
    s->toggle = param != NULL;
    if (!bench_target(&s->t, TW, TH, 1) || !bench_grid(&s->g, WRAP_COLS, WRAP_ROWS, 7, 0))
        return NULL;

    for (int p = 0; p < WRAP_PROGS; p++)
    {
        char fs[512];

        // a function of its own per program, drawing the same colour to the
        // byte: the factor must differ in float (1e-9 would round to 1.0, and
        // all twelve would share one function and one pipeline)
        snprintf(fs, sizeof fs,
                 "#version 460 core\n"
                 "uniform sampler2D t0;\n"
                 "in vec2 v_uv;\n"
                 "in vec4 v_col;\n"
                 "layout(location = 0) out vec4 o;\n"
                 "void main() { o = texture(t0, v_uv) * v_col * (1.0 + float(%d) * 1e-5); }\n", p);
        s->prog[p] = bench_program(BENCH_VS, fs, "tex_wrap_rotate");
        if (!s->prog[p])
            return NULL;
        glUseProgram(s->prog[p]);
        glUniform1i(glGetUniformLocation(s->prog[p], "t0"), 0);
    }

    // every level white, so the bias changes no colour
    s->tex = bench_solid_texture(64, white);
    glBindTexture(GL_TEXTURE_2D, s->tex);
    glGenerateMipmap(GL_TEXTURE_2D);

    glGenSamplers(2, s->smp);
    for (int i = 0; i < 2; i++)
    {
        glSamplerParameteri(s->smp[i], GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glSamplerParameteri(s->smp[i], GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glSamplerParameterf(s->smp[i], GL_TEXTURE_LOD_BIAS, i ? 0.5f : 0.0f);
    }
    return s;
}

static void wrap_frame(void *st, int frame)
{
    WrapRot *s = st;

    (void)frame;
    bench_bind_target(&s->t);
    glViewport(0, 0, s->t.w, s->t.h);
    glClearColor(0, 0, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, s->tex);
    glBindVertexArray(s->g.vao);

    for (int i = 0; i < s->g.tiles; i++)
    {
        glUseProgram(s->prog[i % WRAP_PROGS]);
        // toggled: every draw takes the other selection from the one before,
        // and each program the other from its last draw (24 states)
        glBindSampler(0, s->smp[s->toggle ? (i + i / WRAP_PROGS) & 1 : 0]);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(i));
    }
    glBindSampler(0, 0);
}

static int wrap_verify(void *st, char *msg, size_t n)
{
    WrapRot *s = st;
    static const int tiles[4] = { 0, 13, 600, WRAP_COLS * WRAP_ROWS - 1 };

    for (int k = 0; k < 4; k++)
    {
        unsigned char got[4];
        int x, y;

        bench_tile_centre(&s->g, tiles[k], s->t.w, s->t.h, &x, &y);
        bench_read(&s->t, x, y, got);
        if (!bench_near(got, s->g.rgba[tiles[k]], 2))
        {
            snprintf(msg, n, "tile %d at (%d,%d) is %d,%d,%d, expected %d,%d,%d", tiles[k], x, y, got[0], got[1],
                     got[2], s->g.rgba[tiles[k]][0], s->g.rgba[tiles[k]][1], s->g.rgba[tiles[k]][2]);
            return 0;
        }
    }
    return 1;
}

static void wrap_teardown(void *st)
{
    WrapRot *s = st;

    bench_grid_free(&s->g);
    free(s);
}

static const int P_WRAP_TOGGLE = 1;

const BenchScenario bench_tex_wrap_rotate_steady = {
    "tex_wrap_rotate_steady",
    "1200 draws rotating 12 programs, each sampling through a sampler with no LOD bias",
    wrap_setup, wrap_frame, wrap_verify, wrap_teardown, NULL
};

const BenchScenario bench_tex_wrap_rotate_toggle = {
    "tex_wrap_rotate_toggle",
    "1200 draws rotating 12 programs, the sampler alternating every draw between a LOD bias and none (24 pipeline states)",
    wrap_setup, wrap_frame, wrap_verify, wrap_teardown, &P_WRAP_TOGGLE
};

const BenchScenario bench_layouts_cycling_6 = {
    "layouts_cycling_6",
    "1500 draws cycling 6 VAOs with 6 vertex layouts on one program: more than the pipeline memo keeps",
    draws_setup, frame_layouts, draws_verify, draws_teardown, &P_L6
};

const BenchScenario bench_layouts_cycling_6_alpha = {
    "layouts_cycling_6_alpha",
    "layouts_cycling_6 with the alpha test switched on and off every draw",
    draws_setup, frame_layouts, draws_verify, draws_teardown, &P_L6A, .needs_compat = 1
};

const BenchScenario bench_alpha_toggle_one_program = {
    "alpha_toggle_one_program",
    "1500 draws with one program, the alpha test switched on and off between every two",
    draws_setup, frame_alpha, draws_verify, draws_teardown, &P_A1, .needs_compat = 1
};

const BenchScenario bench_alpha_toggle_10_programs = {
    "alpha_toggle_10_programs",
    "1500 draws cycling 10 programs, each drawn with the alpha test off and then on",
    draws_setup, frame_alpha, draws_verify, draws_teardown, &P_A10, .needs_compat = 1
};

const BenchScenario bench_alpha_toggle_40_programs = {
    "alpha_toggle_40_programs",
    "1500 draws cycling 40 programs every draw, the alpha test switched between every two",
    draws_setup, frame_alpha, draws_verify, draws_teardown, &P_A40, .needs_compat = 1
};

const BenchScenario bench_alpha_toggle_8_states = {
    "alpha_toggle_8_states",
    "1500 draws with one program in 8 pipeline states: blending, the stencil test and the alpha test each on or off",
    draws_setup, frame_alpha, draws_verify, draws_teardown, &P_A8S, .needs_compat = 1
};

/* ---------- a current program linked again every frame (shader hot reload) ---------- */

static const char *RELINK_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
// the two sources a reload alternates between; each is linked from the
// shader cache after its first time, as an unchanged reload would be
static const char *RELINK_FS[2] = {
    "#version 460 core\n"
    "uniform vec4 tint = vec4(1, 0, 0, 1);\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = tint; }\n",
    "#version 460 core\n"
    "uniform vec4 tint = vec4(0, 1, 0, 1);\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = tint; }\n",
};

enum { RELINK_DRAWS = 200 };

typedef struct {
    BenchTarget t;
    GLuint vao, vbo, vs, fs, prog;
    int last;
} Relink;

static void *relink_setup(const void *param)
{
    static const float quad[12] = { -1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1 };
    Relink *s = calloc(1, sizeof *s);
    GLint ok = 0;

    (void)param;
    if (!s || !bench_target(&s->t, 64, 64, 0))
    {
        free(s);
        return NULL;
    }

    s->vs = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(s->vs, 1, &RELINK_VS, NULL);
    glCompileShader(s->vs);
    s->fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(s->fs, 1, &RELINK_FS[0], NULL);
    glCompileShader(s->fs);
    s->prog = glCreateProgram();
    glAttachShader(s->prog, s->vs);
    glAttachShader(s->prog, s->fs);
    glLinkProgram(s->prog);
    glGetProgramiv(s->prog, GL_LINK_STATUS, &ok);
    if (!ok)
    {
        bench_fail("program_relink_every_frame: the first link failed");
        free(s);
        return NULL;
    }

    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(1, &s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glUseProgram(s->prog);
    return s;
}

// the program stays current: the reload links it in use, then the frame draws
static void relink_frame(void *st, int frame)
{
    Relink *s = st;

    s->last = frame & 1;
    glShaderSource(s->fs, 1, &RELINK_FS[s->last], NULL);
    glCompileShader(s->fs);
    glLinkProgram(s->prog);

    bench_bind_target(&s->t);
    glViewport(0, 0, s->t.w, s->t.h);
    for (int i = 0; i < RELINK_DRAWS; i++)
        glDrawArrays(GL_TRIANGLES, 0, 6);
}

static int relink_verify(void *st, char *msg, size_t n)
{
    Relink *s = st;
    unsigned char px[4], want[4] = { s->last ? 0 : 255, s->last ? 255 : 0, 0, 255 };

    bench_read(&s->t, 32, 32, px);
    if (!bench_near(px, want, 2))
    {
        snprintf(msg, n, "centre %d,%d,%d,%d, want %d,%d,%d,%d", px[0], px[1], px[2], px[3],
                 want[0], want[1], want[2], want[3]);
        return 0;
    }
    return 1;
}

static void relink_teardown(void *st)
{
    Relink *s = st;

    glUseProgram(0);
    glDeleteProgram(s->prog);
    glDeleteShader(s->vs);
    glDeleteShader(s->fs);
    glDeleteVertexArrays(1, &s->vao);
    glDeleteBuffers(1, &s->vbo);
    free(s);
}

const BenchScenario bench_program_relink_every_frame = {
    "program_relink_every_frame",
    "one context: the current program's fragment shader recompiled and the program relinked each frame (two sources in turn, from the shader cache), then 200 draws",
    relink_setup, relink_frame, relink_verify, relink_teardown, NULL
};

/* ---------- draws whose program the driver writes uniforms for before each draw ---------- */

// The geometry, tessellation and transform-feedback emulation, and the alpha
// test, each have the driver write uniforms of its own before every draw of a
// program that uses them: these time those draws, nothing else changing.
enum { EMUL_DRAWS = 500 };

typedef enum { EMUL_GEOMETRY, EMUL_TESS, EMUL_XFB, EMUL_ALPHA_TOGGLE, EMUL_ALPHA_STEADY } EmulKind;

typedef struct {
    EmulKind kind;
    const char *vs, *tcs, *tes, *gs, *fs;
} EmulParam;

typedef struct {
    const EmulParam *p;
    BenchTarget t;
    GLuint vao, vbo, xfb_buf, prog;
} Emul;

static const char *EMUL_VS =
    "#version 410 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "void main() { gl_Position = vec4(pos, 0.0, 1.0); }\n";
static const char *EMUL_FS =
    "#version 410 core\n"
    "layout(location = 0) out vec4 frag;\n"
    "void main() { frag = vec4(0.0, 1.0, 0.0, 0.75); }\n";

static const EmulParam P_EMUL_GEOMETRY = {
    EMUL_GEOMETRY, NULL, NULL, NULL,
    "#version 410 core\n"
    "layout(triangles) in;\n"
    "layout(triangle_strip, max_vertices = 3) out;\n"
    "void main() { for (int i = 0; i < 3; i++) { gl_Position = gl_in[i].gl_Position; EmitVertex(); } EndPrimitive(); }\n",
    NULL
};
static const EmulParam P_EMUL_TESS = {
    EMUL_TESS, NULL,
    "#version 410 core\n"
    "layout(vertices = 3) out;\n"
    "void main() {\n"
    "    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;\n"
    "    if (gl_InvocationID == 0) { gl_TessLevelOuter[0] = 1.0; gl_TessLevelOuter[1] = 1.0;\n"
    "        gl_TessLevelOuter[2] = 1.0; gl_TessLevelInner[0] = 1.0; }\n"
    "}\n",
    "#version 410 core\n"
    "layout(triangles) in;\n"
    "void main() { gl_Position = gl_TessCoord.x * gl_in[0].gl_Position + gl_TessCoord.y * gl_in[1].gl_Position +\n"
    "                            gl_TessCoord.z * gl_in[2].gl_Position; }\n",
    NULL, NULL
};
static const EmulParam P_EMUL_XFB = { EMUL_XFB, NULL, NULL, NULL, NULL, NULL };
static const EmulParam P_EMUL_ALPHA_TOGGLE = { EMUL_ALPHA_TOGGLE, NULL, NULL, NULL, NULL, NULL };
static const EmulParam P_EMUL_ALPHA_STEADY = { EMUL_ALPHA_STEADY, NULL, NULL, NULL, NULL, NULL };

static GLuint emulShader(GLuint prog, GLenum type, const char *src)
{
    GLuint sh = glCreateShader(type);

    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    glAttachShader(prog, sh);
    glDeleteShader(sh);
    return sh;
}

static void *emul_setup(const void *param)
{
    static const float quad[12] = { -1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1 };
    const EmulParam *p = param;
    Emul *s = calloc(1, sizeof *s);
    GLint ok = 0;

    if (!s || !bench_target(&s->t, 64, 64, 0))
    {
        free(s);
        return NULL;
    }

    s->p = p;
    s->prog = glCreateProgram();
    emulShader(s->prog, GL_VERTEX_SHADER, p->vs ? p->vs : EMUL_VS);
    if (p->tcs)
        emulShader(s->prog, GL_TESS_CONTROL_SHADER, p->tcs);
    if (p->tes)
        emulShader(s->prog, GL_TESS_EVALUATION_SHADER, p->tes);
    if (p->gs)
        emulShader(s->prog, GL_GEOMETRY_SHADER, p->gs);
    emulShader(s->prog, GL_FRAGMENT_SHADER, p->fs ? p->fs : EMUL_FS);
    if (p->kind == EMUL_XFB)
    {
        static const char *varyings[] = { "gl_Position" };

        glTransformFeedbackVaryings(s->prog, 1, varyings, GL_INTERLEAVED_ATTRIBS);
    }
    glLinkProgram(s->prog);
    glGetProgramiv(s->prog, GL_LINK_STATUS, &ok);
    if (!ok)
    {
        bench_fail("emulated draws: the link failed");
        glDeleteProgram(s->prog);
        free(s);
        return NULL;
    }

    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(1, &s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);

    if (p->kind == EMUL_XFB)
    {
        glGenBuffers(1, &s->xfb_buf);
        glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, s->xfb_buf);
        glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, EMUL_DRAWS * 6 * 4 * sizeof(float), NULL, GL_DYNAMIC_COPY);
        glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, s->xfb_buf);
    }
    if (p->kind == EMUL_TESS)
        glPatchParameteri(GL_PATCH_VERTICES, 3);
    if (p->kind == EMUL_ALPHA_TOGGLE || p->kind == EMUL_ALPHA_STEADY)
        glAlphaFunc(GL_GREATER, 0.5f);
    if (p->kind == EMUL_ALPHA_STEADY)
        glEnable(GL_ALPHA_TEST);

    glUseProgram(s->prog);
    return s;
}

static void emul_frame(void *st, int frame)
{
    Emul *s = st;
    GLenum mode = s->p->kind == EMUL_TESS ? GL_PATCHES : GL_TRIANGLES;

    (void)frame;
    bench_bind_target(&s->t);
    glViewport(0, 0, s->t.w, s->t.h);
    if (s->p->kind == EMUL_XFB)
        glBeginTransformFeedback(GL_TRIANGLES);
    for (int i = 0; i < EMUL_DRAWS; i++)
    {
        if (s->p->kind == EMUL_ALPHA_TOGGLE)
        {
            if (i & 1)
                glEnable(GL_ALPHA_TEST);
            else
                glDisable(GL_ALPHA_TEST);
        }
        glDrawArrays(mode, 0, 6);
    }
    if (s->p->kind == EMUL_XFB)
        glEndTransformFeedback();
}

static int emul_verify(void *st, char *msg, size_t n)
{
    Emul *s = st;
    unsigned char px[4], want[4] = { 0, 255, 0, 191 };

    bench_read(&s->t, 32, 32, px);
    if (!bench_near(px, want, 2))
    {
        snprintf(msg, n, "centre %d,%d,%d,%d, want %d,%d,%d,%d", px[0], px[1], px[2], px[3],
                 want[0], want[1], want[2], want[3]);
        return 0;
    }
    return 1;
}

static void emul_teardown(void *st)
{
    Emul *s = st;

    glUseProgram(0);
    glDisable(GL_ALPHA_TEST);
    glDeleteProgram(s->prog);
    glDeleteVertexArrays(1, &s->vao);
    glDeleteBuffers(1, &s->vbo);
    if (s->xfb_buf)
        glDeleteBuffers(1, &s->xfb_buf);
    free(s);
}

const BenchScenario bench_draws_geometry_shader = {
    "draws_geometry_shader",
    "500 identical draws of a program with a pass-through geometry shader (the geometry emulation's per-draw uniforms)",
    emul_setup, emul_frame, emul_verify, emul_teardown, &P_EMUL_GEOMETRY
};
const BenchScenario bench_draws_tessellation = {
    "draws_tessellation",
    "500 identical draws of 2 triangle patches through a pass-through tessellation pair (the tessellation emulation's per-draw uniforms)",
    emul_setup, emul_frame, emul_verify, emul_teardown, &P_EMUL_TESS
};
const BenchScenario bench_draws_transform_feedback = {
    "draws_transform_feedback",
    "500 identical draws inside one glBeginTransformFeedback capturing gl_Position (the feedback emulation's per-draw uniforms)",
    emul_setup, emul_frame, emul_verify, emul_teardown, &P_EMUL_XFB
};
const BenchScenario bench_draws_alpha_toggle = {
    "draws_alpha_toggle",
    "500 draws of one GLSL program, GL_ALPHA_TEST enabled and disabled between them (the alpha test's driver uniforms change every draw)",
    emul_setup, emul_frame, emul_verify, emul_teardown, &P_EMUL_ALPHA_TOGGLE
};
const BenchScenario bench_draws_alpha_steady = {
    "draws_alpha_steady",
    "500 identical draws of one GLSL program with GL_ALPHA_TEST on and unchanged (the alpha test's driver uniforms, written once)",
    emul_setup, emul_frame, emul_verify, emul_teardown, &P_EMUL_ALPHA_STEADY
};

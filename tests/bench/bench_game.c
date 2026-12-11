/*
 * Copyright (C) The MooGL Project
 *
 * bench_game.c
 * MGL
 *
 * game_frame: one frame shaped like the measured Project Zomboid frame.
 * Every count is in GameRecipe; change GAME_RECIPE to follow a new trace.
 *
 * Frame order:
 *   compute dispatch (SSBO), texture uploads
 *   for each pass: bind FBO, clear on some, then its share of the VAO draws:
 *     program switch when due; 4 textures bound (+ redundant glTexParameteri);
 *     glUniform4f/1f/1i; a stream-buffer glBufferSubData before some draws;
 *     glDrawElements. The draws read the stream buffer through a buffer texture.
 *   the MDI pass adds one glMultiDrawElementsIndirect; after it the readers
 *   issue or poll their PBO readbacks; glCopyBufferSubData out of the stream
 *   buffer; the last pass adds the client-array draws with alpha test.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"

typedef struct {
    int passes;              // FBO switches per frame
    int fbos;                // distinct FBOs (first big_fbos at big_w x big_h)
    int big_fbos, big_w, big_h;
    int clear_every;         // glClear on passes p % clear_every == 0
    int programs;            // distinct programs
    int program_switches;    // program switches per frame
    int draws;               // VAO glDrawElements per frame, spread over the passes
    int tex_per_draw;        // texture units bound per draw
    int tex_pool, tex_size;  // pool the textures come from
    int texparams_per_bind;  // redundant glTexParameteri per bind
    int stream_writes;       // glBufferSubData into the stream buffer per frame
    int stream_bytes;        // bytes per write (multiple of 4)
    int client_draws;        // VAO-0 client-array draws (alpha test) in the last pass
    int mdi_subdraws;        // sub-draws of the one glMultiDrawElementsIndirect
    int mdi_pass;            // pass that carries it (should be a cleared pass)
    int readers;             // async PBO readbacks
    int tex_uploads;         // 64x64 glTexSubImage2D per frame
    int copy_buffers;        // glCopyBufferSubData per frame
    int compute_dispatches;  // compute dispatches per frame
    int stream_ranged;       // read each stream write through glTextureBufferRange at its offset
} GameRecipe;

// the traced frame; kRecipeRanged differs only in how the stream is read
#define GAME_RECIPE \
    .passes = 42, \
    .fbos = 36, \
    .big_fbos = 4, .big_w = 1920, .big_h = 1200, \
    .clear_every = 3, \
    .programs = 40, \
    .program_switches = 50, \
    .draws = 1500, \
    .tex_per_draw = 4, \
    .tex_pool = 300, .tex_size = 256, \
    .texparams_per_bind = 2, \
    .stream_writes = 200, \
    .stream_bytes = 256, \
    .client_draws = 75, \
    .mdi_subdraws = 300, \
    .mdi_pass = 3, \
    .readers = 4, \
    .tex_uploads = 5, \
    .copy_buffers = 2, \
    .compute_dispatches = 1,

static const GameRecipe kRecipe = { GAME_RECIPE };
static const GameRecipe kRecipeRanged = { GAME_RECIPE .stream_ranged = 1 };

#define GRID_COLS 40
#define GRID_ROWS 38
#define STREAM_SIZE (8 * 1024 * 1024)
#define MAX_READERS 16
#define MDI_FIRST_TILE 400
#define CLIENT_FIRST_TILE 1000
#define COMPUTE_N 256

typedef struct {
    GLuint count, instanceCount, firstIndex;
    GLint baseVertex;
    GLuint baseInstance;
} DrawElementsCmd;

typedef struct {
    GameRecipe r;
    BenchTarget *fbo;
    int *seq;
    BenchGrid g;
    BenchTexPool pool;
    GLuint *progs;
    float *prog_k;                  // per-program constant
    GLint (*loc)[3];                // per program: u_tint, u_f, u_base
    GLuint mdi_prog, white, client_tex;
    GLuint stream, stream_tex, copy_dst, indirect, ssbo, compute;
    GLint compute_loc;
    GLuint upload_tex[64];
    unsigned char *upload_data[2];

    // per frame plans, built in setup
    int *pass_first, *pass_count;   // VAO draws of each pass: [first, first+count)
    int *draw_prog;                 // program index for each draw
    int (*pick)[8];                 // textures for each draw
    float (*tint)[4];
    float *f;
    unsigned char *stream_staging;
    int stream_every;               // a write before every nth draw
    int upload_pass;

    // last-frame state for verification
    int last_frame;
    int stream_off;
    int last_write_off;             // offset of the newest stream write
    GLint tbo_align;
    int last_base;                  // u_base of the last VAO draw
    unsigned char last_stream[4];   // the texel that draw read

    // readers
    GLuint pbo[MAX_READERS];
    GLsync sync[MAX_READERS];
    int read_tile[MAX_READERS];
    long rb_completed, rb_mismatched;
} Game;

static const char *GAME_VS =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "layout(location = 1) in vec2 uv;\n"
    "layout(location = 2) in vec4 col;\n"
    "out vec2 v_uv;\n"
    "void main() { v_uv = uv; gl_Position = vec4(pos, 0.0, 1.0); }\n";

static GLuint game_program(float k)
{
    char fs[2048];

    snprintf(fs, sizeof fs,
             "#version 460 core\n"
             "uniform sampler2D t0;\n"
             "uniform sampler2D t1;\n"
             "uniform sampler2D t2;\n"
             "uniform sampler2D t3;\n"
             "uniform samplerBuffer sb;\n"
             "uniform vec4 u_tint;\n"
             "uniform float u_f;\n"
             "uniform int u_base;\n"
             "in vec2 v_uv;\n"
             "layout(location = 0) out vec4 o;\n"
             "void main() {\n"
             "  vec4 t = (texture(t0, v_uv) + texture(t1, v_uv) + texture(t2, v_uv) + texture(t3, v_uv)) * 0.25;\n"
             "  vec4 s = texelFetch(sb, u_base);\n"
             "  o = vec4(t.rgb * u_tint.rgb * %.6f + s.rgb * u_f, 1.0);\n"
             "}\n", k);
    return bench_program(GAME_VS, fs, "game");
}

static const char *GAME_CS =
    "#version 460 core\n"
    "layout(local_size_x = 64) in;\n"
    "layout(std430, binding = 0) buffer Out { uint v[]; };\n"
    "uniform uint u_frame;\n"
    "void main() { v[gl_GlobalInvocationID.x] = u_frame * 3u + gl_GlobalInvocationID.x; }\n";

static void fbo_size(const GameRecipe *r, int i, int *w, int *h)
{
    if (i < r->big_fbos) { *w = r->big_w; *h = r->big_h; }
    else
    {
        static const int sizes[3] = { 1024, 512, 256 };
        int rest = r->fbos - r->big_fbos;
        int band = rest > 0 ? ((i - r->big_fbos) * 3) / rest : 0;

        *w = *h = sizes[band > 2 ? 2 : band];
    }
}

static void stream_texel(int frame, int w, unsigned char out[4])
{
    out[0] = (unsigned char)(w * 37 + frame * 11);
    out[1] = (unsigned char)(w * 91 + frame * 5);
    out[2] = (unsigned char)(w * 13 + frame * 29);
    out[3] = 255;
}

static void *game_setup(const void *param)
{
    Game *s = calloc(1, sizeof *s);
    GameRecipe *r = &s->r;
    uint32_t rng = 4242;
    static const unsigned char w[4] = { 255, 255, 255, 255 };
    int base, extra;

    *r = param ? *(const GameRecipe *)param : kRecipe;
    if (r->readers > MAX_READERS) r->readers = MAX_READERS;
    if (r->tex_per_draw > 4) r->tex_per_draw = 4;
    if (r->tex_uploads > 64) r->tex_uploads = 64;

    s->fbo = calloc((size_t)r->fbos, sizeof *s->fbo);
    s->seq = calloc((size_t)r->passes, sizeof *s->seq);
    for (int i = 0; i < r->fbos; i++)
    {
        int fw, fh;

        fbo_size(r, i, &fw, &fh);
        if (!bench_target(&s->fbo[i], fw, fh, 1)) goto fail;
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    }

    // every FBO once, then back to some of them; the last pass is the main FBO 0
    for (int p = 0; p < r->passes; p++)
        s->seq[p] = p < r->fbos ? p : ((p - r->fbos + 1) * 6) % r->fbos;
    if (r->passes > r->fbos)
        s->seq[r->passes - 1] = 0;

    if (!bench_grid(&s->g, GRID_COLS, GRID_ROWS, 42, 4)) goto fail;
    bench_tex_pool(&s->pool, r->tex_pool, r->tex_size, 7);
    s->white = bench_solid_texture(16, w);
    s->client_tex = s->pool.tex[0];

    s->progs = calloc((size_t)r->programs, sizeof *s->progs);
    s->prog_k = calloc((size_t)r->programs, sizeof *s->prog_k);
    s->loc = calloc((size_t)r->programs, sizeof *s->loc);
    for (int p = 0; p < r->programs; p++)
    {
        GLuint pr;

        s->prog_k[p] = 0.5f + 0.5f * (float)p / (float)(r->programs > 1 ? r->programs - 1 : 1);
        if (!(pr = s->progs[p] = game_program(s->prog_k[p]))) goto fail;
        glUseProgram(pr);
        glUniform1i(glGetUniformLocation(pr, "t0"), 0);
        glUniform1i(glGetUniformLocation(pr, "t1"), 1);
        glUniform1i(glGetUniformLocation(pr, "t2"), 2);
        glUniform1i(glGetUniformLocation(pr, "t3"), 3);
        glUniform1i(glGetUniformLocation(pr, "sb"), 4);
        s->loc[p][0] = glGetUniformLocation(pr, "u_tint");
        s->loc[p][1] = glGetUniformLocation(pr, "u_f");
        s->loc[p][2] = glGetUniformLocation(pr, "u_base");
    }
    if (!(s->mdi_prog = bench_program(BENCH_VS, BENCH_FS_TEX_COL, "mdi"))) goto fail;
    glUseProgram(s->mdi_prog);
    glUniform1i(glGetUniformLocation(s->mdi_prog, "t0"), 0);

    if (r->compute_dispatches > 0)
    {
        if (!(s->compute = bench_compute(GAME_CS, "game"))) goto fail;
        s->compute_loc = glGetUniformLocation(s->compute, "u_frame");
        glGenBuffers(1, &s->ssbo);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->ssbo);
        glBufferData(GL_SHADER_STORAGE_BUFFER, COMPUTE_N * 4, NULL, GL_DYNAMIC_DRAW);
    }
    glUseProgram(0);

    // stream buffer as an RGBA8 buffer texture, and a buffer to copy into
    {
        unsigned char *zero = calloc(1, STREAM_SIZE);

        glGenBuffers(1, &s->stream);
        glBindBuffer(GL_TEXTURE_BUFFER, s->stream);
        glBufferStorage(GL_TEXTURE_BUFFER, STREAM_SIZE, zero, GL_DYNAMIC_STORAGE_BIT);
        free(zero);
        glGenTextures(1, &s->stream_tex);
        glBindTexture(GL_TEXTURE_BUFFER, s->stream_tex);
        glTexBuffer(GL_TEXTURE_BUFFER, GL_RGBA8, s->stream);
        glGetIntegerv(GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT, &s->tbo_align);
        if (s->tbo_align < 1) s->tbo_align = 1;
        glGenBuffers(1, &s->copy_dst);
        glBindBuffer(GL_COPY_WRITE_BUFFER, s->copy_dst);
        glBufferData(GL_COPY_WRITE_BUFFER, 64 * 1024, NULL, GL_DYNAMIC_DRAW);
        s->stream_staging = malloc((size_t)r->stream_bytes);
        for (int i = 0; i < r->stream_bytes; i++)
            s->stream_staging[i] = (unsigned char)(i * 5);
    }

    // indirect commands: one quad per sub-draw, from MDI_FIRST_TILE
    {
        DrawElementsCmd *c = calloc((size_t)r->mdi_subdraws, sizeof *c);

        for (int i = 0; i < r->mdi_subdraws; i++)
            c[i] = (DrawElementsCmd){ 6, 1, 0, (MDI_FIRST_TILE + i) * 4, 0 };
        glGenBuffers(1, &s->indirect);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, s->indirect);
        glBufferData(GL_DRAW_INDIRECT_BUFFER, (GLsizeiptr)((size_t)r->mdi_subdraws * sizeof *c), c, GL_STATIC_DRAW);
        free(c);
    }

    // PBO readers
    glGenBuffers(r->readers, s->pbo);
    for (int i = 0; i < r->readers; i++)
    {
        glBindBuffer(GL_PIXEL_PACK_BUFFER, s->pbo[i]);
        glBufferData(GL_PIXEL_PACK_BUFFER, 4, NULL, GL_STREAM_READ);
    }
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);

    // upload targets and their two alternating contents
    for (int i = 0; i < r->tex_uploads; i++)
        s->upload_tex[i] = bench_solid_texture(256, w);
    for (int p = 0; p < 2; p++)
    {
        s->upload_data[p] = malloc(64 * 64 * 4);
        memset(s->upload_data[p], p ? 0xC0 : 0x40, 64 * 64 * 4);
    }

    // spread the VAO draws over the passes
    s->pass_first = calloc((size_t)r->passes, sizeof *s->pass_first);
    s->pass_count = calloc((size_t)r->passes, sizeof *s->pass_count);
    base = r->draws / r->passes;
    extra = r->draws % r->passes;
    for (int p = 0, first = 0; p < r->passes; p++)
    {
        s->pass_first[p] = first;
        s->pass_count[p] = base + (p < extra ? 1 : 0);
        first += s->pass_count[p];
    }

    // programs: a switch every draws/program_switches draws, cycling all of them
    s->draw_prog = calloc((size_t)r->draws, sizeof *s->draw_prog);
    {
        int every = r->program_switches > 0 ? (r->draws + r->program_switches - 1) / r->program_switches : r->draws;

        if (every < 1) every = 1;
        for (int d = 0; d < r->draws; d++)
            s->draw_prog[d] = ((d / every) * 7) % r->programs;
    }

    s->pick = calloc((size_t)r->draws, sizeof *s->pick);
    s->tint = calloc((size_t)r->draws, sizeof *s->tint);
    s->f = calloc((size_t)r->draws, sizeof *s->f);
    for (int d = 0; d < r->draws; d++)
    {
        for (int u = 0; u < r->tex_per_draw; u++)
            s->pick[d][u] = bench_randi(&rng, r->tex_pool);
        s->tint[d][0] = 0.5f * bench_randf(&rng);
        s->tint[d][1] = 0.5f * bench_randf(&rng);
        s->tint[d][2] = 0.5f * bench_randf(&rng);
        s->tint[d][3] = 1.0f;
        s->f[d] = 0.4f * bench_randf(&rng);
    }
    s->stream_every = r->stream_writes > 0 ? r->draws / r->stream_writes : 0;
    if (r->stream_writes > 0 && s->stream_every < 1) s->stream_every = 1;
    s->upload_pass = r->passes > 2 ? 2 : 0;

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
    glAlphaFunc(GL_GREATER, 0.5f);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    return s;

fail:
    free(s);
    return NULL;
}

static void game_readers(Game *s, int frame)
{
    const BenchTarget *t = &s->fbo[s->seq[s->r.mdi_pass]];

    for (int i = 0; i < s->r.readers; i++)
    {
        if (!s->sync[i])
        {
            int tile = MDI_FIRST_TILE + (i * 37) % (s->r.mdi_subdraws > 0 ? s->r.mdi_subdraws : 1);
            int x, y;

            // staggered: half the readers issue on even frames, half on odd
            if ((frame + i) & 1)
                continue;
            bench_tile_centre(&s->g, tile, t->w, t->h, &x, &y);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, t->fbo);
            glBindBuffer(GL_PIXEL_PACK_BUFFER, s->pbo[i]);
            glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
            glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
            s->sync[i] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            s->read_tile[i] = tile;
        }
        else
        {
            GLenum w = glClientWaitSync(s->sync[i], 0, 0);
            unsigned char got[4];

            if (w != GL_ALREADY_SIGNALED && w != GL_CONDITION_SATISFIED)
                continue;
            glBindBuffer(GL_PIXEL_PACK_BUFFER, s->pbo[i]);
            glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 0, 4, got);
            glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
            glDeleteSync(s->sync[i]);
            s->sync[i] = NULL;
            s->rb_completed++;
            // tex_col with a white texture: the tile colour, alpha included
            if (!bench_near(got, s->g.rgba[s->read_tile[i]], 1))
                s->rb_mismatched++;
        }
    }
}

static void game_client_draws(Game *s)
{
    const size_t stride = sizeof(BenchVertex);

    glUseProgram(0);
    glBindVertexArray(0);
    glActiveTexture(GL_TEXTURE0);
    glEnable(GL_TEXTURE_2D);
    glEnable(GL_ALPHA_TEST);
    glEnableClientState(GL_VERTEX_ARRAY);
    glEnableClientState(GL_TEXTURE_COORD_ARRAY);
    glEnableClientState(GL_COLOR_ARRAY);

    for (int d = 0; d < s->r.client_draws; d++)
    {
        int tile = CLIENT_FIRST_TILE + d;

        bench_bind_tex(0, s->client_tex, s->r.texparams_per_bind);
        if (d & 1)
        {
            glBindBuffer(GL_ARRAY_BUFFER, s->g.vbo);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s->g.ibo);
            glVertexPointer(2, GL_FLOAT, (GLsizei)stride, (const void *)offsetof(BenchVertex, x));
            glTexCoordPointer(2, GL_FLOAT, (GLsizei)stride, (const void *)offsetof(BenchVertex, u));
            glColorPointer(4, GL_UNSIGNED_BYTE, (GLsizei)stride, (const void *)offsetof(BenchVertex, c));
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(tile));
            glBindBuffer(GL_ARRAY_BUFFER, 0);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
        }
        else
        {
            const BenchVertex *v = s->g.verts;

            glVertexPointer(2, GL_FLOAT, (GLsizei)stride, &v->x);
            glTexCoordPointer(2, GL_FLOAT, (GLsizei)stride, &v->u);
            glColorPointer(4, GL_UNSIGNED_BYTE, (GLsizei)stride, v->c);
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, s->g.idx + tile * 6);
        }
    }

    glDisableClientState(GL_VERTEX_ARRAY);
    glDisableClientState(GL_TEXTURE_COORD_ARRAY);
    glDisableClientState(GL_COLOR_ARRAY);
    glDisable(GL_ALPHA_TEST);
    glDisable(GL_TEXTURE_2D);
}

static void game_frame(void *st, int frame)
{
    Game *s = st;
    const GameRecipe *r = &s->r;
    int cur_prog = -1, writes = 0, copies = 0;
    int base = 0;

    s->last_frame = frame;

    for (int i = 0; i < r->compute_dispatches; i++)
    {
        glUseProgram(s->compute);
        glUniform1ui(s->compute_loc, (GLuint)frame);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, s->ssbo);
        glDispatchCompute(COMPUTE_N / 64, 1, 1);
    }
    if (r->compute_dispatches)
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

    glActiveTexture(GL_TEXTURE4);
    glBindTexture(GL_TEXTURE_BUFFER, s->stream_tex);
    glBindBuffer(GL_TEXTURE_BUFFER, s->stream);

    for (int p = 0; p < r->passes; p++)
    {
        const BenchTarget *t = &s->fbo[s->seq[p]];

        bench_bind_target(t);
        if (p % r->clear_every == 0)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glBindVertexArray(s->g.vao);

        if (p == s->upload_pass)
        {
            glActiveTexture(GL_TEXTURE0);
            for (int i = 0; i < r->tex_uploads; i++)
            {
                glBindTexture(GL_TEXTURE_2D, s->upload_tex[i]);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, s->upload_data[frame & 1]);
            }
        }

        for (int k = 0; k < s->pass_count[p]; k++)
        {
            int d = s->pass_first[p] + k;
            int pr = s->draw_prog[d];

            if (pr != cur_prog)
            {
                glUseProgram(s->progs[pr]);
                cur_prog = pr;
            }

            for (int u = 0; u < r->tex_per_draw; u++)
                bench_bind_tex(u, s->pool.tex[s->pick[d][u]], r->texparams_per_bind);

            if (s->stream_every && d % s->stream_every == 0 && writes < r->stream_writes)
            {
                unsigned char tx[4];

                if (r->stream_ranged)
                    s->stream_off = (s->stream_off + s->tbo_align - 1) / s->tbo_align * s->tbo_align;
                if (s->stream_off + r->stream_bytes > STREAM_SIZE)
                    s->stream_off = 0;
                stream_texel(frame, writes, tx);
                memcpy(s->stream_staging, tx, 4);
                glBufferSubData(GL_TEXTURE_BUFFER, s->stream_off, r->stream_bytes, s->stream_staging);
                s->last_write_off = s->stream_off;
                if (r->stream_ranged)
                {
                    glTextureBufferRange(s->stream_tex, GL_RGBA8, s->stream, s->stream_off, r->stream_bytes);
                    base = 0;
                }
                else
                    base = s->stream_off / 4;
                memcpy(s->last_stream, tx, 4);
                s->stream_off += r->stream_bytes;
                writes++;
            }

            glUniform4fv(s->loc[pr][0], 1, s->tint[d]);
            glUniform1f(s->loc[pr][1], s->f[d]);
            glUniform1i(s->loc[pr][2], base);
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(k));
            s->last_base = base;
        }

        if (p == r->mdi_pass && r->mdi_subdraws > 0)
        {
            glUseProgram(s->mdi_prog);
            cur_prog = -1;
            bench_bind_tex(0, s->white, r->texparams_per_bind);
            glBindBuffer(GL_DRAW_INDIRECT_BUFFER, s->indirect);
            glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, NULL, r->mdi_subdraws, 0);
            game_readers(s, frame);
        }

        if (copies < r->copy_buffers && p % 10 == 5)
        {
            glBindBuffer(GL_COPY_READ_BUFFER, s->stream);
            glBindBuffer(GL_COPY_WRITE_BUFFER, s->copy_dst);
            GLintptr src = r->stream_ranged ? (GLintptr)s->last_write_off : (GLintptr)base * 4;

            if (src > STREAM_SIZE - 4096)
                src = STREAM_SIZE - 4096;
            glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, src, (GLintptr)copies * 4096, 4096);
            copies++;
        }

        if (p == r->passes - 1 && r->client_draws > 0)
        {
            game_client_draws(s);
            cur_prog = -1;
        }
    }
}

static int game_check(const BenchTarget *t, const BenchGrid *g, int tile, const unsigned char e[4], int tol,
                      const char *what, char *msg, size_t n)
{
    unsigned char got[4];
    int x, y;

    bench_tile_centre(g, tile, t->w, t->h, &x, &y);
    bench_read(t, x, y, got);
    if (!bench_near(got, e, tol))
    {
        snprintf(msg, n, "%s: tile %d at (%d,%d) of a %dx%d FBO is %d,%d,%d,%d, expected %d,%d,%d,%d",
                 what, tile, x, y, t->w, t->h, got[0], got[1], got[2], got[3], e[0], e[1], e[2], e[3]);
        return 0;
    }
    return 1;
}

static int game_verify(void *st, char *msg, size_t n)
{
    Game *s = st;
    const GameRecipe *r = &s->r;
    int lp = r->passes - 1;
    const BenchTarget *main_fbo = &s->fbo[s->seq[lp]];

    glFinish();

    // the last VAO draw of the last pass
    if (s->pass_count[lp] > 0)
    {
        int k = s->pass_count[lp] - 1, d = s->pass_first[lp] + k, pr = s->draw_prog[d];
        unsigned char e[4];

        for (int c = 0; c < 3; c++)
        {
            float t = 0.0f;

            for (int u = 0; u < r->tex_per_draw; u++)
                t += s->pool.rgba[s->pick[d][u]][c] / 255.0f;
            // unbound units (tex_per_draw < 4) sample as 0
            t *= 0.25f;
            e[c] = (unsigned char)((t * s->tint[d][c] * s->prog_k[pr] + s->last_stream[c] / 255.0f * s->f[d]) * 255.0f
                                   + 0.5f);
        }
        e[3] = 255;
        if (!game_check(main_fbo, &s->g, k, e, 3, "last VAO draw", msg, n)) return 0;
    }

    // client draws: one drawn, one discarded by the alpha test (FBO 0 is not cleared in
    // the last pass, so a discarded tile shows whatever pass 0 left there: the clear)
    {
        int kept = 0, dropped = 0;
        const unsigned char *tc = s->pool.rgba[0];
        static const unsigned char black[4] = { 0, 0, 0, 255 };

        for (int d = r->client_draws - 1; d >= 0 && !(kept && dropped); d--)
        {
            int tile = CLIENT_FIRST_TILE + d;
            const unsigned char *vc = s->g.rgba[tile];

            if (vc[3] < 128 && !dropped)
            {
                if (!game_check(main_fbo, &s->g, tile, black, 1, "alpha-tested client draw", msg, n)) return 0;
                dropped = 1;
            }
            else if (vc[3] >= 128 && !kept)
            {
                unsigned char e[4] = { bench_mul8(tc[0], vc[0]), bench_mul8(tc[1], vc[1]), bench_mul8(tc[2], vc[2]), 255 };

                if (!game_check(main_fbo, &s->g, tile, e, 2, "client draw", msg, n)) return 0;
                kept = 1;
            }
        }
    }

    // MDI sub-draws
    if (r->mdi_subdraws > 0)
    {
        const BenchTarget *t = &s->fbo[s->seq[r->mdi_pass]];
        int last = MDI_FIRST_TILE + r->mdi_subdraws - 1;

        if (!game_check(t, &s->g, MDI_FIRST_TILE, s->g.rgba[MDI_FIRST_TILE], 1, "MDI sub-draw", msg, n)) return 0;
        if (!game_check(t, &s->g, last, s->g.rgba[last], 1, "MDI sub-draw", msg, n)) return 0;
    }

    if (r->readers > 0 && (s->rb_completed == 0 || s->rb_mismatched))
    {
        snprintf(msg, n, "PBO readbacks: %ld completed, %ld wrong", s->rb_completed, s->rb_mismatched);
        return 0;
    }

    if (r->compute_dispatches > 0)
    {
        GLuint v[COMPUTE_N];

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->ssbo);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof v, v);
        for (int i = 0; i < COMPUTE_N; i++)
            if (v[i] != (GLuint)s->last_frame * 3u + (GLuint)i)
            {
                snprintf(msg, n, "compute: v[%d] = %u, expected %u", i, v[i], (GLuint)s->last_frame * 3u + (GLuint)i);
                return 0;
            }
    }

    return 1;
}

static void game_teardown(void *st)
{
    Game *s = st;

    bench_grid_free(&s->g);
    bench_tex_pool_free(&s->pool);
    free(s->fbo); free(s->seq); free(s->progs); free(s->prog_k); free(s->loc);
    free(s->pass_first); free(s->pass_count); free(s->draw_prog); free(s->pick);
    free(s->tint); free(s->f); free(s->stream_staging);
    free(s->upload_data[0]); free(s->upload_data[1]);
    free(s);
}

const BenchScenario bench_game_frame = {
    "game_frame",
    "composite: 42 passes/36 FBOs, 40 programs, 1500 draws x 4 textures + uniforms, stream writes, "
    "75 client-array draws, MDI of 300, 4 readbacks, uploads, copies, 1 compute",
    game_setup, game_frame, game_verify, game_teardown, NULL, .needs_compat = 1
};

const BenchScenario bench_game_frame_ranged = {
    "game_frame_ranged",
    "game_frame with the stream read through glTexBufferRange at each write, as the mod does",
    game_setup, game_frame, game_verify, game_teardown, &kRecipeRanged, .needs_compat = 1
};

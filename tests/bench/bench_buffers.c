/*
 * Copyright (C) The MooGL Project
 *
 * bench_buffers.c
 * MGL
 *
 * Buffer and texture updates between draws: the game's 8 MB stream buffer
 * read through a buffer texture, async PBO readbacks polled with fences,
 * small glTexSubImage2D uploads, and copies into a buffer a draw still reads.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"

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
        snprintf(msg, n, "%s: tile %d at (%d,%d) is %d,%d,%d,%d, expected %d,%d,%d,%d",
                 what, tile, x, y, got[0], got[1], got[2], got[3], e[0], e[1], e[2], e[3]);
        return 0;
    }
    return 1;
}

/* =====================================================================
 * stream_buffer_*: an 8 MB glBufferStorage(GL_DYNAMIC_STORAGE_BIT) buffer
 * seen as a GL_R8 buffer texture. 200 times a frame: glBufferSubData of a
 * chunk at a moving offset, then a draw whose fragment shader reads the
 * chunk's first three bytes and its last byte with texelFetch. Every chunk's
 * bytes depend on the frame, so stale data shows as a wrong colour.
 * The nowrite variant does the same uniforms and draws without the
 * glBufferSubData, to subtract.
 * ===================================================================== */

#define SB_SIZE (8 * 1024 * 1024)
#define SB_DRAWS 200

typedef struct { int chunk, start, step, write; } StreamParam;

typedef struct {
    StreamParam pa;
    BenchTarget t;
    BenchGrid g;
    GLuint prog, buf, tex;
    GLint loc_first, loc_last;
    unsigned char *staging;
    int off;
    int last_frame;
} Stream;

static const char *FS_STREAM =
    "#version 460 core\n"
    "uniform samplerBuffer sb;\n"
    "uniform int u_first;\n"
    "uniform int u_last;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() {\n"
    "  o = vec4(texelFetch(sb, u_first).r, texelFetch(sb, u_first + 1).r,\n"
    "           texelFetch(sb, u_first + 2).r, texelFetch(sb, u_last).r);\n"
    "}\n";

static void stream_bytes(int frame, int d, unsigned char out[4])
{
    out[0] = (unsigned char)(d * 37 + frame * 11);
    out[1] = (unsigned char)(d * 91 + frame * 5);
    out[2] = (unsigned char)(d * 13 + frame * 29);
    out[3] = (unsigned char)(128 + ((d + frame) & 127));
}

static void *stream_setup(const void *param)
{
    Stream *s = calloc(1, sizeof *s);
    unsigned char *zero;

    s->pa = *(const StreamParam *)param;
    if (!bench_target(&s->t, 1920, 1200, 1)) goto fail;
    if (!bench_grid(&s->g, GRID_COLS, GRID_ROWS, 42, 0)) goto fail;
    if (!(s->prog = bench_program(BENCH_VS, FS_STREAM, "stream"))) goto fail;
    s->loc_first = glGetUniformLocation(s->prog, "u_first");
    s->loc_last = glGetUniformLocation(s->prog, "u_last");

    zero = calloc(1, SB_SIZE);
    glGenBuffers(1, &s->buf);
    glBindBuffer(GL_TEXTURE_BUFFER, s->buf);
    glBufferStorage(GL_TEXTURE_BUFFER, SB_SIZE, zero, GL_DYNAMIC_STORAGE_BIT);
    free(zero);

    glGenTextures(1, &s->tex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, s->tex);
    glTexBuffer(GL_TEXTURE_BUFFER, GL_R8, s->buf);

    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "sb"), 0);

    s->staging = malloc((size_t)s->pa.chunk);
    for (int i = 0; i < s->pa.chunk; i++)
        s->staging[i] = (unsigned char)(i * 7);
    s->off = s->pa.start;

    // the nowrite variant reads chunks written once here, with frame 0's bytes
    if (!s->pa.write)
        for (int d = 0; d < SB_DRAWS; d++)
        {
            unsigned char b[4];

            stream_bytes(0, d, b);
            memcpy(s->staging, b, 3);
            s->staging[s->pa.chunk - 1] = b[3];
            glBufferSubData(GL_TEXTURE_BUFFER, s->pa.start + d * s->pa.step, s->pa.chunk, s->staging);
        }

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    return s;

fail:
    free(s);
    return NULL;
}

static void stream_frame(void *st, int frame)
{
    Stream *s = st;

    s->last_frame = frame;
    bench_bind_target(&s->t);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(s->prog);
    glBindVertexArray(s->g.vao);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, s->tex);
    glBindBuffer(GL_TEXTURE_BUFFER, s->buf);

    if (!s->pa.write)
        s->off = s->pa.start;

    for (int d = 0; d < SB_DRAWS; d++)
    {
        if (s->off + s->pa.chunk > SB_SIZE)
            s->off = s->pa.start;

        if (s->pa.write)
        {
            unsigned char b[4];

            stream_bytes(frame, d, b);
            memcpy(s->staging, b, 3);
            s->staging[s->pa.chunk - 1] = b[3];
            glBufferSubData(GL_TEXTURE_BUFFER, s->off, s->pa.chunk, s->staging);
        }

        glUniform1i(s->loc_first, s->off);
        glUniform1i(s->loc_last, s->off + s->pa.chunk - 1);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(d));
        s->off += s->pa.step;
    }
}

static int stream_verify(void *st, char *msg, size_t n)
{
    Stream *s = st;
    static const int tiles[] = { 0, 1, 100, SB_DRAWS - 1 };

    glFinish();
    for (int i = 0; i < 4; i++)
    {
        unsigned char e[4];

        stream_bytes(s->pa.write ? s->last_frame : 0, tiles[i], e);
        if (!check_px(&s->t, &s->g, tiles[i], e, 1, "stream chunk", msg, n))
            return 0;
    }
    return 1;
}

static void stream_teardown(void *st)
{
    Stream *s = st;

    bench_grid_free(&s->g);
    free(s->staging);
    free(s);
}

static const StreamParam SP_64 = { 64, 0, 64, 1 };
static const StreamParam SP_4K = { 4096, 0, 4096, 1 };
static const StreamParam SP_UNALIGNED = { 61, 3, 61, 1 };
static const StreamParam SP_NOWRITE = { 64, 0, 64, 0 };

const BenchScenario bench_stream_buffer_64 = {
    "stream_buffer_64",
    "200 x (glBufferSubData 64 B, 4-byte aligned, at a moving offset of an 8 MB storage buffer + draw reading it via glTexBuffer)",
    stream_setup, stream_frame, stream_verify, stream_teardown, &SP_64
};

const BenchScenario bench_stream_buffer_4k = {
    "stream_buffer_4k",
    "stream_buffer_64 with 4 KB chunks",
    stream_setup, stream_frame, stream_verify, stream_teardown, &SP_4K
};

const BenchScenario bench_stream_buffer_unaligned = {
    "stream_buffer_unaligned",
    "stream_buffer_64 with 61-byte chunks at odd offsets (3 + 61k)",
    stream_setup, stream_frame, stream_verify, stream_teardown, &SP_UNALIGNED
};

const BenchScenario bench_stream_buffer_nowrite = {
    "stream_buffer_nowrite",
    "stream_buffer_64's uniforms and draws without the glBufferSubData (subtract to get the write cost)",
    stream_setup, stream_frame, stream_verify, stream_teardown, &SP_NOWRITE
};

/* =====================================================================
 * stream_submit*: the mod's submit. One glBufferStorage(GL_DYNAMIC_STORAGE_BIT)
 * ring written through GL_COPY_WRITE_BUFFER; each submit puts, at the ring
 * head, records read through glTexBufferRange, indirect commands, instance
 * keys read through vertex binding 6 and a palette read as an SSBO range,
 * then one glMultiDrawElementsIndirect of 4 tiles. Every put is read at the
 * offset just written. stream_submit's 8 MB ring never wraps onto bytes a
 * pending draw reads; stream_submit_wrap's 48 KB ring does.
 * ===================================================================== */

typedef struct { int ring; int submits; } SubmitParam;

typedef struct {
    SubmitParam pa;
    BenchTarget t;
    BenchGrid g;
    GLuint prog, ring, rec_tex;
    GLint tbo_align, ssbo_align;
    GLintptr head;
    int last_frame;
} Submit;

typedef struct {
    GLuint count, instanceCount, firstIndex;
    GLint baseVertex;
    GLuint baseInstance;
} SubmitCmd;

static const char *VS_SUBMIT =
    "#version 460 core\n"
    "layout(location = 0) in vec2 pos;\n"
    "layout(location = 3) in uint key;\n"
    "flat out uint v_key;\n"
    "void main() { v_key = key; gl_Position = vec4(pos, 0.0, 1.0); }\n";

static const char *FS_SUBMIT =
    "#version 460 core\n"
    "uniform samplerBuffer recs;\n"
    "layout(std430, binding = 0) readonly buffer Pal { vec4 pal[]; };\n"
    "flat in uint v_key;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() { o = vec4(texelFetch(recs, int(v_key)).rg, pal[v_key].b, 1.0); }\n";

// what tile k shows in frame f
static void submit_rgb(int frame, int k, unsigned char out[4])
{
    out[0] = (unsigned char)(k * 37 + frame * 11);
    out[1] = (unsigned char)(k * 91 + frame * 5);
    out[2] = (unsigned char)(k * 13 + frame * 29);
    out[3] = 255;
}

static GLintptr submit_put(Submit *s, const void *p, GLsizeiptr n, GLint align)
{
    GLintptr off = (s->head + align - 1) / align * align;

    if (off + n > s->pa.ring)
        off = 0;
    glBindBuffer(GL_COPY_WRITE_BUFFER, s->ring);
    glBufferSubData(GL_COPY_WRITE_BUFFER, off, n, p);
    glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
    s->head = off + n;
    return off;
}

static void *submit_setup(const void *param)
{
    Submit *s = calloc(1, sizeof *s);
    unsigned char *zero;

    s->pa = *(const SubmitParam *)param;
    if (!bench_target(&s->t, 1920, 1200, 1)) goto fail;
    if (!bench_grid(&s->g, GRID_COLS, GRID_ROWS, 42, 0)) goto fail;
    if (s->pa.submits * 4 > s->g.tiles)
    {
        bench_fail("%d submits need more than %d tiles", s->pa.submits, s->g.tiles);
        goto fail;
    }
    if (!(s->prog = bench_program(VS_SUBMIT, FS_SUBMIT, "submit"))) goto fail;

    glBindVertexArray(s->g.vao);
    glVertexAttribIFormat(3, 1, GL_UNSIGNED_INT, 0);
    glVertexAttribBinding(3, 6);
    glVertexBindingDivisor(6, 1);
    glEnableVertexAttribArray(3);
    glBindVertexArray(0);

    zero = calloc(1, (size_t)s->pa.ring);
    glGenBuffers(1, &s->ring);
    glBindBuffer(GL_COPY_WRITE_BUFFER, s->ring);
    glBufferStorage(GL_COPY_WRITE_BUFFER, s->pa.ring, zero, GL_DYNAMIC_STORAGE_BIT);
    glBindBuffer(GL_COPY_WRITE_BUFFER, 0);
    free(zero);

    glGenTextures(1, &s->rec_tex);
    glGetIntegerv(GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT, &s->tbo_align);
    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &s->ssbo_align);
    if (s->tbo_align < 4) s->tbo_align = 4;
    if (s->ssbo_align < 4) s->ssbo_align = 4;

    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "recs"), 0);

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    return s;

fail:
    free(s);
    return NULL;
}

static void submit_frame(void *st, int frame)
{
    Submit *s = st;

    s->last_frame = frame;
    bench_bind_target(&s->t);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(s->prog);
    glBindVertexArray(s->g.vao);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_BUFFER, s->rec_tex);

    for (int sub = 0; sub < s->pa.submits; sub++)
    {
        float rec[4][4], pal[4][4];
        SubmitCmd cmd[4];
        GLuint inst[4];
        GLintptr off, cmd_off;

        for (int j = 0; j < 4; j++)
        {
            int k = sub * 4 + j;
            unsigned char c[4];

            submit_rgb(frame, k, c);
            rec[j][0] = c[0] / 255.0f; rec[j][1] = c[1] / 255.0f; rec[j][2] = 0.0f; rec[j][3] = 1.0f;
            pal[j][0] = 0.0f; pal[j][1] = 0.0f; pal[j][2] = c[2] / 255.0f; pal[j][3] = 0.0f;
            cmd[j] = (SubmitCmd){ 6, 1, (GLuint)k * 6, 0, (GLuint)j };
            inst[j] = (GLuint)j;
        }

        off = submit_put(s, rec, sizeof rec, s->tbo_align);
        glTexBufferRange(GL_TEXTURE_BUFFER, GL_RGBA32F, s->ring, off, sizeof rec);
        cmd_off = submit_put(s, cmd, sizeof cmd, 4);
        off = submit_put(s, inst, sizeof inst, 4);
        glBindVertexBuffer(6, s->ring, off, 4);
        off = submit_put(s, pal, sizeof pal, s->ssbo_align);
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, s->ring, off, sizeof pal);

        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, s->ring);
        glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_SHORT, (const void *)cmd_off, 4, sizeof(SubmitCmd));
    }
}

static int submit_verify(void *st, char *msg, size_t n)
{
    Submit *s = st;
    int tiles[] = { 0, 1, (s->pa.submits / 2) * 4 + 2, s->pa.submits * 4 - 1 };

    glFinish();
    for (int i = 0; i < 4; i++)
    {
        unsigned char e[4];

        submit_rgb(s->last_frame, tiles[i], e);
        if (!check_px(&s->t, &s->g, tiles[i], e, 1, "submit tile", msg, n))
            return 0;
    }
    return 1;
}

static void submit_teardown(void *st)
{
    Submit *s = st;

    bench_grid_free(&s->g);
    free(s);
}

static const SubmitParam SUBMIT = { 8 << 20, 100 };
static const SubmitParam SUBMIT_WRAP = { 48 << 10, 100 };

const BenchScenario bench_stream_submit = {
    "stream_submit",
    "100 x (4 glBufferSubData puts into an 8 MB storage ring: glTexBufferRange records, indirect commands, "
    "instance keys, SSBO palette + glMultiDrawElementsIndirect of 4), as the mod submits",
    submit_setup, submit_frame, submit_verify, submit_teardown, &SUBMIT
};

const BenchScenario bench_stream_submit_wrap = {
    "stream_submit_wrap",
    "stream_submit with a 48 KB ring, so puts wrap onto ranges draws of the frame still read",
    submit_setup, submit_frame, submit_verify, submit_teardown, &SUBMIT_WRAP
};

/* =====================================================================
 * pbo_readback_fence: four readers interleaved with 200 draws. A reader
 * with nothing in flight does glReadPixels of one pixel into its PBO and
 * glFenceSync; on later frames it polls glClientWaitSync(s, 0, 0) once per
 * frame and, once signalled, glGetBufferSubData and starts again next frame.
 * ===================================================================== */

#define RB_DRAWS 200
#define RB_READERS 4

typedef struct {
    BenchTarget t;
    BenchGrid g;
    GLuint prog, white;
    GLuint pbo[RB_READERS];
    GLsync sync[RB_READERS];
    int tile[RB_READERS];
    long issued, polls_pending, completed, mismatched;
    unsigned char last_got[4], last_want[4];
} Readback;

static void *rb_setup(const void *param)
{
    Readback *s = calloc(1, sizeof *s);
    static const unsigned char w[4] = { 255, 255, 255, 255 };

    (void)param;
    if (!bench_target(&s->t, 1920, 1200, 1)) goto fail;
    if (!bench_grid(&s->g, GRID_COLS, GRID_ROWS, 42, 0)) goto fail;
    if (!(s->prog = bench_program(BENCH_VS, BENCH_FS_TEX_COL, "tex_col"))) goto fail;
    s->white = bench_solid_texture(16, w);

    glGenBuffers(RB_READERS, s->pbo);
    for (int i = 0; i < RB_READERS; i++)
    {
        glBindBuffer(GL_PIXEL_PACK_BUFFER, s->pbo[i]);
        glBufferData(GL_PIXEL_PACK_BUFFER, 4, NULL, GL_STREAM_READ);
    }
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);

    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "t0"), 0);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    return s;

fail:
    free(s);
    return NULL;
}

static void rb_reader(Readback *s, int r, int tile, int frame)
{
    if (!s->sync[r])
    {
        int x, y;

        // Readers start on alternate frames, so every frame has two issuing and
        // two collecting instead of all four doing the same thing (a bimodal
        // frame time whose median jumps between the two modes).
        if ((frame + r) & 1)
            return;

        bench_tile_centre(&s->g, tile, s->t.w, s->t.h, &x, &y);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, s->t.fbo);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, s->pbo[r]);
        glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        s->sync[r] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        s->tile[r] = tile;
        s->issued++;
        return;
    }

    {
        GLenum w = glClientWaitSync(s->sync[r], 0, 0);
        unsigned char got[4];

        if (w != GL_ALREADY_SIGNALED && w != GL_CONDITION_SATISFIED)
        {
            s->polls_pending++;
            return;
        }

        glBindBuffer(GL_PIXEL_PACK_BUFFER, s->pbo[r]);
        glGetBufferSubData(GL_PIXEL_PACK_BUFFER, 0, 4, got);
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        glDeleteSync(s->sync[r]);
        s->sync[r] = NULL;
        s->completed++;

        if (!bench_near(got, s->g.rgba[s->tile[r]], 1))
        {
            s->mismatched++;
            memcpy(s->last_got, got, 4);
            memcpy(s->last_want, s->g.rgba[s->tile[r]], 4);
        }
    }
}

static void rb_frame(void *st, int frame)
{
    Readback *s = st;

    bench_bind_target(&s->t);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(s->prog);
    glBindVertexArray(s->g.vao);
    bench_bind_tex(0, s->white, 0);

    for (int d = 0; d < RB_DRAWS; d++)
    {
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(d));
        // reader r acts after draw 50r + 49 and reads a tile drawn before it
        if (d % 50 == 49)
            rb_reader(s, d / 50, d - 20, frame);
    }
}

static int rb_verify(void *st, char *msg, size_t n)
{
    Readback *s = st;

    glFinish();
    if (s->mismatched)
    {
        snprintf(msg, n, "%ld of %ld PBO readbacks wrong, last %d,%d,%d,%d expected %d,%d,%d,%d",
                 s->mismatched, s->completed, s->last_got[0], s->last_got[1], s->last_got[2], s->last_got[3],
                 s->last_want[0], s->last_want[1], s->last_want[2], s->last_want[3]);
        return 0;
    }
    if (s->completed < s->issued / 2)
    {
        snprintf(msg, n, "only %ld of %ld readbacks ever signalled", s->completed, s->issued);
        return 0;
    }
    fprintf(stderr, "  pbo_readback_fence: %ld issued, %ld completed, %ld polls found the fence unsignalled\n",
            s->issued, s->completed, s->polls_pending);
    return check_px(&s->t, &s->g, RB_DRAWS - 1, s->g.rgba[RB_DRAWS - 1], 1, "last draw", msg, n);
}

static void rb_teardown(void *st)
{
    Readback *s = st;

    bench_grid_free(&s->g);
    free(s);
}

const BenchScenario bench_pbo_readback_fence = {
    "pbo_readback_fence",
    "4 readers: glReadPixels 1x1 into a PBO + glFenceSync, later glClientWaitSync(s,0,0) polls + glGetBufferSubData, among 200 draws",
    rb_setup, rb_frame, rb_verify, rb_teardown, NULL
};

/* =====================================================================
 * tex_sub_image: 50 x (glTexSubImage2D 64x64 into its own 256x256 texture,
 * a draw that samples the updated region, a draw with another texture).
 * The uploaded colour alternates between two sets on even and odd frames.
 * ===================================================================== */

#define TS_UPLOADS 50

typedef struct {
    BenchTarget t;
    BenchGrid g;
    GLuint prog, other;
    GLuint tex[TS_UPLOADS];
    unsigned char rgba[2][TS_UPLOADS][4];
    unsigned char *data[2][TS_UPLOADS];
    int last_frame;
} TexSub;

static const char *FS_SUB =
    "#version 460 core\n"
    "uniform sampler2D t0;\n"
    "in vec2 v_uv;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() { o = texture(t0, v_uv * 0.25); }\n";

static void *ts_setup(const void *param)
{
    TexSub *s = calloc(1, sizeof *s);
    uint32_t r = 2024;
    static const unsigned char grey[4] = { 100, 100, 100, 255 };
    unsigned char black[4] = { 0, 0, 0, 255 };

    (void)param;
    if (!bench_target(&s->t, 1920, 1200, 1)) goto fail;
    if (!bench_grid(&s->g, GRID_COLS, GRID_ROWS, 42, 0)) goto fail;
    if (!(s->prog = bench_program(BENCH_VS, FS_SUB, "sub"))) goto fail;
    s->other = bench_solid_texture(64, grey);

    for (int i = 0; i < TS_UPLOADS; i++)
    {
        s->tex[i] = bench_solid_texture(256, black);
        for (int p = 0; p < 2; p++)
        {
            unsigned char *c = s->rgba[p][i];

            c[0] = (unsigned char)(32 + bench_randi(&r, 200));
            c[1] = (unsigned char)(32 + bench_randi(&r, 200));
            c[2] = (unsigned char)(32 + bench_randi(&r, 200));
            c[3] = 255;
            s->data[p][i] = malloc(64 * 64 * 4);
            for (int k = 0; k < 64 * 64; k++)
                memcpy(s->data[p][i] + k * 4, c, 4);
        }
    }

    glUseProgram(s->prog);
    glUniform1i(glGetUniformLocation(s->prog, "t0"), 0);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LEQUAL);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    return s;

fail:
    free(s);
    return NULL;
}

static void ts_frame(void *st, int frame)
{
    TexSub *s = st;
    int p = frame & 1;

    s->last_frame = frame;
    bench_bind_target(&s->t);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(s->prog);
    glBindVertexArray(s->g.vao);
    glActiveTexture(GL_TEXTURE0);

    for (int i = 0; i < TS_UPLOADS; i++)
    {
        glBindTexture(GL_TEXTURE_2D, s->tex[i]);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, s->data[p][i]);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(i));
        glBindTexture(GL_TEXTURE_2D, s->other);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(TS_UPLOADS + i));
    }
}

static int ts_verify(void *st, char *msg, size_t n)
{
    TexSub *s = st;
    static const int tiles[] = { 0, 25, TS_UPLOADS - 1 };
    static const unsigned char grey[4] = { 100, 100, 100, 255 };

    glFinish();
    for (int i = 0; i < 3; i++)
        if (!check_px(&s->t, &s->g, tiles[i], s->rgba[s->last_frame & 1][tiles[i]], 1, "uploaded texture",
                      msg, n))
            return 0;
    return check_px(&s->t, &s->g, TS_UPLOADS + 3, grey, 1, "other texture", msg, n);
}

static void ts_teardown(void *st)
{
    TexSub *s = st;

    for (int p = 0; p < 2; p++)
        for (int i = 0; i < TS_UPLOADS; i++)
            free(s->data[p][i]);
    bench_grid_free(&s->g);
    free(s);
}

const BenchScenario bench_tex_sub_image = {
    "tex_sub_image",
    "50 x (glTexSubImage2D 64x64 into its own texture + a draw sampling it + a draw with another texture)",
    ts_setup, ts_frame, ts_verify, ts_teardown, NULL
};

/* =====================================================================
 * copy_into_busy_uniform: 200 x (16 B written to a persistent client-storage
 * buffer, glCopyBufferSubData of those 16 B into a 256 KB uniform buffer the
 * previous draw still reads, a draw reading it). Each copy must give the
 * uniform buffer fresh storage (a rename), not wait for the draw. This is the
 * shape perf.copies_into_a_busy_buffer_stay_fast used to time; the test now
 * counts GPU waits, and this scenario keeps the CPU cost in view.
 * ===================================================================== */

#define CB_COPIES 200
#define CB_SIZE (256 * 1024)

typedef struct {
    BenchTarget t;
    BenchGrid g;
    GLuint prog, src, ubo;
    float *staging;
    int last_frame;
} CopyBusy;

static const char *FS_CB =
    "#version 460 core\n"
    "layout(std140, binding = 0) uniform C { vec4 colour; };\n"
    "in vec2 v_uv;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() { o = colour; }\n";

static void cb_colour(int frame, int i, unsigned char out[4])
{
    out[0] = (unsigned char)(30 + (i * 37 + frame * 11) % 200);
    out[1] = (unsigned char)(30 + (i * 91) % 200);
    out[2] = (unsigned char)(30 + (frame * 53 + i) % 200);
    out[3] = 255;
}

static void *cb_setup(const void *param)
{
    CopyBusy *s = calloc(1, sizeof *s);

    (void)param;
    if (!bench_target(&s->t, 1920, 1200, 0)) goto fail;
    if (!bench_grid(&s->g, GRID_COLS, GRID_ROWS, 7, 0)) goto fail;
    if (!(s->prog = bench_program(BENCH_VS, FS_CB, "copy_busy"))) goto fail;

    glGenBuffers(1, &s->src);
    glBindBuffer(GL_COPY_READ_BUFFER, s->src);
    glBufferStorage(GL_COPY_READ_BUFFER, CB_SIZE, NULL,
                    GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT | GL_CLIENT_STORAGE_BIT);
    s->staging = glMapBufferRange(GL_COPY_READ_BUFFER, 0, CB_SIZE,
                                  GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT);
    if (!s->staging)
    {
        bench_fail("copy_into_busy_uniform: could not map the staging buffer");
        goto fail;
    }

    glGenBuffers(1, &s->ubo);
    glBindBuffer(GL_UNIFORM_BUFFER, s->ubo);
    glBufferStorage(GL_UNIFORM_BUFFER, CB_SIZE, NULL, GL_DYNAMIC_STORAGE_BIT);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    return s;

fail:
    free(s);
    return NULL;
}

static void cb_frame(void *st, int frame)
{
    CopyBusy *s = st;
    // two banks of slots, so a frame never writes a slot the one before may
    // still be copying from
    int bank = (frame & 1) * CB_COPIES;

    s->last_frame = frame;
    bench_bind_target(&s->t);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(s->prog);
    glBindVertexArray(s->g.vao);
    glBindBuffer(GL_COPY_READ_BUFFER, s->src);
    glBindBuffer(GL_UNIFORM_BUFFER, s->ubo);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, s->ubo);

    for (int i = 0; i < CB_COPIES; i++)
    {
        unsigned char c[4];
        float *slot = s->staging + (bank + i) * 4;

        cb_colour(frame, i, c);
        for (int k = 0; k < 4; k++)
            slot[k] = c[k] / 255.0f;
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_UNIFORM_BUFFER, (GLintptr)(bank + i) * 16, 0, 16);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, BENCH_TILE_OFFSET(i));
    }
}

static int cb_verify(void *st, char *msg, size_t n)
{
    CopyBusy *s = st;
    static const int tiles[] = { 0, CB_COPIES / 2, CB_COPIES - 1 };

    glFinish();
    for (int i = 0; i < 3; i++)
    {
        unsigned char c[4];

        cb_colour(s->last_frame, tiles[i], c);
        if (!check_px(&s->t, &s->g, tiles[i], c, 2, "copied colour", msg, n))
            return 0;
    }
    return 1;
}

static void cb_teardown(void *st)
{
    CopyBusy *s = st;

    glBindBuffer(GL_COPY_READ_BUFFER, s->src);
    glUnmapBuffer(GL_COPY_READ_BUFFER);
    glDeleteBuffers(1, &s->src);
    glDeleteBuffers(1, &s->ubo);
    glDeleteProgram(s->prog);
    bench_grid_free(&s->g);
    free(s);
}

const BenchScenario bench_copy_into_busy_uniform = {
    "copy_into_busy_uniform",
    "200 x (16 B glCopyBufferSubData from a persistent client-storage buffer into a 256 KB uniform buffer "
    "the last draw reads + a draw reading it): each copy renames, none waits",
    cb_setup, cb_frame, cb_verify, cb_teardown, NULL
};

/* =====================================================================
 * sprite_batch_ring: the base game's sprite batches. VAO 0 and a ring of
 * 128 VBO/IBO pairs; 360 batches a frame, each taking the next pair:
 * glBufferData(NULL, GL_STREAM_DRAW) on both, glMapBufferRange(WRITE |
 * INVALIDATE_RANGE | UNSYNCHRONIZED), fill one tile's quad, unmap,
 * re-point the attributes, glDrawRangeElements. The colour depends on the
 * frame, so a draw that reads stale storage shows the wrong one.
 * ===================================================================== */

#define SR_SLOTS 128
#define SR_VBO_BYTES 65536
#define SR_IBO_BYTES 5460
#define SR_COLS 20
#define SR_ROWS 18
#define SR_BATCHES (SR_COLS * SR_ROWS)

typedef struct {
    BenchTarget t;
    BenchGrid g;
    GLuint prog;
    GLuint vbo[SR_SLOTS], ibo[SR_SLOTS];
    int slot;
    int last_frame;
} SpriteRing;

static const char *FS_COL =
    "#version 460 core\n"
    "in vec2 v_uv;\n"
    "in vec4 v_col;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() { o = v_col; }\n";

static void sr_colour(int frame, int b, unsigned char out[4])
{
    out[0] = (unsigned char)(b * 37 + frame * 11);
    out[1] = (unsigned char)(b * 91 + frame * 5);
    out[2] = (unsigned char)(b * 13 + frame * 29);
    out[3] = 255;
}

static void *sr_setup(const void *param)
{
    SpriteRing *s = calloc(1, sizeof *s);

    (void)param;
    if (!bench_target(&s->t, 1920, 1200, 0)) goto fail;
    if (!bench_grid(&s->g, SR_COLS, SR_ROWS, 42, 0)) goto fail;
    if (!(s->prog = bench_program(BENCH_VS, FS_COL, "sprite_ring"))) goto fail;

    glGenBuffers(SR_SLOTS, s->vbo);
    glGenBuffers(SR_SLOTS, s->ibo);
    glBindVertexArray(0);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glEnableVertexAttribArray(2);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    return s;

fail:
    free(s);
    return NULL;
}

static void sr_frame(void *st, int frame)
{
    SpriteRing *s = st;

    s->last_frame = frame;
    bench_bind_target(&s->t);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(s->prog);
    glBindVertexArray(0);

    for (int b = 0; b < SR_BATCHES; b++)
    {
        GLuint vbo = s->vbo[s->slot], ibo = s->ibo[s->slot];
        BenchVertex *v;
        GLushort *ix;
        unsigned char c[4];

        s->slot = (s->slot + 1) % SR_SLOTS;
        sr_colour(frame, b, c);

        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, SR_VBO_BYTES, NULL, GL_STREAM_DRAW);
        v = glMapBufferRange(GL_ARRAY_BUFFER, 0, 4 * sizeof *v,
                             GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_RANGE_BIT | GL_MAP_UNSYNCHRONIZED_BIT);
        if (v)
        {
            memcpy(v, &s->g.verts[b * 4], 4 * sizeof *v);
            for (int i = 0; i < 4; i++)
                memcpy(v[i].c, c, 4);
        }
        glUnmapBuffer(GL_ARRAY_BUFFER);

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ibo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, SR_IBO_BYTES, NULL, GL_STREAM_DRAW);
        ix = glMapBufferRange(GL_ELEMENT_ARRAY_BUFFER, 0, 6 * sizeof *ix,
                              GL_MAP_WRITE_BIT | GL_MAP_INVALIDATE_RANGE_BIT | GL_MAP_UNSYNCHRONIZED_BIT);
        if (ix)
        {
            static const GLushort quad[6] = { 0, 1, 2, 0, 2, 3 };

            memcpy(ix, quad, sizeof quad);
        }
        glUnmapBuffer(GL_ELEMENT_ARRAY_BUFFER);

        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(BenchVertex), (const void *)offsetof(BenchVertex, x));
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(BenchVertex), (const void *)offsetof(BenchVertex, u));
        glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(BenchVertex), (const void *)offsetof(BenchVertex, c));
        glDrawRangeElements(GL_TRIANGLES, 0, 3, 6, GL_UNSIGNED_SHORT, NULL);
    }
}

static int sr_verify(void *st, char *msg, size_t n)
{
    SpriteRing *s = st;
    static const int tiles[] = { 0, 1, 127, 128, 200, SR_BATCHES - 1 };

    glFinish();
    for (int i = 0; i < 6; i++)
    {
        unsigned char e[4];

        sr_colour(s->last_frame, tiles[i], e);
        if (!check_px(&s->t, &s->g, tiles[i], e, 1, "sprite batch", msg, n))
            return 0;
    }
    return 1;
}

static void sr_teardown(void *st)
{
    SpriteRing *s = st;

    bench_grid_free(&s->g);
    free(s);
}

const BenchScenario bench_sprite_batch_ring = {
    "sprite_batch_ring",
    "360 x (next of 128 VBO/IBO pairs: glBufferData(NULL) + map unsynchronized + fill + unmap each, glDrawRangeElements)",
    sr_setup, sr_frame, sr_verify, sr_teardown, NULL, .needs_compat = 1
};

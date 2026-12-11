/*
 * Copyright (C) The MooGL Project
 *
 * bench.h
 * MGL
 *
 * Shared pieces of mgl_bench: the scenario interface and the helpers the
 * scenarios build their objects with. Every scenario runs in a fresh
 * compatibility-profile context with a headless renderer, so GL objects need
 * no cleanup; teardown only frees CPU memory.
 */

#ifndef mgl_bench_h
#define mgl_bench_h

#include <stddef.h>
#include <stdint.h>

#include "harness.h"
#include "legacy_gl.h"

typedef struct BenchScenario {
    const char *name;
    const char *desc;
    // Untimed. Returns the scenario's state, or NULL after bench_fail().
    void *(*setup)(const void *param);
    // One game-like frame: every GL call of it, not including the glFlush
    // and glFinish the driver loop adds. frame counts from 0 across warm-up
    // and timed frames, so content can change from frame to frame.
    void (*frame)(void *st, int frame);
    // After the timed loop: 1 when the target holds what the last frame
    // should have drawn, else 0 with the reason in msg.
    int (*verify)(void *st, char *msg, size_t msg_size);
    void (*teardown)(void *st);
    const void *param;
    // Set for a scenario that draws into a real window: setup makes the
    // window and its context, and present swaps it. Such a scenario opens a
    // window on the display, so it runs only when --filter names it.
    void (*present)(void *st);
    // The headless window's size in pixels; 0 for the default 1024x768.
    int width, height;
    // 1 when the frame uses compatibility-profile features (client arrays,
    // VAO 0, fixed function): a core-only library (make MGL_NO_COMPAT=1)
    // skips it
    int needs_compat;
} BenchScenario;

// Records why setup failed; mgl_bench prints it.
void bench_fail(const char *fmt, ...);
const char *bench_fail_message(void);

// Fixed-seed xorshift, so every run builds the same content.
uint32_t bench_rand(uint32_t *state);
float    bench_randf(uint32_t *state);            // [0, 1)
int      bench_randi(uint32_t *state, int n);     // [0, n)

// Programs; 0 after bench_fail() with the compile/link log.
GLuint bench_program(const char *vs, const char *fs, const char *what);
GLuint bench_compute(const char *cs, const char *what);

// A colour texture plus an optional depth texture, as the game's FBOs are.
typedef struct {
    GLuint fbo, color, depth;
    int w, h;
} BenchTarget;

int  bench_target(BenchTarget *t, int w, int h, int with_depth);
void bench_bind_target(const BenchTarget *t);
void bench_read(const BenchTarget *t, int x, int y, unsigned char out[4]);

// Solid-colour RGBA8 textures; colour i is in rgba[i].
typedef struct {
    GLuint *tex;
    unsigned char (*rgba)[4];
    int n, size;
} BenchTexPool;

int  bench_tex_pool(BenchTexPool *p, int n, int size, uint32_t seed);
void bench_tex_pool_free(BenchTexPool *p);
GLuint bench_solid_texture(int size, const unsigned char rgba[4]);

// The game rebinds with glActiveTexture + glBindTexture and then calls
// glTexParameteri with values the texture already has. nparams of them
// (0-4: min filter, mag filter, wrap s, wrap t).
void bench_bind_tex(int unit, GLuint tex, int nparams);

// A grid of quads covering NDC, one tile per draw, with a colour per tile.
// Vertex layout: location 0 vec2 pos, 1 vec2 uv, 2 vec4 colour (ubyte norm).
typedef struct {
    float x, y, u, v;
    unsigned char c[4];
} BenchVertex;

typedef struct {
    GLuint vao, vbo, ibo;
    int cols, rows, tiles;
    BenchVertex *verts;          // 4 per tile
    GLushort *idx;               // 6 per tile: 4k + {0,1,2, 0,2,3}
    unsigned char (*rgba)[4];    // per tile
} BenchGrid;

// alpha_low_every: every nth tile (by rng) gets alpha 64 instead of 255; 0 = none.
int  bench_grid(BenchGrid *g, int cols, int rows, uint32_t seed, int alpha_low_every);
void bench_grid_free(BenchGrid *g);
void bench_tile_centre(const BenchGrid *g, int tile, int w, int h, int *x, int *y);
void bench_tile_ndc(const BenchGrid *g, int tile, float *x0, float *y0, float *x1, float *y1);
#define BENCH_TILE_OFFSET(tile) ((const void *)(uintptr_t)((size_t)(tile) * 6 * sizeof(GLushort)))

// |a-b| <= tol on all four channels
int bench_near(const unsigned char a[4], const unsigned char b[4], int tol);
unsigned char bench_mul8(unsigned char a, unsigned char b);   // a*b/255 rounded

// Common shaders.
extern const char *BENCH_VS;          // pos/uv/col passthrough
extern const char *BENCH_FS_TEX_COL;  // texture(t0, uv) * col

#endif

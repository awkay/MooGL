/*
 * Copyright (C) The MooGL Project
 *
 * mgl_bench.c
 * MGL
 *
 * Headless frame benchmark for MooGL. Each scenario gets a fresh
 * compatibility-profile context with a headless renderer (no window, no
 * present, no vsync), an untimed setup, warm-up frames, then timed frames.
 *
 * Per timed frame:
 *   cpu_ms        wall time from the frame's first GL call until glFlush returns
 *   thread_cpu_ms the same span in CLOCK_THREAD_CPUTIME_ID (work, not waiting)
 *   instr_k       thousands of instructions this thread retired in that span
 *                 (cycles_k: its cycles), from thread_selfcounts. Exact from
 *                 run to run, and blind to clock speed and timing noise, but
 *                 only for the first scenario a process runs: later ones
 *                 inherit state (cache and table fill) that moves the count by
 *                 tens of instructions per draw, so they leave it out.
 *                 --isolate runs every scenario in a process of its own.
 *   frame_ms      wall time from the first GL call until a glFinish after the
 *                 flush returns, so GPU-side cost shows up
 *   gpu_ms        GPU time of the frame: the change of MGL_STAT_GPU_UNION_NS
 *                 from the glFinish before the frame to the one after it, the
 *                 time the GPU spent on the command buffers the frame
 *                 committed, overlaps counted once
 *   stat_*        delta of every MGL_STAT_* counter over the cpu_ms span (the
 *                 glFinish that ends frame_ms is not counted, so gpu_waits is
 *                 only the waits the frame's own calls caused); the GPU
 *                 time counter (stat_gpu_union_ns) is taken over the gpu_ms
 *                 span instead
 *
 * Usage: mgl_bench [--list] [--filter a,b] [--isolate] [--frames N] [--warmup N]
 *                  [--seconds S] [--save FILE] [--compare FILE]
 */

#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/qos.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
#include <spawn.h>
#include <sys/wait.h>
#include <mach-o/dyld.h>

#include "bench.h"
#include "MGLContext.h"

extern void *CppCreateMGLRendererHeadless(void *glm_ctx);
extern void *CppCreateMGLRendererHeadlessSize(void *glm_ctx, int width, int height);

/* ---------- the scenarios ---------- */

extern const BenchScenario bench_draws_texture_switch;
extern const BenchScenario bench_draws_same_state;
extern const BenchScenario bench_draws_texture_switch_long;
extern const BenchScenario bench_draws_same_state_long;
extern const BenchScenario bench_draws_uniforms;
extern const BenchScenario bench_draws_uniform_table;
extern const BenchScenario bench_draws_image_units;
extern const BenchScenario bench_draws_geometry;
extern const BenchScenario bench_draws_geometry_images;
extern const BenchScenario bench_multidraw_elements_300;
extern const BenchScenario bench_multidraw_multi_elements_300;
extern const BenchScenario bench_multidraw_elements_indirect_300;
extern const BenchScenario bench_multidraw_arrays_300;
extern const BenchScenario bench_multidraw_multi_arrays_300;
extern const BenchScenario bench_multidraw_arrays_indirect_300;
extern const BenchScenario bench_multidraw_elements_3000;
extern const BenchScenario bench_multidraw_multi_elements_3000;
extern const BenchScenario bench_multidraw_elements_indirect_3000;
extern const BenchScenario bench_multidraw_arrays_3000;
extern const BenchScenario bench_multidraw_multi_arrays_3000;
extern const BenchScenario bench_multidraw_arrays_indirect_3000;
extern const BenchScenario bench_tex_wrap_rotate_steady;
extern const BenchScenario bench_tex_wrap_rotate_toggle;
extern const BenchScenario bench_vao_switch_same_program;
extern const BenchScenario bench_program_switch_30;
extern const BenchScenario bench_program_switch_every;
extern const BenchScenario bench_alpha_toggle_one_program;
extern const BenchScenario bench_alpha_toggle_10_programs;
extern const BenchScenario bench_alpha_toggle_40_programs;
extern const BenchScenario bench_alpha_toggle_8_states;
extern const BenchScenario bench_layouts_cycling_6;
extern const BenchScenario bench_layouts_cycling_6_alpha;
extern const BenchScenario bench_program_relink_every_frame;
extern const BenchScenario bench_draws_geometry_shader;
extern const BenchScenario bench_draws_tessellation;
extern const BenchScenario bench_draws_transform_feedback;
extern const BenchScenario bench_draws_alpha_toggle;
extern const BenchScenario bench_draws_alpha_steady;
extern const BenchScenario bench_pass_switch;
extern const BenchScenario bench_pass_restart_flush;
extern const BenchScenario bench_client_arrays_alpha_test;
extern const BenchScenario bench_client_arrays_range_elements;
extern const BenchScenario bench_client_arrays_alpha_toggle;
extern const BenchScenario bench_multi_draw_indirect;
extern const BenchScenario bench_multi_draw_indirect_rewrite;
extern const BenchScenario bench_stream_buffer_64;
extern const BenchScenario bench_stream_buffer_4k;
extern const BenchScenario bench_stream_buffer_unaligned;
extern const BenchScenario bench_stream_buffer_nowrite;
extern const BenchScenario bench_stream_submit;
extern const BenchScenario bench_stream_submit_wrap;
extern const BenchScenario bench_pbo_readback_fence;
extern const BenchScenario bench_tex_sub_image;
extern const BenchScenario bench_copy_into_busy_uniform;
extern const BenchScenario bench_sprite_batch_ring;
extern const BenchScenario bench_redundant_state;
extern const BenchScenario bench_uniform_location_lookup;
extern const BenchScenario bench_clear_mid_pass;
extern const BenchScenario bench_post_chain_depth_attached;
extern const BenchScenario bench_post_chain_no_depth;
extern const BenchScenario bench_invalidate_depth_then_switch;
extern const BenchScenario bench_game_frame;
extern const BenchScenario bench_game_frame_ranged;
extern const BenchScenario bench_gpu_fill_2560_x1;
extern const BenchScenario bench_gpu_fill_2560_x4;
extern const BenchScenario bench_gpu_fill_2560_x16;
extern const BenchScenario bench_gpu_fill_2560_x64;
extern const BenchScenario bench_gpu_image_compute_2560;
extern const BenchScenario bench_gpu_image_fragment_2560;
extern const BenchScenario bench_viewpoint_like_2560;
extern const BenchScenario bench_gbuffer_reentry;
extern const BenchScenario bench_gbuffer_reentry_once;
extern const BenchScenario bench_gbuffer_reentry_hoisted;
extern const BenchScenario bench_gbuffer_reentry_60;
extern const BenchScenario bench_gbuffer_reentry_once_60;
extern const BenchScenario bench_gbuffer_reentry_hoisted_60;
extern const BenchScenario bench_gbuffer_commits_2;
extern const BenchScenario bench_gbuffer_commits_3;
extern const BenchScenario bench_gbuffer_commits_6;
extern const BenchScenario bench_gbuffer_reentry_warm;
extern const BenchScenario bench_gbuffer_reentry_once_warm;
extern const BenchScenario bench_gbuffer_reentry_hoisted_warm;
extern const BenchScenario bench_fill_overdraw_2560;
extern const BenchScenario bench_fill_overdraw_2560_front_to_back;
extern const BenchScenario bench_alu_heavy_2560;
extern const BenchScenario bench_present_vsync;
extern const BenchScenario bench_upscale_fill_s100;
extern const BenchScenario bench_upscale_fill_s075;
extern const BenchScenario bench_upscale_fill_s067;
extern const BenchScenario bench_upscale_fill_s050;
extern const BenchScenario bench_upscale_present_s100;
extern const BenchScenario bench_upscale_present_s050;
extern const BenchScenario bench_upscale_present_lin050;
extern const BenchScenario bench_swap_full_redraw;
extern const BenchScenario bench_swap_full_redraw_undefined;
extern const BenchScenario bench_swap_full_redraw_clear;
extern const BenchScenario bench_swap_full_redraw_invalidate;
extern const BenchScenario bench_swap_full_redraw_blit;

static const BenchScenario *const kScenarios[] = {
    &bench_draws_texture_switch,
    &bench_draws_same_state,
    &bench_draws_texture_switch_long,
    &bench_draws_same_state_long,
    &bench_draws_uniforms,
    &bench_draws_uniform_table,
    &bench_draws_image_units,
    &bench_draws_geometry,
    &bench_draws_geometry_images,
    &bench_multidraw_elements_300,
    &bench_multidraw_multi_elements_300,
    &bench_multidraw_elements_indirect_300,
    &bench_multidraw_arrays_300,
    &bench_multidraw_multi_arrays_300,
    &bench_multidraw_arrays_indirect_300,
    &bench_multidraw_elements_3000,
    &bench_multidraw_multi_elements_3000,
    &bench_multidraw_elements_indirect_3000,
    &bench_multidraw_arrays_3000,
    &bench_multidraw_multi_arrays_3000,
    &bench_multidraw_arrays_indirect_3000,
    &bench_tex_wrap_rotate_steady,
    &bench_tex_wrap_rotate_toggle,
    &bench_vao_switch_same_program,
    &bench_program_switch_30,
    &bench_program_switch_every,
    &bench_alpha_toggle_one_program,
    &bench_alpha_toggle_10_programs,
    &bench_alpha_toggle_40_programs,
    &bench_alpha_toggle_8_states,
    &bench_layouts_cycling_6,
    &bench_layouts_cycling_6_alpha,
    &bench_program_relink_every_frame,
    &bench_draws_geometry_shader,
    &bench_draws_tessellation,
    &bench_draws_transform_feedback,
    &bench_draws_alpha_toggle,
    &bench_draws_alpha_steady,
    &bench_pass_switch,
    &bench_pass_restart_flush,
    &bench_client_arrays_alpha_test,
    &bench_client_arrays_range_elements,
    &bench_client_arrays_alpha_toggle,
    &bench_multi_draw_indirect,
    &bench_multi_draw_indirect_rewrite,
    &bench_stream_buffer_64,
    &bench_stream_buffer_4k,
    &bench_stream_buffer_unaligned,
    &bench_stream_buffer_nowrite,
    &bench_stream_submit,
    &bench_stream_submit_wrap,
    &bench_pbo_readback_fence,
    &bench_tex_sub_image,
    &bench_copy_into_busy_uniform,
    &bench_sprite_batch_ring,
    &bench_redundant_state,
    &bench_uniform_location_lookup,
    &bench_clear_mid_pass,
    &bench_post_chain_depth_attached,
    &bench_post_chain_no_depth,
    &bench_invalidate_depth_then_switch,
    &bench_game_frame,
    &bench_game_frame_ranged,
    &bench_gpu_fill_2560_x1,
    &bench_gpu_fill_2560_x4,
    &bench_gpu_fill_2560_x16,
    &bench_gpu_fill_2560_x64,
    &bench_swap_full_redraw,
    &bench_swap_full_redraw_undefined,
    &bench_swap_full_redraw_clear,
    &bench_swap_full_redraw_invalidate,
    &bench_swap_full_redraw_blit,
    &bench_gpu_image_compute_2560,
    &bench_gpu_image_fragment_2560,
    &bench_viewpoint_like_2560,
    &bench_gbuffer_reentry,
    &bench_gbuffer_reentry_once,
    &bench_gbuffer_reentry_hoisted,
    &bench_gbuffer_reentry_60,
    &bench_gbuffer_reentry_once_60,
    &bench_gbuffer_reentry_hoisted_60,
    &bench_gbuffer_commits_2,
    &bench_gbuffer_commits_3,
    &bench_gbuffer_commits_6,
    &bench_gbuffer_reentry_warm,
    &bench_gbuffer_reentry_once_warm,
    &bench_gbuffer_reentry_hoisted_warm,
    &bench_fill_overdraw_2560,
    &bench_fill_overdraw_2560_front_to_back,
    &bench_alu_heavy_2560,
    &bench_present_vsync,
    &bench_upscale_fill_s100,
    &bench_upscale_fill_s075,
    &bench_upscale_fill_s067,
    &bench_upscale_fill_s050,
    &bench_upscale_present_s100,
    &bench_upscale_present_s050,
    &bench_upscale_present_lin050,
    NULL
};

/* ---------- counters ---------- */

static const struct { GLenum id; const char *name; } kStats[] = {
    { MGL_STAT_PIPELINES_BUILT,    "pipelines_built" },
    { MGL_STAT_PIPELINE_LOOKUPS,   "pipeline_lookups" },
    { MGL_STAT_GPU_WAITS,          "gpu_waits" },
    { MGL_STAT_RENDER_PASSES,      "render_passes" },
    { MGL_STAT_BUFFER_REBINDS,     "buffer_rebinds" },
    { MGL_STAT_CPU_EXPANSIONS,     "cpu_expansions" },
    { MGL_STAT_PROGRAM_REBUILDS,   "program_rebuilds" },
    { MGL_STAT_ATTRIB_CONVERSIONS, "attrib_conversions" },
    { MGL_STAT_FRAMES_PRESENTED,   "frames_presented" },
    { MGL_STAT_SAMPLERS_BUILT,     "samplers_built" },
    { MGL_STAT_BUFFERS_MADE,       "buffers_made" },
    { MGL_STAT_STAGED_BUFFER_WRITES, "staged_buffer_writes" },
    { MGL_STAT_DIRECT_BUFFER_WRITES, "direct_buffer_writes" },
    { MGL_STAT_COMMITS,            "commits" },
    { MGL_STAT_CLEAR_PASSES,       "clear_passes" },
    { MGL_STAT_BUFFER_SETS,        "buffer_sets" },
    { MGL_STAT_BUFFER_OFFSET_SETS, "buffer_offset_sets" },
    { MGL_STAT_UNIFORM_REMAPS,     "uniform_remaps" },
    { MGL_STAT_UNIFORM_CHUNKS,     "uniform_chunks" },
    { MGL_STAT_TEXTURE_SETS,       "texture_sets" },
    { MGL_STAT_PIPELINE_REUSES,    "pipeline_reuses" },
    { MGL_STAT_ENCODER_STATE_SETS, "encoder_state_sets" },
    { MGL_STAT_BACK_BUFFER_RESTORES, "back_buffer_restores" },
    { MGL_STAT_DRAW_BUFFERS_MADE, "draw_buffers_made" },
    { MGL_STAT_TEXTURE_REFILLS, "texture_refills" },
    { MGL_STAT_RESTART_INDICES_SCANNED, "restart_indices_scanned" },
    { MGL_STAT_GS_INDEX_LISTS, "gs_index_lists" },
    { MGL_STAT_FRAMES_UPSCALED, "frames_upscaled" },
    { MGL_STAT_UPSCALERS_MADE, "upscalers_made" },
    { MGL_STAT_INVALIDATED_LOADS, "invalidated_loads" },
    { MGL_STAT_QUEUE_RESETS, "queue_resets" },
    { MGL_STAT_IGNORED_QUEUE_COMMITS, "ignored_queue_commits" },
    { MGL_STAT_ATOMIC_ORDERINGS, "atomic_orderings" },
    { MGL_STAT_FN_VARIANT_COMPILES, "fn_variant_compiles" },
    { MGL_STAT_FN_VARIANTS_LIVE, "fn_variants_live" },
    { MGL_STAT_IMAGE_BUFFER_STAND_INS, "image_buffer_stand_ins" },
    { MGL_STAT_COVERAGE_SWAPS, "coverage_swaps" },
    { MGL_STAT_FRAMES_IN_FLIGHT_MAX, "frames_in_flight_max" },
    { MGL_STAT_FRAME_LATENCY_WAITS, "frame_latency_waits" },
    { MGL_STAT_GPU_UNION_NS, "gpu_union_ns" },
};

// The last kStats entry is GPU time. Reading it waits for the GPU to
// finish the work committed so far, so read_stats leaves it alone and
// read_gpu reads it, only once a glFinish has drained the queue.
// The count comes from the table, so a counter added to it is always reported
// (a separate constant once fell four short, and clang dropped the rest).
#define NSTATS ((int) (sizeof kStats / sizeof kStats[0]))
#define GPU_STAT0 (NSTATS - 1)
#define GPU_UNION_STAT (NSTATS - 1)

static void read_stats(GLuint out[NSTATS])
{
    for (int i = 0; i < GPU_STAT0; i++)
    {
        out[i] = 0;
        MGLget(NULL, kStats[i].id, &out[i]);
    }
}

static int g_gpu_time = 1;
// whether the library has MGL_STAT_GPU_UNION_NS: -1 not asked yet. MGLget
// leaves the value alone for a stat it does not know, so the first read is
// preset to a value no early read can have. Without it gpu_ms is left out of
// the output, not written as 0, so --compare and ab.py show no fake change.
static int g_gpu_known = -1;
#define GPU_UNASKED 0xFFFFFFFFu

static void read_gpu(GLuint out[NSTATS])
{
    if (!g_gpu_time || g_gpu_known == 0)
    {
        memset(out + GPU_STAT0, 0, (NSTATS - GPU_STAT0) * sizeof *out);
        return;
    }
    for (int i = GPU_STAT0; i < NSTATS; i++)
    {
        out[i] = GPU_UNASKED;
        MGLget(NULL, kStats[i].id, &out[i]);
        if (g_gpu_known < 0)
            g_gpu_known = out[i] != GPU_UNASKED;
        if (!g_gpu_known)
            out[i] = 0;
    }
}

static int gpu_reported(void)
{
    return g_gpu_time && g_gpu_known == 1;
}

/* ---------- clocks ---------- */

static inline uint64_t wall_ns(void)   { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static inline uint64_t thread_ns(void) { return clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID); }

// This thread's retired instructions and cycles so far (libsystem_kernel,
// readable without privileges); zero where the kernel does not count them
extern int thread_selfcounts(int type, void *buf, size_t nbytes);

static inline void icount(uint64_t c[2])
{
    if (thread_selfcounts(1, c, 2 * sizeof *c) != 0)
        c[0] = c[1] = 0;
}

// scenarios this process has started: only the first one's instruction
// count is exact (see instr_k above)
static int g_started;

/* ---------- results ---------- */

typedef struct {
    const BenchScenario *sc;
    int ran;
    int ok;
    int skipped;                            // ok, but not run: why is in problem
    char problem[1024];
    int nframes;
    double cpu[3], thr[3], frame[3];        // p10, median, p90
    double ins[3], cyc[3];                  // thousands per frame
    int first;                              // the first scenario this process ran
    double gpu[3];                          // windowed: the mean in all three
    double stat_med[NSTATS];
    double swap[3], fps, drain;             // windowed scenarios only
} Result;

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;

    return (x > y) - (x < y);
}

// p10/median/p90 by nearest rank on a sorted copy
static void quantiles(const double *v, int n, double out[3])
{
    double *s = malloc((size_t)n * sizeof *s);

    memcpy(s, v, (size_t)n * sizeof *s);
    qsort(s, (size_t)n, sizeof *s, cmp_double);
    out[0] = s[(int)lround(0.10 * (n - 1))];
    out[1] = (n % 2) ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
    out[2] = s[(int)lround(0.90 * (n - 1))];
    free(s);
}

static void append_problem(Result *r, const char *fmt, ...) __attribute__((format(printf, 2, 3)));

static void append_problem(Result *r, const char *fmt, ...)
{
    size_t len = strlen(r->problem);
    va_list ap;

    if (len && len + 3 < sizeof r->problem)
    {
        strcat(r->problem, "; ");
        len += 2;
    }
    va_start(ap, fmt);
    vsnprintf(r->problem + len, sizeof r->problem - len, fmt, ap);
    va_end(ap);
}

// glGetError until clean; returns how many and the first
static int drain_errors(GLenum *first)
{
    GLenum e;
    int n = 0;

    *first = GL_NO_ERROR;
    while ((e = glGetError()) != GL_NO_ERROR && n < 64)
    {
        if (n == 0) *first = e;
        n++;
    }
    return n;
}

static void loud(const char *scenario, const char *what)
{
    fprintf(stderr, "\n!!!!!!!! %s: %s\n\n", scenario, what);
    fprintf(stdout, "!!!!!!!! %s: %s\n", scenario, what);
    fflush(stdout);
}

/* ---------- clock keeper ---------- */

// Short frames finish inside the glFinish wait of the frame before, so the
// core idles every frame and the clock it runs the next one at drifts from run
// to run. A thread spinning on another core of the same cluster holds the
// cluster's clock up while a scenario runs. On by default; --no-spin turns it off.
static volatile int g_spin_run = 0;
static pthread_t g_spin_thread;

static void *spin_main(void *arg)
{
    volatile uint64_t n = 0;

    (void)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    while (g_spin_run)
        n++;
    return NULL;
}

static void spin_start(void)
{
    g_spin_run = 1;
    pthread_create(&g_spin_thread, NULL, spin_main, NULL);
}

static void spin_stop(void)
{
    if (!g_spin_run)
        return;
    g_spin_run = 0;
    pthread_join(g_spin_thread, NULL);
}

/* ---------- running one scenario ---------- */

static int g_frames = 200, g_warmup = 30, g_spin = 1;
static double g_seconds = 0.0;

// A scenario with a window of its own: setup makes the window and its context,
// and every frame ends in a swap instead of glFlush + glFinish, so the GPU and
// the display pace it the way they pace a game. Per timed frame:
//   cpu_ms    the frame's GL calls, up to the swap
//   swap_ms   time spent in the swap call
//   frame_ms  swap return to swap return
// fps is frames over the timed seconds (--seconds, default 3) plus the glFinish
// after the last swap, and drain_ms that glFinish: work queued ahead of the GPU.
static void run_windowed(const BenchScenario *sc, Result *r)
{
    GLMContext was = MGLgetCurrentContext();
    void *st;
    GLenum err;
    int nerr, cap = 4096, n = 0, frame = 0;
    double *cpu, *thr, *ins, *cyc, *sw, *fr, *stv[NSTATS], seconds = g_seconds > 0 ? g_seconds : 3.0;
    uint64_t loop_start, prev, gpu_read, gpu_total = 0;
    GLuint g0[NSTATS], g1[NSTATS], gpu_last;

    memset(r, 0, sizeof *r);
    r->sc = sc;
    r->ran = 1;
    r->first = g_started++ == 0;

    st = sc->setup(sc->param);
    if (!st)
    {
        append_problem(r, "setup failed: %s", bench_fail_message());
        loud(sc->name, r->problem);
        MGLsetCurrentContext(was);
        return;
    }
    drain_errors(&err);

    for (int i = 0; i < g_warmup; i++, frame++)
    {
        sc->frame(st, frame);
        sc->present(st);
    }

    if ((nerr = drain_errors(&err)) != 0)
        append_problem(r, "GL error 0x%04x (%d total) during warm-up frames", err, nerr);

    cpu = malloc((size_t)cap * sizeof *cpu);
    thr = malloc((size_t)cap * sizeof *thr);
    ins = malloc((size_t)cap * sizeof *ins);
    cyc = malloc((size_t)cap * sizeof *cyc);
    sw = malloc((size_t)cap * sizeof *sw);
    fr = malloc((size_t)cap * sizeof *fr);
    for (int s = 0; s < NSTATS; s++)
        stv[s] = malloc((size_t)cap * sizeof *stv[s]);

    // Frames here end in a swap, not a glFinish, so GPU time is not split
    // into frames: the GPU time of the whole loop over the frames drawn. The
    // read waits for the warm-up frames' work, before the clock starts.
    read_gpu(g0);
    gpu_last = g0[GPU_UNION_STAT];
    loop_start = prev = gpu_read = wall_ns();

    while (n < cap && (double)(wall_ns() - loop_start) * 1e-9 < seconds)
    {
        GLuint s0[NSTATS] = { 0 }, s1[NSTATS] = { 0 };
        uint64_t w0, t0, w1, t1, w2, c0[2], c1[2];

        read_stats(s0);
        w0 = wall_ns();
        t0 = thread_ns();
        icount(c0);

        sc->frame(st, frame);

        icount(c1);
        w1 = wall_ns();
        sc->present(st);
        w2 = wall_ns();
        t1 = thread_ns();
        read_stats(s1);

        cpu[n] = (double)(w1 - w0) * 1e-6;
        thr[n] = (double)(t1 - t0) * 1e-6;
        ins[n] = (double)(c1[0] - c0[0]) * 1e-3;
        cyc[n] = (double)(c1[1] - c0[1]) * 1e-3;
        sw[n] = (double)(w2 - w1) * 1e-6;
        fr[n] = (double)(w2 - prev) * 1e-6;
        prev = w2;
        for (int s = 0; s < NSTATS; s++)
            stv[s][n] = (double)(s1[s] - s0[s]);

        // the GPU stat is 32 bits of ns and wraps after 4.29 s; a renderer's
        // union cannot grow faster than the wall clock, so a read every 2 s,
        // added up in 64 bits, never misses a wrap. The read waits for the
        // GPU; the next frame's interval starts after it.
        if (gpu_reported() && w2 - gpu_read > 2000000000ull)
        {
            GLuint gx[NSTATS];

            read_gpu(gx);
            gpu_total += (GLuint)(gx[GPU_UNION_STAT] - gpu_last);
            gpu_last = gx[GPU_UNION_STAT];
            prev = gpu_read = wall_ns();
        }

        n++;
        frame++;
    }
    // a GPU-bound window queues frames ahead of the screen; they count only
    // once the GPU has drawn them
    glFinish();
    r->drain = (double)(wall_ns() - prev) * 1e-6;
    r->fps = n / ((double)(wall_ns() - loop_start) * 1e-9);
    read_gpu(g1);

    if ((nerr = drain_errors(&err)) != 0)
        append_problem(r, "GL error 0x%04x (%d total) during the timed frames", err, nerr);

    {
        char msg[512] = "";

        if (!sc->verify(st, msg, sizeof msg))
            append_problem(r, "verification failed: %s", msg[0] ? msg : "(no detail)");
    }

    r->nframes = n;
    quantiles(cpu, n, r->cpu);
    quantiles(thr, n, r->thr);
    quantiles(ins, n, r->ins);
    quantiles(cyc, n, r->cyc);
    quantiles(sw, n, r->swap);
    quantiles(fr, n, r->frame);
    for (int s = 0; s < NSTATS; s++)
    {
        double q[3];

        quantiles(stv[s], n, q);
        r->stat_med[s] = q[1];
        free(stv[s]);
    }
    gpu_total += (GLuint)(g1[GPU_UNION_STAT] - gpu_last);
    for (int s = GPU_STAT0; s < NSTATS; s++)
        r->stat_med[s] = n ? (double)gpu_total / n : 0.0;
    r->gpu[0] = r->gpu[1] = r->gpu[2] = r->stat_med[GPU_UNION_STAT] * 1e-6;
    free(cpu);
    free(thr);
    free(ins);
    free(cyc);
    free(sw);
    free(fr);

    r->ok = r->problem[0] == 0;
    if (!r->ok)
        loud(sc->name, r->problem);

    if (sc->teardown)
        sc->teardown(st);

    MGLsetCurrentContext(was);
}

static void run_one(const BenchScenario *sc, Result *r)
{
    GLMContext ctx, was = MGLgetCurrentContext();
    void *st;
    GLenum err;
    int nerr, cap, n = 0, frame = 0;
    double *cpu, *thr, *ins, *cyc, *fr, *gp, *stv[NSTATS];
    uint64_t loop_start;

    if (sc->present)
    {
        run_windowed(sc, r);
        return;
    }

    memset(r, 0, sizeof *r);
    r->sc = sc;
    r->ran = 1;
    r->first = g_started++ == 0;

#ifdef MGL_NO_COMPAT_PROFILE
    // a core-only library makes no compatibility contexts
    if (sc->needs_compat)
    {
        r->ok = r->skipped = 1;
        append_problem(r, "skipped: needs a compatibility context");
        fprintf(stdout, "%s: %s\n", sc->name, r->problem);
        return;
    }
    ctx = createGLMContextProfile(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, GL_DEPTH_COMPONENT, GL_FLOAT,
                                  GL_STENCIL_INDEX8, GL_UNSIGNED_BYTE, NULL, GL_CONTEXT_CORE_PROFILE_BIT);
#else
    ctx = createGLMContextProfile(GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, GL_DEPTH_COMPONENT, GL_FLOAT,
                                  GL_STENCIL_INDEX8, GL_UNSIGNED_BYTE, NULL, GL_CONTEXT_COMPATIBILITY_PROFILE_BIT);
#endif
    if (!ctx)
    {
        append_problem(r, "could not create a context");
        loud(sc->name, r->problem);
        return;
    }

    MGLsetCurrentContext(ctx);
    if (!(sc->width ? CppCreateMGLRendererHeadlessSize(ctx, sc->width, sc->height)
                    : CppCreateMGLRendererHeadless(ctx)))
    {
        append_problem(r, "headless renderer failed");
        loud(sc->name, r->problem);
        MGLsetCurrentContext(was);
        destroyGLMContext(ctx);
        return;
    }

    drain_errors(&err);
    st = sc->setup(sc->param);
    if (!st)
    {
        append_problem(r, "setup failed: %s", bench_fail_message());
        loud(sc->name, r->problem);
        MGLsetCurrentContext(was);
        destroyGLMContext(ctx);
        return;
    }
    glFinish();

    if ((nerr = drain_errors(&err)) != 0)
        append_problem(r, "GL error 0x%04x (%d total) during setup", err, nerr);

    for (int i = 0; i < g_warmup; i++, frame++)
    {
        sc->frame(st, frame);
        glFlush();
        glFinish();
    }

    if ((nerr = drain_errors(&err)) != 0)
        append_problem(r, "GL error 0x%04x (%d total) during warm-up frames", err, nerr);

    cap = g_seconds > 0 ? 4096 : g_frames;
    cpu = malloc((size_t)cap * sizeof *cpu);
    thr = malloc((size_t)cap * sizeof *thr);
    ins = malloc((size_t)cap * sizeof *ins);
    cyc = malloc((size_t)cap * sizeof *cyc);
    fr = malloc((size_t)cap * sizeof *fr);
    gp = malloc((size_t)cap * sizeof *gp);
    for (int s = 0; s < NSTATS; s++)
        stv[s] = malloc((size_t)cap * sizeof *stv[s]);

    loop_start = wall_ns();

    for (;;)
    {
        GLuint s0[NSTATS] = { 0 }, s1[NSTATS] = { 0 };
        uint64_t w0, t0, w1, t1, w2, c0[2], c1[2];

        if (g_seconds > 0)
        {
            if ((double)(wall_ns() - loop_start) * 1e-9 >= g_seconds)
                break;
        }
        else if (n >= g_frames)
            break;

        if (n == cap)
        {
            cap *= 2;
            cpu = realloc(cpu, (size_t)cap * sizeof *cpu);
            thr = realloc(thr, (size_t)cap * sizeof *thr);
            ins = realloc(ins, (size_t)cap * sizeof *ins);
            cyc = realloc(cyc, (size_t)cap * sizeof *cyc);
            fr = realloc(fr, (size_t)cap * sizeof *fr);
            gp = realloc(gp, (size_t)cap * sizeof *gp);
            for (int s = 0; s < NSTATS; s++)
                stv[s] = realloc(stv[s], (size_t)cap * sizeof *stv[s]);
        }

        // the frame before ended in glFinish, so this read does not wait
        read_gpu(s0);
        read_stats(s0);
        w0 = wall_ns();
        t0 = thread_ns();
        icount(c0);

        sc->frame(st, frame);
        glFlush();

        icount(c1);
        t1 = thread_ns();
        w1 = wall_ns();
        read_stats(s1);

        glFinish();
        w2 = wall_ns();
        // after the clock: waits for the completed handlers of the frame's
        // last buffers, which can run just after glFinish returns
        read_gpu(s1);

        cpu[n] = (double)(w1 - w0) * 1e-6;
        thr[n] = (double)(t1 - t0) * 1e-6;
        ins[n] = (double)(c1[0] - c0[0]) * 1e-3;
        cyc[n] = (double)(c1[1] - c0[1]) * 1e-3;
        fr[n] = (double)(w2 - w0) * 1e-6;
        gp[n] = (double)(GLuint)(s1[GPU_UNION_STAT] - s0[GPU_UNION_STAT]) * 1e-6;
        for (int s = 0; s < NSTATS; s++)
            stv[s][n] = (double)(GLuint)(s1[s] - s0[s]);

        n++;
        frame++;
    }

    if ((nerr = drain_errors(&err)) != 0)
        append_problem(r, "GL error 0x%04x (%d total) during the timed frames", err, nerr);

    {
        char msg[512] = "";

        if (!sc->verify(st, msg, sizeof msg))
            append_problem(r, "verification failed: %s", msg[0] ? msg : "(no detail)");
    }

    if ((nerr = drain_errors(&err)) != 0)
        append_problem(r, "GL error 0x%04x (%d total) during verification readback", err, nerr);

    r->nframes = n;
    quantiles(cpu, n, r->cpu);
    quantiles(thr, n, r->thr);
    quantiles(ins, n, r->ins);
    quantiles(cyc, n, r->cyc);
    quantiles(fr, n, r->frame);
    quantiles(gp, n, r->gpu);
    for (int s = 0; s < NSTATS; s++)
    {
        double q[3];

        quantiles(stv[s], n, q);
        r->stat_med[s] = q[1];
        free(stv[s]);
    }
    free(cpu);
    free(thr);
    free(ins);
    free(cyc);
    free(fr);
    free(gp);

    r->ok = r->problem[0] == 0;
    if (!r->ok)
        loud(sc->name, r->problem);

    if (sc->teardown)
        sc->teardown(st);

    MGLsetCurrentContext(was);
    destroyGLMContext(ctx);
}

/* ---------- output ---------- */

typedef struct { char scenario[64]; char metric[64]; double value; } Metric;

typedef struct { Metric *m; int n, cap; } MetricList;

static void metric_add(MetricList *l, const char *sc, const char *metric, double v)
{
    if (l->n == l->cap)
    {
        l->cap = l->cap ? l->cap * 2 : 256;
        l->m = realloc(l->m, (size_t)l->cap * sizeof *l->m);
    }
    snprintf(l->m[l->n].scenario, sizeof l->m[l->n].scenario, "%s", sc);
    snprintf(l->m[l->n].metric, sizeof l->m[l->n].metric, "%s", metric);
    l->m[l->n].value = v;
    l->n++;
}

static const Metric *metric_find(const MetricList *l, const char *sc, const char *metric)
{
    for (int i = 0; i < l->n; i++)
        if (!strcmp(l->m[i].scenario, sc) && !strcmp(l->m[i].metric, metric))
            return &l->m[i];
    return NULL;
}

static void collect(const Result *res, int nres, MetricList *l)
{
    for (int i = 0; i < nres; i++)
    {
        const Result *r = &res[i];
        const char *nm = r->sc->name;

        if (!r->ran || r->skipped)
            continue;

        metric_add(l, nm, "ok", r->ok ? 1 : 0);
        if (r->nframes == 0)
            continue;

        metric_add(l, nm, "cpu_ms", r->cpu[1]);
        metric_add(l, nm, "cpu_ms_p10", r->cpu[0]);
        metric_add(l, nm, "cpu_ms_p90", r->cpu[2]);
        metric_add(l, nm, "thread_cpu_ms", r->thr[1]);
        metric_add(l, nm, "thread_cpu_ms_p10", r->thr[0]);
        metric_add(l, nm, "thread_cpu_ms_p90", r->thr[2]);
        // exact only for a process's first scenario; zero where not counted
        if (r->first && r->ins[1] > 0.0)
        {
            metric_add(l, nm, "instr_k", r->ins[1]);
            metric_add(l, nm, "instr_k_p10", r->ins[0]);
            metric_add(l, nm, "instr_k_p90", r->ins[2]);
            metric_add(l, nm, "cycles_k", r->cyc[1]);
        }
        metric_add(l, nm, "frame_ms", r->frame[1]);
        metric_add(l, nm, "frame_ms_p10", r->frame[0]);
        metric_add(l, nm, "frame_ms_p90", r->frame[2]);
        if (gpu_reported())
            metric_add(l, nm, "gpu_ms", r->gpu[1]);
        if (r->sc->present)
        {
            metric_add(l, nm, "fps", r->fps);
            metric_add(l, nm, "drain_ms", r->drain);
            metric_add(l, nm, "swap_ms", r->swap[1]);
            metric_add(l, nm, "swap_ms_p10", r->swap[0]);
            metric_add(l, nm, "swap_ms_p90", r->swap[2]);
        }
        else if (gpu_reported())
        {
            metric_add(l, nm, "gpu_ms_p10", r->gpu[0]);
            metric_add(l, nm, "gpu_ms_p90", r->gpu[2]);
        }

        for (int s = 0; s < NSTATS; s++)
            if (r->stat_med[s] != 0.0)
            {
                char name[64];

                snprintf(name, sizeof name, "stat_%s", kStats[s].name);
                metric_add(l, nm, name, r->stat_med[s]);
            }
    }
}

static void print_table(const Result *res, int nres)
{
    printf("\n%-34s %8s %17s %8s %8s %17s %8s %17s %6s %5s  %s\n",
           "scenario", "cpu_ms", "[p10 .. p90]", "thr_ms", "frame_ms", "[p10 .. p90]",
           "gpu_ms", "[p10 .. p90]", "passes", "waits", "status");

    for (int i = 0; i < nres; i++)
    {
        const Result *r = &res[i];
        char counters[512] = "";
        size_t len = 0;

        if (!r->ran)
            continue;

        if (r->skipped)
        {
            printf("%-34s %s\n", r->sc->name, r->problem);
            continue;
        }

        if (r->nframes == 0)
        {
            printf("%-34s %8s %17s %8s %8s %17s %8s %17s %6s %5s  FAILED\n", r->sc->name,
                   "-", "-", "-", "-", "-", "-", "-", "-", "-");
            continue;
        }

        if (gpu_reported())
            printf("%-34s %8.3f [%6.3f .. %6.3f] %8.3f %8.3f [%6.3f .. %6.3f] %8.3f [%6.3f .. %6.3f] %6.0f %5.0f  %s\n",
                   r->sc->name, r->cpu[1], r->cpu[0], r->cpu[2], r->thr[1],
                   r->frame[1], r->frame[0], r->frame[2],
                   r->gpu[1], r->gpu[0], r->gpu[2],
                   r->stat_med[3], r->stat_med[2], r->ok ? "ok" : "FAILED");
        else
            printf("%-34s %8.3f [%6.3f .. %6.3f] %8.3f %8.3f [%6.3f .. %6.3f] %8s %17s %6.0f %5.0f  %s\n",
                   r->sc->name, r->cpu[1], r->cpu[0], r->cpu[2], r->thr[1],
                   r->frame[1], r->frame[0], r->frame[2], "-", "-",
                   r->stat_med[3], r->stat_med[2], r->ok ? "ok" : "FAILED");

        for (int s = 0; s < NSTATS; s++)
        {
            if (s == 2 || s == 3 || s >= GPU_STAT0 || r->stat_med[s] == 0.0)
                continue;
            len += (size_t)snprintf(counters + len, sizeof counters - len, "%s%s=%.0f",
                                    len ? " " : "", kStats[s].name, r->stat_med[s]);
        }
        if (len)
            printf("%-34s   per-frame median: %s\n", "", counters);
        if (r->sc->present)
            printf("%-34s   drawn %.1f fps, swap blocked %.3f ms [%.3f .. %.3f], %.1f ms queued at the end\n", "",
                   r->fps, r->swap[1], r->swap[0], r->swap[2], r->drain);
    }
}

static void print_bench_lines(FILE *f, const MetricList *l)
{
    for (int i = 0; i < l->n; i++)
        fprintf(f, "BENCH %s %s %.6g\n", l->m[i].scenario, l->m[i].metric, l->m[i].value);
}

static int load_metrics(const char *path, MetricList *l)
{
    FILE *f = fopen(path, "r");
    char line[512];

    if (!f)
        return 0;

    while (fgets(line, sizeof line, f))
    {
        char sc[64], metric[64];
        double v;

        if (sscanf(line, "BENCH %63s %63s %lf", sc, metric, &v) == 3)
            metric_add(l, sc, metric, v);
    }
    fclose(f);
    return 1;
}

static void print_compare(const MetricList *now, const MetricList *old, const char *path)
{
    printf("\ncompared with %s (change = new vs old; negative is faster/fewer)\n", path);
    printf("%-34s %-26s %12s %12s %9s\n", "scenario", "metric", "old", "new", "change");

    for (int i = 0; i < now->n; i++)
    {
        const Metric *m = &now->m[i];
        const Metric *o = metric_find(old, m->scenario, m->metric);

        if (!o)
            printf("%-34s %-26s %12s %12.4f %9s\n", m->scenario, m->metric, "-", m->value, "new");
        else if (o->value == 0.0)
            printf("%-34s %-26s %12.4f %12.4f %9s\n", m->scenario, m->metric, o->value, m->value,
                   m->value == 0.0 ? "+0.0%" : "inf");
        else
            printf("%-34s %-26s %12.4f %12.4f %+8.1f%%\n", m->scenario, m->metric, o->value, m->value,
                   100.0 * (m->value - o->value) / o->value);
    }

    // counters that went to zero, for scenarios that ran this time
    for (int i = 0; i < old->n; i++)
    {
        const Metric *o = &old->m[i];

        if (strncmp(o->metric, "stat_", 5) || metric_find(now, o->scenario, o->metric))
            continue;
        // the GPU stats are missing, not zero, in a run without GPU time
        // (--no-gpu-time, or a library without the stat); gpu_ms says so
        {
            int gpu = 0;

            for (int s = GPU_STAT0; s < NSTATS; s++)
                gpu |= !strcmp(o->metric + 5, kStats[s].name);
            if (gpu)
                continue;
        }
        if (metric_find(now, o->scenario, "cpu_ms"))
            printf("%-34s %-26s %12.4f %12.4f %+8.1f%%\n", o->scenario, o->metric, o->value, 0.0, -100.0);
    }
}

/* ---------- main ---------- */

static int matches(const char *name, const char *filter)
{
    char buf[512];
    char *tok, *save = NULL;

    if (!filter || !*filter)
        return 1;

    snprintf(buf, sizeof buf, "%s", filter);
    for (tok = strtok_r(buf, ",", &save); tok; tok = strtok_r(NULL, ",", &save))
        if (strstr(name, tok))
            return 1;
    return 0;
}

// --isolate: run sc in a child process of this binary (--only), with the
// options that shape a run passed on, and add its BENCH lines to l. Returns
// 0 when it ran and passed, 1 when it failed or did not finish.
static int run_isolated(const BenchScenario *sc, char **pass, int npass, MetricList *l)
{
    char self[4096], tmp[1024];
    uint32_t size = sizeof self;
    const char *dir = getenv("TMPDIR");
    char *args[64];
    int na = 0, fd, status = 0;
    pid_t pid;
    MetricList one = { 0 };
    extern char **environ;

    if (_NSGetExecutablePath(self, &size) != 0 || npass > 50)
        return 1;
    snprintf(tmp, sizeof tmp, "%s/mgl_bench.XXXXXX", dir && *dir ? dir : "/tmp");
    if ((fd = mkstemp(tmp)) < 0)
    {
        fprintf(stderr, "--isolate: cannot make a temporary file\n");
        return 1;
    }
    close(fd);

    args[na++] = self;
    args[na++] = "--only";
    args[na++] = (char *)sc->name;
    args[na++] = "--save";
    args[na++] = tmp;
    for (int i = 0; i < npass; i++)
        args[na++] = pass[i];
    args[na] = NULL;

    // the child's table and BENCH lines go to stderr: stdout carries only the
    // gathered BENCH lines, once
    posix_spawn_file_actions_t fa;

    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, 2, 1);
    fflush(stdout);
    fflush(stderr);
    if (posix_spawn(&pid, self, &fa, NULL, args, environ) != 0 || waitpid(pid, &status, 0) != pid)
        status = -1;
    posix_spawn_file_actions_destroy(&fa);

    if (!load_metrics(tmp, &one) || !metric_find(&one, sc->name, "ok"))
    {
        char how[64];

        if (status == -1)
            snprintf(how, sizeof how, "it could not be started");
        else if (WIFSIGNALED(status))
            snprintf(how, sizeof how, "killed by signal %d", WTERMSIG(status));
        else
            snprintf(how, sizeof how, "exit status %d", WEXITSTATUS(status));
        fprintf(stderr, "--isolate: %s left no results (%s)\n", sc->name, how);
        metric_add(l, sc->name, "ok", 0);
        status = -1;
    }
    else
        for (int i = 0; i < one.n; i++)
            metric_add(l, one.m[i].scenario, one.m[i].metric, one.m[i].value);
    free(one.m);
    unlink(tmp);
    return !(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

static void usage(void)
{
    printf("usage: mgl_bench [options]\n"
           "  --list             list scenarios and exit\n"
           "  --filter a[,b...]  run scenarios whose name contains any substring\n"
           "  --only NAME        run the scenario of exactly this name\n"
           "  --isolate          run each scenario in a process of its own (exact instr_k for every one)\n"
           "  --frames N         timed frames per scenario (default 200)\n"
           "  --warmup N         untimed warm-up frames (default 30)\n"
           "  --seconds S        time frames for S seconds instead of a count (for sampling)\n"
           "  --no-spin          do not run the clock-keeping spinner thread\n"
           "  --no-gpu-time      do not read GPU time (gpu_ms is then left out): reading it waits for\n"
           "                     the GPU's completion handlers between frames\n"
           "  --save FILE        write the BENCH lines to FILE\n"
           "  --compare FILE     print each metric's change against a saved run\n");
}

int main(int argc, char **argv)
{
    const char *filter = NULL, *only = NULL, *save = NULL, *compare = NULL;
    int list = 0, isolate = 0, count = 0, nres = 0, failed = 0, npass = 0;
    char *pass[16];
    Result *res;
    MetricList now = { 0 };

    for (int i = 1; i < argc; i++)
    {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;

        if (npass > (int)(sizeof pass / sizeof pass[0]) - 2)
        {
            fprintf(stderr, "too many options\n");
            return 2;
        }
        if (!strcmp(a, "--list")) list = 1;
        else if (!strcmp(a, "--filter") && v) { filter = v; i++; }
        else if (!strcmp(a, "--only") && v) { only = v; i++; }
        else if (!strcmp(a, "--isolate")) isolate = 1;
        // these shape a run, so --isolate passes them on
        else if ((!strcmp(a, "--frames") || !strcmp(a, "--warmup") || !strcmp(a, "--seconds")) && v)
        {
            if (!strcmp(a, "--frames")) g_frames = atoi(v);
            else if (!strcmp(a, "--warmup")) g_warmup = atoi(v);
            else g_seconds = atof(v);
            pass[npass++] = argv[i];
            pass[npass++] = argv[++i];
        }
        else if (!strcmp(a, "--no-spin")) { g_spin = 0; pass[npass++] = argv[i]; }
        else if (!strcmp(a, "--no-gpu-time")) { g_gpu_time = 0; pass[npass++] = argv[i]; }
        else if (!strcmp(a, "--save") && v) { save = v; i++; }
        else if (!strcmp(a, "--compare") && v) { compare = v; i++; }
        else if (!strcmp(a, "--help") || !strcmp(a, "-h")) { usage(); return 0; }
        else { fprintf(stderr, "unknown or incomplete option: %s\n", a); usage(); return 2; }
    }

    if (g_frames < 1) g_frames = 1;
    if (g_warmup < 0) g_warmup = 0;

    if (list)
    {
        for (int i = 0; kScenarios[i]; i++)
            printf("%-34s %s\n", kScenarios[i]->name, kScenarios[i]->desc);
        return 0;
    }

    // scenarios raise no errors on purpose; keep MooGL's logging out of the timing
    if (!getenv("MGL_LOG_LEVEL"))
        setenv("MGL_LOG_LEVEL", "0", 1);

    // the render thread of a game is interactive work; keep the scheduler from
    // putting this one on efficiency cores or letting it drift between them
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

    {
        char model[128] = "?", os[64] = "?";
        size_t len = sizeof model;

        sysctlbyname("hw.model", model, &len, NULL, 0);
        len = sizeof os;
        sysctlbyname("kern.osproductversion", os, &len, NULL, 0);
        printf("mgl_bench pid %d  machine %s  macOS %s  frames %d  warmup %d  spinner %s%s\n",
               (int)getpid(), model, os, g_frames, g_warmup,
               !g_spin ? "off" : isolate ? "in each child" : "on",
               g_seconds > 0 ? "  (timed by --seconds)" : "");
        fflush(stdout);
    }

    // under --isolate each child keeps the clock up for itself
    if (g_spin && !isolate)
        spin_start();

    for (int i = 0; kScenarios[i]; i++)
        count++;
    res = calloc((size_t)count, sizeof *res);

    for (int i = 0; kScenarios[i]; i++)
    {
        const char *name = kScenarios[i]->name;

        if (only ? strcmp(name, only) != 0 : !matches(name, filter))
            continue;

        // a window on the display only when asked for by name
        if (kScenarios[i]->present && !only && (!filter || !strstr(filter, name)))
            continue;

        fprintf(stderr, "running %s ...\n", name);
        if (isolate)
        {
            failed += run_isolated(kScenarios[i], pass, npass, &now);
            nres++;
            continue;
        }
        run_one(kScenarios[i], &res[nres]);
        if (!res[nres].ok)
            failed++;
        nres++;
    }

    spin_stop();

    if (nres == 0)
    {
        fprintf(stderr, "no scenario matches %s\n", only ? only : filter ? filter : "");
        return 2;
    }

    // under --isolate each child printed its own table
    if (!isolate)
    {
        int later = 0;

        print_table(res, nres);
        collect(res, nres, &now);
        for (int i = 0; i < nres; i++)
            later += res[i].ran && res[i].nframes && !res[i].first;
        if (later)
            printf("\ninstr_k and cycles_k left out for the %d scenario(s) after the first: their counts depend on\n"
                   "the scenarios before them in this process. --isolate runs each in a process of its own.\n",
                   later);
    }
    printf("\n");
    print_bench_lines(stdout, &now);

    if (save)
    {
        FILE *f = fopen(save, "w");

        if (!f)
            fprintf(stderr, "cannot write %s\n", save);
        else
        {
            fprintf(f, "# mgl_bench frames %d warmup %d\n", g_frames, g_warmup);
            print_bench_lines(f, &now);
            fclose(f);
            printf("\nsaved %s\n", save);
        }
    }

    if (compare)
    {
        MetricList old = { 0 };

        if (!load_metrics(compare, &old))
            fprintf(stderr, "cannot read %s\n", compare);
        else
            print_compare(&now, &old, compare);
    }

    if (failed)
        printf("\n%d scenario(s) FAILED: their numbers do not measure what they claim\n", failed);

    return failed ? 1 : 0;
}

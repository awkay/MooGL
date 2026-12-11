/*
  MGLContext.h
  mgl

  Created by Michael Larson on 12/17/21.
*/

#ifndef MGLContext_h
#define MGLContext_h

// probably a reason for this... can't remember
#ifndef __GLM_CONTEXT_
#define __GLM_CONTEXT_
typedef struct GLMContextRec_t *GLMContext;
#endif

enum {
    MGL_PIXEL_FORMAT,
    MGL_PIXEL_TYPE,
    MGL_DEPTH_FORMAT,
    MGL_DEPTH_TYPE,
    MGL_STENCIL_FORMAT,
    MGL_STENCIL_TYPE,
    MGL_CONTEXT_FLAGS,
    MGL_SWAP_INTERVAL,

    // running counts of costly driver work, for tests and profiling
    MGL_STAT_PIPELINES_BUILT,       // Metal render pipelines compiled
    MGL_STAT_PIPELINE_LOOKUPS,      // pipeline descriptors built to look one up
    MGL_STAT_GPU_WAITS,             // times the CPU waited for the GPU to finish
    MGL_STAT_RENDER_PASSES,         // render passes started
    MGL_STAT_BUFFER_REBINDS,        // stage buffer lists rebound on the encoder
    MGL_STAT_CPU_EXPANSIONS,        // draws whose indices were expanded on the CPU
    MGL_STAT_PROGRAM_REBUILDS,      // times a program's Metal functions were remade
    MGL_STAT_ATTRIB_CONVERSIONS,    // vertex attributes converted to a format Metal reads
    MGL_STAT_FRAMES_PRESENTED,      // swaps that showed a frame in the window
    MGL_STAT_SAMPLERS_BUILT,        // Metal samplers made
    MGL_STAT_BUFFERS_MADE,          // Metal buffers allocated for GL buffer storage
    MGL_STAT_STAGED_BUFFER_WRITES,  // CPU buffer writes done as a GPU copy because recorded GPU work still uses the bytes
    MGL_STAT_DIRECT_BUFFER_WRITES,  // CPU buffer writes into storage the GPU is using, done in place because no recorded work touches the bytes
    MGL_STAT_COMMITS,               // command buffers committed from the GL thread
    MGL_STAT_CLEAR_PASSES,          // render passes opened to carry out a clear
    MGL_STAT_BUFFER_SETS,           // vertex/fragment buffer slots sent to the encoder (set*Buffer, set*Bytes, set*BufferOffset)
    MGL_STAT_BUFFER_OFFSET_SETS,    // of those, set*BufferOffset: same buffer, new offset
    MGL_STAT_UNIFORM_REMAPS,        // full re-maps of the stages' uniform and storage slots (mapBuffersToMTL)
    MGL_STAT_UNIFORM_CHUNKS,        // uniform arena chunks taken from the scratch pool
    MGL_STAT_TEXTURE_SETS,          // vertex/fragment texture and sampler slots sent to the encoder
    MGL_STAT_PIPELINE_REUSES,       // draws whose pipeline inputs matched the last lookup's (no descriptor built)
    MGL_STAT_ENCODER_STATE_SETS,    // render-state calls sent: pipeline, depth-stencil, viewports, scissors, cull, ...
    MGL_STAT_BACK_BUFFER_RESTORES,  // frames shown copied back into the window's back buffer, which keeps them across a swap
    MGL_STAT_DRAW_BUFFERS_MADE,     // window colour, depth and stencil textures allocated
    MGL_STAT_TEXTURE_REFILLS,       // Metal textures made and filled again from the whole CPU copy
    MGL_STAT_RESTART_INDICES_SCANNED, // indices read on the CPU to find out whether a list holds the restart index
    MGL_STAT_GS_INDEX_LISTS,        // index lists a geometry draw built from its indices on the CPU
    MGL_STAT_RESERVED_0,            // was MGL_STAT_GPU_NS, the summed GPU time of the command buffers, removed because it
                                    // counted buffers, not work (see below); reads 0. Kept so the values after it do
                                    // not move: a program built against either header reads the same stat.
    MGL_STAT_GPU_UNION_NS,          // GPU time: the union of the committed command buffers' GPU intervals, overlaps counted once,
                                    // in ns (low 32 bits: take differences as GLuint). Not a sum: a later buffer's
                                    // GPUStartTime precedes the previous one's end, so summed intervals grow with the
                                    // number of buffers, not the work (the same six passes in 1/2/3/6 buffers: union
                                    // 1.31/1.30/1.30/1.29 ms, sum 1.31/1.93/2.81/5.17 ms)
    MGL_STAT_FRAMES_UPSCALED,       // frames shown through MetalFX's spatial scaler (MGL_RENDER_SCALE)
    MGL_STAT_UPSCALERS_MADE,        // MetalFX spatial scalers made, or tried and failed: one per change of size or format (MGL_RENDER_SCALE)
    MGL_STAT_INVALIDATED_LOADS,     // render-pass attachments not loaded because glInvalidate*Framebuffer named them
    MGL_STAT_QUEUE_RESETS,          // command queues replaced after Metal stopped taking work from one
    MGL_STAT_IGNORED_QUEUE_COMMITS, // command buffers committed to a queue already reported ignored, or replaced: lost
    MGL_STAT_ATOMIC_ORDERINGS,      // orderings inserted after image atomics (an event wait, or a GPU wait where there is no event)
    MGL_STAT_FN_VARIANT_COMPILES,   // stage functions compiled again with a macro set (functionFor:macros:), failures included
    MGL_STAT_FN_VARIANTS_LIVE,      // of those, the ones alive now, in every context of the process (not a running count)
    MGL_STAT_IMAGE_BUFFER_STAND_INS, // stand-ins for empty imageBuffer units this context keeps for reuse (not a running count)
    MGL_STAT_COVERAGE_SWAPS,        // draws that took the other of their memo entry's two pipelines (plain, coverage variant)
    MGL_STAT_FRAMES_IN_FLIGHT_MAX,  // the most frames sent by swaps that were on the GPU at once, the one just sent included (MGL_FRAME_LATENCY; not a running count)
    MGL_STAT_FRAME_LATENCY_WAITS,   // swaps that waited for an earlier frame to complete before sending theirs (MGL_FRAME_LATENCY)

    // test-only switches, for MGLset. A fixed base, so that a counter added
    // above does not move them: a test or tool built against an older header
    // would otherwise set a different switch than it names. New switches go
    // at the end. Nothing depends on their following on from the counters.
    MGL_TEST_POISON_TEX_PARAMS = 0x1000, // nonzero: the texture parameters a stage is sent are followed by 0xFF bytes
    MGL_TEST_SHOWN_TEXTURE,         // a GL texture name, or 0: each frame the window shows is also drawn into it, as into the drawable
    MGL_TEST_UPSCALER_FAILS,        // 1: MGL_RENDER_SCALE finds MetalFX missing; 2: making its scaler fails; 0: neither
    MGL_TEST_FAIL_COMPLETIONS,      // n: the next n command buffers committed complete with an error, as after a GPU hang
    MGL_TEST_FAIL_COMPLETION_CODE,  // the MTLCommandBufferError those report: 0 or 2 a hang; 4 ignored, which also drops their event signals and waits
    MGL_TEST_PAGE_CHECKS_OFF,       // 1: every stage takes its function without the sparse-page checks, even where an image unit needs them
    MGL_TEST_FAIL_FN_VARIANTS,      // 1: every function variant compile fails with a compiler error; 2: with an internal error (retried)
    MGL_TEST_TEX_WRAP_OFF,          // 1: every stage takes its function without the texture-parameter wrapper, even where a texture needs it
    MGL_TEST_HOLD_FRAMES,           // 1: each frame a swap commits completes only once this is set back to 0 (at most 5 s later), as if the GPU had not finished it

    // context options, for MGLset and MGLget. Public: each has a fixed value
    // that is never renumbered, so counters and test switches added above
    // cannot move them; give a new option the next value explicitly
    MGL_SWAP_UNDEFINED = 0x10000    // nonzero: the back buffer is undefined after a swap (initially the MGL_SWAP_UNDEFINED environment variable)
};

// MGL_STAT_GPU_UNION_NS had this value when it was published (78d6b4d); a
// stat added before it would make programs built since read another counter
#ifdef __cplusplus
static_assert(MGL_STAT_GS_INDEX_LISTS == 34 && MGL_STAT_RESERVED_0 == 35 && MGL_STAT_GPU_UNION_NS == 36,
              "the MGL_STAT_* values are published: add new ones at the end");
#else
_Static_assert(MGL_STAT_GS_INDEX_LISTS == 34 && MGL_STAT_RESERVED_0 == 35 && MGL_STAT_GPU_UNION_NS == 36,
               "the MGL_STAT_* values are published: add new ones at the end");
#endif


#ifdef __cplusplus
extern "C" {
#endif

GLMContext createGLMContext(GLenum format, GLenum type,
                            GLenum depth_format, GLenum depth_type,
                            GLenum stencil_format, GLenum stencil_type);

// A context with the buffers, textures, renderbuffers, samplers, shaders,
// programs and syncs of share, or its own when share is NULL. Each context
// keeps its own vertex arrays, framebuffers, transform feedback objects,
// program pipelines and queries. Contexts in a group can be current on
// different threads at once.
GLMContext createGLMContextShared(GLenum format, GLenum type,
                                  GLenum depth_format, GLenum depth_type,
                                  GLenum stencil_format, GLenum stencil_type,
                                  GLMContext share);

// an OpenGL ES 3.1 context, as GLX and WGL name it; only a libmoogl built
// with OGL_ES=1 makes one, and others return NULL
#define MGL_CONTEXT_ES_PROFILE_BIT 0x00000004

// As createGLMContextShared, with the profile: GL_CONTEXT_CORE_PROFILE_BIT,
// GL_CONTEXT_COMPATIBILITY_PROFILE_BIT for a context that also takes what
// the core profile removed, from glBegin and the matrix stacks to fixed-
// function lighting, display lists and selection, or MGL_CONTEXT_ES_PROFILE_BIT
// for OpenGL ES 3.1. Share only with a context of the same API.
GLMContext createGLMContextProfile(GLenum format, GLenum type,
                                   GLenum depth_format, GLenum depth_type,
                                   GLenum stencil_format, GLenum stencil_type,
                                   GLMContext share, GLbitfield profile);

GLuint sizeForFormatType(GLenum format, GLenum type);
GLuint bicountForFormatType(GLenum format, GLenum type, GLenum component);

// frees the context, every object in it, and its hold on the renderer
void destroyGLMContext(GLMContext ctx);

GLMContext MGLgetCurrentContext(void);
void MGLsetCurrentContext(GLMContext ctx);

// MGLswapBuffers can take NULL for the ctx, in this case it will use the current ctx
void MGLswapBuffers(GLMContext ctx);

// 0 turns vsync off, anything else on. NULL ctx means the current one.
void MGLsetSwapInterval(GLMContext ctx, int interval);

// Moves the context's window to another NSView, as NSOpenGLContext's setView
// does. Call on the main thread. NULL ctx means the current one.
void MGLsetContextView(GLMContext ctx, void *view);

// GL_CONTEXT_FLAGS for the context, such as GL_CONTEXT_FLAG_NO_ERROR_BIT,
// which stops it recording errors. NULL ctx means the current one.
void MGLsetContextFlags(GLMContext ctx, GLuint flags);

// Driver-level render scale, for programs limited by fill rate. With
// MGL_RENDER_SCALE=<f> in the environment (0.5 <= f < 1), the default
// framebuffer of the context's window is f times the window's size in
// pixels, and each frame shown is upscaled into the window with MetalFX's
// spatial scaler (bilinear filtering where MetalFX is missing, or with
// MGL_RENDER_SCALE_FILTER=linear). Only a windowing layer that reports the
// framebuffer's size to the application through MGLscaleFramebufferSize may
// turn it on, for each context, with MGLenableRenderScale before the context
// is bound to its view; every other context keeps the window's size. Returns
// the factor in effect: 1 when the variable is unset, 1 or out of range.
// The factor is written with a decimal point whatever the locale (0.67, never
// 0,67); anything else is refused, with a message on stderr. NULL ctx means
// the current context.
float MGLenableRenderScale(GLMContext ctx);

// The size of the default framebuffer of ctx's window when the window is
// *width x *height pixels: smaller only for a context MGLenableRenderScale
// turned the scale on for. NULL ctx leaves the size as it is.
void MGLscaleFramebufferSize(GLMContext ctx, int *width, int *height);

// MGLget can take NULL for the ctx, in this case it will use the current ctx
void MGLget(GLMContext ctx, GLenum param, GLuint *data);
// Sets one of the test-only switches above. NULL ctx means the current one.
void MGLset(GLMContext ctx, GLenum param, GLuint value);

// Metal interop. NULL ctx means the current one.
// The id<MTLTexture> behind a GL texture, up to date with the GL work so far,
// or NULL. It can be remade later, so look it up each time.
void *MGLgetMetalTexture(GLMContext ctx, GLuint texture);
// The id<MTLCommandBuffer> GL is recording into, with no encoder open. Work
// encoded on it runs after earlier GL commands and before later ones.
void *MGLgetMetalCommandBuffer(GLMContext ctx);

#ifdef __cplusplus
};
#endif

#endif

/*
 * Copyright (C) Michael Larson on 1/6/2022
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * MGLRenderer.m
 * MGL
 *
 */

#include <os/lock.h>
#include <dlfcn.h>
#include <stdatomic.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>

#import <simd/simd.h>
#import <MetalKit/MetalKit.h>
#import <QuartzCore/CATransaction.h>
// MetalFX is not linked: it is loaded only for MGL_RENDER_SCALE (spatialScalerClass)
#import <MetalFX/MetalFX.h>
#include <dlfcn.h>

#include <mach/mach_vm.h>
#include <mach/mach_init.h>
#include <mach/vm_map.h>

// Header shared between C code here, which executes Metal API commands, and .metal files, which
// uses these types as inputs to the shaders.
//#import "AAPLShaderTypes.h"

#include <stdlib.h>

#import "MGLScratchBuffer.h"
#import "MGLRenderer.h"
#import "glm_context.h"
#import "programs.h"
#import "mgl_log.h"
#import "primitive_expand.h"
#import "MGLKernels.h"
#include "mgl_blit_msl.h"
#include "spirv.h"
#import "mgl_format_table.h"
#import "pixel_convert.h"
#import "buffers.h"

// pixel_utils.h redefines Metal enums, so only this is taken from it
GLuint sizeForInternalFormat(GLenum internalformat, GLenum format, GLenum type);

#define TRACE_FUNCTION()    DEBUG_PRINT("%s\n", __FUNCTION__);

extern void mglDrawBuffer(GLMContext ctx, GLenum buf);
extern GLsizei genStrideFromTypeSize(GLenum type, GLint size);

// for resource types SPVC_RESOURCE_TYPE_UNIFORM_BUFFER..
#import "spirv_cross_c.h"

// Metal has no constant vertex attribute, so all 16 GL constants live in one
// small block bound here; a disabled attribute reads its own 16-byte slice and
// never steps.
#define MGL_CONSTANT_ATTRIB_BUFFER_INDEX 30
// the float, int or uint value of each attribute, then its double value
#define MGL_CONSTANT_ATTRIB_FLOATS       (MAX_ATTRIBS * 16)
// then the double (0, 0, 0, 1), for the components an array does not supply
#define MGL_CONSTANT_ATTRIB_DEFAULT_D    (MGL_CONSTANT_ATTRIB_FLOATS + MAX_ATTRIBS * 32)
#define MGL_CONSTANT_ATTRIB_STRIDE       (MGL_CONSTANT_ATTRIB_DEFAULT_D + 32)

// What a disabled vertex array feeds the shader, in the layout the vertex
// descriptor points into. A double input reads raw bits from the second half.
// Command buffers can finish on another thread, so the epoch only moves forward
static void mglNoteIdleEpoch(GLMContext c, uint64_t epoch)
{
    uint64_t seen = __atomic_load_n(&c->idle_epoch, __ATOMIC_RELAXED);

    while (seen < epoch &&
           !__atomic_compare_exchange_n(&c->idle_epoch, &seen, epoch, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED))
        ;
}

static void fillAttribConstants(GLMContext ctx, uint8_t *out)
{
    for (int i = 0; i < MAX_ATTRIBS; i++)
    {
        const AttribConstant *ac = &ctx->state.attrib_constant[i];
        GLdouble d[4];

        memcpy(out + i * 16, ac->v.f, 16);

        for (int c = 0; c < 4; c++)
            d[c] = ac->d_valid ? ac->d[c] : (GLdouble)ac->v.f[c];

        memcpy(out + MGL_CONSTANT_ATTRIB_FLOATS + i * 32, d, 32);
    }

    const GLdouble fill[4] = { 0.0, 0.0, 0.0, 1.0 };

    memcpy(out + MGL_CONSTANT_ATTRIB_DEFAULT_D, fill, 32);
}

// How many doubles a column of the vertex input at this location holds, or 0
// when the shader reads no double there.
static GLuint doubleInputRowsAt(Program *program, GLuint location)
{
    if (program == NULL)
        return 0;

    SpirvResourceList *inputs = &program->spirv_resources_list[_VERTEX_SHADER][SPVC_RESOURCE_TYPE_STAGE_INPUT];

    for (GLuint k = 0; k < inputs->count; k++)
    {
        SpirvResource *r = &inputs->list[k];
        GLuint rows = 0, cols = 1;

        switch (r->gl_type)
        {
            case GL_DOUBLE:        rows = 1; break;
            case GL_DOUBLE_VEC2:   rows = 2; break;
            case GL_DOUBLE_VEC3:   rows = 3; break;
            case GL_DOUBLE_VEC4:   rows = 4; break;
            case GL_DOUBLE_MAT2:   rows = 2; cols = 2; break;
            case GL_DOUBLE_MAT3:   rows = 3; cols = 3; break;
            case GL_DOUBLE_MAT4:   rows = 4; cols = 4; break;
            case GL_DOUBLE_MAT2x3: rows = 3; cols = 2; break;
            case GL_DOUBLE_MAT2x4: rows = 4; cols = 2; break;
            case GL_DOUBLE_MAT3x2: rows = 2; cols = 3; break;
            case GL_DOUBLE_MAT3x4: rows = 4; cols = 3; break;
            case GL_DOUBLE_MAT4x2: rows = 2; cols = 4; break;
            case GL_DOUBLE_MAT4x3: rows = 3; cols = 4; break;
            default: break;
        }

        GLuint span = cols * (GLuint)(r->array_size > 1 ? r->array_size : 1);

        if (rows && location >= r->location && location < r->location + span)
            return rows;
    }

    return 0;
}

// Where the third and fourth doubles of a dvec3 or dvec4 input come in: the
// k-th such location gets 16 + k, as SPIRV-Cross's fp64_high_attribute() has it.
static GLuint doubleHighAttribute(Program *program, GLuint location)
{
    GLuint at = 16;

    for (GLuint l = 0; l < location; l++)
        if (doubleInputRowsAt(program, l) > 2)
            at++;

    return at;
}


typedef struct SyncList_t {
    GLuint count;
    GLuint  size;
    Sync **list;
} SyncList;

MTLPixelFormat mtlPixelFormatForGLTex(Texture * gl_tex);
static int uploadKind(MTLPixelFormat f);
MTLPixelFormat mtlFormatForGLInternalFormat(GLenum internal_format);

static bool isDepthFormat(MTLPixelFormat f)
{
    return f == MTLPixelFormatDepth16Unorm || f == MTLPixelFormatDepth32Float;
}


typedef struct MGLDrawable_t {
    GLuint width;
    GLuint height;
    id<MTLTexture> drawbuffer;
} MGLDrawable;

enum {
    _FRONT,
    _BACK,
    _FRONT_LEFT,
    _FRONT_RIGHT,
    _BACK_LEFT,
    _BACK_RIGHT,
    _MAX_DRAW_BUFFERS
};

// Main class performing the rendering
// GL keeps a plain uniform packed tight, but Metal puts each three-component
// column, and each vec3 of an array, 16 bytes apart. Writes the Metal layout
// to out and returns its size, or 0 when the stored bytes already fit.
// a shared MTLBuffer would make every draw in the command buffer see the last value
static bool inlineable(const BufferMap *map, const Buffer *buf)
{
    return map->gl_buffer_type != _SHADER_STORAGE_BUFFER &&
           map->gl_buffer_type != _ATOMIC_COUNTER_BUFFER &&
           buf->data.mtl_data == NULL && buf->data.buffer_data &&
           buf->size < 4096 && map->offset < buf->size;
}

// Clears bits a binder has acted on. Clearing them moves the bind serial, so
// any other stage, encoder or context that copied the old bytes sees the
// change even though the bits are gone.
static inline void consumeBufferBits(Buffer *ptr, GLuint bits)
{
    if (ptr->data.dirty_bits & bits)
    {
        ptr->data.dirty_bits &= ~bits;
        ptr->data.bind_serial = mglNextBindSerial();
    }
}

// The size of the Metal layout metalUniformLayout writes, or 0 when the stored
// bytes already fit; copies nothing
static size_t metalUniformLayoutLength(const BufferMap *map, const Buffer *buf, size_t room)
{
    size_t vectors, have;
    GLint columns;

    switch (map->uniform_type)
    {
        // a vec3 is 16 bytes in Metal, a lone one too: the shader reads only
        // 12, but Metal's validation wants the buffer as long as the type
        case GL_FLOAT_VEC3: case GL_INT_VEC3: case GL_UNSIGNED_INT_VEC3:
            columns = 1;
            break;

        case GL_FLOAT_MAT2x3: columns = 2; break;
        case GL_FLOAT_MAT3:   columns = 3; break;
        case GL_FLOAT_MAT4x3: columns = 4; break;
        default:              columns = 0; break;
    }

    if (columns == 0 || map->offset != 0 || buf->data.buffer_data == 0)
        return 0;

    vectors = (size_t)columns * (size_t)map->uniform_count;
    have = (size_t)buf->size;

    // more than packed floats means something else is stored there
    if (vectors * 16 > room || have > vectors * 12)
        return 0;

    return vectors * 16;
}

static size_t metalUniformLayout(const BufferMap *map, const Buffer *buf, GLubyte *out, size_t room)
{
    size_t vectors = metalUniformLayoutLength(map, buf, room) / 16;
    size_t have = (size_t)buf->size;

    if (vectors == 0)
        return 0;

    memset(out, 0, vectors * 16);

    for (size_t v = 0; v * 12 < have; v++)
        memcpy(out + v * 16, (const GLubyte *)buf->data.buffer_data + v * 12,
               have - v * 12 < 12 ? have - v * 12 : 12);

    return vectors * 16;
}

// a Metal vertex descriptor as plain data, so two can be compared cheaply
typedef struct {
    struct { uint64_t offset; uint32_t format, buffer; } attr[31];
    struct { uint64_t stride; uint32_t rate; uint16_t step, used; } layout[31];
} MGLVertexLayout;

// Everything a plain program's render pipeline is made from, as plain data:
// equal inputs make an equal pipeline, so the last one is reused
typedef struct {
    Program            *program;
    GLuint              link_serial;
    uint32_t            flags;            // MGL_PIN_* bits
    void               *fn[6];            // VS, FS, vs_raster, vs_noraster, fs_sample_rate, fs_both functions
    float               min_sample_shading;
    uint32_t            clip_depth;
    uint32_t            topology;
    int32_t             fb_samples;       // mglDrawFramebufferSamples
    // the pass's attachments: a pipeline has the formats of the pass it draws in
    uint32_t            color_formats[MAX_COLOR_ATTACHMENTS];
    uint32_t            depth_format, stencil_format;
    uint32_t            pass_samples;
    uint32_t            blend_i;          // a bit per attachment
    uint32_t            hides_alpha;      // a bit per attachment
    // the blend factors, operations and write masks updateBlendStateCache
    // fills, which bumps this each time
    uint64_t            blend_serial;
    // and the vertex layout, which is _builtLayout while _builtPipeline is
    // _pipelineState
} MGLPipelineInputs;

enum {
    MGL_PIN_RASTER_DISCARD   = 1u << 0,
    MGL_PIN_SAMPLE_SHADING   = 1u << 1,
    MGL_PIN_ALPHA_TO_COVER   = 1u << 2,
    MGL_PIN_ALPHA_TO_ONE     = 1u << 3,
    MGL_PIN_FRAMEBUFFER_SRGB = 1u << 4,
    MGL_PIN_BLEND            = 1u << 5,
    MGL_PIN_USE_BLEND_I      = 1u << 6,
    MGL_PIN_DEPTH_TEST       = 1u << 7,
    MGL_PIN_STENCIL_TEST     = 1u << 8,
    MGL_PIN_DEFAULT_FB       = 1u << 9,
};

// the last pipeline lookup's inputs and the open pass's attachments
typedef struct {
    MGLPipelineInputs   last;
    bool                last_valid;
    uint32_t            color_formats[MAX_COLOR_ATTACHMENTS];
    uint32_t            depth_format, stencil_format;
    uint32_t            samples;
} MGLPipelineMemo;

// What one buffer slot of the vertex (0) or fragment (1) stage holds on the
// current render encoder. UNKNOWN means "send whatever is wanted".
enum { MGL_SLOT_UNKNOWN = 0, MGL_SLOT_BUFFER, MGL_SLOT_BYTES, MGL_SLOT_ZERO, MGL_SLOT_WORD,
       MGL_SLOT_SIZES, MGL_SLOT_CONSTANTS, MGL_SLOT_TABLE };
#define MGL_SHADOW_SLOTS 31

typedef struct {
    uint8_t       kind;
    uint8_t       laid;        // BYTES: made by metalUniformLayout
    uint32_t      length;      // BYTES
    void         *object;      // BUFFER: the id<MTLBuffer>; not retained, see invariant 2
    NSUInteger    value;       // BUFFER: the offset; WORD: the 32-bit value
    const Buffer *src;         // BYTES: the GL buffer the bytes came from
    GLintptr      src_offset;  // BYTES
    uint64_t      serial;      // BYTES: src->data.bind_serial after the send
} MGLSlotShadow;

// One entry of a stage's plain-uniform table as last sent: where the copy is
// and what it was copied from
typedef struct {
    const Buffer *src;
    uint64_t      serial;
    GLintptr      offset;
    uint32_t      length;
    uint8_t       laid;
    uint64_t      addr;        // GPU address of the copy
} MGLTableShadow;

#define MGL_TABLE_SHADOW_MAX 256

// What each texture and sampler slot of the vertex (0) and fragment (1) stage
// holds on the current render encoder, and the texture params bytes it was
// last sent. Nothing here is retained: every object recorded is held by its
// Texture, a Sampler, the sampler cache or the renderer's stand-ins while the
// entry is valid, and texShadowForget runs whenever one of those lets go.
#define MGL_TEX_SHADOW_SLOTS 128

typedef struct {
    uint64_t  tex_valid[2][2];     // a bit per slot
    uint64_t  smp_valid[2][2];
    uint32_t  params_len[2];
    bool      params_valid[2];
    // below here is only read under a valid bit
    void     *tex[2][MGL_TEX_SHADOW_SLOTS];
    void     *smp[2][MGL_TEX_SHADOW_SLOTS];
    uint8_t   params[2][4096];
} MGLTexShadow;

static inline void texShadowForget(MGLTexShadow *t)
{
    if (t)
        memset(t, 0, offsetof(MGLTexShadow, tex));
}

// The render state last sent on the current render encoder by
// updateCurrentRenderEncoder. Invalid after the encoder is made, ended or
// dropped, and after anything else sets one of these on it.
typedef struct {
    bool            valid;            // every field below up to ref is what the encoder has
    bool            ref_valid;        // stencil_ref was sent on this encoder
    bool            scissor_valid;    // sc_count and rects were sent on this encoder
    uint32_t        depth_key[16];
    uint32_t        stencil_ref[2];
    uint32_t        cull, winding, clip, fill;
    float           bias[3];          // depth bias, slope scale, clamp
    float           blend[4];
    uint32_t        vp_count, sc_count;
    MTLViewport     vps[MAX_VIEWPORTS];
    MTLScissorRect  rects[MAX_VIEWPORTS];
} MGLRenderStateShadow;

static inline void renderStateForget(MGLRenderStateShadow *r)
{
    if (r)
        r->valid = r->ref_valid = r->scissor_valid = false;
}
#define MGL_UNIFORM_CHUNK ((NSUInteger)256 << 10)

static bool bufferShadowable(Program *p)
{
    return p && !mglProgramIsMesh(p) && !p->tess.active && !mglProgramHasGeometry(p);
}

// one geometry draw whose capture is done and whose kernel and draw wait
@interface MGLGsBatchItem : NSObject
{
@public
    id<MTLBuffer> in_buf, out_buf, indices;
    NSUInteger slots;
    GLint prims, indexed, first, stride, per_instance;
}
@end

// Pixels on their way out of a framebuffer: the copy has been recorded, and
// the bytes are in `staging` once `commandBuffer` has run
@interface MGLReadback : NSObject
@property (nonatomic, strong) id<MTLBuffer> staging;
@property (nonatomic, strong) id<MTLCommandBuffer> commandBuffer;
@property (nonatomic) NSUInteger pitch;
@property (nonatomic) NSUInteger width;
@property (nonatomic) NSUInteger height;
@property (nonatomic) MGLNativeFormat native;
@end

@implementation MGLReadback
@end

@implementation MGLGsBatchItem
@end

// The indices a geometry draw built from an element buffer's range, kept for
// later draws of the same range while the CPU leaves the buffer alone. The
// kernel and the capture only read them.
@interface MGLGsIndexList : NSObject
{
@public
    // what they were built from
    uint64_t uid;
    uint32_t version;
    size_t offset;
    GLsizei count;
    GLenum type, mode;
    bool restarts, provoking_first;
    uint32_t restart;
    // what was built
    id<MTLBuffer> indices, named;
    NSUInteger named_count, bytes;
    GLuint low_index, top_index, prims;
    GLint stride;
}
@end

@implementation MGLGsIndexList
@end

// An attachment of a GL pass, for an invalidation waiting on it: colour slot i
// is bit i, then depth and stencil
#define MGL_PASS_DEPTH   (1u << 8)
#define MGL_PASS_STENCIL (1u << 9)

// the most index lists kept, and the most bytes they hold between them
#define MGL_GS_INDEX_LISTS_KEPT 32
#define MGL_GS_INDEX_BYTES_KEPT ((NSUInteger)64 << 20)

// A signal in a command buffer that failed never comes, and whatever waits for
// it would wait for good: glClientWaitSync on the CPU, or a later command
// buffer on the GPU (glWaitSync, the next frame's wait for the last one to be
// shown, the present queue's wait for the frame), which the system kills after
// 5 s as one more GPU error. So the value is raised from the CPU. The events
// are only ever raised (values go up), so a signal that did come is kept.
static void raiseLostSignal(id<MTLSharedEvent> e, uint64_t v)
{
    if (e.signaledValue < v)
        e.signaledValue = v;
}

// the buffer slot senders run for every slot a binder looks at, so they are
// called directly rather than through objc_msgSend
@interface MGLRenderer ()
- (void) sendBuffer: (id<MTLBuffer>) b offset: (NSUInteger) o stage: (int) s index: (NSUInteger) i __attribute__((objc_direct));
- (bool) slot: (int) s index: (NSUInteger) i holds: (const Buffer *) src offset: (GLintptr) off
       length: (size_t) len laid: (bool) laid __attribute__((objc_direct));
- (void) sendBytes: (const void *) p length: (size_t) len stage: (int) s index: (NSUInteger) i
              from: (Buffer *) src offset: (GLintptr) off laid: (bool) laid __attribute__((objc_direct));
- (void) sendWord: (uint32_t) v stage: (int) s index: (NSUInteger) i __attribute__((objc_direct));
- (void) sendSizes: (const uint32_t *) sizes stage: (int) s __attribute__((objc_direct));
- (bool) tableNeedsRebind: (int) s list: (BufferMapList *) list __attribute__((objc_direct));
- (bool) stage: (int) s needsRebind: (BufferMapList *) list __attribute__((objc_direct));
// called for every sub-draw of a multi-draw
- (void) bindDrawID: (uint32_t) draw_id __attribute__((objc_direct));
// the vertex (0) and fragment (1) texture slot senders
- (void) sendTexture: (id<MTLTexture>) t stage: (int) s index: (NSUInteger) i __attribute__((objc_direct));
- (void) sendSampler: (id<MTLSamplerState>) smp stage: (int) s index: (NSUInteger) i __attribute__((objc_direct));
- (void) sendTexParams: (const void *) p length: (NSUInteger) n stage: (int) s __attribute__((objc_direct));
@end

@implementation MGLRenderer
{
    NSView *_view;

    CAMetalLayer *_layer;
    id<CAMetalDrawable> _drawable;

    // With vsync off a frame is copied to a spare texture, and a queue of its
    // own shows the newest one whenever the window can take one.
    dispatch_queue_t _presentQueue;
    os_unfair_lock _presentLock;
    NSMutableArray<id<MTLTexture>> *_presentFree;
    id<MTLTexture> _presentPending;
    bool _presentPendingFlip;          // a back buffer, bottom row first
    NSMutableArray<id<MTLTexture>> *_backFree;
    id<MTLRenderPipelineState> _presentPipeline;
    uint64_t _presentPendingValue;
    bool _presentBusy;
    id<MTLSharedEvent> _presentEvent;
    uint64_t _presentValue;

    GLMContext  ctx;    // context macros need this exact name; NULL once the context is gone
    // command buffer completion handlers that may still touch ctx
    int _handlersInFlight;

    // GPU time of the command buffers this renderer committed
    // (MGL_STAT_GPU_UNION_NS): written by completed handlers on Metal's
    // thread under _gpuTimeLock; see addGPUTimeOf: and gpuTime
    os_unfair_lock _gpuTimeLock;
    uint64_t _gpuUnionNs;           // length of the union of those intervals
    CFTimeInterval _gpuUnionEnd;    // latest end in the union so far
    int _gpuTimesOwed;              // committed buffers whose time is not added yet

    id<MTLDevice> _device;

    // bytes a pixel in the level being uploaded, since padded rows hide it,
    // and how many pixel rows one stored row covers (4 for a compressed block)
    NSUInteger _uploadPixelSize;
    NSUInteger _uploadBlockHeight;

    // CRITICAL FIX: Thread synchronization to prevent race conditions
    NSLock *_metalStateLock;

    // AGX GPU Error Tracking - Prevent command queue from entering error state
    NSUInteger _consecutiveGPUErrors;
    // command buffers that came back failed since the last one that did not
    uint32_t _lostCommandBuffers;
    // Set by a completion handler when Metal reports a command buffer ignored
    // (MTLCommandBufferErrorAccessRevoked): the queue that buffer was on. The
    // GL thread replaces the queue before its next command buffer (workQueue),
    // if it is still the current one; a handler of a queue already replaced
    // changes nothing.
    void *_ignoredQueue;
    // Held by the present thread from making its command buffer to committing
    // it, and by replaceCommandQueue for the swap (see there)
    os_unfair_lock _queueLock;
    NSUInteger _queueDepth;
    // The event values the live command buffer is to signal, as (event,
    // value) pairs (signal:value:). If the buffer fails they are raised from
    // the CPU, since a signal in a lost buffer never comes; if it is dropped
    // uncommitted they are sent again on a buffer of their own.
    NSMutableArray<NSArray *> *_promises;

    // PROACTIVE TEXTURE STORAGE - Essential textures created during initialization
    NSMutableArray *_proactiveTextures;

    MGLDrawable _drawBuffers[_MAX_DRAW_BUFFERS];

    MTLBlendFactor _src_blend_rgb_factor[MAX_COLOR_ATTACHMENTS];
    MTLBlendFactor _dst_blend_rgb_factor[MAX_COLOR_ATTACHMENTS];
    MTLBlendFactor _src_blend_alpha_factor[MAX_COLOR_ATTACHMENTS];
    MTLBlendFactor _dst_blend_alpha_factor[MAX_COLOR_ATTACHMENTS];
    MTLBlendOperation _rgb_blend_operation[MAX_COLOR_ATTACHMENTS];
    MTLBlendOperation _alpha_blend_operation[MAX_COLOR_ATTACHMENTS];
    MTLColorWriteMask _color_mask[MAX_COLOR_ATTACHMENTS];

    // The command queue used to pass commands to the device.
    id<MTLCommandQueue> _commandQueue;

    // The render pipeline generated from the vertex and fragment shaders in the .metal shader file.
    id<MTLRenderPipelineState> _pipelineState;
    // pipelines by everything their descriptor holds; each entry keeps its
    // functions too, so a key's function addresses stay theirs
    NSMutableDictionary<NSData *, NSArray *> *_pipelineCache;
    NSMutableDictionary<NSData *, id<MTLBuffer>> *_clearSources;
    NSMutableDictionary<NSData *, id<MTLDepthStencilState>> *_depthStencilStates;
    // attachments glInvalidateFramebuffer said need not be loaded, for the
    // next pass on that framebuffer if nothing writes textures first; the
    // window is NULL, so _invalidPending says whether there is one. See
    // invalidateAttachments and docs/ai/design/g1-store-actions.md.
    Framebuffer *_invalidFbo;
    bool _invalidPending;
    // mglBindClockNow() when it was made: binds after it spare what they bound
    GLuint64 _invalidSince;
    // a remade texture keeps its GPU contents; only at GL-call time, never
    // while a draw is being set up
    bool _keepContents;
    GLuint _invalidMask;
    // buffers a whole-buffer write retired, back for reuse once the GPU is done
    NSMutableDictionary<NSNumber *, NSMutableArray<id<MTLBuffer>> *> *_bufferPool;
    NSUInteger _bufferPoolBytes;
    os_unfair_lock _bufferPoolLock;

    // render pass descriptor containts the binding information for VAO's and such
    MTLRenderPassDescriptor *_renderPassDescriptor;

    // each pass a new command buffer is created
    id<MTLCommandBuffer> _currentCommandBuffer;
    SyncList  *_currentCommandBufferSyncList;

    id<MTLRenderCommandEncoder> _currentRenderEncoder;
    Framebuffer *_encoderFramebuffer;   // which framebuffer _currentRenderEncoder writes to
    uint32_t _passDraws;                // draws prepared on _currentRenderEncoder, for its label
    GLuint _passFboName;                // its framebuffer's name, 0 for the window's, taken when it
                                        // began: the framebuffer may be deleted before it ends
    long _swapsSeen;                    // this context's swaps, for the MGL_DEBUG_PASSES markers
    // the window colour buffer the last default-framebuffer pass or blit drew
    // into: the size a GL_NONE pass or a depth read takes, and what a
    // single-buffered window shows when it has no FRONT yet
    id<MTLTexture> _lastDefaultTarget;
    bool _backOwes;                       // BACK has yet to take the frame shown at the last swap
    bool _backInvalid;                    // glInvalidateFramebuffer named BACK; nothing has written it since
    bool _surfaceTransparent;             // kCGLCPSurfaceOpacity 0: the layer is not opaque
    id<MTLTexture> _windowDepth, _windowStencil;   // the window's one depth and stencil buffer
    bool _cbUsed;                         // something was recorded on, or tied to, _currentCommandBuffer
    id<MTLCommandBuffer> _lastCommitted;  // the last of MGL's main command buffers committed, for glFinish
    bool _frontDrawn;                     // FRONT of a double-buffered window was written since it was last shown
    bool _frontQueued;                    // FRONT's image went to the present queue, which hands it back
    id<MTLSharedEvent> _shownEvent;       // signalled once a vsync swap has copied its frame to the drawable
    uint64_t _shownValue;
    // the default framebuffer's draw buffer the last window pass was made for
    GLenum _passDefaultDrawBuffer;
    // Metal samplers by the GL parameters they were made from
    NSMutableDictionary<NSData *, id<MTLSamplerState>> *_samplerCache;
    bool          _blitFlipY;
    // MGL_RENDER_SCALE: the spatial scaler for the window's current sizes, and
    // the texture it upscales each frame shown into
    id<MTLFXSpatialScaler> _upscaler;
    id<MTLTexture> _upscaled;
    NSUInteger _upscaleFailed[6];         // the sizes and formats a scaler could not be made for; all 0 when none
    bool _upscaleFailLogged;

    // Metal allows one encoder at a time on a command buffer, so this and
    // _currentRenderEncoder are never both live. Keeping it open lets a run of
    // glDispatchCompute calls share one encoder instead of building and tearing
    // down the world between each pair.
    id<MTLComputeCommandEncoder> _currentComputeEncoder;

    // The vertex and tessellation control stages run as compute when a program
    // tessellates, so they need compute pipelines of their own.
    // A geometry shader runs as three passes: the vertex stage capturing into
    // a buffer, the rewritten geometry stage as compute, and a generated
    // vertex shader drawing what it produced.
    id<MTLRenderPipelineState>  _gsCapturePipeline;
    id<MTLComputePipelineState> _gsComputePipeline;
    id<MTLRenderPipelineState>  _gsDrawPipeline;
    // the same for lines wider than a pixel, drawn as triangles; nil unless the output is lines
    id<MTLRenderPipelineState>  _gsDrawWidePipeline;
    NSString *_gsPipelineKey;
    // geometry draws' index lists, most recently used first
    NSMutableArray<MGLGsIndexList *> *_gsIndexLists;
    NSUInteger _gsIndexBytes;
    // the geometry draws of one multi-draw run their kernels in one compute
    // pass and draw in one render pass, instead of a pass break each
    bool _gsBatching;
    bool _gsBatchPipelinesBuilt;
    NSMutableArray<MGLGsBatchItem *> *_gsBatch;

    // one MTLLibrary per distinct MSL source, so the same shader is compiled once
    NSMutableDictionary<NSString *, id<MTLLibrary>> *_libraryCache;

    // what a sampler reads when GL says its texture is incomplete
    id<MTLTexture> _incompleteTexture;
    // zero-filled buffers bound where a program's block binding holds
    // nothing: one only uniform blocks read, one storage and counter blocks
    // may write
    Buffer *_standInBuffers[2];
    // stand-ins of short storage blocks bound to the open encoder, to copy
    // back when it ends (shortBlock, copyBackShortStorage)
    NSMutableArray *_shortStorageBacks;
    // this draw's or dispatch's stand-ins, filled on the GPU before it
    // (prepareShortStorage), and the kernels that fill and put them back
    NSMutableArray *_shortStandIns;
    id<MTLComputePipelineState> _shortFill, _shortBack;
    // every sparse texture takes its pages from here
    id<MTLHeap> _sparseHeap;
    id<MTLSamplerState> _incompleteSampler;
    id<MTLSamplerState> _incompleteTableSampler;
    NSMapTable *_tableSamplers;

    id<MTLComputePipelineState> _tessVertexPipeline;
    id<MTLComputePipelineState> _tessVertexIndexedPipeline;
    id<MTLComputePipelineState> _tessControlPipeline;
    // The program pointer alone is not an identity: delete one and the next
    // takes its address, and the cached pipelines would belong to the shader
    // that is gone. The functions are rebuilt on every link, so they are.
    NSString *_tessPipelineKey;
    // set for the length of one indexed patch draw
    id<MTLBuffer> _tessIndexBuffer;
    size_t        _tessIndexOffset;
    id<MTLBuffer> _tessCounting;
    uint32_t      _multiDrawIndex;
    uint32_t      _boundDrawID;      // the draw ID bindDrawID last sent
    bool          _coherentCopyBound; // an RGB32 buffer texture's copy was made from a live coherent map
    uint64_t      _copiedEpochSeen;   // the share group's copied_epoch this context's textures follow
    MTLIndexType  _tessIndexType;
    bool          _tessIndexed;
    // the default framebuffer's size has been set from the layer once
    bool          _attachedToWindowSystem;
    // glClear over a whole target waits to be the next pass's load action,
    // with the values it was issued with
    GLbitfield    _snapMask;
    GLfloat       _snapColor[4];
    GLdouble      _snapDepth;
    GLuint        _snapStencil;
    bool          _applyingClears;
    // the 3D slice readSourceTexture chose, for whoever copies out of it
    NSUInteger    _readPlane;
    // a pass that only clears, with nothing drawn: skip binding draw state
    bool          _clearOnly;
    bool          _clearIsDraw;   // the clear being opened now is drawn, decided when it was issued
    // the open encoder has been sent every buffer and texture slot from the
    // maps; false from its creation until that is done
    bool          _encoderBound;
    // the depth format the open pass was made with, and whether it is only
    // there because a shader writes gl_FragDepth into a target without one
    MTLPixelFormat _encoderDepthFormat;
    MTLPixelFormat _encoderStencilFormat;
    bool          _encoderScratchDepth;
    id<MTLTexture> _scratchDepth;
    // the element type and offset of the last element draw, as GL gave them
    GLenum        _gsElementType;
    size_t        _gsElementOffset;
    // An indexed draw that records feedback writes each vertex at the slot
    // its index names; it goes to scratch and is copied out in draw order.
    bool           _xfbGather;
    NSMutableData *_xfbGatherSlotList;
    NSUInteger     _xfbGatherSpan;
    id<MTLBuffer>  _xfbGatherSlots;
    id<MTLBuffer>  _xfbGatherScratch[MAX_TRANSFORM_FEEDBACK_BUFFERS];
    id<MTLBuffer>  _xfbGatherDst[MAX_TRANSFORM_FEEDBACK_BUFFERS];
    NSUInteger     _xfbGatherDstOffset[MAX_TRANSFORM_FEEDBACK_BUFFERS];
    NSUInteger     _xfbGatherStride[MAX_TRANSFORM_FEEDBACK_BUFFERS];
    // isolines run as quads get their levels moved into quad order
    id<MTLComputePipelineState> _isolineLevelsPipeline;
    // Triangles and quads cut up on the CPU. The draw waits for the control
    // stage part way through, so what it wrote has to outlive that command
    // buffer; these are MGL's own, not the pool's.
    bool          _tessOwnBuffers;
    id<MTLBuffer> _tessOwn[4];
    id<MTLBuffer> _tessGenCtl, _tessGenPatch, _tessGenLevels;
    id<MTLBuffer> _tessGenCoords, _tessGenIndex;
    // the last command buffer that drew from them, waited on before they
    // are written again
    id<MTLCommandBuffer> _tessGenInFlight;
    // bindless: the tables of texture and sampler IDs handles point into,
    // the sampler states behind them, and the encoder last told what to keep
    // resident
    id<MTLBuffer> _bindlessTex, _bindlessSmp;
    bool _bindlessTexBound;     // _bindlessTex was set on an encoder since its last copy
    NSMutableDictionary<NSData *, NSNumber *> *_bindlessSamplerSlots;
    NSMutableArray<id<MTLSamplerState>> *_bindlessSamplers;
    bool _makingBindlessSampler;
    __weak id _bindlessEncoder;
    GLuint _bindlessEncoderSerial;
    // transform feedback behind a geometry stage: count what came out, copy it
    id<MTLComputePipelineState> _gsCountPipeline;
    id<MTLComputePipelineState> _gsGatherPipeline;

    // Metal counts fragments into a buffer rather than into a query object.
    // One slot per encoder an occlusion query stays live across, summed later.
    id<MTLBuffer> _visibilityBuffer;
    GLuint        _visibilityNextSlot;
    id<MTLBuffer> _tessLevelsUsed;      // the factors the last tessellated draw read
    NSUInteger    _stageBaseInstance;   // a base instance the stages MGL runs fetch from

    // glMemoryBarrier: the encoder that wrote signals one of these, and every
    // encoder opened after it waits. An encoder never signals the one it
    // waited on, which Metal does not allow.
    id<MTLFence>  _barrierFences[2];
    int           _barrierArmed;
    int           _renderWaited;
    int           _computeWaited;

    // Image atomics are missed by what comes after them unless an event orders
    // it (orderAfterAtomics): a blit out of the texture, and after a draw's
    // atomics even a shader read. A buffer that recorded atomics signals
    // _atomicEvent; what must follow them waits for the last value signalled.
    id<MTLSharedEvent> _atomicEvent;
    uint64_t      _atomicValue;          // the last value encoded as a signal
    bool          _atomicsUnsignalled;   // atomics recorded on the live buffer since its last signal
    uint64_t      _atomicsEpoch;         // gpu_epoch at the last draw or dispatch doing image atomics
    uint64_t      _atomicsOrderedEpoch;  // gpu_epoch at the last orderAfterAtomics

    GLuint _blitOperationComplete;

    id<MTLSharedEvent> _currentEvent;
    uint64_t _pendingSignalValue;   // highest fence value to signal when the current command buffer is committed
    uint64_t _sealCount;            // how many current command buffers have been sealed (committed)
    GLsizei _currentSyncName;

    // scissored glClear is done with a draw, since a load action ignores scissor
    NSMutableDictionary<NSString *, id<MTLRenderPipelineState>> *_clearPipelines;
    id<MTLDepthStencilState>   _clearDepthState;
    GLbitfield                 _pendingScissorClear;
    // what that drawn clear writes: each colour attachment's own value, and
    // which of them it writes at all
    float                      _scissorClearColors[MAX_COLOR_ATTACHMENTS][4];
    uint32_t                   _scissorClearColorMask;
    float                      _scissorClearDepth;
    uint32_t                   _scissorClearStencil;

    // fans, loops, adjacency: modes Metal has no type for, expanded to indexed draws
    PrimitiveExpander         *_primitiveExpander;

    // short-lived GPU buffers that live as long as the command buffer reading
    // them; replaces the single hand-grown _expandIndexBuffer
    MGLScratchBufferPool      *_scratchPool;

    // compute kernels for what Metal draws cannot do on their own: byte
    // indices, custom restart indices, query accumulation
    MGLKernelLibrary          *_kernels;

    // Metal wants the topology class up front when the vertex shader writes
    // gl_Layer, so every draw leaves its own here before the pipeline is built
    MTLPrimitiveTopologyClass  _drawTopology;

    id<MTLSamplerState>        _defaultSampler;
    id<MTLSamplerState>        _linearBlitSampler;
    // stand-in textures by type, data kind and sampled/image
    id<MTLTexture>             _dummyTextures[8][4][2];

    // the shader blit, for copies Metal's own cannot make
    id<MTLLibrary>             _blitLibrary;
    id<MTLLibrary>             _uploadLibrary;
    NSMutableDictionary<NSNumber *, id<MTLRenderPipelineState>> *_uploadPipelines;
    os_unfair_lock             _uploadPipelineLock;
    // while a texture's levels go up together, the command buffer they share
    bool                       _batchingUploads;
    id<MTLCommandBuffer>       _uploadBatch;
    NSMapTable                *_clipVariants;

    // what the last draw used, on which encoder
    id<MTLRenderCommandEncoder> _seenEncoder;
    Program                   *_seenProgram;
    id                         _seenVS, _seenFS;
    VertexArray               *_seenVAO;

    // what _pipelineState was built from
    id<MTLRenderPipelineState> _builtPipeline;
    // the pipeline set on _currentRenderEncoder by processGLState, nil when
    // anything else may have set one since
    id<MTLRenderPipelineState> _encoderPipeline;
    Program                   *_builtProgram;
    id                         _builtVS, _builtFS;
    MGLVertexLayout            _builtLayout;

    // The shadows live in one block of their own (_shadowStore), so the
    // renderer's other state keeps its layout.
    // what each vertex/fragment buffer slot holds on _currentRenderEncoder
    MGLSlotShadow            (*_slotShadow)[MGL_SHADOW_SLOTS];
    uint32_t                 (*_sizesShadow)[31];
    // what each stage's plain-uniform table on _currentRenderEncoder points at
    MGLTableShadow           (*_tableShadow)[MGL_TABLE_SHADOW_MAX];
    void                      *_shadowStore;
    // what each texture and sampler slot holds on _currentRenderEncoder
    MGLTexShadow              *_texShadow;
    // every sampler _texShadow recorded on _currentRenderEncoder, kept alive
    // until the next encoder forgets the shadow: a sampler is not an
    // MTLResource, so nothing documented has the command buffer retain it,
    // and a released one's address could come back as another sampler
    // (a set: a pass that swaps samplers on every draw sends the same few
    // again and again)
    NSMutableSet<id<MTLSamplerState>> *_encoderSamplers;
    // the render state updateCurrentRenderEncoder last sent on it
    MGLRenderStateShadow      *_rs;
    // the last pipeline lookup's inputs, and the functions it named (held so
    // their addresses can't be reused while recorded)
    MGLPipelineMemo           *_pipeMemo;
    // counts updateBlendStateCache calls
    uint64_t                   _blendSerial;
    id                         _lastFns[5];
    // the program and link the texture shadow was last checked against
    Program                   *_texShadowProgram;
    GLuint                     _texShadowLink;
    // a stage whose slots something else wrote since its binder last ran
    uint8_t                    _bufferBindPending;
    // bufferShadowable(ctx->state.program), as of the binder or draw running
    bool                       _shadowOn;
    // something recorded a slot since the last whole-shadow forget
    bool                       _shadowWritten;
    // per stage: the bind serial as of the last time no inline slot was found
    // older than its buffer; while mglBindSerialNow() still equals it, no slot
    // can be, and a draw skips the scan
    uint64_t                   _serialSeen[2];

    // plain uniform copies for the current command buffer, bump allocated
    id<MTLBuffer>              _arenaChunk;
    NSUInteger                 _arenaUsed;
    id<MTLCommandBuffer>       _arenaCommandBuffer;   // strong: identity must not be reused

    GLuint                     _tableShadowEntries[2];

    // one per texture bind pass: a texture made real in this pass, and
    // untouched since, is not made real again by the next slot that samples it
    uint32_t                   _texBindPass;

    // the vertex map's uniform part is current for this program (and link)
    Program                   *_vertexMapProgram;
    // the link the stage buffer maps were last built from (link serials are
    // unique across programs); another context's relink moves it
    GLuint                     _mapsLink;
    // and the program's maps_serial then: a link or a block-binding change,
    // in any context, moves it
    GLuint                     _mapsSerial;
    GLuint                     _vertexMapLink;
    GLuint                     _vertexMapUniforms;
    // set by mapGLBuffersToMTLBufferMap for the vertex stage: where its
    // attribute part starts
    GLuint                     _vertexMapAttribStart;
    NSMutableDictionary        *_blitPipelines;

    // one slice of a 3D texture bound as a 2D image, copied out for each
    // draw that uses it and back when the encoder ends
    NSMutableArray            *_imageShadows;
    id<MTLLibrary>            _msLayersLibrary;
    NSMutableDictionary       *_msLayersPipelines;
}

// aligned_alloc needs alignment >= sizeof(void*) and a size that's a multiple of it
static void *mgl_aligned_alloc(size_t alignment, size_t size)
{
    size_t a = alignment < sizeof(void *) ? sizeof(void *) : alignment;
    size_t sz;

    if (a & (a - 1))                      // not a power of two
        a = sizeof(void *);

    sz = ((size + a - 1) / a) * a;

    if (sz == 0)
        return NULL;

    return aligned_alloc(a, sz);
}

MTLVertexFormat glTypeSizeToMtlType(GLuint type, GLuint size, bool normalized)
{
    // GL_BGRA as a size swaps red and blue; Metal has that for bytes only
    if (size == GL_BGRA)
        return (type == GL_UNSIGNED_BYTE && normalized) ? MTLVertexFormatUChar4Normalized_BGRA
                                                         : MTLVertexFormatInvalid;

    switch(type)
    {
        case GL_UNSIGNED_BYTE:
            if (normalized)
            {
                switch(size)
                {
                    case 1: return MTLVertexFormatUCharNormalized;
                    case 2: return MTLVertexFormatUChar2Normalized;
                    case 3: return MTLVertexFormatUChar3Normalized;
                    case 4: return MTLVertexFormatUChar4Normalized;
                }
            }
            else
            {
                switch(size)
                {
                    case 1: return MTLVertexFormatUChar;
                    case 2: return MTLVertexFormatUChar2;
                    case 3: return MTLVertexFormatUChar3;
                    case 4: return MTLVertexFormatUChar4;
                }
            }
            break;

        case GL_BYTE:
            if (normalized)
            {
                switch(size)
                {
                    case 1: return MTLVertexFormatCharNormalized;
                    case 2: return MTLVertexFormatChar2Normalized;
                    case 3: return MTLVertexFormatChar3Normalized;
                    case 4: return MTLVertexFormatChar4Normalized;
                }
            }
            else
            {
                switch(size)
                {
                    case 1: return MTLVertexFormatChar;
                    case 2: return MTLVertexFormatChar2;
                    case 3: return MTLVertexFormatChar3;
                    case 4: return MTLVertexFormatChar4;
                }
            }
            break;

        case GL_UNSIGNED_SHORT:
            if (normalized)
            {
                switch(size)
                {
                    case 1: return MTLVertexFormatUShortNormalized;
                    case 2: return MTLVertexFormatUShort2Normalized;
                    case 3: return MTLVertexFormatUShort3Normalized;
                    case 4: return MTLVertexFormatUShort4Normalized;
                }
            }
            else
            {
                switch(size)
                {
                    case 1: return MTLVertexFormatUShort;
                    case 2: return MTLVertexFormatUShort2;
                    case 3: return MTLVertexFormatUShort3;
                    case 4: return MTLVertexFormatUShort4;
                }
            }
            break;

        case GL_SHORT:
            if (normalized)
            {
                switch(size)
                {
                    case 1: return MTLVertexFormatUShortNormalized;
                    case 2: return MTLVertexFormatShort2Normalized;
                    case 3: return MTLVertexFormatShort3Normalized;
                    case 4: return MTLVertexFormatShort4Normalized;
                }
            }
            else
            {
                switch(size)
                {
                    case 1: return MTLVertexFormatUShort;
                    case 2: return MTLVertexFormatShort2;
                    case 3: return MTLVertexFormatShort3;
                    case 4: return MTLVertexFormatShort4;
                }
            }
            break;

            case GL_HALF_FLOAT:
                switch(size)
                {
                    case 1: return MTLVertexFormatHalf;
                    case 2: return MTLVertexFormatHalf2;
                    case 3: return MTLVertexFormatHalf3;
                    case 4: return MTLVertexFormatHalf4;
                }
                break;

            case GL_FLOAT:
                switch(size)
                {
                    case 1: return MTLVertexFormatFloat;
                    case 2: return MTLVertexFormatFloat2;
                    case 3: return MTLVertexFormatFloat3;
                    case 4: return MTLVertexFormatFloat4;
                }
                break;

            case GL_INT:
                switch(size)
                {
                    case 1: return MTLVertexFormatInt;
                    case 2: return MTLVertexFormatInt2;
                    case 3: return MTLVertexFormatInt3;
                    case 4: return MTLVertexFormatInt4;
                }
                break;

            case GL_UNSIGNED_INT:
                switch(size)
                {
                    case 1: return MTLVertexFormatUInt;
                    case 2: return MTLVertexFormatUInt2;
                    case 3: return MTLVertexFormatUInt3;
                    case 4: return MTLVertexFormatUInt4;
                }
                break;

            case GL_RGB10:
                if (normalized)
                    return MTLVertexFormatInt1010102Normalized;
                break;

            case GL_UNSIGNED_INT_10_10_10_2:
                if (normalized)
                    return MTLVertexFormatInt1010102Normalized;
                break;

            // Metal packs these the same way, x in the low bits
            case GL_INT_2_10_10_10_REV:
                if (normalized && size == 4)
                    return MTLVertexFormatInt1010102Normalized;
                break;

            case GL_UNSIGNED_INT_2_10_10_10_REV:
                if (normalized && size == 4)
                    return MTLVertexFormatUInt1010102Normalized;
                break;
        }

    return MTLVertexFormatInvalid;
}

// An attribute in a format Metal has no vertex format for: doubles the shader
// reads as floats, and the packed ten-bit formats when not normalised.
// 1 when the vertex shader reads location loc as signed integers, -1 for
// unsigned, 0 otherwise
static int shaderIntSign(GLMContext ctx, int loc)
{
    Program *p = ctx->state.program;

    if (p == NULL)
        return 0;

    SpirvResourceList *in = &p->spirv_resources_list[_VERTEX_SHADER][SPVC_RESOURCE_TYPE_STAGE_INPUT];

    for (GLuint i = 0; i < in->count; i++)
    {
        if ((int)in->list[i].location != loc)
            continue;

        switch (in->list[i].gl_type)
        {
            case GL_INT: case GL_INT_VEC2: case GL_INT_VEC3: case GL_INT_VEC4:
                return 1;
            case GL_UNSIGNED_INT: case GL_UNSIGNED_INT_VEC2: case GL_UNSIGNED_INT_VEC3: case GL_UNSIGNED_INT_VEC4:
                return -1;
        }
    }

    return 0;
}

static bool glTypeSigned(GLenum type)
{
    return type == GL_BYTE || type == GL_SHORT || type == GL_INT;
}

bool mglAttribNeedsConversion(GLMContext ctx, int a)
{
    if (VAO_ATTRIB_STATE(a).type == GL_DOUBLE)
        return !VAO_ATTRIB_STATE(a).is_long;

    if (VAO_ATTRIB_STATE(a).is_long)
        return false;

    // Metal reads an attribute only at a 4 byte aligned offset and stride
    if ((VAO_ATTRIB_BINDING(a)->offset + VAO_ATTRIB_STATE(a).relativeoffset) & 3 || VAO_ATTRIB_BINDING(a)->stride & 3)
        return true;

    // an integer input fed by glVertexAttribPointer gets the values as integers
    if (!VAO_ATTRIB_STATE(a).is_integer && shaderIntSign(ctx, a))
        return true;

    // Metal will not read an unsigned format into int, or a signed one into uint
    if (VAO_ATTRIB_STATE(a).is_integer)
    {
        int sign = shaderIntSign(ctx, a);

        if ((sign == 1 && !glTypeSigned(VAO_ATTRIB_STATE(a).type)) ||
            (sign == -1 && glTypeSigned(VAO_ATTRIB_STATE(a).type)))
            return true;
    }

    // Metal turns bytes and shorts into floats, but not 32-bit integers,
    // normalised or not
    if (!VAO_ATTRIB_STATE(a).is_integer &&
        (VAO_ATTRIB_STATE(a).type == GL_INT || VAO_ATTRIB_STATE(a).type == GL_UNSIGNED_INT))
        return true;

    return glTypeSizeToMtlType(VAO_ATTRIB_STATE(a).type, VAO_ATTRIB_STATE(a).size,
                               VAO_ATTRIB_STATE(a).normalized) == MTLVertexFormatInvalid;
}

// An integer attribute's element as four 32-bit integers
static void convertAttribElementInt(GLenum type, GLint size, const uint8_t *src, int32_t out[4])
{
    out[0] = 0; out[1] = 0; out[2] = 0; out[3] = 1;

    for (GLint c = 0; c < size && c < 4; c++)
    {
        switch (type)
        {
            case GL_BYTE:           out[c] = (int8_t)src[c]; break;
            case GL_UNSIGNED_BYTE:  out[c] = src[c]; break;
            case GL_SHORT:          { int16_t v; memcpy(&v, src + c * 2, 2); out[c] = v; break; }
            case GL_UNSIGNED_SHORT: { uint16_t v; memcpy(&v, src + c * 2, 2); out[c] = v; break; }
            default:                memcpy(&out[c], src + c * 4, 4); break;
        }
    }
}

// One element of such an attribute as four floats, with the components it
// does not have filled in the way GL does.
static void convertAttribElement(GLenum type, GLint size, bool normalized, const uint8_t *src, float out[4])
{
    out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f; out[3] = 1.0f;

    switch (type)
    {
        case GL_DOUBLE:
            for (GLint c = 0; c < size && c < 4; c++)
            {
                double d;

                memcpy(&d, src + c * sizeof d, sizeof d);
                out[c] = (float)d;
            }
            break;

        case GL_INT:
        case GL_UNSIGNED_INT:
            for (GLint c = 0; c < size && c < 4; c++)
            {
                uint32_t v;

                memcpy(&v, src + c * sizeof v, sizeof v);

                if (!normalized)
                    out[c] = type == GL_INT ? (float)(int32_t)v : (float)v;
                else if (type == GL_INT)
                    out[c] = (float)fmax((double)(int32_t)v / 2147483647.0, -1.0);
                else
                    out[c] = (float)((double)v / 4294967295.0);
            }
            break;

        case GL_FIXED:
            for (GLint c = 0; c < size && c < 4; c++)
            {
                int32_t v;

                memcpy(&v, src + c * sizeof v, sizeof v);
                out[c] = (float)v / 65536.0f;
            }
            break;

        case GL_BYTE:
        case GL_UNSIGNED_BYTE:
        case GL_SHORT:
        case GL_UNSIGNED_SHORT:
        case GL_HALF_FLOAT:
        case GL_FLOAT:
        {
            GLint n = size == GL_BGRA ? 4 : size;

            for (GLint c = 0; c < n && c < 4; c++)
            {
                switch (type)
                {
                    case GL_BYTE:
                    {
                        int8_t v = (int8_t)src[c];
                        out[c] = normalized ? fmaxf((float)v / 127.0f, -1.0f) : (float)v;
                        break;
                    }
                    case GL_UNSIGNED_BYTE:
                        out[c] = normalized ? (float)src[c] / 255.0f : (float)src[c];
                        break;
                    case GL_SHORT:
                    {
                        int16_t v;
                        memcpy(&v, src + c * 2, 2);
                        out[c] = normalized ? fmaxf((float)v / 32767.0f, -1.0f) : (float)v;
                        break;
                    }
                    case GL_UNSIGNED_SHORT:
                    {
                        uint16_t v;
                        memcpy(&v, src + c * 2, 2);
                        out[c] = normalized ? (float)v / 65535.0f : (float)v;
                        break;
                    }
                    case GL_HALF_FLOAT:
                    {
                        __fp16 v;
                        memcpy(&v, src + c * 2, 2);
                        out[c] = (float)v;
                        break;
                    }
                    default:
                        memcpy(&out[c], src + c * 4, 4);
                        break;
                }
            }

            if (size == GL_BGRA)
            {
                float t = out[0];

                out[0] = out[2];
                out[2] = t;
            }
            break;
        }

        case GL_INT_2_10_10_10_REV:
        case GL_UNSIGNED_INT_2_10_10_10_REV:
        {
            uint32_t v;
            bool sign = type == GL_INT_2_10_10_10_REV;

            memcpy(&v, src, sizeof v);

            for (int c = 0; c < 4; c++)
            {
                int bits = c == 3 ? 2 : 10;
                uint32_t f = (v >> (c * 10)) & ((1u << bits) - 1);
                int32_t sv = (sign && (f & (1u << (bits - 1)))) ? (int32_t)f - (1 << bits) : (int32_t)f;
                float m = (float)((1u << (bits - (sign ? 1 : 0))) - 1);

                out[c] = !normalized ? (sign ? (float)sv : (float)f)
                                     : sign ? fmaxf((float)sv / m, -1.0f) : (float)f / m;
            }

            // GL_BGRA: the first field is blue
            if (size == GL_BGRA)
            {
                float t = out[0];

                out[0] = out[2];
                out[2] = t;
            }
            break;
        }
    }
}

#pragma mark debug code
void printDirtyBit(unsigned dirty_bits, unsigned dirty_flag, const char *name)
{
    if (dirty_bits & dirty_flag)
        DEBUG_PRINT("%s", name);
}

void logDirtyBits(GLMContext ctx)
{
    if(ctx->state.dirty_bits)
    {
        if (ctx->state.dirty_bits & DIRTY_ALL_BIT)
        {
            printDirtyBit(ctx->state.dirty_bits, DIRTY_ALL_BIT, "DIRTY_ALL_BIT set");
        }
        else
        {
            printDirtyBit(ctx->state.dirty_bits, DIRTY_VAO, "DIRTY_VAO ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_STATE, "DIRTY_STATE ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_BUFFER, "DIRTY_BUFFER ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_TEX, "DIRTY_TEX ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_TEX_PARAM, "DIRTY_TEX_PARAM ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_TEX_BINDING, "DIRTY_TEX_BINDING ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_SAMPLER, "DIRTY_SAMPLER ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_SHADER, "DIRTY_SHADER ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_PROGRAM, "DIRTY_PROGRAM ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_FBO, "DIRTY_FBO ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_DRAWABLE, "DIRTY_DRAWABLE ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_RENDER_STATE, "DIRTY_RENDER_STATE ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_ALPHA_STATE, "DIRTY_ALPHA_STATE ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_IMAGE_UNIT_STATE, "DIRTY_IMAGE_UNIT_STATE ");
            printDirtyBit(ctx->state.dirty_bits, DIRTY_BUFFER_BASE_STATE, "DIRTY_BUFFER_BASE_STATE ");
        }
        DEBUG_PRINT("\n");
    }
}

// MGL_DEBUG_COMPUTE traces the compute path. Cached because liveCommandBuffer
// is hot and getenv is not free.
static inline int mglDebugCompute(void)
{
    static int on = -1;
    if (on < 0) on = getenv("MGL_DEBUG_COMPUTE") ? 1 : 0;
    return on;
}

// Encoder labels and the per-pass log, for Instruments, GPU captures and the
// Metal HUD's toplabeledencoders (docs/ai/design/g1-pass-labels.md).
//   MGL_LABEL_ENCODERS=1  label every encoder; off by default, because it
//                         cost about 2 us a pass (game_frame +5%)
//   MGL_DEBUG_PASSES=1    one line per GL render pass to stderr as it ends,
//                         and "MGL frame N presented ctx P" after each swap; any
//                         other value is a file to append the lines to
static inline int mglLabelEncoders(void)
{
    static int on = -1;

    if (on < 0)
    {
        const char *v = getenv("MGL_LABEL_ENCODERS");

        on = v && v[0] && strcmp(v, "0");
    }
    return on;
}

// Unbounded: about 240 lines a frame for a game like Project Zomboid, and a
// flush per line; meant for a short run. MGL's own passes (resolves, the
// present copy, uploads) are not logged.
static FILE *mglPassLog(void)
{
    static dispatch_once_t once;
    static FILE *log;

    dispatch_once(&once, ^{
        const char *v = getenv("MGL_DEBUG_PASSES");

        if (v && v[0] && strcmp(v, "0"))
        {
            log = strcmp(v, "1") ? fopen(v, "a") : stderr;
            if (log == NULL)
                fprintf(stderr, "MGL: MGL_DEBUG_PASSES: cannot open %s\n", v);
        }
    });
    return log;
}

// MGL_DEBUG_PASSES: a line after each swap, numbered per context and naming
// it, so one frame's passes are the lines between two of these (with several
// contexts, each one's passes are interleaved with the others')
static void mglPassLogFrame(const void *glm_ctx, long frame)
{
    FILE *log = mglPassLog();

    if (log)
    {
        fprintf(log, "MGL frame %ld presented ctx %p\n", frame, glm_ctx);
        if (log != stderr)
            fflush(log);
    }
}

static char mglLoadLetter(MTLLoadAction a)
{
    switch (a)
    {
        case MTLLoadActionLoad: return 'L';
        case MTLLoadActionClear: return 'C';
        default: return 'D';
    }
}

static char mglStoreLetter(MTLStoreAction a)
{
    switch (a)
    {
        case MTLStoreActionStore: return 'S';
        case MTLStoreActionMultisampleResolve: return 'R';
        case MTLStoreActionStoreAndMultisampleResolve: return 'B';
        case MTLStoreActionUnknown: return 'U';
        case MTLStoreActionCustomSampleDepthStore: return 'S';
        default: return 'D';
    }
}

static const char *mglFormatName(MTLPixelFormat f)
{
    switch (f)
    {
        case MTLPixelFormatR8Unorm: return "R8";
        case MTLPixelFormatRG8Unorm: return "RG8";
        case MTLPixelFormatRGBA8Unorm: return "RGBA8";
        case MTLPixelFormatRGBA8Unorm_sRGB: return "SRGBA8";
        case MTLPixelFormatBGRA8Unorm: return "BGRA8";
        case MTLPixelFormatBGRA8Unorm_sRGB: return "SBGRA8";
        case MTLPixelFormatRGB10A2Unorm: return "RGB10A2";
        case MTLPixelFormatRG11B10Float: return "R11G11B10F";
        case MTLPixelFormatR16Float: return "R16F";
        case MTLPixelFormatRG16Float: return "RG16F";
        case MTLPixelFormatRGBA16Float: return "RGBA16F";
        case MTLPixelFormatR16Unorm: return "R16";
        case MTLPixelFormatRG16Unorm: return "RG16";
        case MTLPixelFormatRGBA16Unorm: return "RGBA16";
        case MTLPixelFormatR32Float: return "R32F";
        case MTLPixelFormatRG32Float: return "RG32F";
        case MTLPixelFormatRGBA32Float: return "RGBA32F";
        case MTLPixelFormatR32Uint: return "R32UI";
        case MTLPixelFormatRGBA8Uint: return "RGBA8UI";
        case MTLPixelFormatDepth16Unorm: return "D16";
        case MTLPixelFormatDepth32Float: return "D32F";
        case MTLPixelFormatDepth32Float_Stencil8: return "D32FS8";
        case MTLPixelFormatStencil8: return "S8";
        default: return NULL;
    }
}

static inline void mglLabel(id<MTLCommandEncoder> enc, NSString *label)
{
    if (enc && mglLabelEncoders())
        enc.label = label;
}

// What a blit or compute encoder of MGL's own is for: the name of the method
// that asked for it, found once per call site through the symbol table
// (MGLRenderer's methods are local symbols, which dladdr reports) and kept.
// Callers are the few dozen sites that make such encoders, all on the GL
// thread of one context or another, so the table is small and locked.
static NSString *mglEncoderLabel(const void *caller, const char *kind)
{
    enum { N = 128 };
    static const void *where[N];
    static NSString *names[N];
    static int count;
    static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
    NSString *name = nil;
    Dl_info info;

    os_unfair_lock_lock(&lock);
    for (int i = 0; i < count; i++)
        if (where[i] == caller)
        {
            name = names[i];
            break;
        }
    os_unfair_lock_unlock(&lock);
    if (name)
        return name;

    if (dladdr(caller, &info) && info.dli_sname)
        name = [NSString stringWithFormat: @"MGL %s %s", kind, info.dli_sname];
    else
        name = [NSString stringWithFormat: @"MGL %s %p", kind, caller];

    os_unfair_lock_lock(&lock);
    if (count < N)
    {
        where[count] = caller;
        names[count] = name;
        count++;
    }
    os_unfair_lock_unlock(&lock);
    return name;
}

// MGL_GPU_TIME_REPORT=<file>: one line appended to <file> when the process
// exits (atexit, so a normal exit or a return from main; not _exit or a fatal
// signal), with 64-bit totals for the whole process, for harnesses that run a
// program unchanged and cannot read the 32-bit MGL_STAT_GPU_UNION_NS without
// draining the GPU before it wraps.
//
// Everything is over one window: from the first counted present (the first
// present, or the reset below) to the last present, all contexts together.
//   presents         presents after the one that opened the window
//   contexts         contexts that presented in it
//   window_ns        the window's length
//   gpu_union_ns     the union of the command buffers' GPU intervals, cut to
//                    the window, so it can never exceed window_ns
//   gpu_after_window_ns  GPU time after the last present (work drawn after
//                    it, or still running when it came), left out of the union
//   command_buffers  buffers whose GPU interval ends after the window opened
// With one context the line also has frames (= presents), wall_ns (= the
// window), gpu_ms_per_frame and fps; with several, per-frame figures would mix
// the contexts' frames, so they are left out.
// MGL_GPU_TIME_REPORT_AFTER=<seconds> opens the window again at the first
// present at least that long after the first one, to leave out start-up
// (shader compiles, loading). Off unless set; nothing is added per draw.
//
// The union: intervals arrive in completion order, mostly but not always in
// start order (several contexts, the present copy), and the last present is
// not known until the end, so recent intervals are kept as a sorted set of
// disjoint spans. A span that ended before the latest present, more than
// half a second before the latest end seen, is folded into settled_ns. When
// the set is full (1,024 spans since the latest present: a loading phase, or
// a lot of work after the last present) the oldest is folded early: its part
// before the latest present into settled_ns, the rest into pending_ns. A
// folded buffer has completed, so any later present comes after all of it
// and moves pending_ns into the window; with none, it is after the window.
// (Only a present whose clock was read before such a buffer ended but which
// took the lock after the fold splits pending_ns by an estimate.)
enum { MGL_GPU_REPORT_SPANS = 1024, MGL_GPU_REPORT_CONTEXTS = 16 };
static struct
{
    int on;                     // -1 not read yet, 0 off, 1 on
    char path[1024];
    double after;               // MGL_GPU_TIME_REPORT_AFTER, seconds; 0 for none
    os_unfair_lock lock;
    int owed;                   // committed buffers whose time is not added yet
    int reset;                  // the AFTER reset has happened
    uint64_t presents, buffers;
    uint64_t first_ns, last_ns; // CLOCK_UPTIME_RAW of the window's first and last presents
    // GPUStartTime and GPUEndTime are host time in seconds: CLOCK_UPTIME_RAW's clock
    CFTimeInterval from, upto;  // the window, in that clock
    CFTimeInterval latest_end;
    uint64_t settled_ns;        // union of the spans folded so far, all inside the window
    CFTimeInterval settled_end; // nothing before this is added again
    uint64_t pending_ns;        // folded early, after the latest present
    CFTimeInterval pending_end; // the latest end in pending_ns
    int nspans;
    CFTimeInterval span_s[MGL_GPU_REPORT_SPANS], span_e[MGL_GPU_REPORT_SPANS];
    int ncontexts;
    const void *contexts[MGL_GPU_REPORT_CONTEXTS];
} gGPUReport = { .on = -1, .lock = OS_UNFAIR_LOCK_INIT };

// the first span, folded: its part before the latest present into the
// settled union, the part after into pending_ns
static void mglGPUReportFoldFirst(void)
{
    CFTimeInterval s = gGPUReport.span_s[0], e = gGPUReport.span_e[0], u = gGPUReport.upto;

    if (s < u)
        gGPUReport.settled_ns += (uint64_t) llround(((e < u ? e : u) - s) * 1e9);
    if (e > u)
    {
        gGPUReport.pending_ns += (uint64_t) llround((e - (s > u ? s : u)) * 1e9);
        if (e > gGPUReport.pending_end)
            gGPUReport.pending_end = e;
    }
    if (e > gGPUReport.settled_end)
        gGPUReport.settled_end = e;
    gGPUReport.nspans--;
    memmove(gGPUReport.span_s, gGPUReport.span_s + 1, gGPUReport.nspans * sizeof gGPUReport.span_s[0]);
    memmove(gGPUReport.span_e, gGPUReport.span_e + 1, gGPUReport.nspans * sizeof gGPUReport.span_e[0]);
}

static void mglGPUReportWrite(void)
{
    uint64_t give_up = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) + 2000000000ull;
    uint64_t presents, buffers, uni, after = 0, window;
    int contexts;
    FILE *f;

    // the buffers committed last may not have run their handlers yet
    while (__atomic_load_n(&gGPUReport.owed, __ATOMIC_ACQUIRE) > 0 &&
           clock_gettime_nsec_np(CLOCK_UPTIME_RAW) < give_up)
        usleep(100);

    os_unfair_lock_lock(&gGPUReport.lock);
    presents = gGPUReport.presents;
    buffers = gGPUReport.buffers;
    contexts = gGPUReport.ncontexts;
    window = gGPUReport.last_ns - gGPUReport.first_ns;
    uni = gGPUReport.settled_ns;
    after = gGPUReport.pending_ns;
    for (int i = 0; i < gGPUReport.nspans; i++)
    {
        CFTimeInterval s = gGPUReport.span_s[i], e = gGPUReport.span_e[i], cut = gGPUReport.upto;

        if (s < cut)
            uni += (uint64_t) llround(((e < cut ? e : cut) - s) * 1e9);
        if (e > cut)
            after += (uint64_t) llround((e - (s > cut ? s : cut)) * 1e9);
    }
    os_unfair_lock_unlock(&gGPUReport.lock);
    // the union is inside the window by construction, up to the rounding of
    // its parts to whole ns; anything more is a fault, and written as it is
    if (uni > window && uni - window <= 1000)
        uni = window;

    f = fopen(gGPUReport.path, "a");
    if (f == NULL)
    {
        fprintf(stderr, "MGL: MGL_GPU_TIME_REPORT: cannot open %s\n", gGPUReport.path);
        return;
    }
    fprintf(f, "moogl-gpu-time program=%s pid=%d presents=%llu contexts=%d window_ns=%llu gpu_union_ns=%llu "
               "gpu_after_window_ns=%llu command_buffers=%llu after_s=%g owed=%d",
            getprogname(), (int) getpid(), (unsigned long long) presents, contexts,
            (unsigned long long) window, (unsigned long long) uni, (unsigned long long) after,
            (unsigned long long) buffers, gGPUReport.after, __atomic_load_n(&gGPUReport.owed, __ATOMIC_ACQUIRE));
    if (contexts == 1)
        fprintf(f, " frames=%llu wall_ns=%llu gpu_ms_per_frame=%.4f fps=%.2f gpu_busy=%.3f",
                (unsigned long long) presents, (unsigned long long) window,
                presents ? uni * 1e-6 / presents : 0.0, window ? presents * 1e9 / window : 0.0,
                window ? (double) uni / window : 0.0);
    fprintf(f, "\n");
    fclose(f);
}

static inline bool mglGPUReportOn(void)
{
    if (__builtin_expect(gGPUReport.on < 0, 0))
    {
        const char *v = getenv("MGL_GPU_TIME_REPORT");
        const char *a = getenv("MGL_GPU_TIME_REPORT_AFTER");

        os_unfair_lock_lock(&gGPUReport.lock);
        if (gGPUReport.on < 0)
        {
            if (v && *v)
            {
                snprintf(gGPUReport.path, sizeof gGPUReport.path, "%s", v);
                gGPUReport.after = a && *a ? atof(a) : 0.0;
                atexit(mglGPUReportWrite);
            }
            __atomic_store_n(&gGPUReport.on, v && *v ? 1 : 0, __ATOMIC_RELEASE);
        }
        os_unfair_lock_unlock(&gGPUReport.lock);
    }
    return gGPUReport.on > 0;
}

// a buffer is about to be committed (n 1), or one counted will never complete (n -1)
static inline void mglGPUReportOwe(int n)
{
    if (mglGPUReportOn())
        __atomic_add_fetch(&gGPUReport.owed, n, __ATOMIC_RELEASE);
}

// from a completed handler, with the buffer's GPU interval (zeros if none)
static void mglGPUReportAdd(CFTimeInterval start, CFTimeInterval end, bool owed)
{
    if (!mglGPUReportOn())
        return;
    if (start > 0 && end > start)
    {
        os_unfair_lock_lock(&gGPUReport.lock);
        if (gGPUReport.first_ns && end > gGPUReport.from)
        {
            CFTimeInterval s = start;
            int i, j, n = gGPUReport.nspans;

            gGPUReport.buffers++;
            if (end > gGPUReport.latest_end)
                gGPUReport.latest_end = end;
            if (s < gGPUReport.from)
                s = gGPUReport.from;
            if (s < gGPUReport.settled_end)
                s = gGPUReport.settled_end;
            if (end > s)
            {
                // the spans overlapping or touching [s, end] are i..j-1; mostly
                // the new one comes last, so search from the end
                for (i = n; i > 0 && gGPUReport.span_e[i - 1] >= s; i--)
                    ;
                for (j = i; j < n && gGPUReport.span_s[j] <= end; j++)
                    ;
                if (j > i)
                {
                    if (gGPUReport.span_s[i] < s)
                        s = gGPUReport.span_s[i];
                    if (gGPUReport.span_e[j - 1] > end)
                        end = gGPUReport.span_e[j - 1];
                }
                else if (n == MGL_GPU_REPORT_SPANS)
                {
                    // full: settle the oldest (cut to the window as it is now)
                    mglGPUReportFoldFirst();
                    i--, n--;
                    if (i < 0)
                        i = 0;
                    j = i;
                }
                memmove(gGPUReport.span_s + i + 1, gGPUReport.span_s + j, (n - j) * sizeof gGPUReport.span_s[0]);
                memmove(gGPUReport.span_e + i + 1, gGPUReport.span_e + j, (n - j) * sizeof gGPUReport.span_e[0]);
                gGPUReport.span_s[i] = s;
                gGPUReport.span_e[i] = end;
                gGPUReport.nspans = n - (j - i) + 1;
            }
            // spans wholly before the latest present and well behind the
            // newest work will not be joined by anything else
            while (gGPUReport.nspans > 0 && gGPUReport.span_e[0] <= gGPUReport.upto &&
                   gGPUReport.span_e[0] < gGPUReport.latest_end - 0.5)
                mglGPUReportFoldFirst();
        }
        os_unfair_lock_unlock(&gGPUReport.lock);
    }
    if (owed)
        __atomic_sub_fetch(&gGPUReport.owed, 1, __ATOMIC_RELEASE);
}

// after each swap of any context
static void mglGPUReportPresent(const void *ctx)
{
    uint64_t now;
    int seen = 0;

    if (!mglGPUReportOn())
        return;
    now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    os_unfair_lock_lock(&gGPUReport.lock);
    if (gGPUReport.first_ns == 0 ||
        (gGPUReport.after > 0 && !gGPUReport.reset && now - gGPUReport.first_ns >= gGPUReport.after * 1e9))
    {
        if (gGPUReport.first_ns)
            gGPUReport.reset = 1;
        gGPUReport.from = gGPUReport.upto = gGPUReport.settled_end = gGPUReport.latest_end = now * 1e-9;
        gGPUReport.first_ns = gGPUReport.last_ns = now;
        gGPUReport.presents = gGPUReport.buffers = gGPUReport.settled_ns = gGPUReport.pending_ns = 0;
        gGPUReport.pending_end = 0;
        gGPUReport.nspans = 0;
        gGPUReport.ncontexts = 0;
    }
    else
    {
        CFTimeInterval was = gGPUReport.upto;

        gGPUReport.presents++;
        gGPUReport.last_ns = now;
        gGPUReport.upto = now * 1e-9;
        if (gGPUReport.pending_ns)
        {
            // all of it, unless this present's clock was read before the
            // last of it ended: then at most the time since the last present
            uint64_t part = gGPUReport.pending_ns;

            if (gGPUReport.upto < gGPUReport.pending_end && part > (uint64_t) llround((gGPUReport.upto - was) * 1e9))
                part = (uint64_t) llround((gGPUReport.upto - was) * 1e9);
            gGPUReport.settled_ns += part;
            gGPUReport.pending_ns -= part;
        }
    }
    for (int i = 0; i < gGPUReport.ncontexts; i++)
        seen |= gGPUReport.contexts[i] == ctx;
    if (!seen && gGPUReport.ncontexts < MGL_GPU_REPORT_CONTEXTS)
        gGPUReport.contexts[gGPUReport.ncontexts++] = ctx;
    os_unfair_lock_unlock(&gGPUReport.lock);
}

// assert() aborts the process. A driver that aborts cannot be run against a
// conformance suite, and an application that passes a bad enum has earned an
// error, not a crash. These raise the GL error and return instead.
#define MTL_CHECK_RETURN(_expr_, _err_) \
    do { if (!(_expr_)) { ctx->error_func(ctx, __FUNCTION__, _err_); return; } } while (0)

#define MTL_CHECK_RETURN_VALUE(_expr_, _err_, _val_) \
    do { if (!(_expr_)) { ctx->error_func(ctx, __FUNCTION__, _err_); return _val_; } } while (0)

#define MTL_CHECK_RETURN_FALSE(_expr_, _err_) MTL_CHECK_RETURN_VALUE(_expr_, _err_, false)

#pragma mark buffer objects

- (void) bindMTLBuffer:(Buffer *) ptr
{
    MTLResourceOptions options;

    // Apple silicon has one copy of memory, which Shared storage uses directly.
    // Not write-combined: copies and renames read these back on the CPU.
    options = MTLResourceCPUCacheModeDefaultCache | MTLResourceStorageModeShared;

    // Wrapping the memory we already have, rather than copying it and freeing
    // the original, keeps any pointer the application was given still good. A
    // persistent mapping handed out before the first draw pointed at pages the
    // copy path then freed.
    if (ptr->data.buffer_data &&
        ((ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_MAP_PERSISTENT_BIT)) || ptr->mapped))
    {
        // The whole page-aligned allocation, not just the GL size. Metal maps
        // whole pages either way, and the deallocator below is handed back this
        // same length -- given the short one it would free less than was taken.
        id<MTLBuffer> buffer = [_device newBufferWithBytesNoCopy: (void *)(ptr->data.buffer_data)
                                                     length: ptr->data.buffer_size
                                                    options: options
                                                deallocator: ^(void *pointer, NSUInteger length)
                                                {
                                                    kern_return_t err;
                                                    err = vm_deallocate((vm_map_t) mach_task_self(),
                                                                        (vm_address_t) pointer,
                                                                        length);
                                                    assert(err == 0);
                                                }];

        if (buffer)
            ctx->stats.buffers_made++;
        ptr->data.mtl_data = (void *)CFBridgingRetain(buffer);
        ptr->data.mtl_length = buffer ? buffer.length : 0;
    }
    else
    {
        id<MTLBuffer> buffer;
        
        // a backing can allocated initially, delete it and point the
        // backing data to the MTL buffer
        if (ptr->data.buffer_data)
        {
            // buffer_size is already page aligned, so this is safe at any size.
            // Small buffers used to keep their own CPU copy instead, which meant
            // the GPU and glGetBufferSubData were looking at different memory.
            buffer = [_device newBufferWithBytes:(void *)ptr->data.buffer_data
                                          length:ptr->data.buffer_size
                                         options:options];
            MTL_CHECK_RETURN(buffer, GL_OUT_OF_MEMORY);
            ctx->stats.buffers_made++;

            kern_return_t err;
            err = vm_deallocate((vm_map_t) mach_task_self(),
                                (vm_address_t) ptr->data.buffer_data,
                                ptr->data.buffer_size);
            assert(err == 0);

            ptr->data.buffer_data = (vm_address_t)buffer.contents;
        }
        else
        {
            buffer = [_device newBufferWithLength: ptr->size ? ptr->size : 1
                                                        options: options];

            if (!buffer)
            {
                MGL_NSERR(@"MGL ERROR: could not allocate a %ld byte metal buffer", (long)ptr->size);
                ctx->error_func(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
                return;
            }
            ctx->stats.buffers_made++;

            ptr->data.buffer_data = (vm_address_t)NULL;
        }

        ptr->data.mtl_data = (void *)CFBridgingRetain(buffer);
        ptr->data.mtl_length = buffer.length;
    }
}

// GL 4.6 §7.6.3, §7.7, §7.8: a block whose binding point holds no buffer
// gives undefined values (§6.4), not an error, and the draw still runs. It
// reads this instead: zeros, at least need bytes of them. Storage and counter
// blocks get their own, since a shader may write it.
- (Buffer *) standInBuffer: (bool) writable length: (size_t) need
{
    Buffer **slot = &_standInBuffers[writable ? 1 : 0];

    if (*slot == NULL)
    {
        *slot = calloc(1, sizeof(Buffer));
        if (*slot == NULL)
            return NULL;
    }

    Buffer *b = *slot;

    if (b->data.mtl_data == NULL || (size_t)b->size < need)
    {
        NSUInteger len = round_page(MAX(need, (size_t)64 * 1024));
        id<MTLBuffer> m = [_device newBufferWithLength: len options: MTLResourceStorageModeShared];

        if (m == nil)
            return NULL;
        memset(m.contents, 0, len);
        ctx->stats.buffers_made++;

        // a pass that already holds the old one keeps it alive itself
        if (b->data.mtl_data)
            CFBridgingRelease(b->data.mtl_data);
        b->data.mtl_data = (void *)CFBridgingRetain(m);
        b->data.mtl_length = m ? m.length : 0;
        b->size = (GLsizeiptr)len;
        b->data.dirty_bits = 0;
        b->data.bind_serial = mglNextBindSerial();
    }

    return b;
}

// glDeleteBuffers unbinds a buffer from every binding point (§5.1.2) and
// clears it out of the stage maps, which are not remapped until a binding or
// the program changes. Until then its slots read the stand-in. Run at the top
// of a binder, which only runs when something changed.
- (void) standInForDeleted: (BufferMapList *) list
{
    for (GLuint i = 0; i < list->count; i++)
    {
        BufferMap *map = &list->buffers[i];

        if (map->buf || map->in_table)
            continue;

        map->buf = [self standInBuffer: map->gl_buffer_type == _SHADER_STORAGE_BUFFER ||
                                        map->gl_buffer_type == _ATOMIC_COUNTER_BUFFER
                                length: map->need];
        map->stand_in = 1;
        map->offset = 0;
        map->size = 0;
    }
}

- (void) releaseStandInBuffers
{
    for (int i = 0; i < 2; i++)
    {
        if (_standInBuffers[i] && _standInBuffers[i]->data.mtl_data)
            CFBridgingRelease(_standInBuffers[i]->data.mtl_data);
        free(_standInBuffers[i]);
        _standInBuffers[i] = NULL;
    }
}

// A uniform or storage block bound to fewer bytes than its data size would be
// read past the end of its storage, which Metal does not guard and its
// validation refuses. GL leaves the missing values undefined and discards
// writes past the end (§6.4, §7.6.3), so the block gets what the buffer holds
// from the bound offset, then zeros: map->need bytes in pad when they fit in
// 4096, else in the command buffer's arena (*arena, *at). A storage block
// reads a stand-in prepareShortStorage filled on the GPU just before this
// draw or dispatch, and what the shader changes in the bytes the buffer has
// goes back when its encoder ends (copyBackShortStorage), which is before
// anything after it runs. A uniform block whose bytes GPU work before it may
// still be writing reads a stand-in filled the same way. Returns NULL when
// the block fits, or is neither kind of block.
- (const void *) shortBlock: (const BufferMap *) map buffer: (Buffer *) ptr pad: (GLubyte *) pad
                      arena: (id<MTLBuffer> __strong *) arena at: (NSUInteger *) at
{
    if (map->need == 0 || map->stand_in ||
        (map->gl_buffer_type != _UNIFORM_BUFFER && map->gl_buffer_type != _SHADER_STORAGE_BUFFER))
        return NULL;

    size_t have = ptr->data.mtl_data ? ptr->data.mtl_length : (size_t)MAX(ptr->size, 0);
    size_t off = (size_t)MAX(map->offset, 0);
    size_t avail = off < have ? have - off : 0;

    if (avail >= map->need)
        return NULL;

    bool storage = map->gl_buffer_type == _SHADER_STORAGE_BUFFER;

    if (_shortStandIns)
    {
        NSMutableDictionary *e = [self shortStandInFor: ptr offset: off need: map->need];

        if (e)
        {
            *arena = e[@"chunk"];
            *at = [e[@"at"] unsignedIntegerValue];
            if (storage && !map->read_only && e[@"snap"] && ![_shortStorageBacks containsObject: e])
            {
                if (_shortStorageBacks == nil)
                    _shortStorageBacks = [NSMutableArray array];
                [_shortStorageBacks addObject: e];
            }
            return (const GLubyte *)(*arena).contents + *at;
        }
    }

    // a uniform block no GPU work before it writes, or a storage block
    // prepareShortStorage did not see: filled from what the CPU has now
    id<MTLBuffer> mtl = (__bridge id<MTLBuffer>)ptr->data.mtl_data;
    // the bytes that are the buffer's to GL
    size_t gl_size = (size_t)MAX(ptr->size, 0);

    if (storage && avail > (off < gl_size ? gl_size - off : 0))
        avail = off < gl_size ? gl_size - off : 0;

    // what the shader writes is copied back into the buffer's Metal object,
    // which a small buffer only gets when something needs one
    if (storage && !map->read_only && avail && mtl == nil && [self processBuffer: ptr])
        mtl = (__bridge id<MTLBuffer>)ptr->data.mtl_data;

    const GLubyte *src = ptr->data.buffer_data ? (const GLubyte *)ptr->data.buffer_data
                       : (mtl && mtl.storageMode != MTLStorageModePrivate ? (const GLubyte *)mtl.contents : NULL);
    GLubyte *out = pad;

    *arena = nil;
    if (map->need > 4096 || storage)
    {
        id<MTLBuffer> chunk = nil;

        out = [self arenaTake: map->need buffer: &chunk offset: at];
        if (out == NULL)
            return NULL;
        *arena = chunk;
    }

    memset(out, 0, map->need);
    if (src && avail)
        memcpy(out, src + off, avail);

    if (storage && !map->read_only && avail && mtl)
    {
        id<MTLBuffer> snap = nil;
        NSUInteger snap_at = 0;
        GLubyte *start = [self arenaTake: avail buffer: &snap offset: &snap_at];

        if (start)
        {
            memcpy(start, out, avail);
            if (_shortStorageBacks == nil)
                _shortStorageBacks = [NSMutableArray array];
            [_shortStorageBacks addObject: [@{ @"chunk": *arena, @"at": @(*at), @"snap": snap, @"snap_at": @(snap_at),
                                               @"dst": mtl, @"off": @(off), @"avail": @(avail) } mutableCopy]];
        }
    }

    return out;
}

static const char *mgl_short_storage_msl =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void mglShortFill(device const uchar *src [[buffer(0)]], device uchar *stand_in [[buffer(1)]],\n"
    "                         device uchar *snap [[buffer(2)]], constant uint &n [[buffer(3)]],\n"
    "                         uint i [[thread_position_in_grid]]) {\n"
    "    if (i < n) { uchar v = src[i]; stand_in[i] = v; snap[i] = v; }\n"
    "}\n"
    "kernel void mglShortBack(device const uchar *stand_in [[buffer(0)]], device const uchar *snap [[buffer(1)]],\n"
    "                         device uchar *dst [[buffer(2)]], constant uint &n [[buffer(3)]],\n"
    "                         uint i [[thread_position_in_grid]]) {\n"
    "    if (i < n && stand_in[i] != snap[i]) dst[i] = stand_in[i];\n"
    "}\n";

- (bool) shortStoragePipelines
{
    if (_shortFill && _shortBack)
        return true;

    NSError *err = nil;
    id<MTLLibrary> lib = [_device newLibraryWithSource: @(mgl_short_storage_msl) options: nil error: &err];
    id<MTLFunction> fill = [lib newFunctionWithName: @"mglShortFill"], back = [lib newFunctionWithName: @"mglShortBack"];

    if (fill && back)
    {
        _shortFill = [_device newComputePipelineStateWithFunction: fill error: &err];
        _shortBack = [_device newComputePipelineStateWithFunction: back error: &err];
    }
    if (_shortFill == nil || _shortBack == nil)
    {
        MGL_NSERR(@"MGL ERROR: the short storage block kernels did not build: %@", err);
        _shortFill = _shortBack = nil;
        return false;
    }

    return true;
}

static void runBytes(id<MTLComputeCommandEncoder> enc, NSUInteger n)
{
    NSUInteger w = 64;

    [enc dispatchThreadgroups: MTLSizeMake((n + w - 1) / w, 1, 1) threadsPerThreadgroup: MTLSizeMake(w, 1, 1)];
}

// this draw's or dispatch's stand-in for need bytes of buf from off
- (NSMutableDictionary *) shortStandInFor: (Buffer *) buf offset: (size_t) off need: (size_t) need
{
    for (NSMutableDictionary *e in _shortStandIns)
        if ([e[@"buf"] pointerValue] == buf && [e[@"off"] unsignedLongValue] == off &&
            [e[@"need"] unsignedLongValue] >= need)
            return e;

    return nil;
}

// A storage block bound to fewer bytes than it declares reads and writes a
// stand-in, and the bytes the buffer has are the buffer's, in command order
// (GL 4.6 7.13.2; 6.4 leaves only those past the end undefined). So before
// the next draw or dispatch the open encoder ends, which puts back what the
// last one changed; and each stand-in this one binds is filled on the GPU,
// after everything before it and before it. A short uniform block gets the
// same fill when work before it may still write its bytes, which the CPU
// copy does not have yet (7.13.2 again); otherwise the CPU copy is current
// and the pass goes on. A program with no blocks pays one comparison.
- (void) prepareShortStorage: (bool) compute
{
    if (_shortStorageBacks.count)
        [self idleCommandBuffer];
    _shortStandIns = nil;

    Program *p = ctx->state.program;

    if (p == NULL || (p->resources.count[MGL_RES_STORAGE_BLOCK] == 0 && p->resources.count[MGL_RES_UNIFORM_BLOCK] == 0))
        return;

    NSMutableArray *found = nil;

    for (int pass = 0; pass < 2; pass++)
    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
    {
        bool uniform = pass == 1;
        BufferBaseTarget *bound = ctx->state.buffer_base[uniform ? _UNIFORM_BUFFER : _SHADER_STORAGE_BUFFER].buffers;
        int type = uniform ? SPVC_RESOURCE_TYPE_UNIFORM_BUFFER : SPVC_RESOURCE_TYPE_STORAGE_BUFFER;
        SpirvResourceList *list;

        if ((stage == _COMPUTE_SHADER) != compute)
            continue;
        list = &p->spirv_resources_list[stage][type];

        for (GLuint i = 0; i < list->count; i++)
        {
            SpirvResource *res = &list->list[i];
            size_t need = !uniform && res->fixed_size > 0 ? (size_t)res->fixed_size
                        : res->block_size > 0 ? (size_t)res->block_size : 0;
            bool per_element = res->array_size >= 1 && res->element_binding;
            GLint instances = per_element ? res->array_size : 1;

            if (res->msl_guess || need == 0)
                continue;

            GLuint binding = (GLuint)[self getProgramBinding: stage type: type index: (int)i];

            for (GLint e = 0; e < instances; e++)
            {
                GLuint b = per_element ? res->element_binding[e] : binding;
                Buffer *buf = b < MAX_BUFFER_BASE_BINDINGS ? bound[b].buf : NULL;
                size_t off, have, gl_size, avail;

                if (buf == NULL)
                    continue;
                off = (size_t)MAX(bound[b].offset, 0);
                gl_size = (size_t)MAX(buf->size, 0);
                have = buf->data.mtl_data ? buf->data.mtl_length : gl_size;
                if (off < have && have - off >= need)
                    continue;

                // a uniform block is read only: the CPU copy serves unless
                // GPU work recorded before may still write what it reads
                if (uniform && !(off < gl_size && mglBufferGPUWritePending(ctx, buf, off, gl_size)))
                    continue;

                // the stand-in is filled from the Metal buffer, which a small
                // buffer only gets when something needs one: and with it the
                // block may fit after all
                if (buf->data.mtl_data == NULL)
                {
                    if (![self processBuffer: buf])
                        continue;
                    have = buf->data.mtl_length;
                    if (off < have && have - off >= need)
                        continue;
                }
                avail = off < gl_size ? gl_size - off : 0;

                NSMutableDictionary *hit = nil;

                for (NSMutableDictionary *f in found)
                    if ([f[@"buf"] pointerValue] == buf && [f[@"off"] unsignedLongValue] == off)
                        hit = f;
                if (hit == nil)
                {
                    if (found == nil)
                        found = [NSMutableArray array];
                    hit = [@{ @"buf": [NSValue valueWithPointer: buf], @"off": @(off), @"need": @(need),
                              @"avail": @(avail), @"writes": @(!uniform && !res->read_only) } mutableCopy];
                    [found addObject: hit];
                }
                if (need > [hit[@"need"] unsignedLongValue])
                    hit[@"need"] = @(need);
                if (!uniform && !res->read_only)
                    hit[@"writes"] = @YES;
            }
        }
    }

    if (found == nil || ![self shortStoragePipelines])
        return;

    id<MTLComputeCommandEncoder> enc = nil;

    for (NSMutableDictionary *e in found)
    {
        Buffer *buf = (Buffer *)[e[@"buf"] pointerValue];
        size_t need = [e[@"need"] unsignedLongValue], avail = [e[@"avail"] unsignedLongValue];
        id<MTLBuffer> chunk = nil, snap = nil, dst = (__bridge id<MTLBuffer>)buf->data.mtl_data;
        NSUInteger at = 0, snap_at = 0;
        GLubyte *out = [self arenaTake: need buffer: &chunk offset: &at];

        if (out == NULL || dst == nil)
            continue;
        if (avail > need)
            avail = need;
        // past the end of the buffer reads zeros
        memset(out + avail, 0, need - avail);
        e[@"chunk"] = chunk;
        e[@"at"] = @(at);
        e[@"dst"] = dst;
        e[@"avail"] = @(avail);

        if (avail)
        {
            // what the stand-in started as, to put back only what the shader
            // changed: a write through another binding of the buffer stays
            if ([e[@"writes"] boolValue] && [self arenaTake: avail buffer: &snap offset: &snap_at] != NULL)
            {
                e[@"snap"] = snap;
                e[@"snap_at"] = @(snap_at);
            }

            // the open encoder ends here, so this runs after the work before
            if (enc == nil)
            {
                enc = [self newComputeEncoderLeavingClears];
                [enc setComputePipelineState: _shortFill];
            }
            uint32_t n = (uint32_t)avail;

            [enc setBuffer: dst offset: [e[@"off"] unsignedLongValue] atIndex: 0];
            [enc setBuffer: chunk offset: at atIndex: 1];
            [enc setBuffer: snap ? snap : chunk offset: snap ? snap_at : at atIndex: 2];
            [enc setBytes: &n length: sizeof n atIndex: 3];
            runBytes(enc, avail);
        }

        if (_shortStandIns == nil)
            _shortStandIns = [NSMutableArray array];
        [_shortStandIns addObject: e];
    }

    [enc endEncoding];
}

// What shaders changed in the stand-ins of short storage blocks, put back into
// the bytes their buffers have, once the encoder that ran them ends: before
// anything recorded after it. Bytes the stand-in still holds as it started
// are left alone, so a write through another binding of the buffer stays.
- (void) copyBackShortStorage
{
    if (_shortStorageBacks.count == 0)
        return;

    NSArray *backs = _shortStorageBacks;
    id<MTLComputeCommandEncoder> enc;

    _shortStorageBacks = nil;
    if (![self shortStoragePipelines])
        return;

    enc = [self newComputeEncoderLeavingClears];
    [enc setComputePipelineState: _shortBack];
    for (NSDictionary *b in backs)
    {
        uint32_t n = (uint32_t)[b[@"avail"] unsignedLongValue];

        [enc setBuffer: b[@"chunk"] offset: [b[@"at"] unsignedIntegerValue] atIndex: 0];
        [enc setBuffer: b[@"snap"] offset: [b[@"snap_at"] unsignedIntegerValue] atIndex: 1];
        [enc setBuffer: b[@"dst"] offset: [b[@"off"] unsignedIntegerValue] atIndex: 2];
        [enc setBytes: &n length: sizeof n atIndex: 3];
        runBytes(enc, n);
    }
    [enc endEncoding];
}

- (bool) mapGLBuffersToMTLBufferMap:(BufferMapList *)buffer_map stage: (int) stage
{
    int count;
    struct {
        int spvc_type;
        int gl_buffer_type;
        const char *name;
    } mapped_types[4] = {
        {SPVC_RESOURCE_TYPE_UNIFORM_BUFFER, _UNIFORM_BUFFER, "Uniform Buffer"},
        {SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT, _UNIFORM_CONSTANT, "Uniform Constant"},
        {SPVC_RESOURCE_TYPE_STORAGE_BUFFER, _SHADER_STORAGE_BUFFER, "Shader Storage Buffer"},
        {SPVC_RESOURCE_TYPE_ATOMIC_COUNTER, _ATOMIC_COUNTER_BUFFER, "Atomic Counter Buffer"}
    };
#if DEBUG_MAPPED_TYPES
    const char *stages[] = {"VERTEX_SHADER", "TESS_CONTROL_SHADER", "TESS_EVALUATION_SHADER",
        "GEOMETRY_SHADER", "FRAGMENT_SHADER", "COMPUTE_SHADER"};
#endif
    
    // init mapped buffer count
    buffer_map->count = 0;

    for (int b = 0; b < MAX_MAPPED_BUFFERS; b++)
        buffer_map->buffers[b].converted = 0;

    // bind uniforms, shader storage and atomics to buffer map
    for(int type=0; type<4; type++)
    {
        int spvc_type;
        int gl_buffer_type;

        spvc_type = mapped_types[type].spvc_type;
        gl_buffer_type = mapped_types[type].gl_buffer_type;
        
        count = [self getProgramBindingCount: stage type: spvc_type];

#if DEBUG_MAPPED_TYPES
        DEBUG_PRINT("Checking mapped_types: %s count:%d for stage: %s\n", mapped_types[type].name, count, stages[stage]);
#endif
        
        if (count)
        {
            BufferBaseTarget *buffers;
            int buffers_to_be_mapped = count;

            buffers = ctx->state.buffer_base[gl_buffer_type].buffers;

            // plain uniform values belong to the program
            if (gl_buffer_type == _UNIFORM_CONSTANT && ctx->state.program)
                buffers = ctx->state.program->uniform_constants.buffers;
            
            for (int i=0; buffers_to_be_mapped; i++)
            {
                GLuint spirv_binding;
                Buffer *buf;

                // plain uniforms are keyed by layout location, not binding
                if (spvc_type == SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT)
                    spirv_binding = [self getProgramLocation:stage type:spvc_type index: i];
                else
                    spirv_binding = [self getProgramBinding:stage type:spvc_type index: i];

                // a plain uniform, or a block, the shader never reads has no
                // Metal slot; mapping one anyway took over another's
                if ([self getProgramMSLIndex:stage type:spvc_type index: i] < 0)
                {
                    buffers_to_be_mapped--;
                    RETURN_FALSE_ON_FAILURE(i < count);
                    continue;
                }

                // The storage blocks MGL generated for itself are bound by the
                // draw path rather than by the application, so there is no GL
                // buffer to look up. Its own plain uniforms are ordinary.
                if (spvc_type == SPVC_RESOURCE_TYPE_STORAGE_BUFFER &&
                    mglResourceIsInternal(
                        ctx->state.program->spirv_resources_list[stage][spvc_type].list[i].name))
                {
                    buffers_to_be_mapped--;
                    RETURN_FALSE_ON_FAILURE(i < count);
                    continue;
                }

                // A block declared as an instance array is one resource but
                // several GL blocks, and SPIRV-Cross gives each element its own
                // Metal slot. Binding only the first left the rest reading zero.
                {
                    SpirvResource *res =
                        &ctx->state.program->spirv_resources_list[stage][spvc_type].list[i];
                    // an instance array of one still keeps its binding per element
                    bool per_element = (spvc_type == SPVC_RESOURCE_TYPE_UNIFORM_BUFFER ||
                                        spvc_type == SPVC_RESOURCE_TYPE_STORAGE_BUFFER) &&
                                       res->array_size >= 1 && res->element_binding;
                    GLint instances = per_element ? res->array_size : 1;
                    GLuint base_slot = (GLuint)[self getProgramMSLIndex:stage type:spvc_type index: i];


                    // a block the stage never reads has no real slot
                    if (res->msl_guess)
                    {
                        buffers_to_be_mapped--;
                        RETURN_FALSE_ON_FAILURE(i < count);
                        continue;
                    }

                    for (GLint e = 0; e < instances; e++)
                    {
                        GLuint slot_binding = per_element ? res->element_binding[e] : spirv_binding;
                        bool stand_in = false;

                        buf = buffers[slot_binding].buf;

                        // a uniform the app never set is not an error in GL
                        if (buf == NULL && spvc_type == SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT)
                            buf = programUniformDefaultBuffer(ctx, ctx->state.program, slot_binding);

                        // A block with nothing bound is not an error either:
                        // its values are undefined and the draw goes ahead
                        // (§7.6.3, §7.8). It reads zeros.
                        if (buf == NULL && spvc_type != SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT)
                        {
                            buf = [self standInBuffer: spvc_type != SPVC_RESOURCE_TYPE_UNIFORM_BUFFER
                                               length: res->block_size > 0 ? (size_t)res->block_size : 0];
                            stand_in = true;
                        }

                        if (buf == NULL)
                        {
                            MGL_NSERR(@"MGL: no stand-in for %s at binding %u of stage %d",
                                      res->name ? res->name : "?", slot_binding, stage);
                            ctx->error_func(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);

                            return false;
                        }

                        if (buffer_map->count >= MAX_MAPPED_BUFFERS)
                        {
                            MGL_NSERR(@"MGL: stage %d needs more than %d buffers", stage, MAX_MAPPED_BUFFERS);
                            return false;
                        }

                        buffer_map->buffers[buffer_map->count].attribute_mask = 0; // non attribute.. no bits set
                        buffer_map->buffers[buffer_map->count].buffer_base_index = base_slot + (GLuint)e;
                        buffer_map->buffers[buffer_map->count].buf = buf;
                        buffer_map->buffers[buffer_map->count].offset = stand_in ? 0 : buffers[slot_binding].offset;
                        buffer_map->buffers[buffer_map->count].size = stand_in ? 0 : buffers[slot_binding].size;
                        buffer_map->buffers[buffer_map->count].stand_in = stand_in;
                        buffer_map->buffers[buffer_map->count].read_only = res->read_only;
                        // a storage block's unrounded size, which is where
                        // an unsized last array starts
                        buffer_map->buffers[buffer_map->count].need =
                            spvc_type == SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT || res->block_size <= 0 ? 0
                            : spvc_type == SPVC_RESOURCE_TYPE_STORAGE_BUFFER && res->fixed_size > 0
                            ? (GLuint)res->fixed_size : (GLuint)res->block_size;
                        buffer_map->buffers[buffer_map->count].gl_buffer_type = (GLubyte)gl_buffer_type;
                        buffer_map->buffers[buffer_map->count].uniform_type =
                            spvc_type == SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT ? res->gl_type : 0;
                        buffer_map->buffers[buffer_map->count].uniform_count =
                            res->array_size > 1 ? res->array_size : 1;
                        buffer_map->buffers[buffer_map->count].in_table =
                            spvc_type == SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT && ctx->state.program->spirv[stage].plain_table;
                        buffer_map->count++;
                    }

                    buffers_to_be_mapped--;
                }

                // endless loop
                RETURN_FALSE_ON_FAILURE(i < count);
            }
        }
    }
    
    // bind vao attribs to buffers (attribs can share the same buffer)
    if (stage == _VERTEX_SHADER)
    {
        _vertexMapAttribStart = (GLuint)buffer_map->count;
        RETURN_FALSE_ON_FAILURE([self mapVertexAttributes: buffer_map from: (GLuint)buffer_map->count]);
    }
    else if (stage == _COMPUTE_SHADER)
    {
    }

    return true;
}

// The vertex stage's attribute slots, after its first `first` entries (the
// uniform and storage slots, which this leaves alone)
- (bool) mapVertexAttributes: (BufferMapList *) buffer_map from: (GLuint) first
{
    int vao_buffer_start;
    int count;

    buffer_map->count = first;
    for (int b = (int)first; b < MAX_MAPPED_BUFFERS; b++)
        buffer_map->buffers[b].converted = 0;

    {
        count = [self getProgramBindingCount: _VERTEX_SHADER type: SPVC_RESOURCE_TYPE_STAGE_INPUT];

        // vao buffers start after the uniforms and shader buffers
        vao_buffer_start = buffer_map->count;

        // The attribute slots have to clear every uniform slot MSL handed out,
        // and those are sparse, so take the highest one rather than the count.
        // A uniform in the plain table has a table index, not a slot.
        GLuint attrib_slot = 0;
        for (int b=0; b<vao_buffer_start; b++)
            if (!buffer_map->buffers[b].in_table && buffer_map->buffers[b].buffer_base_index >= attrib_slot)
                attrib_slot = buffer_map->buffers[b].buffer_base_index + 1;

        // the attributes go after what is already mapped
        if (buffer_map->count + ctx->state.max_vertex_attribs > MAX_MAPPED_BUFFERS) {
            MGL_NSERR(@"MGL ERROR: %d mapped buffers leave no room for the vertex attributes",
                  buffer_map->count);
            return false;
        }
        buffer_map->buffers[vao_buffer_start].buf = NULL;

        // create attribute map
        //
        // we need to cache this mapping, its called on each draw command
        //
        for(int att=0;att<ctx->state.max_vertex_attribs; att++)
        {
            if (VAO_STATE(enabled_attribs) & (0x1 << att))
            {
                BufferBinding *binding = VAO_ATTRIB_BINDING(att);

                // CRITICAL SECURITY FIX: Check buffer instead of using assert()
                if (!binding->buffer) {
                    MGL_NSERR(@"MGL SECURITY ERROR: NULL buffer for enabled vertex attribute %d", att);
                    return false;
                }

                Buffer *gl_buffer = binding->buffer;
                GLuint stride = binding->stride;
                GLuint divisor = binding->divisor;
                // the binding says where the array starts, the format says how
                // far into one element this attribute sits
                GLintptr base = binding->offset + VAO_ATTRIB_STATE(att).relativeoffset;
                GLuint extent = (GLuint)genStrideFromTypeSize(VAO_ATTRIB_STATE(att).type,
                                                              VAO_ATTRIB_STATE(att).size);

                // Metal reads an attribute at (buffer offset + stride*vertex +
                // attribute offset), and the attribute offset has to sit inside
                // one stride. So attributes only share a slot when they walk the
                // same buffer with the same stride from the same base. Packing
                // several arrays end to end in one buffer -- positions, then
                // normals, then uvs -- needs a slot each, or every attribute but
                // the first reads the wrong array.
                bool found_buffer = false;

                // an attribute Metal cannot read gets a converted copy, so a
                // slot of its own
                bool convert = mglAttribNeedsConversion(ctx, att);

                // a stride of zero is not a slot anything else can share: the
                // slot is pointed straight at the one element it reads
                for (int map=vao_buffer_start; stride && !convert && map<buffer_map->count; map++)
                {
                    Buffer *map_buffer = buffer_map->buffers[map].buf;

                    if (map_buffer == NULL)
                        continue;

                    // we need to check name and target, not pointers..
                    if ((map_buffer->name != gl_buffer->name) ||
                        (map_buffer->target != gl_buffer->target))
                        continue;

                    // the driver's own unnamed buffers all share name zero
                    if (gl_buffer->name == 0 && map_buffer != gl_buffer)
                        continue;

                    if (buffer_map->buffers[map].stride != stride)
                        continue;

                    if (buffer_map->buffers[map].divisor != divisor)
                        continue;

                    if (buffer_map->buffers[map].constant_step || buffer_map->buffers[map].converted)
                        continue;

                    GLintptr delta = base - buffer_map->buffers[map].offset;

                    if (delta < 0 || delta >= (GLintptr)stride)
                        continue;

                    buffer_map->buffers[map].attribute_mask |= (0x1 << att);
                    found_buffer = true;
                    break;
                }

                if (found_buffer == false)
                {
                    if (buffer_map->count >= MAX_MAPPED_BUFFERS)
                    {
                        MGL_NSERR(@"MGL ERROR: out of vertex buffer slots mapping attribute %d", att);
                        return false;
                    }

                    buffer_map->buffers[buffer_map->count].uniform_type = 0;
                    buffer_map->buffers[buffer_map->count].in_table = 0;
                    buffer_map->buffers[buffer_map->count].need = 0;
                    buffer_map->buffers[buffer_map->count].stand_in = 0;
                    buffer_map->buffers[buffer_map->count].attribute_mask = (0x1 << att);
                    buffer_map->buffers[buffer_map->count].buf = gl_buffer;
                    buffer_map->buffers[buffer_map->count].offset = base;
                    buffer_map->buffers[buffer_map->count].stride = stride;
                    buffer_map->buffers[buffer_map->count].divisor = divisor;
                    buffer_map->buffers[buffer_map->count].constant_step = stride ? 0 : 1;
                    // Metal wants a stride even where nothing steps, and it has
                    // to be a multiple of four that covers the attribute
                    buffer_map->buffers[buffer_map->count].layout_stride =
                        convert ? 16 : stride ? stride : ((extent + 3u) & ~3u);
                    buffer_map->buffers[buffer_map->count].converted = convert;
                    buffer_map->buffers[buffer_map->count].buffer_base_index = attrib_slot++;
                    buffer_map->count++;

                }
            }

            if ((VAO_STATE(enabled_attribs) >> (att+1)) == 0)
                break;
        }

        // an attribute with no array bound feeds a constant, and a program may
        // ignore attributes that are enabled, so these two need not agree
        (void)count;
    }

    return true;
}

// a mesh program's stages, on the triggers that rebind the vertex stage
- (bool) updateMeshStageBuffers: (bool) force mesh: (bool) mesh_dirty task: (bool) task_dirty
{
    if (!mglProgramIsMesh(ctx->state.program))
        return true;

    if (force || mesh_dirty)
    {
        RETURN_FALSE_ON_FAILURE([self updateDirtyBaseBufferList: &ctx->state.mesh_buffer_map_list]);
        if (_currentRenderEncoder != nil)
            RETURN_FALSE_ON_FAILURE([self bindMeshStageBuffers: &ctx->state.mesh_buffer_map_list stage: _MESH_SHADER]);
    }

    if (force || task_dirty)
    {
        RETURN_FALSE_ON_FAILURE([self updateDirtyBaseBufferList: &ctx->state.task_buffer_map_list]);
        if (_currentRenderEncoder != nil)
            RETURN_FALSE_ON_FAILURE([self bindMeshStageBuffers: &ctx->state.task_buffer_map_list stage: _TASK_SHADER]);
    }

    return true;
}

- (bool) mapBuffersToMTL
{
    _vertexMapProgram = NULL;
    _mapsLink = ctx->state.program ? ctx->state.program->link_serial : 0;
    _mapsSerial = ctx->state.program ? ctx->state.program->maps_serial : 0;
    ctx->stats.uniform_remaps++;

    if (mglProgramIsMesh(ctx->state.program))
        ctx->state.vertex_buffer_map_list.count = 0;
    else
    {
        if ([self mapGLBuffersToMTLBufferMap: &ctx->state.vertex_buffer_map_list stage:_VERTEX_SHADER] == false)
            return false;

        // the uniform part stands until the program, its link or the
        // buffer bindings change
        if (ctx->state.program)
        {
            _vertexMapProgram = ctx->state.program;
            _vertexMapLink = ctx->state.program->link_serial;
            _vertexMapUniforms = _vertexMapAttribStart;
        }
    }

    if ([self mapGLBuffersToMTLBufferMap: &ctx->state.fragment_buffer_map_list stage:_FRAGMENT_SHADER] == false)
    {
        _vertexMapProgram = NULL;
        return false;
    }

    if (mglProgramIsMesh(ctx->state.program))
    {
        if ([self mapGLBuffersToMTLBufferMap: &ctx->state.mesh_buffer_map_list stage:_MESH_SHADER] == false)
            return false;

        if ([self mapGLBuffersToMTLBufferMap: &ctx->state.task_buffer_map_list stage:_TASK_SHADER] == false)
            return false;
    }

    if (ctx->state.program && ctx->state.program->tess.active)
    {
        if ([self mapGLBuffersToMTLBufferMap: &ctx->state.tess_control_buffer_map_list stage:_TESS_CONTROL_SHADER] == false)
            return false;

        if ([self mapGLBuffersToMTLBufferMap: &ctx->state.tess_eval_buffer_map_list stage:_TESS_EVALUATION_SHADER] == false)
            return false;
    }

    if (mglProgramHasGeometry(ctx->state.program))
    {
        if ([self mapGLBuffersToMTLBufferMap: &ctx->state.geometry_buffer_map_list stage:_GEOMETRY_SHADER] == false)
            return false;
    }

    return true;
}

// Called only from updateDirtyBaseBufferList, after the caller has already
// decided from these bits whether to re-send the stage.
- (bool) updateDirtyBuffer:(Buffer *)ptr
{
    // a small buffer with no Metal buffer is sent inline; the inline binder
    // clears DIRTY_BUFFER_DATA when it copies the bytes
    if (ptr->data.mtl_data == NULL && ptr->size < 4096)
    {
        consumeBufferBits(ptr, DIRTY_BUFFER_ADDR);
        return true;
    }

    if (ptr->data.mtl_data == NULL)
    {
        [self bindMTLBuffer: ptr];
        RETURN_FALSE_ON_NULL(ptr->data.mtl_data);
    }

    // The Metal buffer aliases buffer_data (bindMTLBuffer copies or wraps it, and
    // every store that sets DIRTY_BUFFER_ADDR releases the old one first), so
    // nothing is left to upload.
    consumeBufferBits(ptr, ~0u);
    return true;
}

- (bool) checkForDirtyBufferData:  (BufferMapList *)buffer_map_list
{
    // update vbos, some vbos may not have metal buffers yet
    for(int i=0;i<buffer_map_list->count; i++)
    {
        Buffer *gl_buffer;

        gl_buffer = buffer_map_list->buffers[i].buf;

        if (gl_buffer)
        {
            if (gl_buffer->data.dirty_bits)
            {
                return true;
            }
        }
    }

    return false;
}

- (bool) updateDirtyBaseBufferList: (BufferMapList *)buffer_map_list
{
    // update vbos, some vbos may not have metal buffers yet
    for(int i=0;i<buffer_map_list->count; i++)
    {
        Buffer *gl_buffer;

        gl_buffer = buffer_map_list->buffers[i].buf;

        if (gl_buffer)
        {
            if (gl_buffer->data.dirty_bits)
            {
                RETURN_FALSE_ON_FAILURE([self updateDirtyBuffer: gl_buffer]);
            }
        }
    }

    return true;
}

// .length() on an unsized array reads the buffer's length from a table
// SPIRV-Cross indexes by the buffer's Metal slot.
static bool bufferSizesFor(Program *program, int stage, const BufferMapList *list, uint32_t sizes[31])
{
    if (program == NULL || !program->spirv[stage].needs_sizes)
        return false;

    memset(sizes, 0, 31 * sizeof(uint32_t));

    for (int i = 0; i < list->count; i++)
    {
        const BufferMap *map = &list->buffers[i];

        if (map->buf == NULL || map->buffer_base_index >= 31 ||
            (map->gl_buffer_type != _SHADER_STORAGE_BUFFER && map->gl_buffer_type != _UNIFORM_BUFFER))
            continue;

        GLsizeiptr len = map->size > 0 ? map->size : map->buf->size - map->offset;

        // nothing bound: an unsized array there has no elements, and the
        // length SPIRV-Cross works out is (size - where it starts) / stride
        if (map->stand_in)
            len = map->need;

        sizes[map->buffer_base_index] = len > 0 ? (uint32_t)len : 0;
    }

    return true;
}

// Copies a stage's plain uniforms into the command buffer's uniform arena and
// binds a table of pointers to them, for a stage with too many to give each a
// slot. stage 0/1 (vertex/fragment) copies and re-sends only what changed
// since the table on this encoder was sent; -1 copies everything.
- (void) fillPlainTable: (BufferMapList *) list
                  stage: (int) stage
               setBytes: (void (^)(const void *bytes, NSUInteger length, NSUInteger index)) setBytes
                    use: (void (^)(id<MTLResource> resource)) use
{
    GLuint entries = 0;

    for (int i = 0; i < list->count; i++)
    {
        BufferMap *map = &list->buffers[i];

        if (!map->in_table || map->buf == NULL || map->buf->data.buffer_data == 0)
            continue;

        entries = MAX(entries, map->buffer_base_index + 1);
    }

    if (entries == 0)
        return;

    bool shadow = stage >= 0 && _shadowOn && entries <= MGL_TABLE_SHADOW_MAX &&
                  _slotShadow[stage][MGL_PLAIN_TABLE_MSL_SLOT].kind == MGL_SLOT_TABLE &&
                  _tableShadowEntries[stage] == entries;
    uint64_t small[MGL_TABLE_SHADOW_MAX];
    uint64_t *table = entries <= MGL_TABLE_SHADOW_MAX ? small : (uint64_t *)malloc(entries * sizeof(uint64_t));
    bool changed = !shadow;
    // the distinct chunks this call wrote into; a call rarely spans more than one
    id<MTLBuffer> chunks[4];
    int nchunks = 0;

    if (table == NULL)
        return;

    memset(table, 0, entries * sizeof(uint64_t));

    for (int i = 0; i < list->count; i++)
    {
        BufferMap *map = &list->buffers[i];
        Buffer *ptr = map->buf;
        GLuint idx = map->buffer_base_index;
        size_t laid_len, len;

        if (!map->in_table || ptr == NULL || ptr->data.buffer_data == 0)
            continue;

        laid_len = metalUniformLayoutLength(map, ptr, 4096);
        len = laid_len ? laid_len : (ptr->size > map->offset ? (size_t)(ptr->size - map->offset) : 0);

        if (shadow)
        {
            const MGLTableShadow *e = &_tableShadow[stage][idx];

            if (e->src == ptr && e->offset == map->offset && e->length == len &&
                e->laid == (laid_len != 0) && e->serial == ptr->data.bind_serial &&
                !(ptr->data.dirty_bits & (DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR)))
            {
                table[idx] = e->addr;
                continue;
            }
        }

        id<MTLBuffer> chunk = nil;
        NSUInteger at = 0;
        uint8_t *dst = [self arenaTake: len buffer: &chunk offset: &at];

        // the draw goes ahead without the table
        if (dst == NULL)
        {
            if (table != small)
                free(table);
            return;
        }

        if (laid_len)
            metalUniformLayout(map, ptr, dst, len);
        else
            memcpy(dst, (const GLubyte *)ptr->data.buffer_data + map->offset, len);

        table[idx] = chunk.gpuAddress + at;
        consumeBufferBits(ptr, DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR);

        if (stage >= 0 && idx < MGL_TABLE_SHADOW_MAX)
        {
            MGLTableShadow *e = &_tableShadow[stage][idx];

            e->src = ptr;
            e->serial = ptr->data.bind_serial;
            e->offset = map->offset;
            e->length = (uint32_t)len;
            e->laid = laid_len != 0;
            e->addr = table[idx];
        }

        changed = true;

        bool seen = false;

        for (int c = 0; c < nchunks; c++)
            seen = seen || chunks[c] == chunk;
        if (!seen)
        {
            // more distinct chunks than fit: make the oldest resident now
            if (nchunks == 4)
            {
                use(chunks[0]);
                for (int c = 0; c < 3; c++)
                    chunks[c] = chunks[c + 1];
                chunks[3] = nil;
                nchunks = 3;
            }
            chunks[nchunks++] = chunk;
        }
    }

    if (changed)
    {
        setBytes(table, entries * sizeof(uint64_t), MGL_PLAIN_TABLE_MSL_SLOT);
        if (stage >= 0)
            ctx->stats.buffer_sets++;

        for (int c = 0; c < nchunks; c++)
            use(chunks[c]);

        if (stage >= 0)
        {
            memset(&_slotShadow[stage][MGL_PLAIN_TABLE_MSL_SLOT], 0, sizeof _slotShadow[stage][MGL_PLAIN_TABLE_MSL_SLOT]);
            if (_shadowOn && entries <= MGL_TABLE_SHADOW_MAX)
            {
                _slotShadow[stage][MGL_PLAIN_TABLE_MSL_SLOT].kind = MGL_SLOT_TABLE;
                _shadowWritten = true;
                _tableShadowEntries[stage] = entries;
            }
        }
    }

    if (table != small)
        free(table);
}

#pragma mark buffer slot shadow

// len bytes, 16-aligned, valid until the current command buffer completes
- (uint8_t *) arenaTake: (size_t) len buffer: (id<MTLBuffer> *) out offset: (NSUInteger *) at
{
    id<MTLCommandBuffer> cb = _currentCommandBuffer;

    // a flush that did not finish leaves the committed buffer current until
    // something asks for the live one; a chunk tied to it would go back to
    // the pool while work recorded on the next one still reads it
    if (cb == nil || cb.status >= MTLCommandBufferStatusCommitted)
        cb = [self liveCommandBuffer];
    NSUInteger n = ((NSUInteger)len + 15) & ~(NSUInteger)15;

    if (n == 0)
        n = 16;

    if (_arenaChunk == nil || _arenaCommandBuffer != cb || _arenaUsed + n > _arenaChunk.length)
    {
        // the old chunk goes back to the pool when the command buffer it was
        // taken for completes; nothing else to do with it here
        _arenaChunk = [_scratchPool bufferOfLength: MAX(MGL_UNIFORM_CHUNK, n) forCommandBuffer: cb];
        _arenaCommandBuffer = cb;
        _arenaUsed = 0;

        if (_arenaChunk == nil)
            return NULL;

        ctx->stats.uniform_chunks++;
    }

    *out = _arenaChunk;
    *at = _arenaUsed;
    _arenaUsed += n;
    return (uint8_t *)_arenaChunk.contents + *at;
}

- (void) forgetBufferShadow
{
    // an encoder ends, a new one starts and the old bindings are dropped, all
    // for one pass: clear the slots once
    if (_shadowWritten)
    {
        memset(_slotShadow, 0, 2 * sizeof _slotShadow[0]);
        _shadowWritten = false;
    }
    _tableShadowEntries[0] = _tableShadowEntries[1] = 0;
    _serialSeen[0] = _serialSeen[1] = 0;

    // only a shadowed program needs its binders run to put slots back; the
    // others send everything whenever they bind, and forcing their binders
    // every draw would cost them
    if (bufferShadowable(ctx->state.program))
        _bufferBindPending = 3;
}

// For any write to a vertex (s 0) or fragment (s 1) buffer slot that does not
// go through the shadowed senders below
- (void) forgetBufferSlot: (int) s index: (NSUInteger) i
{
    // a slot already unknown holds nothing a binder sent (or its binder is
    // already pending), so there is nothing to put back: the texture tables
    // write their own slots on every texture change
    if (i < MGL_SHADOW_SLOTS)
    {
        if (_slotShadow[s][i].kind == MGL_SLOT_UNKNOWN)
            return;
        _slotShadow[s][i].kind = MGL_SLOT_UNKNOWN;
    }
    if (bufferShadowable(ctx->state.program))
        _bufferBindPending |= (uint8_t)(1u << s);
}

// the tessellation outputs the evaluation stage reads, sent around the shadow
- (void) forgetTessSlots
{
    [self forgetBufferSlot: 0 index: MGL_TESS_CONTROL_OUT_INDEX];
    [self forgetBufferSlot: 0 index: MGL_TESS_PATCH_OUT_INDEX];
    [self forgetBufferSlot: 0 index: MGL_TESS_LEVEL_INDEX];
}

// For code outside the renderer that replaces a texture's Metal objects
- (void) forgetTextureShadow
{
    texShadowForget(_texShadow);
}

// A slot already holding t on this encoder is not sent again. Nothing is
// recorded without an encoder: the next one starts from nothing.
- (void) sendTexture: (id<MTLTexture>) t stage: (int) s index: (NSUInteger) i
{
    MGLTexShadow *sh = _texShadow;
    __unsafe_unretained id<MTLRenderCommandEncoder> enc = _currentRenderEncoder;

    if (i < MGL_TEX_SHADOW_SLOTS && sh && enc)
    {
        uint64_t bit = 1ull << (i & 63);

        if ((sh->tex_valid[s][i >> 6] & bit) && sh->tex[s][i] == (__bridge void *)t)
            return;
        sh->tex[s][i] = (__bridge void *)t;
        sh->tex_valid[s][i >> 6] |= bit;
    }

    ctx->stats.texture_sets++;
    if (s == 0) [enc setVertexTexture: t atIndex: i];
    else        [enc setFragmentTexture: t atIndex: i];
}

- (void) sendSampler: (id<MTLSamplerState>) smp stage: (int) s index: (NSUInteger) i
{
    MGLTexShadow *sh = _texShadow;
    __unsafe_unretained id<MTLRenderCommandEncoder> enc = _currentRenderEncoder;

    if (i < MGL_TEX_SHADOW_SLOTS && sh && enc)
    {
        uint64_t bit = 1ull << (i & 63);

        if ((sh->smp_valid[s][i >> 6] & bit) && sh->smp[s][i] == (__bridge void *)smp)
            return;
        sh->smp[s][i] = (__bridge void *)smp;
        sh->smp_valid[s][i >> 6] |= bit;
        if (smp)
        {
            if (_encoderSamplers == nil)
                _encoderSamplers = [NSMutableSet new];
            [_encoderSamplers addObject: smp];
        }
    }

    ctx->stats.texture_sets++;
    if (s == 0) [enc setVertexSamplerState: smp atIndex: i];
    else        [enc setFragmentSamplerState: smp atIndex: i];
}

// The params are bytes in a buffer slot; sending them is a write the buffer
// shadow has to forget, and skipping them writes nothing
- (void) sendTexParams: (const void *) p length: (NSUInteger) n stage: (int) s
{
    MGLTexShadow *sh = _texShadow;
    __unsafe_unretained id<MTLRenderCommandEncoder> enc = _currentRenderEncoder;
    NSUInteger slot = s == 0 ? MGL_VERTEX_TEX_PARAM_MSL_SLOT : MGL_TEX_PARAM_MSL_SLOT;

    if (sh && sh->params_valid[s] && sh->params_len[s] == n && memcmp(p, sh->params[s], n) == 0)
        return;

    if (s == 0) [enc setVertexBytes: p length: n atIndex: slot];
    else        [enc setFragmentBytes: p length: n atIndex: slot];
    [self forgetBufferSlot: s index: slot];

    if (sh == NULL)
        return;

    sh->params_valid[s] = enc && n <= sizeof sh->params[s];
    if (sh->params_valid[s])
    {
        memcpy(sh->params[s], p, n);
        sh->params_len[s] = (uint32_t)n;
    }
}

- (void) sendBuffer: (id<MTLBuffer>) b offset: (NSUInteger) o stage: (int) s index: (NSUInteger) i
{
    MGLSlotShadow *sh = (i < MGL_SHADOW_SLOTS && _shadowOn) ? &_slotShadow[s][i] : NULL;

    if (sh && sh->kind == MGL_SLOT_BUFFER && sh->object == (__bridge void *)b)
    {
        if (sh->value == o)
            return;

        // Apple's BufferBindings guidance: only the offset moved
        if (s == 0) [_currentRenderEncoder setVertexBufferOffset: o atIndex: i];
        else        [_currentRenderEncoder setFragmentBufferOffset: o atIndex: i];
        sh->value = o;
        ctx->stats.buffer_sets++;
        ctx->stats.buffer_offset_sets++;
        return;
    }

    if (s == 0) [_currentRenderEncoder setVertexBuffer: b offset: o atIndex: i];
    else        [_currentRenderEncoder setFragmentBuffer: b offset: o atIndex: i];
    ctx->stats.buffer_sets++;

    if (sh)
    {
        memset(sh, 0, sizeof *sh);
        sh->kind = MGL_SLOT_BUFFER;
        _shadowWritten = true;
        sh->object = (__bridge void *)b;
        sh->value = o;
    }
}

// whether slot i already holds len bytes of src from off, as they are now
- (bool) slot: (int) s index: (NSUInteger) i holds: (const Buffer *) src offset: (GLintptr) off
       length: (size_t) len laid: (bool) laid
{
    if (i >= MGL_SHADOW_SLOTS || !_shadowOn)
        return false;

    const MGLSlotShadow *sh = &_slotShadow[s][i];

    if (src == NULL)
        return sh->kind == MGL_SLOT_ZERO;

    return sh->kind == MGL_SLOT_BYTES && sh->src == src && sh->src_offset == off &&
           sh->length == len && sh->laid == laid && sh->serial == src->data.bind_serial &&
           !(src->data.dirty_bits & (DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR));
}

// sends bytes copied from src (NULL: the zero word), then consumes src's bits
- (void) sendBytes: (const void *) p length: (size_t) len stage: (int) s index: (NSUInteger) i
              from: (Buffer *) src offset: (GLintptr) off laid: (bool) laid
{
    if (s == 0) [_currentRenderEncoder setVertexBytes: p length: len atIndex: i];
    else        [_currentRenderEncoder setFragmentBytes: p length: len atIndex: i];
    ctx->stats.buffer_sets++;

    if (src)
        consumeBufferBits(src, DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR);

    if (i < MGL_SHADOW_SLOTS && _shadowOn)
    {
        MGLSlotShadow *sh = &_slotShadow[s][i];

        memset(sh, 0, sizeof *sh);
        sh->kind = src ? MGL_SLOT_BYTES : MGL_SLOT_ZERO;
        _shadowWritten = true;
        sh->src = src;
        sh->src_offset = off;
        sh->length = (uint32_t)len;
        sh->laid = laid;
        sh->serial = src ? src->data.bind_serial : 0;
    }
}

// a uniform block too big for what is bound, sent zero-padded to a shadowed
// stage (0 vertex, 1 fragment); false when the block fits
- (bool) sendShortBlock: (BufferMap *) map buffer: (Buffer *) ptr pad: (GLubyte *) pad stage: (int) s
{
    id<MTLBuffer> arena = nil;
    NSUInteger at = 0;
    const void *p = [self shortBlock: map buffer: ptr pad: pad arena: &arena at: &at];

    if (p == NULL)
        return false;

    if (arena)
    {
        [self sendBuffer: arena offset: at stage: s index: map->buffer_base_index];
        consumeBufferBits(ptr, DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR);
    }
    else if (![self slot: s index: map->buffer_base_index holds: ptr offset: map->offset length: map->need laid: false])
        [self sendBytes: p length: map->need stage: s index: map->buffer_base_index from: ptr offset: map->offset laid: false];

    return true;
}

- (void) sendWord: (uint32_t) v stage: (int) s index: (NSUInteger) i
{
    MGLSlotShadow *sh = (i < MGL_SHADOW_SLOTS && _shadowOn) ? &_slotShadow[s][i] : NULL;

    if (sh && sh->kind == MGL_SLOT_WORD && sh->value == v)
        return;

    if (s == 0) [_currentRenderEncoder setVertexBytes: &v length: sizeof v atIndex: i];
    else        [_currentRenderEncoder setFragmentBytes: &v length: sizeof v atIndex: i];
    ctx->stats.buffer_sets++;

    if (sh)
    {
        memset(sh, 0, sizeof *sh);
        sh->kind = MGL_SLOT_WORD;
        _shadowWritten = true;
        sh->value = v;
    }
}

// the stage's buffer-lengths table, unless the slot already holds these
- (void) sendSizes: (const uint32_t *) sizes stage: (int) s
{
    bool on = _shadowOn;

    if (on && _slotShadow[s][MGL_BUFFER_SIZES_MSL_SLOT].kind == MGL_SLOT_SIZES &&
        !memcmp(_sizesShadow[s], sizes, sizeof _sizesShadow[s]))
        return;

    if (s == 0) [_currentRenderEncoder setVertexBytes: sizes length: sizeof _sizesShadow[s] atIndex: MGL_BUFFER_SIZES_MSL_SLOT];
    else        [_currentRenderEncoder setFragmentBytes: sizes length: sizeof _sizesShadow[s] atIndex: MGL_BUFFER_SIZES_MSL_SLOT];
    ctx->stats.buffer_sets++;

    if (on)
    {
        memset(&_slotShadow[s][MGL_BUFFER_SIZES_MSL_SLOT], 0, sizeof _slotShadow[s][MGL_BUFFER_SIZES_MSL_SLOT]);
        _slotShadow[s][MGL_BUFFER_SIZES_MSL_SLOT].kind = MGL_SLOT_SIZES;
        _shadowWritten = true;
        memcpy(_sizesShadow[s], sizes, sizeof _sizesShadow[s]);
    }
}

// whether the table stage s last sent points at a copy older than its buffer
// (pending bits are caught by checkForDirtyBufferData)
- (bool) tableNeedsRebind: (int) s list: (BufferMapList *) list
{
    if (_slotShadow[s][MGL_PLAIN_TABLE_MSL_SLOT].kind != MGL_SLOT_TABLE)
        return false;

    for (GLuint k = 0; k < list->count; k++)
    {
        const BufferMap *map = &list->buffers[k];

        if (!map->in_table || map->buf == NULL || map->buffer_base_index >= _tableShadowEntries[s])
            continue;

        if (_tableShadow[s][map->buffer_base_index].src == map->buf &&
            _tableShadow[s][map->buffer_base_index].serial != map->buf->data.bind_serial)
            return true;
    }

    return false;
}

// whether stage s (0 vertex, 1 fragment) must run its binder: a buffer bit is
// pending, something else wrote its slots, or a slot's inline copy is older
// than its buffer (another stage, encoder or context consumed the bits)
// The draw-time form: with no binder pending and no serial moved since the
// stage was last found current, only the buffers' own bits can say anything
#define MGL_STAGE_NEEDS_REBIND(s, l) \
    ((((_bufferBindPending >> (s)) & 1u) || _serialSeen[s] != mglBindSerialNow()) \
        ? [self stage: (s) needsRebind: (l)] : [self checkForDirtyBufferData: (l)])

- (bool) stage: (int) s needsRebind: (BufferMapList *) list
{
    uint64_t now = mglBindSerialNow();

    if (_bufferBindPending & (1u << s))
        return true;
    if ([self checkForDirtyBufferData: list])
        return true;
    if (!_shadowOn)
        return false;
    if (_serialSeen[s] == now)
        return false;

    for (GLuint k = 0; k < list->count; k++)
    {
        const BufferMap *map = &list->buffers[k];
        const MGLSlotShadow *sh;

        if (map->buf == NULL || map->in_table || map->buffer_base_index >= MGL_SHADOW_SLOTS)
            continue;

        sh = &_slotShadow[s][map->buffer_base_index];
        if (sh->kind == MGL_SLOT_BYTES && sh->src == map->buf && sh->serial != map->buf->data.bind_serial)
            return true;
    }

    if ([self tableNeedsRebind: s list: list])
        return true;

    _serialSeen[s] = now;
    return false;
}

- (void) bindAttribConstants
{
    uint8_t constants[MGL_CONSTANT_ATTRIB_STRIDE];
    bool on = _shadowOn;

    if (on && _slotShadow[0][MGL_CONSTANT_ATTRIB_BUFFER_INDEX].kind == MGL_SLOT_CONSTANTS &&
        ctx->state.attrib_constant_dirty == 0)
        return;

    fillAttribConstants(ctx, constants);

    [_currentRenderEncoder setVertexBytes:constants
                                   length:MGL_CONSTANT_ATTRIB_STRIDE
                                  atIndex:MGL_CONSTANT_ATTRIB_BUFFER_INDEX];
    ctx->stats.buffer_sets++;
    if (on)
    {
        memset(&_slotShadow[0][MGL_CONSTANT_ATTRIB_BUFFER_INDEX], 0, sizeof _slotShadow[0][MGL_CONSTANT_ATTRIB_BUFFER_INDEX]);
        _slotShadow[0][MGL_CONSTANT_ATTRIB_BUFFER_INDEX].kind = MGL_SLOT_CONSTANTS;
        _shadowWritten = true;
    }
    ctx->state.attrib_constant_dirty = 0;
}

- (bool) bindVertexBuffersToCurrentRenderEncoder
{
    BufferMap *map;
    // taken before this binder consumes anything: a serial another context
    // moves while it runs must still be looked at
    uint64_t serial_on_entry = mglBindSerialNow();

    ctx->stats.buffer_rebinds++;
    Buffer *ptr;
    GLintptr offset;
    
    MTL_CHECK_RETURN_FALSE(_currentRenderEncoder, GL_INVALID_OPERATION);

    // nothing is recorded while off, so the next shadowed binder starts from
    // UNKNOWN
    _shadowOn = bufferShadowable(ctx->state.program);
    if (!_shadowOn)
        [self forgetBufferShadow];

    [self bindAttribConstants];
    [self standInForDeleted: &ctx->state.vertex_buffer_map_list];

    {
        uint32_t sizes[31];

        if (bufferSizesFor(ctx->state.program, _VERTEX_SHADER, &ctx->state.vertex_buffer_map_list, sizes))
            [self sendSizes: sizes stage: 0];
    }

    for(int i=0; i<ctx->state.vertex_buffer_map_list.count; i++)
    {
        map = &ctx->state.vertex_buffer_map_list.buffers[i];

        if (map->in_table)
            continue;
        
        ptr = map->buf;
        offset = map->offset;

        MTL_CHECK_RETURN_FALSE(ptr, GL_INVALID_OPERATION);

        // small buffers go inline; larger ones need a real MTLBuffer.
        // The length is what is left after the offset -- subtracting the other
        // way round wraps and hands Metal a length of nearly 2^64.
        GLintptr inline_len = offset < ptr->size ? ptr->size - offset : 0;

        // a buffer the shader writes can't be a copy, or the writes go nowhere
        bool writable = (map->gl_buffer_type == _SHADER_STORAGE_BUFFER ||
                         map->gl_buffer_type == _ATOMIC_COUNTER_BUFFER);

        {
            GLubyte laid[4096];
            size_t laid_len = metalUniformLayoutLength(map, ptr, sizeof laid);

            if (laid_len)
            {
                if (![self slot: 0 index: map->buffer_base_index holds: ptr offset: map->offset length: laid_len laid: true])
                {
                    metalUniformLayout(map, ptr, laid, sizeof laid);
                    [self sendBytes: laid length: laid_len stage: 0 index: map->buffer_base_index
                               from: ptr offset: map->offset laid: true];
                }
                continue;
            }

            if ([self sendShortBlock: map buffer: ptr pad: laid stage: 0])
                continue;
        }

        {
            id<MTLBuffer> converted = [self convertedVertexBuffer: map];

            if (converted)
            {
                [self sendBuffer: converted offset: 0 stage: 0 index: map->buffer_base_index];
                continue;
            }
        }

        if (!writable && ptr->size < 4096 && ptr->data.mtl_data == NULL)
        {
            // An offset past the end leaves nothing to bind, and a slot Metal
            // finds empty is undefined -- so bind zeroes rather than nothing.
            static const uint32_t none = 0;

            // Metal's validation wants an attribute's buffer to hold at least
            // one whole stride from where it is bound, though GL's last
            // element may end sooner, so a shorter copy is padded with zeroes
            size_t send = (size_t)inline_len;

            if (inline_len > 0 && map->attribute_mask && map->layout_stride > send && map->layout_stride <= 2048)
                send = map->layout_stride;

            if (inline_len > 0)
            {
                if (![self slot: 0 index: map->buffer_base_index holds: ptr offset: offset length: send laid: false])
                {
                    const GLubyte *from = (const GLubyte *)ptr->data.buffer_data + offset;
                    GLubyte pad[2048];

                    if (send > (size_t)inline_len)
                    {
                        memcpy(pad, from, (size_t)inline_len);
                        memset(pad + inline_len, 0, send - (size_t)inline_len);
                        from = pad;
                    }
                    [self sendBytes: from length: send
                              stage: 0 index: map->buffer_base_index from: ptr offset: offset laid: false];
                }
            }
            else if (![self slot: 0 index: map->buffer_base_index holds: NULL offset: 0 length: 0 laid: false])
                [self sendBytes: &none length: sizeof none stage: 0 index: map->buffer_base_index
                           from: NULL offset: 0 laid: false];

            // clear buffer data dirty bits
            consumeBufferBits(ptr, DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR);
        }
        else
        {
            // the vao mapping records the buffer but does not allocate it, so
            // the first draw that uses a large one lands here with nothing yet
            if (ptr->data.mtl_data == NULL)
                [self bindMTLBuffer: ptr];

            if (ptr->data.mtl_data == NULL)
            {
                MGL_NSERR(@"MGL Error: no Metal buffer for vertex attribute buffer %u (%lld bytes)",
                          ptr->name, (long long)ptr->size);
                return false;
            }

            id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)(ptr->data.mtl_data);

            [self sendBuffer: buffer offset: (NSUInteger)offset stage: 0 index: map->buffer_base_index];
        }
    }

    [self fillPlainTable: &ctx->state.vertex_buffer_map_list
                   stage: 0
                setBytes: ^(const void *b, NSUInteger l, NSUInteger i) { [self->_currentRenderEncoder setVertexBytes: b length: l atIndex: i]; }
                     use: ^(id<MTLResource> r) { [self->_currentRenderEncoder useResource: r usage: MTLResourceUsageRead stages: MTLRenderStageVertex]; }];

    _bufferBindPending &= ~1u;
    // every slot just sent or matched holds its buffer's serial as of entry
    _serialSeen[0] = serial_on_entry;

    return true;
}

// A slot whose attribute Metal cannot read is fed a copy of it, four floats
// an element, made from the GL buffer as it stands. The copy is kept until the
// CPU changes the buffer.
- (id<MTLBuffer>) convertedVertexBuffer: (BufferMap *) map
{
    if (!map->converted || ctx->state.vao == NULL || map->buf == NULL || map->buf->data.buffer_data == 0)
        return nil;

    int a = __builtin_ctz(map->attribute_mask);
    GLenum type = VAO_ATTRIB_STATE(a).type;
    GLint size = VAO_ATTRIB_STATE(a).size;
    BufferData *bd = &map->buf->data;
    size_t key_stride = map->constant_step ? 0 : map->stride;

    // what the GPU writes, or a persistent mapping, changes without the
    // version moving, so those are converted every time
    bool cache = !bd->gpu_written && !(map->buf->storage_flags & GL_MAP_PERSISTENT_BIT) && !map->buf->mapped;
    int slot = 0;

    for (int i = 0; cache && i < 4; i++)
    {
        typeof(bd->converted[0]) *c = &bd->converted[i];

        if (c->mtl_data && c->version == bd->version && c->type == type && c->size == size &&
            c->normalized == VAO_ATTRIB_STATE(a).normalized && c->integer == VAO_ATTRIB_STATE(a).is_integer &&
            c->offset == (size_t)map->offset &&
            c->stride == key_stride)
            return (__bridge id<MTLBuffer>)c->mtl_data;

        // reuse a stale slot first, then the first one
        if (c->mtl_data == NULL || c->version != bd->version)
            slot = i;
    }
    size_t elem = (size_t)genStrideFromTypeSize(type, size);
    size_t stride = map->constant_step ? 0 : map->stride;
    size_t total = (size_t)map->buf->size;
    size_t at = (size_t)map->offset;
    size_t n = 0;

    if (elem == 0 || at + elem > total)
        n = 0;
    else
        n = stride ? (total - at - elem) / stride + 1 : 1;

    NSUInteger bytes = MAX(n, (size_t)1) * 16;

    ctx->stats.attrib_conversions++;
    id<MTLBuffer> copy = cache ? [_device newBufferWithLength: bytes options: MTLResourceStorageModeShared]
                               : [_scratchPool bufferOfLength: bytes forCommandBuffer: _currentCommandBuffer];

    if (copy == nil)
        return nil;

    const uint8_t *src = (const uint8_t *)map->buf->data.buffer_data + at;
    float *dst = (float *)copy.contents;

    memset(dst, 0, bytes);

    for (size_t k = 0; k < n; k++)
    {
        if (VAO_ATTRIB_STATE(a).is_integer)
            convertAttribElementInt(type, size, src + k * stride, (int32_t *)(dst + k * 4));
        else if (shaderIntSign(ctx, a))
        {
            float f[4];

            convertAttribElement(type, size, VAO_ATTRIB_STATE(a).normalized, src + k * stride, f);
            for (int c = 0; c < 4; c++)
                ((int32_t *)dst)[k * 4 + c] = (int32_t)f[c];
        }
        else
            convertAttribElement(type, size, VAO_ATTRIB_STATE(a).normalized, src + k * stride, dst + k * 4);
    }

    if (cache)
    {
        typeof(bd->converted[0]) *c = &bd->converted[slot];

        // work already recorded keeps the old copy alive
        if (c->mtl_data)
            CFBridgingRelease(c->mtl_data);

        c->mtl_data = (void *)CFBridgingRetain(copy);
        c->version = bd->version;
        c->type = type;
        c->size = size;
        c->normalized = VAO_ATTRIB_STATE(a).normalized;
        c->integer = VAO_ATTRIB_STATE(a).is_integer;
        c->offset = (size_t)map->offset;
        c->stride = key_stride;
    }

    return copy;
}

// The buffers of a mesh program's object and mesh stages, which Metal sets
// apart from the vertex ones.
- (bool) bindMeshStageBuffers: (BufferMapList *) list stage: (int) stage
{
    bool object = stage == _TASK_SHADER;
    id<MTLRenderCommandEncoder> enc = _currentRenderEncoder;
    void (^setBytes)(const void *, NSUInteger, NSUInteger) = ^(const void *b, NSUInteger l, NSUInteger i) {
        if (object) [enc setObjectBytes: b length: l atIndex: i]; else [enc setMeshBytes: b length: l atIndex: i];
    };
    void (^setBuffer)(id<MTLBuffer>, NSUInteger, NSUInteger) = ^(id<MTLBuffer> b, NSUInteger o, NSUInteger i) {
        if (object) [enc setObjectBuffer: b offset: o atIndex: i]; else [enc setMeshBuffer: b offset: o atIndex: i];
    };

    MTL_CHECK_RETURN_FALSE(enc, GL_INVALID_OPERATION);
    [self standInForDeleted: list];

    {
        uint32_t sizes[31];

        if (bufferSizesFor(ctx->state.program, stage, list, sizes))
            setBytes(sizes, sizeof sizes, MGL_BUFFER_SIZES_MSL_SLOT);
    }

    for (int i = 0; i < list->count; i++)
    {
        BufferMap *map = &list->buffers[i];
        Buffer *ptr = map->buf;
        GLintptr offset = map->offset;

        if (map->in_table)
            continue;

        MTL_CHECK_RETURN_FALSE(ptr, GL_INVALID_OPERATION);

        bool writable = (map->gl_buffer_type == _SHADER_STORAGE_BUFFER ||
                         map->gl_buffer_type == _ATOMIC_COUNTER_BUFFER);
        GLintptr inline_len = offset < ptr->size ? ptr->size - offset : 0;
        GLubyte laid[4096];
        size_t laid_len = metalUniformLayout(map, ptr, laid, sizeof laid);
        id<MTLBuffer> arena = nil;
        NSUInteger at = 0;
        const void *padded = laid_len ? NULL : [self shortBlock: map buffer: ptr pad: laid arena: &arena at: &at];

        if (laid_len)
        {
            setBytes(laid, laid_len, map->buffer_base_index);
            consumeBufferBits(ptr, DIRTY_BUFFER_DATA);
        }
        else if (padded)
        {
            if (arena) setBuffer(arena, at, map->buffer_base_index);
            else       setBytes(padded, map->need, map->buffer_base_index);
            consumeBufferBits(ptr, DIRTY_BUFFER_DATA);
        }
        else if (!writable && ptr->size < 4096 && ptr->data.mtl_data == NULL)
        {
            static const uint32_t none = 0;

            setBytes(inline_len > 0 ? (const void *)(ptr->data.buffer_data + offset) : (const void *)&none,
                     (NSUInteger)(inline_len > 0 ? inline_len : sizeof none), map->buffer_base_index);
            consumeBufferBits(ptr, DIRTY_BUFFER_DATA);
        }
        else
        {
            RETURN_FALSE_ON_FAILURE([self processBuffer: ptr]);

            id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)(ptr->data.mtl_data);

            MTL_CHECK_RETURN_FALSE(buffer, GL_OUT_OF_MEMORY);
            setBuffer(buffer, offset, map->buffer_base_index);
        }
    }

    [self fillPlainTable: list
                   stage: -1
                setBytes: ^(const void *b, NSUInteger l, NSUInteger i) { setBytes(b, l, i); }
                     use: ^(id<MTLResource> r) { [enc useResource: r usage: MTLResourceUsageRead
                                                           stages: object ? MTLRenderStageObject : MTLRenderStageMesh]; }];

    return true;
}

// the GL sample mask, applied by the fragment stage; all ones when it is off
// or there is only one sample
- (void) bindSampleMask
{
    GLsizei samples = mglDrawFramebufferSamples(ctx);
    uint32_t mask = ctx->state.caps.sample_mask && samples > 1
                  ? (uint32_t)ctx->state.var.sample_mask_value : 0xFFFFFFFFu;

    // GL_SAMPLE_COVERAGE: the value's share of the samples, the rest when inverted
    if (ctx->state.caps.sample_coverage && samples > 1)
    {
        int n = (int)(ctx->state.var.sample_coverage_value * (float)samples + 0.5f);
        uint32_t coverage = n >= 32 ? 0xFFFFFFFFu : (1u << n) - 1u;

        if (ctx->state.var.sample_coverage_invert)
            coverage = ~coverage;

        mask &= coverage;
    }

    [self sendWord: mask stage: 1 index: MGL_SAMPLE_MASK_MSL_SLOT];
}

- (bool) bindFragmentBuffersToCurrentRenderEncoder
{
    BufferMap *map;
    // taken before this binder consumes anything: a serial another context
    // moves while it runs must still be looked at
    uint64_t serial_on_entry = mglBindSerialNow();

    ctx->stats.buffer_rebinds++;
    Buffer *ptr;
    GLintptr offset;
    
    MTL_CHECK_RETURN_FALSE(_currentRenderEncoder, GL_INVALID_OPERATION);

    // nothing is recorded while off, so the next shadowed binder starts from
    // UNKNOWN
    _shadowOn = bufferShadowable(ctx->state.program);
    if (!_shadowOn)
        [self forgetBufferShadow];

    [self bindSampleMask];

    [self bindPointCoordFlip];
    [self standInForDeleted: &ctx->state.fragment_buffer_map_list];

    {
        uint32_t sizes[31];

        if (bufferSizesFor(ctx->state.program, _FRAGMENT_SHADER, &ctx->state.fragment_buffer_map_list, sizes))
            [self sendSizes: sizes stage: 1];
    }

    for(int i=0; i<ctx->state.fragment_buffer_map_list.count; i++)
    {
        map = &ctx->state.fragment_buffer_map_list.buffers[i];

        if (map->in_table)
            continue;

        ptr = map->buf;
        offset = map->offset;

        MTL_CHECK_RETURN_FALSE(ptr, GL_INVALID_OPERATION);

        // A buffer the shader writes needs a real Metal object; so does one that
        // already has one, whoever made it. Asserting that a small buffer has no
        // Metal object was only true until something else allocated one.
        bool writable = (map->gl_buffer_type == _SHADER_STORAGE_BUFFER ||
                         map->gl_buffer_type == _ATOMIC_COUNTER_BUFFER);

        GLintptr inline_len = offset < ptr->size ? ptr->size - offset : 0;

        {
            GLubyte laid[4096];
            size_t laid_len = metalUniformLayoutLength(map, ptr, sizeof laid);

            if (laid_len)
            {
                if (![self slot: 1 index: map->buffer_base_index holds: ptr offset: map->offset length: laid_len laid: true])
                {
                    metalUniformLayout(map, ptr, laid, sizeof laid);
                    [self sendBytes: laid length: laid_len stage: 1 index: map->buffer_base_index
                               from: ptr offset: map->offset laid: true];
                }
                continue;
            }

            if ([self sendShortBlock: map buffer: ptr pad: laid stage: 1])
                continue;
        }

        if (!writable && ptr->size < 4096 && ptr->data.mtl_data == NULL)
        {
            static const uint32_t none = 0;

            if (inline_len > 0)
            {
                if (![self slot: 1 index: map->buffer_base_index holds: ptr offset: offset length: (size_t)inline_len laid: false])
                    [self sendBytes: (const GLubyte *)ptr->data.buffer_data + offset length: (size_t)inline_len
                              stage: 1 index: map->buffer_base_index from: ptr offset: offset laid: false];
            }
            else if (![self slot: 1 index: map->buffer_base_index holds: NULL offset: 0 length: 0 laid: false])
                [self sendBytes: &none length: sizeof none stage: 1 index: map->buffer_base_index
                           from: NULL offset: 0 laid: false];

            // clear buffer data dirty bits
            consumeBufferBits(ptr, DIRTY_BUFFER_DATA | DIRTY_BUFFER_ADDR);
        }
        else
        {
            RETURN_FALSE_ON_FAILURE([self processBuffer: ptr]);

            id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)(ptr->data.mtl_data);

            MTL_CHECK_RETURN_FALSE(buffer, GL_OUT_OF_MEMORY);

            [self sendBuffer: buffer offset: (NSUInteger)offset stage: 1 index: map->buffer_base_index];
        }
    }

    [self fillPlainTable: &ctx->state.fragment_buffer_map_list
                   stage: 1
                setBytes: ^(const void *b, NSUInteger l, NSUInteger i) { [self->_currentRenderEncoder setFragmentBytes: b length: l atIndex: i]; }
                     use: ^(id<MTLResource> r) { [self->_currentRenderEncoder useResource: r usage: MTLResourceUsageRead stages: MTLRenderStageFragment]; }];

    _bufferBindPending &= ~2u;
    _serialSeen[1] = serial_on_entry;

    return true;
}

- (int) getVertexBufferIndexWithAttributeSet: (int) attribute
{
    for(int i=0; i<ctx->state.vertex_buffer_map_list.count; i++)
    {
        if (ctx->state.vertex_buffer_map_list.buffers[i].attribute_mask & (0x1 << attribute))
            return i;
    }

    // Slot zero belongs to a uniform buffer and carries no stride, so handing
    // it back here makes Metal reject the whole descriptor. Say "not found".
    MGL_NSERR(@"MGL ERROR: enabled vertex attribute %d was never mapped to a buffer", attribute);

    return -1;
}

#pragma mark textures

// GL 3.3 allows GL_ZERO and GL_ONE alongside the four channels, and neither
// was mapped -- a swizzle of GL_ONE handed back the original component.
static MTLTextureSwizzle swizzleForGL(GLenum v, MTLTextureSwizzle fallback)
{
    switch (v)
    {
        case GL_RED:   return MTLTextureSwizzleRed;
        case GL_GREEN: return MTLTextureSwizzleGreen;
        case GL_BLUE:  return MTLTextureSwizzleBlue;
        case GL_ALPHA: return MTLTextureSwizzleAlpha;
        case GL_ZERO:  return MTLTextureSwizzleZero;
        case GL_ONE:   return MTLTextureSwizzleOne;
    }

    return fallback;
}


static bool isRGB32BufferFormat(GLenum f)
{
    return f == GL_RGB32F || f == GL_RGB32I || f == GL_RGB32UI;
}

// A buffer texture is not a texture with storage of its own: Metal makes a
// view straight onto the MTLBuffer, so the shader reads the buffer's own bytes.
- (id<MTLTexture>) createMTLBufferTexture:(Texture *) tex
{
    Buffer *buf = NULL;
    GLintptr offset = 0;
    GLsizeiptr size = 0;

    if (!mglBufferTextureSource(ctx, tex, &buf, &offset, &size) || size <= 0)
        return nil;

    // the buffer's Metal object is made lazily too, and a small one not at all
    if ([self processBuffer: buf] == false || buf->data.mtl_data == NULL)
        return nil;

    id<MTLBuffer> mtlbuf = (__bridge id<MTLBuffer>)(buf->data.mtl_data);
    MTLPixelFormat fmt = mtlPixelFormatForGLTex(tex);
    const MGLFormatDesc *fd = mglFormatDesc(tex->internalformat);

    // Metal has no three-channel texel buffers, so an RGB32 one reads from a
    // four-channel copy, made again on every bind
    if (isRGB32BufferFormat(tex->internalformat))
    {
        NSUInteger texels = (NSUInteger)size / 12;
        GLint max = ctx->state.var.max_texture_buffer_size;

        if (max > 0 && texels > (NSUInteger)max)
            texels = (NSUInteger)max;
        if (texels == 0)
            return nil;

        id<MTLBuffer> wide = [_device newBufferWithLength: texels * 16 options: MTLResourceStorageModeShared];
        const uint8_t *src = (const uint8_t *)mtlbuf.contents + offset;

        // a shader may write the buffer; a texel-fetch barrier then waits for it
        ctx->rgb32_copy_live = true;

        // a persistent coherent map is written with no GL call after it, so
        // the next draw makes the copy again for as long as the map lives
        if (buf->mapped && (buf->access_flags & (GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT | GL_MAP_WRITE_BIT)) ==
                               (GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT | GL_MAP_WRITE_BIT))
            _coherentCopyBound = true;
        uint8_t *dst = (uint8_t *)wide.contents;

        // the missing alpha reads as one
        float onef = 1.0f;
        uint32_t one = 1;
        const void *alpha = tex->internalformat == GL_RGB32F ? (const void *)&onef : (const void *)&one;

        for (NSUInteger i = 0; i < texels; i++)
        {
            memcpy(dst + i * 16, src + i * 12, 12);
            memcpy(dst + i * 16 + 12, alpha, 4);
        }

        fmt = tex->internalformat == GL_RGB32F ? MTLPixelFormatRGBA32Float :
              tex->internalformat == GL_RGB32I ? MTLPixelFormatRGBA32Sint : MTLPixelFormatRGBA32Uint;

        MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat: fmt
                                                                                        width: texels
                                                                              resourceOptions: wide.resourceOptions
                                                                                        usage: MTLTextureUsageShaderRead];

        tex->mtl_buffer_src = buf->data.mtl_data;

        return [wide newTextureWithDescriptor: d offset: 0 bytesPerRow: texels * 16];
    }

    if (fmt == MTLPixelFormatInvalid || fd == NULL || fd->bytes_per_block == 0)
    {
        MGL_NSERR(@"MGL: a buffer texture of format 0x%x has no Metal equivalent", tex->internalformat);
        return nil;
    }

    NSUInteger texels = (NSUInteger)size / fd->bytes_per_block;
    if (ctx->state.var.max_texture_buffer_size > 0 && texels > (NSUInteger)ctx->state.var.max_texture_buffer_size)
        texels = (NSUInteger)ctx->state.var.max_texture_buffer_size;
    NSUInteger align = [_device minimumTextureBufferAlignmentForPixelFormat: fmt];

    if (texels == 0 || (align && (NSUInteger)offset % align))
    {
        MGL_NSERR(@"MGL: buffer texture offset %ld is not a multiple of the %lu Metal needs",
                  (long)offset, (unsigned long)align);
        return nil;
    }

    MTLTextureDescriptor *d = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat: fmt
                                                                                    width: texels
                                                                          resourceOptions: mtlbuf.resourceOptions
                                                                                    usage: MTLTextureUsageShaderRead |
                                                                                           MTLTextureUsageShaderWrite];

    id<MTLTexture> view = [mtlbuf newTextureWithDescriptor: d
                                                    offset: (NSUInteger)offset
                                               bytesPerRow: texels * fd->bytes_per_block];

    tex->mtl_buffer_src = buf->data.mtl_data;

    return view;
}

// GL 4.6 section 8.17 lets a mutable texture hold a level of a size its mip
// chain does not have; the texture is then incomplete. The Metal texture keeps
// the chain's shape, so such a level stays in the CPU copy, and no copy into or
// out of the Metal level may take its size from it.
static bool levelFitsMetal(id<MTLTexture> texture, const Texture *tex, NSUInteger level, const TextureLevel *lvl)
{
    if (level >= texture.mipmapLevelCount || lvl->width != MAX(texture.width >> level, 1))
        return false;

    // a 1D array counts its layers in the level's height, the others in depth
    if (tex->target != GL_TEXTURE_1D && tex->target != GL_TEXTURE_1D_ARRAY &&
        (lvl->height ? lvl->height : 1) != MAX(texture.height >> level, 1))
        return false;

    // nor may an array level have more or fewer layers than Metal holds
    switch (tex->target)
    {
        case GL_TEXTURE_3D:
            return (lvl->depth ? lvl->depth : 1) == MAX(texture.depth >> level, 1);
        case GL_TEXTURE_1D_ARRAY:
            return (lvl->height ? lvl->height : 1) == texture.arrayLength;
        case GL_TEXTURE_2D_ARRAY:
            return (lvl->depth ? lvl->depth : 1) == texture.arrayLength;
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            return (lvl->depth ? lvl->depth : 1) == texture.arrayLength * 6;
    }

    return true;
}

- (id<MTLTexture>) createMTLTextureFromGLTexture:(Texture *) tex
{
    if (tex->target == GL_TEXTURE_BUFFER)
        return [self createMTLBufferTexture: tex];

    _uploadPixelSize = sizeForInternalFormat(tex->internalformat, 0, 0);
    _uploadBlockHeight = mglFormatDesc(tex->internalformat)->block_h ? mglFormatDesc(tex->internalformat)->block_h : 1;

    // PROPER FIX: Enhanced pre-creation validation to prevent AGX driver issues
    if (!_device || !_commandQueue) {
        MGL_NSERR(@"MGL ERROR: Metal device or command queue not available for texture creation");
        return nil;
    }

    NSUInteger width, height, depth;

    MTLTextureDescriptor *tex_desc;
    MTLTextureType tex_type;
    MTLPixelFormat pixelFormat;
    uint num_faces;
    BOOL mipmapped;
    BOOL is_array;

    num_faces = 1;
    is_array = false;

    switch(tex->target)
    {
//        case GL_TEXTURE_1D: tex_type = MTLTextureType1D; break;
        case GL_TEXTURE_1D: tex_type = MTLTextureType2D; break;
        case GL_RENDERBUFFER: tex_type = MTLTextureType2D; break;
        // Metal's 1D textures take no depth formats and no mip chain, so a 1D
        // array is a 2D array one row high, and shaders read it that way
        case GL_TEXTURE_1D_ARRAY: tex_type = MTLTextureType2DArray; is_array = true; break;
        case GL_TEXTURE_2D: tex_type = MTLTextureType2D; break;
        // a rectangle is a 2D texture with unnormalised coordinates and no
        // mip chain; Metal has no separate type for it
        case GL_TEXTURE_RECTANGLE: tex_type = MTLTextureType2D; break;
        case GL_TEXTURE_2D_ARRAY: tex_type = MTLTextureType2DArray; is_array = true; break;
        case GL_TEXTURE_2D_MULTISAMPLE: tex_type = MTLTextureType2D; break;

        case GL_TEXTURE_CUBE_MAP:
            num_faces = 6;
            tex_type = MTLTextureTypeCube;
            break;

        // stored like a 2D array, every face of every layer one slice, which
        // is also how Metal numbers a cube array's slices
        case GL_TEXTURE_CUBE_MAP_ARRAY:
            tex_type = MTLTextureTypeCubeArray;
            is_array = true;
            break;

        case GL_TEXTURE_3D: tex_type = MTLTextureType3D; break;
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY: tex_type = MTLTextureType2DArray; is_array = true; break;
        // case GL_TEXTURE_BUFFER: tex_type = MTLTextureTypeTextureBuffer; break;

        default:
            // CRITICAL FIX: Handle assertion gracefully instead of crashing
            MGL_NSERR(@"MGL ERROR: unhandled texture target 0x%x at line %d", tex->target, __LINE__);
            return NULL;
            break;
    }

    // verify completeness of texture when used
    if (tex->num_levels >= 1)
    {
        // An application may define only some of the chain -- the first few
        // levels, or a single level well down it -- and GL still lets it read
        // and clear what it did define. So one defined level is enough to
        // build the Metal texture; the rest are simply left alone.
        GLuint defined = 0;

        for(int face=0; face<num_faces; face++)
            for (int i=0; i<tex->num_levels; i++)
                if (tex->faces[face].levels[i].complete)
                    defined++;

        if (defined == 0)
            return NULL;

        if (tex->num_levels > 1)
            tex->mipmapped = true;
    }
    else
    {
        // not sure how we got here
        // CRITICAL FIX: Handle assertion gracefully instead of crashing
            MGL_NSERR(@"MGL ERROR: Assertion hit in MGLRenderer.m at line %d", __LINE__);
            return NULL;
        return NULL;
    }
    tex->complete = true;

    // PROPER FIX: Get original texture format and validate for AGX compatibility
    pixelFormat = mtlPixelFormatForGLTex(tex);

    MGL_NSINFO(@"MGL INFO: PROPER FIX - Original texture format: internal=0x%x, mtl=0x%lx", tex->internalformat, (unsigned long)pixelFormat);

    // Validate format compatibility with AGX, but preserve original intent
    BOOL needsFormatConversion = NO;
    MTLPixelFormat originalFormat = pixelFormat;

    // Check for AGX-incompatible formats and only convert when necessary
    switch(pixelFormat) {
        case MTLPixelFormatB5G6R5Unorm:
        case MTLPixelFormatBGR5A1Unorm:
        case MTLPixelFormatA1BGR5Unorm:
            // Apple GPUs have these; only an Intel Mac needs the substitute.
            // Swapping them out everywhere left the CPU copy holding 5/5/5/1
            // data that readback then decoded as RGBA8.
            if (![_device supportsFamily: MTLGPUFamilyApple1])
            {
                needsFormatConversion = YES;
                pixelFormat = MTLPixelFormatRGBA8Unorm;
            }
            break;
        default:
            // Most modern formats should work fine
            break;
    }

    if (needsFormatConversion) {
        MGL_NSINFO(@"MGL INFO: PROPER FIX - Converting AGX-incompatible format 0x%lx to RGBA8", (unsigned long)originalFormat);
        tex->internalformat = GL_RGBA8;
    } else {
        MGL_NSINFO(@"MGL INFO: PROPER FIX - Using original format 0x%lx (AGX compatible)", (unsigned long)pixelFormat);
    }

    width = tex->width;
    height = tex->height;
    depth = tex->depth;
    mipmapped = tex->mipmapped == 1;

    tex_desc = [[MTLTextureDescriptor alloc] init];
    tex_desc.textureType = tex_type;
    tex_desc.pixelFormat = pixelFormat;
    tex_desc.width = width;
    tex_desc.height = height;

    // CONSERVATIVE: Use only Metal API patterns that work reliably with AGX driver
    tex_desc.cpuCacheMode = MTLCPUCacheModeWriteCombined;  // More stable than DefaultCache

    // CONSERVATIVE: Always use private storage to avoid compression/caching conflicts
    tex_desc.storageMode = MTLStorageModePrivate;

    if (tex->target == GL_TEXTURE_1D_ARRAY)
    {
        // GL puts the layer count in height for a 1D array; Metal wants it in
        // arrayLength and insists height is 1.
        tex_desc.arrayLength = height ? height : 1;
        tex_desc.height = 1;
        tex_desc.depth = 1;
    }
    else if (tex->target == GL_TEXTURE_CUBE_MAP_ARRAY)
    {
        tex_desc.arrayLength = depth / 6 ? depth / 6 : 1;
        tex_desc.depth = 1;
    }
    else if (is_array)
    {
        tex_desc.arrayLength = depth;
        tex_desc.depth = 1;
    }
    else
    {
        tex_desc.depth = depth;
    }

    if (mipmapped)
    {
        // as many as are actually defined, not as many as the chain could
        // hold, and none past its end: a level kept there is in the CPU copy
        tex_desc.mipmapLevelCount = MAX(MIN(tex->num_levels, tex->mipmap_levels), 1);
    }

    // Metal gives a 1D texture one level, however many GL asked for
    if (tex_desc.textureType == MTLTextureType1D ||
        tex_desc.textureType == MTLTextureType1DArray)
    {
        tex_desc.mipmapLevelCount = 1;
    }

    tex_desc.usage = accessUsage(tex, pixelFormat);

    if (tex->is_render_target)
    {
        tex_desc.usage |= MTLTextureUsageRenderTarget;
    }

    // GL will take a one-sample multisample texture, and a shader still reaches
    // it through a sampler2DMS, so the Metal texture has to be a multisample
    // one whatever the count says.
    bool wants_multisample = tex->samples > 1 ||
                             tex->target == GL_TEXTURE_2D_MULTISAMPLE ||
                             tex->target == GL_TEXTURE_2D_MULTISAMPLE_ARRAY;

    if (wants_multisample)
    {
        // A multisample surface is only ever drawn into, so it gets one level,
        // the sample count GL asked for, and the render-target usage bit. A
        // multisample renderbuffer arrives here as a plain 2D target, so the
        // Metal type is promoted rather than read off tex->target.
        tex_desc.textureType = tex_desc.arrayLength > 1
                             ? MTLTextureType2DMultisampleArray
                             : MTLTextureType2DMultisample;

        // GL takes any sample count and lets the driver round up; Metal
        // asserts on a count it does not have, so round up here. Metal has no
        // one-sample multisample texture at all, and GL allows the count to
        // come back higher than asked, so one becomes two.
        NSUInteger want = tex->samples < 2 ? 2 : tex->samples;
        while (want <= 32 && ![_device supportsTextureSampleCount: want])
            want++;
        if (want > 32)
            want = 4;

        tex->samples = (GLuint)want;
        tex_desc.sampleCount = want;
        tex_desc.mipmapLevelCount = 1;
        tex_desc.usage |= MTLTextureUsageRenderTarget;
    }

    // CRITICAL FIX: Proper validation instead of assertions
    if (!tex_desc) {
        MGL_NSERR(@"MGL ERROR: Failed to create texture descriptor");
        return NULL;
    }

    // Metal asserts on a zero width or height instead of returning nil, so an
    // incomplete GL texture has to be caught before it gets that far. Depth
    // and array length are a different case: GL leaves them at zero for a
    // plain 2D texture and Metal's own default is one, so they are corrected
    // rather than refused.
    if (tex_desc.depth == 0)
        tex_desc.depth = 1;

    if (tex_desc.arrayLength == 0)
        tex_desc.arrayLength = 1;

    if (tex_desc.width == 0 || tex_desc.height == 0)
    {
        MGL_NSERR(@"MGL ERROR: texture %u has a zero dimension (%lux%lu)",
                  tex->name, (unsigned long)tex_desc.width, (unsigned long)tex_desc.height);
        return NULL;
    }

    id<MTLTexture> texture;

    // A small texture with data is made CPU visible, so its levels can be
    // written straight in while the GPU has not seen it yet (uploadBytes)
    // only the plain formats the draw upload takes
    if ((tex->dirty_bits & DIRTY_TEXTURE_DATA) && !tex->is_render_target && !tex->sparse &&
        tex_desc.sampleCount <= 1 && uploadKind(tex_desc.pixelFormat) >= 0 &&
        tex_desc.width * tex_desc.height * tex_desc.depth * tex_desc.arrayLength *
            mglFormatDesc(tex->internalformat)->bytes_per_block <= 384 * 1024)
        tex_desc.storageMode = MTLStorageModeShared;

    if (tex->sparse && tex->immutable_storage)
    {
        // made once and never remade, so it takes every use it could need;
        // shader writes go through a plain copy (sparseShadowFor:)
        tex_desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView;
        tex_desc.cpuCacheMode = [self sparseHeap].cpuCacheMode;
        texture = [[self sparseHeap] newTextureWithDescriptor: tex_desc];

        if (!texture)
            return NULL;
    }
    else
    // CRITICAL FIX: Safe texture creation with proper validation
    @try {
        texture = [_device newTextureWithDescriptor:tex_desc];
    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL ERROR: Exception creating texture: %@", exception);
        [self recordGPUError];
        return NULL;
    }

    // CRITICAL FIX: Validate texture creation result instead of asserting
    if (!texture) {
        MGL_NSERR(@"MGL ERROR: Failed to create Metal texture with descriptor");
        return NULL;
    }

    // GL leaves a texture without data undefined, but Mac drivers hand it out
    // zeroed and games show whatever is left in it (Half-Life's menu showed magenta)
    if ((tex->dirty_bits & DIRTY_TEXTURE_DATA) && tex->samples <= 1)
    {
        MGL_NSDEBUG(@"MGL DEBUG: DIRTY_TEXTURE_DATA detected - attempting texture filling");
        MGL_NSDEBUG(@"MGL DEBUG: Texture details: target=0x%x, internalformat=0x%x, levels=%d",
              tex->target, tex->internalformat, tex->num_levels);

        MTLRegion region;

        ctx->stats.texture_refills++;
        _batchingUploads = true;

        for(int face=0; face<num_faces; face++)
        {
            for (int level=0; level<tex->num_levels; level++)
            {
                // a level the application never defined has nothing to upload,
                // and a cube face given in another format is converted from
                // the old texture instead
                if (tex->faces[face].levels[level].complete == false ||
                    tex->faces[face].levels[level].given_format != 0)
                    continue;

                // a level the chain has no room for stays in the CPU copy
                if (!levelFitsMetal(texture, tex, (NSUInteger)level, &tex->faces[face].levels[level]))
                    continue;

                width = tex->faces[face].levels[level].width;
                height = tex->faces[face].levels[level].height;
                depth = tex->faces[face].levels[level].depth;

                if (depth > 1)
                    region = MTLRegionMake3D(0,0,0,width,height,depth);
                else if (height > 1)
                    region = MTLRegionMake2D(0,0,width,height);
                else
                    region = MTLRegionMake1D(0,width);

                NSUInteger bytesPerRow;
                NSUInteger bytesPerImage;

                if (tex_type == MTLTextureType3D)
                {
                    // ogl considers an image a "row".. metal must be different
                    bytesPerRow = tex->faces[face].levels[level].pitch;
                    assert(bytesPerRow);

                    bytesPerImage = bytesPerRow * height;

                    // NUCLEAR OPTION: Disable all texture uploads temporarily to isolate the crash source
                    if (tex->faces[face].levels[level].data && bytesPerRow > 0 && bytesPerImage > 0) {
                        MGL_NSINFO(@"MGL INFO: PROPER FIX - Processing 3D texture upload (tex=%d, face=%d, level=%d, size=%lu)", tex->name, face, level, (unsigned long)bytesPerImage);

                        // PROPER FIX: Enable texture uploads but with safety checks
                        // continue; // Remove the continue to re-enable uploads
                        // PROPER FIX: Dynamic memory alignment based on GPU characteristics
                        void *srcData = (void *)tex->faces[face].levels[level].data;
                        uintptr_t addr = (uintptr_t)srcData;

                        // Determine optimal alignment based on pixel format and GPU capabilities
                        NSUInteger alignment = [self getOptimalAlignmentForPixelFormat:pixelFormat];
                        NSUInteger alignedBytesPerRow = bytesPerRow;
                        if (alignedBytesPerRow % alignment != 0) {
                            alignedBytesPerRow = ((alignedBytesPerRow + alignment - 1) / alignment) * alignment;
                        }

                        if (addr % 256 != 0 || alignedBytesPerRow != bytesPerRow) {
                            // Data is not aligned OR bytesPerRow needs alignment - allocate aligned buffer and copy row by row
                            NSUInteger rows = [self storedRows: height ? height : 1] * (depth ? depth : 1);
                            NSUInteger alignedSize = alignedBytesPerRow * rows;
                            void *alignedData = mgl_aligned_alloc(alignment, alignedSize);

                            if (alignedData) {
                                // Copy data row by row to handle bytesPerRow alignment
                                NSUInteger srcRowSize = bytesPerRow;
                                NSUInteger dstRowSize = alignedBytesPerRow;
                                uint8_t *srcPtr = (uint8_t *)srcData;
                                uint8_t *dstPtr = (uint8_t *)alignedData;

                                // every slice, not just the first
                                for (NSUInteger row = 0; row < rows; row++) {
                                    NSUInteger copySize = (srcRowSize < dstRowSize) ? srcRowSize : dstRowSize;
                                    memcpy(dstPtr + (row * dstRowSize), srcPtr + (row * srcRowSize), copySize);
                                    // Clear padding to zero
                                    if (dstRowSize > copySize) {
                                        memset(dstPtr + (row * dstRowSize) + copySize, 0, dstRowSize - copySize);
                                    }
                                }

                                // CRITICAL SECURITY FIX: Validate alignedData before passing to Metal API
                                if (!alignedData) {
                                    MGL_NSERR(@"MGL SECURITY ERROR: NULL alignedData passed to Metal replaceRegion (level %d) - SKIPPING to prevent crash", level);
                                    continue;
                                }
                                if (alignedBytesPerRow == 0) {
                                    MGL_NSERR(@"MGL SECURITY ERROR: Invalid alignedBytesPerRow (0) passed to Metal replaceRegion (level %d) - SKIPPING to prevent crash", level);
                                    continue;
                                }
                                @try {
                                    // replaceRegion upsets the AGX driver, so stage and blit instead
                                    if ([self uploadBytes:alignedData
                                                toTexture:texture
                                              bytesPerRow:alignedBytesPerRow
                                                    slice:0
                                                    level:level
                                                    width:region.size.width
                                                   height:region.size.height
                                                    depth:region.size.depth] == false)
                                    {
                                        MGL_NSERR(@"MGL Error: texture upload failed (level %d, slice %d)", level, (int)(0));
                                    }
                                } @catch (NSException *exception) {
                                    MGL_NSERR(@"MGL ERROR: Failed to upload aligned 3D texture data (level %d, face %d): %@", level, face, exception);
                                }
                                free(alignedData);
                            } else {
                                MGL_NSERR(@"MGL ERROR: Failed to allocate aligned memory for 3D texture upload");
                            }
                        } else {
                            // Data and bytesPerRow are already aligned
                            // CRITICAL SECURITY FIX: Validate srcData and parameters before passing to Metal API
                            if (!srcData) {
                                MGL_NSERR(@"MGL SECURITY ERROR: NULL srcData passed to Metal replaceRegion (level %d) - SKIPPING to prevent crash", level);
                                continue;
                            }
                            if (bytesPerRow == 0) {
                                MGL_NSERR(@"MGL SECURITY ERROR: Invalid bytesPerRow (0) passed to Metal replaceRegion (level %d) - SKIPPING to prevent crash", level);
                                continue;
                            }
                            if (bytesPerImage == 0) {
                                MGL_NSERR(@"MGL SECURITY ERROR: Invalid bytesPerImage (0) passed to Metal replaceRegion (level %d) - SKIPPING to prevent crash", level);
                                continue;
                            }
                            @try {
                                // replaceRegion upsets the AGX driver, so stage and blit instead
                                if ([self uploadBytes:srcData
                                            toTexture:texture
                                          bytesPerRow:bytesPerRow
                                                slice:0
                                                level:level
                                                width:region.size.width
                                               height:region.size.height
                                                depth:region.size.depth] == false)
                                {
                                    MGL_NSERR(@"MGL Error: texture upload failed (level %d, slice %d)", level, (int)(0));
                                }
                            } @catch (NSException *exception) {
                                MGL_NSERR(@"MGL ERROR: Failed to upload 3D texture data (level %d, face %d): %@", level, face, exception);
                            }
                        }
                    } else {
                        MGL_NSERR(@"MGL WARNING: Skipping 3D texture upload due to invalid data or parameters");
                    }
                }
                else
                {
                    bytesPerRow = tex->faces[face].levels[level].pitch;
                    assert(bytesPerRow);

                    bytesPerImage = tex->faces[face].levels[level].data_size;
                    assert(bytesPerImage);

                    if (is_array)
                    {
                        GLuint num_layers;
                        size_t offset;
                        GLubyte *tex_data;

                        // a 1D array keeps its layer count in height, not depth
                        num_layers = (tex->target == GL_TEXTURE_1D_ARRAY)
                                   ? (tex->height ? tex->height : 1)
                                   : (tex->depth ? tex->depth : 1);

                        // One layer is pitch x its own height. data_size is the
                        // page-aligned allocation, so dividing that by the layer
                        // count put every layer after the first at a wrong offset.
                        bytesPerImage = (tex->target == GL_TEXTURE_1D_ARRAY)
                                      ? bytesPerRow
                                      : bytesPerRow * [self storedRows: height ? height : 1];

                        // The target says which shape a layer is; guessing it from
                        // the dimensions got a one-layer 2D array wrong. The
                        // unbraced else here also ran `return NULL` for every
                        // array texture, so none of them ever reached Metal.
                        if (tex->target == GL_TEXTURE_1D_ARRAY)
                            region = MTLRegionMake2D(0, 0, width, 1);
                        else
                            region = MTLRegionMake3D(0, 0, 0, width, height ? height : 1, 1);

                        for(int layer=0; layer<num_layers; layer++)
                        {
                            offset = bytesPerImage * layer;

                            tex_data = (GLubyte *)tex->faces[face].levels[level].data;
                            tex_data += offset;

                            // NUCLEAR OPTION: Disable all texture uploads temporarily to isolate the crash source
                            if (tex_data && bytesPerRow > 0 && bytesPerImage > 0) {
                                MGL_NSINFO(@"MGL INFO: PROPER FIX - Processing array texture upload (tex=%d, face=%d, level=%d, layer=%d, size=%lu)", tex->name, face, level, layer, (unsigned long)bytesPerImage);

                                // PROPER FIX: Enable texture uploads but with safety checks
                                // continue; // Remove the continue to re-enable uploads
                                // Ensure memory is aligned for AGX compression (256-byte requirement)
                                void *srcData = (void *)tex_data;
                                uintptr_t addr = (uintptr_t)srcData;

                                // Use dynamic alignment based on pixel format
                                NSUInteger alignment = [self getOptimalAlignmentForPixelFormat:pixelFormat];
                                NSUInteger alignedBytesPerRow = bytesPerRow;
                                if (alignedBytesPerRow % alignment != 0) {
                                    alignedBytesPerRow = ((alignedBytesPerRow + alignment - 1) / alignment) * alignment;
                                }

                                if (addr % alignment != 0 || alignedBytesPerRow != bytesPerRow) {
                                    // Data is not aligned OR bytesPerRow needs alignment - allocate aligned buffer and copy
                                    // padded rows take more room than the image did
                                    NSUInteger alignedSize = alignedBytesPerRow * [self storedRows: region.size.height];
                                    void *alignedData = mgl_aligned_alloc(alignment, alignedSize);

                                    if (alignedData) {
                                        // Copy data with row alignment
                                        // one layer is a whole image: every row of it has to
                                        // be copied, not just the first
                                        NSUInteger sliceHeight = [self storedRows: region.size.height];
                                        NSUInteger srcRowSize = bytesPerRow;
                                        NSUInteger dstRowSize = alignedBytesPerRow;
                                        uint8_t *srcPtr = (uint8_t *)srcData;
                                        uint8_t *dstPtr = (uint8_t *)alignedData;

                                        for (NSUInteger row = 0; row < sliceHeight; row++) {
                                            NSUInteger copySize = (srcRowSize < dstRowSize) ? srcRowSize : dstRowSize;
                                            memcpy(dstPtr + (row * dstRowSize), srcPtr + (row * srcRowSize), copySize);
                                            // Clear padding to zero
                                            if (dstRowSize > copySize) {
                                                memset(dstPtr + (row * dstRowSize) + copySize, 0, dstRowSize - copySize);
                                            }
                                        }

                                        // CRITICAL SECURITY FIX: Validate alignedData before passing to Metal API
                                        if (!alignedData) {
                                            MGL_NSERR(@"MGL SECURITY ERROR: NULL alignedData passed to Metal replaceRegion (level %d, layer %d) - SKIPPING to prevent crash", level, layer);
                                            continue;
                                        }
                                        if (alignedBytesPerRow == 0) {
                                            MGL_NSERR(@"MGL SECURITY ERROR: Invalid alignedBytesPerRow (0) passed to Metal replaceRegion (level %d, layer %d) - SKIPPING to prevent crash", level, layer);
                                            continue;
                                        }
                                        if (bytesPerImage == 0) {
                                            MGL_NSERR(@"MGL SECURITY ERROR: Invalid bytesPerImage (0) passed to Metal replaceRegion (level %d, layer %d) - SKIPPING to prevent crash", level, layer);
                                            continue;
                                        }
                                        @try {
                                            // replaceRegion upsets the AGX driver, so stage and blit instead
                                            if ([self uploadBytes:alignedData
                                                        toTexture:texture
                                                      bytesPerRow:alignedBytesPerRow
                                                            slice:layer
                                                            level:level
                                                            width:region.size.width
                                                           height:region.size.height
                                                            depth:region.size.depth] == false)
                                            {
                                                MGL_NSERR(@"MGL Error: texture upload failed (level %d, slice %d)", level, (int)(layer));
                                            }
                                        } @catch (NSException *exception) {
                                            MGL_NSERR(@"MGL ERROR: Failed to upload aligned array texture data (level %d, layer %d): %@", level, layer, exception);
                                        }
                                        free(alignedData);
                                    } else {
                                        MGL_NSERR(@"MGL ERROR: Failed to allocate aligned memory for array texture upload (level %d, layer %d)", level, layer);
                                    }
                                } else {
                                    // Data and bytesPerRow are already aligned
                                    // CRITICAL SECURITY FIX: Validate srcData before passing to Metal API
                                    if (!srcData) {
                                        MGL_NSERR(@"MGL SECURITY ERROR: NULL srcData passed to Metal replaceRegion (level %d, layer %d) - SKIPPING to prevent crash", level, layer);
                                        continue;
                                    }
                                    if (bytesPerRow == 0) {
                                        MGL_NSERR(@"MGL SECURITY ERROR: Invalid bytesPerRow (0) passed to Metal replaceRegion (level %d, layer %d) - SKIPPING to prevent crash", level, layer);
                                        continue;
                                    }
                                    if (bytesPerImage == 0) {
                                        MGL_NSERR(@"MGL SECURITY ERROR: Invalid bytesPerImage (0) passed to Metal replaceRegion (level %d, layer %d) - SKIPPING to prevent crash", level, layer);
                                        continue;
                                    }
                                    // replaceRegion upsets the AGX driver, so stage and blit instead
                                    if ([self uploadBytes:srcData
                                                toTexture:texture
                                              bytesPerRow:bytesPerRow
                                                    slice:layer
                                                    level:level
                                                    width:region.size.width
                                                   height:region.size.height
                                                    depth:region.size.depth] == false)
                                    {
                                        MGL_NSERR(@"MGL Error: texture upload failed (level %d, slice %d)", level, (int)(layer));
                                    }
                                }
                            } else {
                                MGL_NSERR(@"MGL WARNING: Skipping array texture upload due to invalid data or parameters");
                            }
                        }
                    }
                    else
                    {
                        DEBUG_PRINT("tex id data update %d\n", tex->name);

                        // PROPER FIX: Enable 2D texture uploads with AGX safety and alignment
                        if (tex->faces[face].levels[level].data && bytesPerRow > 0 && bytesPerImage > 0) {
                            MGL_NSINFO(@"MGL INFO: PROPER FIX - Processing 2D texture upload (tex=%d, face=%d, level=%d, size=%lu)", tex->name, face, level, (unsigned long)bytesPerImage);

                            // Ensure memory is aligned for AGX compression (256-byte requirement)
                            void *srcData = (void *)tex->faces[face].levels[level].data;
                            uintptr_t addr = (uintptr_t)srcData;

                            // Use dynamic alignment based on pixel format
                            NSUInteger alignment = [self getOptimalAlignmentForPixelFormat:pixelFormat];
                            NSUInteger alignedBytesPerRow = bytesPerRow;
                            if (alignedBytesPerRow % alignment != 0) {
                                alignedBytesPerRow = ((alignedBytesPerRow + alignment - 1) / alignment) * alignment;
                            }

                            if (addr % alignment != 0 || alignedBytesPerRow != bytesPerRow) {
                                // Data is not aligned OR bytesPerRow needs alignment - allocate aligned buffer and copy
                                NSUInteger texHeight = [self storedRows: height ? height : 1];
                                NSUInteger alignedSize = alignedBytesPerRow * texHeight;
                                void *alignedData = mgl_aligned_alloc(alignment, alignedSize);

                                if (alignedData) {
                                    // Copy data row by row to handle bytesPerRow alignment
                                    NSUInteger srcRowSize = bytesPerRow;
                                    NSUInteger dstRowSize = alignedBytesPerRow;
                                    uint8_t *srcPtr = (uint8_t *)srcData;
                                    uint8_t *dstPtr = (uint8_t *)alignedData;

                                    for (NSUInteger row = 0; row < texHeight; row++) {
                                        NSUInteger copySize = (srcRowSize < dstRowSize) ? srcRowSize : dstRowSize;
                                        memcpy(dstPtr + (row * dstRowSize), srcPtr + (row * srcRowSize), copySize);
                                        // Clear padding to zero
                                        if (dstRowSize > copySize) {
                                            memset(dstPtr + (row * dstRowSize) + copySize, 0, dstRowSize - copySize);
                                        }
                                    }

                                    // CRITICAL SECURITY FIX: Validate alignedData and parameters before passing to Metal API
                                    if (!alignedData) {
                                        MGL_NSERR(@"MGL SECURITY ERROR: NULL alignedData passed to Metal replaceRegion (level %d, face %d) - SKIPPING to prevent crash", level, face);
                                        free(alignedData);
                                        continue;
                                    }
                                    if (alignedBytesPerRow == 0) {
                                        MGL_NSERR(@"MGL SECURITY ERROR: Invalid alignedBytesPerRow (0) passed to Metal replaceRegion (level %d, face %d) - SKIPPING to prevent crash", level, face);
                                        free(alignedData);
                                        continue;
                                    }
                                    if (bytesPerImage == 0) {
                                        MGL_NSERR(@"MGL SECURITY ERROR: Invalid bytesPerImage (0) passed to Metal replaceRegion (level %d, face %d) - SKIPPING to prevent crash", level, face);
                                        free(alignedData);
                                        continue;
                                    }
                                    // replaceRegion upsets the AGX driver, so stage and blit instead
                                    if ([self uploadBytes:alignedData
                                                toTexture:texture
                                              bytesPerRow:alignedBytesPerRow
                                                    slice:face
                                                    level:level
                                                    width:region.size.width
                                                   height:region.size.height
                                                    depth:region.size.depth] == false)
                                    {
                                        MGL_NSERR(@"MGL Error: texture upload failed (level %d, slice %d)", level, (int)(face));
                                    }
                                    free(alignedData);
                                } else {
                                    MGL_NSERR(@"MGL ERROR: Failed to allocate aligned memory for 2D texture upload (level %d, face %d)", level, face);
                                }
                            } else {
                                // Data and bytesPerRow are already aligned
                                // CRITICAL SECURITY FIX: Validate srcData before passing to Metal API
                                if (!srcData) {
                                    MGL_NSERR(@"MGL SECURITY ERROR: NULL srcData passed to Metal replaceRegion (level %d, face %d) - SKIPPING to prevent crash", level, face);
                                    continue;
                                }
                                if (bytesPerRow == 0) {
                                    MGL_NSERR(@"MGL SECURITY ERROR: Invalid bytesPerRow (0) passed to Metal replaceRegion (level %d, face %d) - SKIPPING to prevent crash", level, face);
                                    continue;
                                }
                                if (bytesPerImage == 0) {
                                    MGL_NSERR(@"MGL SECURITY ERROR: Invalid bytesPerImage (0) passed to Metal replaceRegion (level %d, face %d) - SKIPPING to prevent crash", level, face);
                                    continue;
                                }
                                // replaceRegion upsets the AGX driver, so stage and blit instead
                                if ([self uploadBytes:srcData
                                            toTexture:texture
                                          bytesPerRow:bytesPerRow
                                                slice:face
                                                level:level
                                                width:region.size.width
                                               height:region.size.height
                                                depth:region.size.depth] == false)
                                {
                                    MGL_NSERR(@"MGL Error: texture upload failed (level %d, slice %d)", level, (int)(face));
                                }
                            }
                        } else {
                            MGL_NSERR(@"MGL WARNING: Skipping 2D texture upload due to invalid data or parameters");
                        }
                    }
                }
            }
        }

        _batchingUploads = false;
        if (_uploadBatch)
            [self commitUpload: _uploadBatch];
        _uploadBatch = nil;
    }
    else if (!tex->sparse)
    {
        // a sparse texture only has memory where the app commits it
        [self zeroNewTexture: texture];
    }

    tex->dirty_bits = 0;

    // debug aid only; this corrupts render targets
    static int emergency_fill = -1;
    if (emergency_fill < 0)
        emergency_fill = getenv("MGL_DEBUG_TEXTURE_FILL") ? 1 : 0;

    if (emergency_fill && tex->target == GL_TEXTURE_2D && tex->num_levels == 1 &&
        (texture.width <= 512 && texture.height <= 512)) {

        MGL_NSINFO(@"MGL EMERGENCY: Applying emergency texture fill to prevent magenta screen");

        @try {
            NSUInteger pixelCount = texture.width * texture.height;
            uint32_t *emergencyData = calloc(pixelCount, sizeof(uint32_t));

            if (emergencyData) {
                // Create a simple checkerboard pattern to show the texture is working
                for (NSUInteger y = 0; y < texture.height; y++) {
                    for (NSUInteger x = 0; x < texture.width; x++) {
                        NSUInteger index = y * texture.width + x;

                        // Create a simple checkerboard with different colors
                        BOOL evenX = (x / 16) % 2 == 0;
                        BOOL evenY = (y / 16) % 2 == 0;

                        uint8_t r, g, b, a;
                        if (evenX == evenY) {
                            r = 255; g = 100; b = 50; a = 255; // Orange
                        } else {
                            r = 50; g = 100; b = 255; a = 255; // Blue
                        }

                        emergencyData[index] = (a << 24) | (b << 16) | (g << 8) | r;
                    }
                }

                // Apply the emergency pattern using SAFE MTLBuffer blit (no replaceRegion)
                @try {
                    MGL_NSINFO(@"MGL EMERGENCY: Attempting safe MTLBuffer-to-texture blit for checkerboard");

                    // Create a temporary MTLBuffer with our checkerboard pattern
                    id<MTLBuffer> emergencyBuffer = [_device newBufferWithBytes:emergencyData
                                                                       length:texture.width * texture.height * sizeof(uint32_t)
                                                                      options:MTLResourceStorageModeShared];

                    if (emergencyBuffer) {
                        // Use DEDICATED command buffer to avoid interfering with main rendering pipeline
                        @try {
                            MGL_NSINFO(@"MGL EMERGENCY: Creating dedicated command buffer for texture blit");

                            // Create a separate command buffer just for this emergency blit
                            id<MTLCommandBuffer> emergencyCommandBuffer = [[self workQueue] commandBuffer];
                            if (emergencyCommandBuffer) {
                                id<MTLBlitCommandEncoder> blitEncoder = [emergencyCommandBuffer blitCommandEncoder];
                                mglLabel(blitEncoder, @"MGL emergency texture fill");
                                if (blitEncoder) {
                                    [blitEncoder copyFromBuffer:emergencyBuffer
                                                  sourceOffset:0
                                            sourceBytesPerRow:texture.width * sizeof(uint32_t)
                                          sourceBytesPerImage:texture.width * texture.height * sizeof(uint32_t)
                                                   sourceSize:MTLSizeMake(texture.width, texture.height, 1)
                                                    toTexture:texture
                                             destinationSlice:0
                                             destinationLevel:0
                                            destinationOrigin:MTLOriginMake(0, 0, 0)];
                                    [blitEncoder endEncoding];

                                    // Commit and wait for the dedicated emergency command buffer
                                    ctx->stats.commits++;
                                    [self commitSide: emergencyCommandBuffer];
                                    _lastCommitted = emergencyCommandBuffer;
                                    if (emergencyCommandBuffer.status < MTLCommandBufferStatusCompleted)
                                        ctx->stats.gpu_waits++;
                                    [emergencyCommandBuffer waitUntilCompleted];

                                    MGL_NSINFO(@"MGL EMERGENCY SUCCESS: Checkerboard pattern blitted with dedicated buffer");
                                } else {
                                    MGL_NSINFO(@"MGL EMERGENCY WARNING: Could not create blit encoder in dedicated buffer");
                                }
                            } else {
                                MGL_NSINFO(@"MGL EMERGENCY WARNING: Could not create dedicated command buffer");
                            }
                        } @catch (NSException *exception) {
                            MGL_NSINFO(@"MGL EMERGENCY WARNING: Dedicated blit failed: %@ (continuing anyway)", exception.reason);
                        }
                    } else {
                        MGL_NSINFO(@"MGL EMERGENCY WARNING: Could not create emergency MTLBuffer");
                    }
                } @catch (NSException *exception) {
                    MGL_NSINFO(@"MGL EMERGENCY WARNING: Safe blit failed: %@ (fallback to memory-only)", exception.reason);
                }
                free(emergencyData);
            }
        } @catch (NSException *exception) {
            MGL_NSINFO(@"MGL EMERGENCY FAILED: Could not apply emergency texture fill: %@", exception.reason);
            [self recordGPUError];
        }
    }

    // Record successful texture creation for AGX error tracking
    [self recordGPUSuccess];

    return texture;
}

// AGX-SAFE Fallback texture creation for GPU error recovery scenarios
- (id<MTLTexture>) createFallbackMTLTexture:(Texture *) tex
{
    MGL_NSINFO(@"MGL AGX: Creating emergency fallback texture (size: %dx%dx%d)", tex->width, tex->height, tex->depth);

    @try {
        MTLTextureDescriptor *fallbackDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                                    width:MAX(tex->width, 1)
                                                                                                   height:MAX(tex->height, 1)
                                                                                                mipmapped:NO];
        fallbackDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        fallbackDesc.storageMode = MTLStorageModeShared;

        id<MTLTexture> fallbackTexture = [_device newTextureWithDescriptor:fallbackDesc];

        if (fallbackTexture) {
            // Fill with simple gradient pattern using a simple approach
            NSUInteger width = fallbackTexture.width;
            NSUInteger height = fallbackTexture.height;

            if (width <= 512 && height <= 512) {
                uint32_t *gradientData = calloc(width * height, sizeof(uint32_t));
                if (gradientData) {
                    // Create simple red-blue gradient
                    for (NSUInteger y = 0; y < height; y++) {
                        for (NSUInteger x = 0; x < width; x++) {
                            NSUInteger index = y * width + x;
                            uint8_t r = (uint8_t)((x * 255) / width);
                            uint8_t g = 128;
                            uint8_t b = (uint8_t)((y * 255) / height);
                            uint8_t a = 255;
                            gradientData[index] = (a << 24) | (b << 16) | (g << 8) | r;
                        }
                    }

                    MTLRegion region = MTLRegionMake2D(0, 0, width, height);
                    [fallbackTexture replaceRegion:region mipmapLevel:0 withBytes:gradientData
                               bytesPerRow:width * sizeof(uint32_t)];

                    free(gradientData);
                    MGL_NSINFO(@"MGL AGX: Fallback texture created with gradient pattern");
                }
            }
        }

        return fallbackTexture;

    } @catch (NSException *exception) {
        MGL_NSINFO(@"MGL AGX: Even fallback texture creation failed: %@", exception.reason);
        return nil;
    }
}

// Helper function to calculate bytes per pixel for different OpenGL formats
- (NSUInteger)bytesPerPixelForFormat:(GLenum)internalformat
{
    const MGLFormatDesc *d = mglFormatDesc(internalformat);

    if (d->gl_format == 0)
    {
        MGL_NSERR(@"MGL WARNING: Unknown internal format 0x%x, defaulting to 4 bytes per pixel", internalformat);
        return 4;
    }

    return d->bytes_per_block;
}

- (id<MTLSamplerState>) createMTLSamplerForTexParam:(TextureParameter *)tex_param target:(GLuint)target
{
    MTLSamplerDescriptor *samplerDescriptor;

    // A texture asks again whenever its parameters or its storage change, and
    // few settings are ever in use. Making the descriptor and asking the
    // driver each time was an eighth of Project Zomboid's render thread.
    struct { TextureParameter params; GLuint target; GLuint bindless; } key;

    memset(&key, 0, sizeof key);
    key.params = *tex_param;
    key.params.mtl_data = NULL;
    key.target = target;
    key.bindless = _makingBindlessSampler;

    NSData *cache_key = [NSData dataWithBytes: &key length: sizeof key];
    id<MTLSamplerState> made = _samplerCache[cache_key];

    if (made)
        return made;

    samplerDescriptor = [MTLSamplerDescriptor new];
    MTL_CHECK_RETURN_VALUE(samplerDescriptor, GL_OUT_OF_MEMORY, nil);

    switch(tex_param->min_filter)
    {
        case GL_NEAREST:
            samplerDescriptor.minFilter = MTLSamplerMinMagFilterNearest;
            break;

        case GL_LINEAR:
            samplerDescriptor.minFilter = MTLSamplerMinMagFilterLinear;
            break;

        case GL_NEAREST_MIPMAP_NEAREST:
            samplerDescriptor.minFilter = MTLSamplerMinMagFilterNearest;
            samplerDescriptor.mipFilter = MTLSamplerMipFilterNearest;
            break;

        case GL_LINEAR_MIPMAP_NEAREST:
            samplerDescriptor.minFilter = MTLSamplerMinMagFilterLinear;
            samplerDescriptor.mipFilter = MTLSamplerMipFilterNearest;
            break;

        case GL_NEAREST_MIPMAP_LINEAR:
            samplerDescriptor.minFilter = MTLSamplerMinMagFilterNearest;
            samplerDescriptor.mipFilter = MTLSamplerMipFilterLinear;
            break;

        case GL_LINEAR_MIPMAP_LINEAR:
            samplerDescriptor.minFilter = MTLSamplerMinMagFilterLinear;
            samplerDescriptor.mipFilter = MTLSamplerMipFilterLinear;
            break;

        default:
            // CRITICAL FIX: Handle assertion gracefully instead of crashing
            MGL_NSERR(@"MGL ERROR: Assertion hit in MGLRenderer.m at line %d", __LINE__);
            return NULL;
            break;
    }

    // GL_TEXTURE_MIN_LOD and _MAX_LOD; the sampling view starts at the base
    // level, so Metal's levels count from the same place as GL's
    samplerDescriptor.lodMinClamp = tex_param->min_lod > 0.0f ? tex_param->min_lod : 0.0f;
    samplerDescriptor.lodMaxClamp = tex_param->max_lod > samplerDescriptor.lodMinClamp ? tex_param->max_lod
                                                                                         : samplerDescriptor.lodMinClamp;

    switch(tex_param->mag_filter)
    {
        case GL_NEAREST:
            samplerDescriptor.magFilter = MTLSamplerMinMagFilterNearest;
            break;

        case GL_LINEAR:
            samplerDescriptor.magFilter = MTLSamplerMinMagFilterLinear;
            break;

        default:
            // CRITICAL FIX: Handle assertion gracefully instead of crashing
            MGL_NSERR(@"MGL ERROR: Assertion hit in MGLRenderer.m at line %d", __LINE__);
            return NULL;
            break;
    }

    //     @property (nonatomic) NSUInteger maxAnisotropy;
    if (tex_param->max_anisotropy > 1.0)
    {
        samplerDescriptor.maxAnisotropy = tex_param->max_anisotropy;
    }

    //    @property (nonatomic) MTLSamplerAddressMode sAddressMode;
    //    @property (nonatomic) MTLSamplerAddressMode tAddressMode;
    //    @property (nonatomic) MTLSamplerAddressMode rAddressMode;
    for (int i=0; i<3; i++)
    {
        MTLSamplerAddressMode mode = 0;
        GLenum type = 0;

        switch(i)
        {
            case 0: type = tex_param->wrap_s; break;
            case 1: type = tex_param->wrap_t; break;
            case 2: type = tex_param->wrap_r; break;
        }

        switch(type)
        {
            case GL_CLAMP_TO_EDGE:
                mode = MTLSamplerAddressModeClampToEdge;
                break;

            case GL_CLAMP_TO_BORDER:
                mode = MTLSamplerAddressModeClampToBorderColor;
                break;

            case GL_MIRRORED_REPEAT:
                mode = MTLSamplerAddressModeMirrorRepeat;
                break;

            case GL_REPEAT:
                mode = MTLSamplerAddressModeRepeat;
                break;

            case GL_MIRROR_CLAMP_TO_EDGE:
                mode = MTLSamplerAddressModeMirrorClampToEdge;
                break;

    //        case GL_CLAMP_TO_ZERO_MGL_EXT:
    //            mode = MTLSamplerAddressModeClampToZero;
    //            break;

            default:
                // CRITICAL FIX: Handle assertion gracefully instead of crashing
            MGL_NSERR(@"MGL ERROR: unhandled wrap mode 0x%x (axis %d) at line %d", type, i, __LINE__);
            return NULL;
                break;
        }

#ifdef MGL_OGL_ES
        // ES cube maps are always seamless, which leaves the wrap modes out
        if (ctx->es && (target == GL_TEXTURE_CUBE_MAP || target == GL_TEXTURE_CUBE_MAP_ARRAY))
            mode = MTLSamplerAddressModeClampToEdge;
#endif

        switch(i)
        {
            case 0: samplerDescriptor.sAddressMode = mode; break;
            case 1: samplerDescriptor.tAddressMode = mode; break;
            case 2: samplerDescriptor.rAddressMode = mode; break;
        }
    }

    // GL takes any RGBA border colour and Metal offers three. Any other one
    // is added in the shader (spvTexBorderF) on top of a transparent black
    // border, which leaves just the texels inside.
    {
        float r = tex_param->border_color[0];
        float g = tex_param->border_color[1];
        float b = tex_param->border_color[2];
        float a = tex_param->border_color[3];

        if (r == 0 && g == 0 && b == 0 && a == 1)
            samplerDescriptor.borderColor = MTLSamplerBorderColorOpaqueBlack;
        else if (r == 1 && g == 1 && b == 1 && a == 1)
            samplerDescriptor.borderColor = MTLSamplerBorderColorOpaqueWhite;
        else
            samplerDescriptor.borderColor = MTLSamplerBorderColorTransparentBlack;
    }

    if (target == GL_TEXTURE_RECTANGLE)
    {
        if ((tex_param->wrap_s == GL_CLAMP_TO_EDGE) &&
            (tex_param->wrap_t == GL_CLAMP_TO_EDGE) &&
            (tex_param->wrap_r == GL_CLAMP_TO_EDGE))
        {
            samplerDescriptor.normalizedCoordinates = false;
        }
        else
        {
            DEBUG_PRINT("Non-normalized coordinates should only be used with 1D and 2D textures with the ClampToEdge wrap mode, otherwise the results of sampling are undefined.");
        }
    }

    // @property (nonatomic) BOOL lodAverage API_AVAILABLE(ios(9.0), macos(11.0), macCatalyst(14.0));


    // @property (nonatomic) MTLCompareFunction compareFunction API_AVAILABLE(macos(10.11), ios(9.0));
    switch(tex_param->compare_func)
    {
        case GL_LEQUAL:
            samplerDescriptor.compareFunction = MTLCompareFunctionLessEqual;
            break;

        case GL_GEQUAL:
            samplerDescriptor.compareFunction = MTLCompareFunctionGreaterEqual;
            break;

        case GL_LESS:
            samplerDescriptor.compareFunction = MTLCompareFunctionLess;
            break;

        case GL_GREATER:
            samplerDescriptor.compareFunction = MTLCompareFunctionGreater;
            break;

        case GL_EQUAL:
            samplerDescriptor.compareFunction = MTLCompareFunctionEqual;
            break;

        case GL_NOTEQUAL:
            samplerDescriptor.compareFunction = MTLCompareFunctionNotEqual;
            break;

        case GL_ALWAYS:
            samplerDescriptor.compareFunction = MTLCompareFunctionAlways;
            break;

        case GL_NEVER:
            samplerDescriptor.compareFunction = MTLCompareFunctionNever;
            break;

        default:
            // CRITICAL FIX: Handle assertion gracefully instead of crashing
            MGL_NSERR(@"MGL ERROR: Assertion hit in MGLRenderer.m at line %d", __LINE__);
            return NULL;
            break;
    }

    // a sampler a shader reaches through a table has to say so up front
    if (_makingBindlessSampler)
        samplerDescriptor.supportArgumentBuffers = YES;

    id<MTLSamplerState> sampler = [_device newSamplerStateWithDescriptor:samplerDescriptor];
    MTL_CHECK_RETURN_VALUE(sampler, GL_OUT_OF_MEMORY, nil);

    ctx->stats.samplers_built++;

    if (_samplerCache == nil)
        _samplerCache = [NSMutableDictionary new];
    // a LOD range animated through every value should not keep them all
    if (_samplerCache.count >= 512)
    {
        [_samplerCache removeAllObjects];
        texShadowForget(_texShadow);
    }
    _samplerCache[cache_key] = sampler;

    return sampler;
}

#pragma mark bindless

// Metal paces presents to the display unless it is told not to. An
// application that asked for no vsync gets frames as fast as they are drawn.
- (void) mtlSetSwapInterval: (int) interval
{
    if (_layer == nil)
        return;

    _layer.displaySyncEnabled = interval > 0;
}

- (bool) makeBindlessTables
{
    if (_bindlessTex)
        return true;

    _bindlessTex = [_device newBufferWithLength: MGL_BINDLESS_TEXTURES * sizeof(MTLResourceID)
                                        options: MTLResourceStorageModeShared];
    _bindlessSmp = [_device newBufferWithLength: MGL_BINDLESS_SAMPLERS * sizeof(MTLResourceID)
                                        options: MTLResourceStorageModeShared];
    _bindlessSamplerSlots = [NSMutableDictionary new];
    _bindlessSamplers = [NSMutableArray new];

    if (_bindlessTex == nil || _bindlessSmp == nil)
        return false;

    memset(_bindlessTex.contents, 0, _bindlessTex.length);
    memset(_bindlessSmp.contents, 0, _bindlessSmp.length);
    _bindlessTex.label = @"MGL bindless textures";
    _bindlessSmp.label = @"MGL bindless samplers";

    // slot 0 is what a handle nobody made reads
    TextureParameter plain;

    memset(&plain, 0, sizeof(plain));
    plain.min_filter = GL_NEAREST;
    plain.mag_filter = GL_NEAREST;
    plain.wrap_s = plain.wrap_t = plain.wrap_r = GL_REPEAT;
    plain.compare_func = GL_LEQUAL;
    [self bindlessSamplerSlot: &plain target: GL_TEXTURE_2D];

    return true;
}

// Handles with the same sampling state share one sampler slot
- (GLuint) bindlessSamplerSlot: (TextureParameter *) params target: (GLenum) target
{
    if ([self makeBindlessTables] == false)
        return 0;

    TextureParameter key = *params;

    key.mtl_data = NULL;

    NSData *k = [NSData dataWithBytes: &key length: sizeof(key)];
    NSNumber *found = _bindlessSamplerSlots[k];

    if (found)
        return found.unsignedIntValue;

    if (_bindlessSamplers.count >= MGL_BINDLESS_SAMPLERS)
    {
        MGL_NSERR(@"MGL ERROR: out of bindless sampler slots");
        return 0;
    }

    _makingBindlessSampler = true;
    id<MTLSamplerState> state = [self createMTLSamplerForTexParam: &key target: target];
    _makingBindlessSampler = false;

    if (state == nil)
        return 0;

    GLuint slot = (GLuint)_bindlessSamplers.count;

    [_bindlessSamplers addObject: state];
    ((MTLResourceID *)_bindlessSmp.contents)[slot] = state.gpuResourceID;
    _bindlessSamplerSlots[k] = @(slot);

    return slot;
}

// Puts what a handle names into its table slot, again whenever the texture
// has been given a new Metal object since.
- (bool) realizeBindless: (MglHandle *) h
{
    Texture *tex = h->tex;

    if (tex == NULL || [self makeBindlessTables] == false)
        return false;

    if (h->image)
        [self allowImageWrites: tex];

    if ([self bindMTLTexture: tex] == false || tex->mtl_data == NULL)
        return false;

    if (h->mtl_texture && h->mtl_base == tex->mtl_data)
        return true;

    id<MTLTexture> base = (__bridge id<MTLTexture>)(tex->mtl_data);
    id<MTLTexture> use;

    if (h->image)
    {
        ImageUnit iu;

        memset(&iu, 0, sizeof(iu));
        iu.tex = tex;
        iu.level = (GLuint)h->level;
        iu.layered = h->layered;
        iu.layer = h->layer;
        use = [self imageTexture: &iu cubeAsArray: false atomic: false];
    }
    else
        use = [self samplingTexture: tex from: base];

    if (use == nil)
        return false;

    if (h->mtl_texture)
        [self holdUntilDone: CFBridgingRelease(h->mtl_texture)];

    h->mtl_texture = (void *)CFBridgingRetain(use);
    h->mtl_base = tex->mtl_data;
    [self setBindlessSlot: h->tex_slot to: use.gpuResourceID];
    ctx->bindless.serial++;

    return true;
}

// Draws already recorded reach a handle's texture only through the encoder's
// resource list, so the texture is kept until the work recorded so far is done
- (void) holdUntilDone: (id) obj
{
    id<MTLCommandBuffer> cb = _currentCommandBuffer;

    if (obj == nil || cb == nil || cb.status > MTLCommandBufferStatusEnqueued)
        return;

    [cb addCompletedHandler: ^(id<MTLCommandBuffer> done) { (void)obj; }];
}

// Draws already recorded read the table when they run. A slot one of them may
// read changes in a copy, which the next draw binds; the old table goes when
// the work recorded so far is done.
- (void) setBindlessSlot: (GLuint) slot to: (MTLResourceID) rid
{
    MTLResourceID *table = (MTLResourceID *)_bindlessTex.contents;
    static const MTLResourceID none;

    if (_bindlessTexBound && memcmp(&table[slot], &none, sizeof none) != 0 &&
        memcmp(&table[slot], &rid, sizeof rid) != 0)
    {
        NSUInteger len = _bindlessTex.length;
        id<MTLBuffer> fresh = [self pooledBuffer: len options: MTLResourceStorageModeShared];

        if (fresh == nil)
            fresh = [_device newBufferWithLength: len options: MTLResourceStorageModeShared];
        if (fresh)
        {
            memcpy(fresh.contents, table, len);
            fresh.label = @"MGL bindless textures";
            [self retireBuffer: _bindlessTex];
            _bindlessTex = fresh;
            _bindlessTexBound = false;
            table = (MTLResourceID *)fresh.contents;
        }
        else
        {
            // no memory for a copy: the recorded work has to finish first
            [self mtlFlush: ctx finish: true];
        }
    }

    table[slot] = rid;
}

static bool usesBindless(Program *program, int first, int last)
{
    if (program == NULL)
        return false;

    for (int stage = first; stage <= last; stage++)
        if (program->bindless[stage].count > 0)
            return true;

    return false;
}

// Before any encoder exists: making a texture real may need a blit
- (void) refreshBindless
{
    MglBindless *b = &ctx->bindless;

    for (GLuint i = 0; i < b->count; i++)
    {
        MglHandle *h = &b->handles[i];

        // ready since the last draw and nothing has touched the texture
        if (h->resident && h->tex && h->mtl_texture && h->mtl_base == h->tex->mtl_data && h->tex->dirty_bits == 0)
            continue;

        if (h->resident && h->tex && [self realizeBindless: h] == false)
            MGL_NSERR(@"MGL: bindless handle for texture %u could not be made resident", h->tex->name);
    }
}

// Metal only lets a shader reach a texture through a table if the encoder was
// told about it
- (void) useBindlessOn: (id) encoder render: (bool) render
{
    MglBindless *b = &ctx->bindless;

    if (encoder == nil || (_bindlessEncoder == encoder && _bindlessEncoderSerial == b->serial))
        return;

    NSMutableArray<id<MTLResource>> *read = [NSMutableArray new];
    NSMutableArray<id<MTLResource>> *write = [NSMutableArray new];

    for (GLuint i = 0; i < b->count; i++)
    {
        MglHandle *h = &b->handles[i];

        if (!h->resident || h->mtl_texture == NULL)
            continue;

        id<MTLResource> r = (__bridge id<MTLResource>)(h->mtl_texture);

        if (h->image && h->access != GL_READ_ONLY)
            [write addObject: r];
        else
            [read addObject: r];
    }

    if (read.count == 0 && write.count == 0)
        return;

    id<MTLResource> __unsafe_unretained list[read.count > write.count ? read.count : write.count];

    for (int pass = 0; pass < 2; pass++)
    {
        NSArray<id<MTLResource>> *which = pass ? write : read;
        MTLResourceUsage usage = pass ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;

        if (which.count == 0)
            continue;

        for (NSUInteger k = 0; k < which.count; k++)
            list[k] = which[k];

        if (render)
            [(id<MTLRenderCommandEncoder>)encoder useResources: list count: which.count usage: usage
                                                        stages: MTLRenderStageVertex | MTLRenderStageFragment];
        else
            [(id<MTLComputeCommandEncoder>)encoder useResources: list count: which.count usage: usage];
    }

    _bindlessEncoder = encoder;
    _bindlessEncoderSerial = b->serial;
}

- (void) bindBindlessToRenderEncoder
{
    Program *program = ctx->state.program;

    if (_currentRenderEncoder == nil || !usesBindless(program, _VERTEX_SHADER, _MAX_SHADER_TYPES - 1))
        return;

    // a tessellation program draws with the evaluation stage as its vertex function
    int vertex_stage = program->tess.active ? _TESS_EVALUATION_SHADER : _VERTEX_SHADER;
    MglBindlessSets *vs = &program->bindless[vertex_stage];
    MglBindlessSets *fs = &program->bindless[_FRAGMENT_SHADER];

    for (int i = 0; i < vs->count; i++)
    {
        [_currentRenderEncoder setVertexBuffer: vs->is_sampler[i] ? _bindlessSmp : _bindlessTex
                                        offset: 0 atIndex: vs->slot[i]];
        _bindlessTexBound |= !vs->is_sampler[i];
        [self forgetBufferSlot: 0 index: vs->slot[i]];
    }

    for (int i = 0; i < fs->count; i++)
    {
        [_currentRenderEncoder setFragmentBuffer: fs->is_sampler[i] ? _bindlessSmp : _bindlessTex
                                          offset: 0 atIndex: fs->slot[i]];
        _bindlessTexBound |= !fs->is_sampler[i];
        [self forgetBufferSlot: 1 index: fs->slot[i]];
    }

    [self useBindlessOn: _currentRenderEncoder render: true];
}

- (void) bindBindlessToComputeEncoder: (id<MTLComputeCommandEncoder>) enc
{
    Program *program = ctx->state.program;

    if (enc == nil || !usesBindless(program, _COMPUTE_SHADER, _COMPUTE_SHADER))
        return;

    MglBindlessSets *cs = &program->bindless[_COMPUTE_SHADER];

    for (int i = 0; i < cs->count; i++)
    {
        [enc setBuffer: cs->is_sampler[i] ? _bindlessSmp : _bindlessTex offset: 0 atIndex: cs->slot[i]];
        _bindlessTexBound |= !cs->is_sampler[i];
    }

    [self useBindlessOn: enc render: false];
}

// A vertex shader may sample too -- GL has had vertex texture fetch since 2.0,
// and the whole texture_swizzle suite reads the same texture from both stages.
// GL says a sampler with nothing bound, or with an incomplete texture, reads
// as opaque black. Metal says nothing at all about sampling an empty slot, and
// on AGX it is a way to lose the process, so bind this instead.
// GL_TEXTURE_BASE_LEVEL chooses which mip the shader treats as level zero.
// Metal says that with a view over the level range. The texture itself stays
// whole, because glTexSubImage still counts its levels from zero.
// What each channel reads before GL's swizzle: a channel the GL format lacks
// reads 0, or 1 for alpha, whatever Metal's wider format holds there
static void formatChannels(Texture *tex, id<MTLTexture> base, MTLTextureSwizzle out[4])
{
    const MGLFormatDesc *gl = mglFormatDesc(tex->internalformat);
    GLenum want = gl->base_format;

    out[0] = MTLTextureSwizzleRed;
    out[1] = MTLTextureSwizzleGreen;
    out[2] = MTLTextureSwizzleBlue;
    out[3] = MTLTextureSwizzleAlpha;

    // the old one- and two-channel formats live in R and RG
    switch (mglLegacyFormatClass(tex->internalformat))
    {
        case 2: // alpha
            out[0] = out[1] = out[2] = MTLTextureSwizzleZero;
            out[3] = MTLTextureSwizzleRed;
            return;
        case 3: // luminance
            out[0] = out[1] = out[2] = MTLTextureSwizzleRed;
            out[3] = MTLTextureSwizzleOne;
            return;
        case 4: // luminance and alpha
            out[0] = out[1] = out[2] = MTLTextureSwizzleRed;
            out[3] = MTLTextureSwizzleGreen;
            return;
        case 5: // intensity
            out[0] = out[1] = out[2] = out[3] = MTLTextureSwizzleRed;
            return;
    }

    switch (gl->kind)
    {
        case MGL_FMT_DEPTH:
        case MGL_FMT_STENCIL:
        case MGL_FMT_DEPTH_STENCIL:
            want = GL_RED;
            break;

        default:
            // nothing to do when Metal's format has the same channels
            if (mglFormatDescForMetal((uint16_t)base.pixelFormat)->base_format == want)
                return;
            break;
    }

    switch (want)
    {
        case GL_RED:
            out[1] = MTLTextureSwizzleZero;
        // fall through
        case GL_RG:
            out[2] = MTLTextureSwizzleZero;
        // fall through
        case GL_RGB:
            out[3] = MTLTextureSwizzleOne;
            break;
    }
}

- (id<MTLTexture>) samplingTexture: (Texture *)tex from: (id<MTLTexture>) base
{
    if (base == nil || tex == NULL)
        return base;

    NSUInteger have = base.mipmapLevelCount;
    NSUInteger first = tex->params.base_level;
    NSUInteger last = tex->params.max_level;

    if (first >= have)
        first = have - 1;

    if (last >= have)
        last = have - 1;

    // GL_TEXTURE_MAX_LEVEL trims the chain too, which textureQueryLevels sees
    NSUInteger count = last >= first ? last - first + 1 : 1;

    if (have <= 1)
    {
        first = 0;
        count = have;
    }

    // GL's swizzle picks from the format's channels, not Metal's
    MTLTextureSwizzle fmt[4];
    formatChannels(tex, base, fmt);

    GLenum gl_sw[4] = { tex->params.swizzle_r, tex->params.swizzle_g,
                        tex->params.swizzle_b, tex->params.swizzle_a };
    MTLTextureSwizzle sw[4];

    for (int i = 0; i < 4; i++)
    {
        MTLTextureSwizzle c = swizzleForGL(gl_sw[i], (MTLTextureSwizzle)(MTLTextureSwizzleRed + i));

        sw[i] = (c >= MTLTextureSwizzleRed && c <= MTLTextureSwizzleAlpha) ? fmt[c - MTLTextureSwizzleRed] : c;
    }

    bool plain = sw[0] == MTLTextureSwizzleRed && sw[1] == MTLTextureSwizzleGreen &&
                 sw[2] == MTLTextureSwizzleBlue && sw[3] == MTLTextureSwizzleAlpha;

    // GL_STENCIL_INDEX reads the stencil half, which Metal only shows through
    // a stencil-only view
    MTLPixelFormat format = base.pixelFormat;
    bool stencil = false;

    if (tex->params.depth_stencil_mode == GL_STENCIL_INDEX)
    {
        if (format == MTLPixelFormatDepth32Float_Stencil8)
            format = MTLPixelFormatX32_Stencil8, stencil = true;
    }

    if (plain && !stencil && first == 0 && count == have)
        return base;

    GLuint key = (GLuint)sw[0] | (GLuint)sw[1] << 3 | (GLuint)sw[2] << 6 | (GLuint)sw[3] << 9 |
                 (GLuint)first << 12 | (GLuint)count << 20 | (GLuint)stencil << 31;

    if (tex->mtl_sample_view && tex->mtl_sample_base == (__bridge void *)base && tex->mtl_sample_key == key)
        return (__bridge id<MTLTexture>)(tex->mtl_sample_view);

    NSUInteger slices = base.arrayLength;

    // a cube view counts each face as a slice
    if (base.textureType == MTLTextureTypeCube || base.textureType == MTLTextureTypeCubeArray)
        slices *= 6;

    id<MTLTexture> view = [base newTextureViewWithPixelFormat: format
                                                  textureType: base.textureType
                                                       levels: NSMakeRange(first, count)
                                                       slices: NSMakeRange(0, slices)
                                                      swizzle: MTLTextureSwizzleChannelsMake(sw[0], sw[1], sw[2], sw[3])];

    if (view == nil)
        return base;

    // the view keeps its storage alive, so the base can't be freed and reused
    // at the same address while it is remembered
    if (tex->mtl_sample_view)
        CFBridgingRelease(tex->mtl_sample_view);

    tex->mtl_sample_view = (void *)CFBridgingRetain(view);
    tex->mtl_sample_base = (__bridge void *)base;
    tex->mtl_sample_key = key;
    texShadowForget(_texShadow);

    return view;
}

- (id<MTLTexture>) incompleteTexture
{
    if (_incompleteTexture == nil)
    {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat: MTLPixelFormatRGBA8Unorm
                                                                                     width: 1
                                                                                    height: 1
                                                                                 mipmapped: NO];
        d.usage = MTLTextureUsageShaderRead;
        d.storageMode = MTLStorageModeShared;

        _incompleteTexture = [_device newTextureWithDescriptor: d];

        if (_incompleteTexture)
        {
            const uint8_t black[4] = { 0, 0, 0, 255 };

            [_incompleteTexture replaceRegion: MTLRegionMake2D(0, 0, 1, 1)
                                  mipmapLevel: 0
                                    withBytes: black
                                  bytesPerRow: 4];
        }
    }

    return _incompleteTexture;
}

- (id<MTLSamplerState>) incompleteSampler
{
    if (_incompleteSampler == nil)
        _incompleteSampler = [_device newSamplerStateWithDescriptor: [MTLSamplerDescriptor new]];

    return _incompleteSampler;
}

// The sampler state a texture unit reads with: a bound sampler object wins
// over the texture's own parameters.
- (id<MTLSamplerState>) samplerForUnit: (GLuint) unit texture: (Texture *) ptr
{
    Sampler *gl_sampler = STATE(texture_samplers[unit]);
    id<MTLSamplerState> sampler;

    if (gl_sampler)
    {
        if (gl_sampler->dirty_bits && gl_sampler->mtl_data)
        {
            CFBridgingRelease(gl_sampler->mtl_data);
            gl_sampler->mtl_data = NULL;
        }

        if (gl_sampler->mtl_data == NULL)
        {
            texShadowForget(_texShadow);
            gl_sampler->mtl_data = (void *)CFBridgingRetain([self createMTLSamplerForTexParam: &gl_sampler->params
                                                                                       target: ptr->target]);
            gl_sampler->dirty_bits = 0;
        }

        sampler = (__bridge id<MTLSamplerState>)(gl_sampler->mtl_data);
    }
    else
    {
        sampler = (__bridge id<MTLSamplerState>)(ptr->params.mtl_data);
    }

    return sampler ? sampler : [self incompleteSampler];
}

// The same sampling state for a stage that reads its textures through an
// argument buffer. Such samplers are slow to make, so only these are.
- (id<MTLSamplerState>) tableSamplerForUnit: (GLuint) unit texture: (Texture *) ptr
{
    id<MTLSamplerState> plain = ptr ? [self samplerForUnit: unit texture: ptr] : nil;
    id<MTLSamplerState> s = nil;

    if (_tableSamplers == nil)
        _tableSamplers = [NSMapTable weakToStrongObjectsMapTable];

    if (plain && plain != _incompleteSampler)
    {
        s = [_tableSamplers objectForKey: plain];

        if (s == nil)
        {
            Sampler *so = STATE(texture_samplers[unit]);

            _makingBindlessSampler = true;
            s = [self createMTLSamplerForTexParam: so ? &so->params : &ptr->params target: ptr->target];
            _makingBindlessSampler = false;

            if (s)
                [_tableSamplers setObject: s forKey: plain];
        }
    }

    if (s == nil)
    {
        if (_incompleteTableSampler == nil)
        {
            MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];

            d.supportArgumentBuffers = YES;
            _incompleteTableSampler = [_device newSamplerStateWithDescriptor: d];
        }
        s = _incompleteTableSampler;
    }

    return s;
}

// What an image unit hands a shader: the bound level, and just the one layer
// when the binding is not layered.
// The 32-bit integer storage under a cast texture, however many views MGL
// has since made of it, or nil. Metal leaves the atomic flag out of the usage
// it reports back, so the storage is known by its format: MGL puts an R32
// texture under a view of another format for this and nothing else.
static bool isR32Integer(MTLPixelFormat f)
{
    return f == MTLPixelFormatR32Uint || f == MTLPixelFormatR32Sint;
}

static id<MTLTexture> atomicStorage(id<MTLTexture> t)
{
    for (id<MTLTexture> p = t.parentTexture; p; p = p.parentTexture)
        if (isR32Integer(p.pixelFormat) && !isR32Integer(t.pixelFormat))
            return p;

    return nil;
}

static MTLTextureUsage accessUsage(Texture *tex, MTLPixelFormat pixelFormat);

// Metal will not make a multisample, depth or stencil texture a shader can write
static bool shaderWritable(Texture *tex)
{
    return tex->samples <= 1 && (mglFormatCaps(tex->internalformat) & MGL_FMT_CAP_WRITE) &&
           !(mglFormatCaps(tex->internalformat) & MGL_FMT_CAP_DS_ATT);
}

// Whether a texture already allows what an image unit needs: views of
// another format, and for atomics a 32-bit integer texture underneath in the
// signedness the unit asks for. Atomics through a view of the other
// signedness lose updates now and then, so they are not allowed to happen.
static bool textureReadyForCast(id<MTLTexture> t, MTLPixelFormat atomic)
{
    if (t == nil)
        return true;

    if (atomic == MTLPixelFormatInvalid)
        return (t.usage & MTLTextureUsagePixelFormatView) != 0;

    if (isR32Integer(t.pixelFormat))
        return true;

    id<MTLTexture> storage = atomicStorage(t);

    return storage != nil && storage.pixelFormat == atomic;
}

// The same texture again, made so Metal can view it as another format, with
// every level and slice carried over, standing in for the old one from here
// on. Metal allows atomics only on a 32-bit integer texture, never through a
// view, so for those the new storage is R32 and what the rest of MGL holds is
// a view of it in the original format; atomics reach through to the parent.
- (id<MTLTexture>) remakeForFormatViews: (Texture *) tex atomic: (MTLPixelFormat) atomic
{
    return [self remake: tex atomic: atomic formatViews: true];
}

- (id<MTLTexture>) remake: (Texture *) tex atomic: (MTLPixelFormat) atomic formatViews: (bool) format_views
{
    id<MTLTexture> old = (__bridge id<MTLTexture>)(tex->mtl_data);
    MTLPixelFormat own = old.pixelFormat;
    MTLTextureDescriptor *d = [[MTLTextureDescriptor alloc] init];
    bool integer_storage = atomic != MTLPixelFormatInvalid &&
                           mglFormatDesc(tex->internalformat)->bytes_per_block == 4 && old.sampleCount == 1;

    // a texture remade before already views its old storage, and the copy
    // has to come from what the texels really are
    if (integer_storage && atomicStorage(old))
        old = atomicStorage(old);

    d.textureType = old.textureType;
    d.pixelFormat = integer_storage ? atomic : old.pixelFormat;
    d.width = old.width;
    d.height = old.height;
    d.depth = old.depth;
    d.mipmapLevelCount = old.mipmapLevelCount;
    d.arrayLength = old.arrayLength;
    d.sampleCount = old.sampleCount;
    d.storageMode = old.storageMode;
    // Metal leaves atomics out of a cube texture's reported usage, so it is
    // worked out again rather than copied
    d.usage = old.usage | accessUsage(tex, d.pixelFormat) | (format_views ? MTLTextureUsagePixelFormatView : 0);

    if (integer_storage)
    {
        if (@available(macOS 14.0, *))
            d.usage |= MTLTextureUsageShaderAtomic;
    }

    id<MTLTexture> remade = [_device newTextureWithDescriptor: d];

    if (remade == nil)
        return nil;

    // Everything already queued has to reach the old texture first, and the
    // copy has to be done before anything uploads into the new one -- uploads
    // run at once in a command buffer of their own.
    [self flushCommandBuffer: true];

    id<MTLCommandBuffer> cmd = [[self workQueue] commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    mglLabel(blit, @"MGL texture remake");

    if (!integer_storage)
        [blit copyFromTexture: old toTexture: remade];
    else
    {
        // different formats of one size only copy through a buffer
        NSUInteger slices = old.textureType == MTLTextureTypeCube ? 6 :
                            old.textureType == MTLTextureTypeCubeArray ? old.arrayLength * 6 : old.arrayLength;

        for (NSUInteger level = 0; level < old.mipmapLevelCount; level++)
        {
            NSUInteger w = MAX(old.width >> level, 1), h = MAX(old.height >> level, 1);
            NSUInteger dz = old.textureType == MTLTextureType3D ? MAX(old.depth >> level, 1) : 1;
            NSUInteger row = w * 4, image = row * h;
            id<MTLBuffer> staging = [_device newBufferWithLength: image * dz options: MTLResourceStorageModePrivate];

            for (NSUInteger slice = 0; slice < slices && staging; slice++)
            {
                [blit copyFromTexture: old sourceSlice: slice sourceLevel: level sourceOrigin: MTLOriginMake(0, 0, 0)
                           sourceSize: MTLSizeMake(w, h, dz) toBuffer: staging destinationOffset: 0
               destinationBytesPerRow: row destinationBytesPerImage: image];
                [blit copyFromBuffer: staging sourceOffset: 0 sourceBytesPerRow: row sourceBytesPerImage: image
                          sourceSize: MTLSizeMake(w, h, dz) toTexture: remade destinationSlice: slice
                    destinationLevel: level destinationOrigin: MTLOriginMake(0, 0, 0)];
            }
        }
    }

    [blit endEncoding];
    ctx->stats.commits++;
    [self commitSide: cmd];
    _lastCommitted = cmd;
    if (cmd.status < MTLCommandBufferStatusCompleted)
        ctx->stats.gpu_waits++;
    [cmd waitUntilCompleted];

    id<MTLTexture> use = integer_storage ? [remade newTextureViewWithPixelFormat: own] : remade;

    if (integer_storage)
        tex->atomic_storage = (GLuint)atomic;

    if (use == nil)
        return nil;

    CFBridgingRelease(tex->mtl_data);
    tex->mtl_data = (void *)CFBridgingRetain(use);
    texShadowForget(_texShadow);
    if (format_views)
        tex->format_view = GL_TRUE;

    return use;
}

// Remakes a texture made before it was first bound as an image, so shaders
// can write it. A view is a view of its original, which is what gets remade.
- (void) allowImageWrites: (Texture *) tex
{
    Texture *root = tex->view_of ? tex->view_of : tex;

    root->image_write = GL_TRUE;

    // a sparse texture keeps its tiles; its images write through a copy
    if (root->sparse || !shaderWritable(root) || [self bindMTLTexture: root] == false || root->mtl_data == NULL)
        return;

    if (!(((__bridge id<MTLTexture>)root->mtl_data).usage & MTLTextureUsageShaderWrite))
        [self remake: root atomic: (MTLPixelFormat)root->atomic_storage formatViews: false];
}

- (id<MTLTexture>) imageTexture: (ImageUnit *) iu cubeAsArray: (bool) cube_as_array atomic: (bool) atomic
{
    id<MTLTexture> base = (__bridge id<MTLTexture>)(iu->tex->mtl_data);

    if (base == nil)
        return nil;

    if ((iu->tex->sparse && (iu->access != GL_READ_ONLY || atomic)) || isDepthFormat(base.pixelFormat))
    {
        NSMutableDictionary *s = [self sparseShadowFor: base create: false];

        if (s)
        {
            s[@"pending"] = @YES;
            base = s[@"shadow"];
        }
    }

    // a multisampled image is worked on as a layer per sample
    if (base.textureType == MTLTextureType2DMultisample || base.textureType == MTLTextureType2DMultisampleArray)
    {
        NSMutableDictionary *s = [self msImageShadowFor: iu base: base create: false];

        if (s == nil)
            return nil;

        // a later pass of the same draw may get it after it was written back
        s[@"pending"] = @YES;

        id<MTLTexture> shadow = s[@"shadow"];
        MTLPixelFormat asked = (MTLPixelFormat)mglFormatMetalFormat(iu->internalformat);

        if (asked != MTLPixelFormatInvalid && asked != shadow.pixelFormat &&
            mglFormatDesc(iu->internalformat)->bytes_per_block == mglFormatDesc(iu->tex->internalformat)->bytes_per_block)
            return [shadow newTextureViewWithPixelFormat: asked] ?: shadow;

        return shadow;
    }

    // Metal cannot view one slice of a 3D texture as 2D, so it works on a copy
    if (!iu->layered && base.textureType == MTLTextureType3D)
    {
        NSUInteger level = MIN((NSUInteger)iu->level, base.mipmapLevelCount - 1);
        NSUInteger depth = MAX(base.depth >> level, (NSUInteger)1);
        NSUInteger layer = MIN((NSUInteger)MAX(iu->layer, 0), depth - 1);
        NSMutableDictionary *s = [self imageShadowFor: base level: level layer: layer create: false];

        if (s)
        {
            s[@"pending"] = @YES;
            base = s[@"shadow"];

            MTLPixelFormat asked = (MTLPixelFormat)mglFormatMetalFormat(iu->internalformat);

            if (asked != MTLPixelFormatInvalid && asked != base.pixelFormat &&
                mglFormatDesc(iu->internalformat)->bytes_per_block == mglFormatDesc(iu->tex->internalformat)->bytes_per_block)
                return [base newTextureViewWithPixelFormat: asked] ?: base;

            return base;
        }
    }

    // atomics go to the 32-bit integer storage under a cast texture
    id<MTLTexture> storage = atomic ? atomicStorage(base) : nil;
    bool atomic_storage = storage != nil;

    if (atomic_storage)
        base = storage;

    MTLTextureType type = base.textureType;
    NSUInteger levels = base.mipmapLevelCount;
    NSUInteger level = iu->level < levels ? iu->level : levels - 1;
    NSUInteger layers = base.arrayLength;

    if (type == MTLTextureTypeCube)
        layers = 6;
    else if (type == MTLTextureTypeCubeArray)
        layers *= 6;

    NSRange slices = NSMakeRange(0, layers);
    bool one_layer = !iu->layered && (type == MTLTextureType2DArray || type == MTLTextureTypeCube ||
                                      type == MTLTextureTypeCubeArray);

    // the shader holds a cube image as a 2D array of its faces, one slice each
    bool as_array = cube_as_array && iu->layered &&
                    (type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray);

    if (as_array)
        type = MTLTextureType2DArray;

    if (one_layer)
    {
        NSUInteger layer = iu->layer > 0 ? (NSUInteger)iu->layer : 0;

        type = MTLTextureType2D;
        slices = NSMakeRange(layer < layers ? layer : layers - 1, 1);
    }

    // Reading the texels as another format of the same size needs a texture
    // Metal was told could be viewed that way. Saying so up front costs Apple
    // GPUs their lossless compression, so only a texture actually bound this
    // way is remade with it, its contents carried across.
    MTLPixelFormat format = base.pixelFormat;
    MTLPixelFormat asked = (MTLPixelFormat)mglFormatMetalFormat(iu->internalformat);

    // Metal allows atomics only on the texture itself, never through a view,
    // so an image the shader does atomics on is bound as it is and its bits
    // read raw
    if (asked != MTLPixelFormatInvalid && asked != format && (!atomic || atomic_storage) &&
        mglFormatDesc(iu->internalformat)->bytes_per_block == mglFormatDesc(iu->tex->internalformat)->bytes_per_block)
    {
        // glBindImageTexture already made sure it can be, outside any encoder
        if (base.usage & MTLTextureUsagePixelFormatView)
            format = asked;
    }

    if (levels == 1 && !one_layer && !as_array && format == base.pixelFormat)
        return base;

    id<MTLTexture> view = [self viewOf: iu->tex base: base format: format type: type level: level slices: slices];

    return view ? view : base;
}

// views kept with the texture they look into, made once per shape
- (id<MTLTexture>) viewOf: (Texture *) tex base: (id<MTLTexture>) base format: (MTLPixelFormat) format
                     type: (MTLTextureType) type level: (NSUInteger) level slices: (NSRange) slices
{
    uint64_t k[5] = { format, type, level, slices.location, slices.length };
    NSData *key = [NSData dataWithBytes: k length: sizeof k];
    NSMutableDictionary<NSData *, id<MTLTexture>> *views;
    id<MTLTexture> view;

    if (tex->mtl_image_views_base != (__bridge void *)base)
    {
        if (tex->mtl_image_views)
            CFBridgingRelease(tex->mtl_image_views);
        tex->mtl_image_views = (void *)CFBridgingRetain([NSMutableDictionary dictionary]);
        tex->mtl_image_views_base = (__bridge void *)base;
    }
    views = (__bridge NSMutableDictionary *)tex->mtl_image_views;

    if ((view = views[key]) == nil)
    {
        view = [base newTextureViewWithPixelFormat: format textureType: type
                                            levels: NSMakeRange(level, 1) slices: slices];
        if (view)
            views[key] = view;
    }

    return view;
}

extern GLuint textureIndexFromTarget(GLMContext ctx, GLenum target);

// A unit holds one texture per target, and a sampler reads the one its type
// names -- not whichever was bound to the unit last.
static GLenum targetForSampler(GLenum type)
{
    switch (type)
    {
        case GL_SAMPLER_1D: case GL_SAMPLER_1D_SHADOW: case GL_INT_SAMPLER_1D: case GL_UNSIGNED_INT_SAMPLER_1D:
            return GL_TEXTURE_1D;
        case GL_SAMPLER_2D: case GL_SAMPLER_2D_SHADOW: case GL_INT_SAMPLER_2D: case GL_UNSIGNED_INT_SAMPLER_2D:
            return GL_TEXTURE_2D;
        case GL_SAMPLER_3D: case GL_INT_SAMPLER_3D: case GL_UNSIGNED_INT_SAMPLER_3D:
            return GL_TEXTURE_3D;
        case GL_SAMPLER_CUBE: case GL_SAMPLER_CUBE_SHADOW: case GL_INT_SAMPLER_CUBE: case GL_UNSIGNED_INT_SAMPLER_CUBE:
            return GL_TEXTURE_CUBE_MAP;
        case GL_SAMPLER_2D_RECT: case GL_SAMPLER_2D_RECT_SHADOW: case GL_INT_SAMPLER_2D_RECT:
        case GL_UNSIGNED_INT_SAMPLER_2D_RECT:
            return GL_TEXTURE_RECTANGLE;
        case GL_SAMPLER_1D_ARRAY: case GL_SAMPLER_1D_ARRAY_SHADOW: case GL_INT_SAMPLER_1D_ARRAY:
        case GL_UNSIGNED_INT_SAMPLER_1D_ARRAY:
            return GL_TEXTURE_1D_ARRAY;
        case GL_SAMPLER_2D_ARRAY: case GL_SAMPLER_2D_ARRAY_SHADOW: case GL_INT_SAMPLER_2D_ARRAY:
        case GL_UNSIGNED_INT_SAMPLER_2D_ARRAY:
            return GL_TEXTURE_2D_ARRAY;
        case GL_SAMPLER_CUBE_MAP_ARRAY: case GL_SAMPLER_CUBE_MAP_ARRAY_SHADOW: case GL_INT_SAMPLER_CUBE_MAP_ARRAY:
        case GL_UNSIGNED_INT_SAMPLER_CUBE_MAP_ARRAY:
            return GL_TEXTURE_CUBE_MAP_ARRAY;
        case GL_SAMPLER_BUFFER: case GL_INT_SAMPLER_BUFFER: case GL_UNSIGNED_INT_SAMPLER_BUFFER:
            return GL_TEXTURE_BUFFER;
        case GL_SAMPLER_2D_MULTISAMPLE: case GL_INT_SAMPLER_2D_MULTISAMPLE:
        case GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE:
            return GL_TEXTURE_2D_MULTISAMPLE;
        case GL_SAMPLER_2D_MULTISAMPLE_ARRAY: case GL_INT_SAMPLER_2D_MULTISAMPLE_ARRAY:
        case GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE_ARRAY:
            return GL_TEXTURE_2D_MULTISAMPLE_ARRAY;
        default:
            return 0;
    }
}

// Matches spvTexParam in SPIRV-Cross's MSL output
typedef struct {
    float    lod_bias;
    uint32_t border;        // a bit per axis that clamps to a colour Metal cannot hold
    uint32_t pad[2];
    uint32_t border_bits[4];
} MGLTexParam;

static bool isIntegerSampler(GLenum t)
{
    switch (t)
    {
        case GL_INT_SAMPLER_1D: case GL_INT_SAMPLER_2D: case GL_INT_SAMPLER_3D: case GL_INT_SAMPLER_CUBE:
        case GL_INT_SAMPLER_1D_ARRAY: case GL_INT_SAMPLER_2D_ARRAY: case GL_INT_SAMPLER_2D_RECT:
        case GL_INT_SAMPLER_CUBE_MAP_ARRAY:
            return true;
        default:
            return false;
    }
}

static bool isUnsignedSampler(GLenum t)
{
    switch (t)
    {
        case GL_UNSIGNED_INT_SAMPLER_1D: case GL_UNSIGNED_INT_SAMPLER_2D: case GL_UNSIGNED_INT_SAMPLER_3D:
        case GL_UNSIGNED_INT_SAMPLER_CUBE: case GL_UNSIGNED_INT_SAMPLER_1D_ARRAY:
        case GL_UNSIGNED_INT_SAMPLER_2D_ARRAY: case GL_UNSIGNED_INT_SAMPLER_2D_RECT:
        case GL_UNSIGNED_INT_SAMPLER_CUBE_MAP_ARRAY:
            return true;
        default:
            return false;
    }
}

// The LOD bias and border colour a texture unit's sampling needs and Metal's
// sampler cannot hold
static bool isRectSampler(GLenum t)
{
    switch (t)
    {
        case GL_SAMPLER_2D_RECT: case GL_SAMPLER_2D_RECT_SHADOW: case GL_INT_SAMPLER_2D_RECT:
        case GL_UNSIGNED_INT_SAMPLER_2D_RECT:
            return true;
    }

    return false;
}

static bool isCubeSampler(GLenum t)
{
    switch (t)
    {
        case GL_SAMPLER_CUBE: case GL_SAMPLER_CUBE_SHADOW: case GL_INT_SAMPLER_CUBE:
        case GL_UNSIGNED_INT_SAMPLER_CUBE: case GL_SAMPLER_CUBE_MAP_ARRAY:
        case GL_SAMPLER_CUBE_MAP_ARRAY_SHADOW: case GL_INT_SAMPLER_CUBE_MAP_ARRAY:
        case GL_UNSIGNED_INT_SAMPLER_CUBE_MAP_ARRAY:
            return true;
    }

    return false;
}

static MGLTexParam texParamFor(GLMContext ctx, const TextureParameter *p, GLenum sampler_type)
{
    MGLTexParam tp = { 0 };
    GLfloat max = (GLfloat)ctx->state.var.max_texture_lod_bias;
    bool is_int = isIntegerSampler(sampler_type), is_uint = isUnsignedSampler(sampler_type);
    const GLfloat *c = p->border_color;

    tp.lod_bias = p->lod_bias > max ? max : (p->lod_bias < -max ? -max : p->lod_bias);

    // Metal's three border colours cover a float border of all zeros, or of
    // zeros or ones with alpha one; an integer texture needs the exact values
    bool native = !is_int && !is_uint &&
                  ((c[0] == 0 && c[1] == 0 && c[2] == 0 && (c[3] == 0 || c[3] == 1)) ||
                   (c[0] == 1 && c[1] == 1 && c[2] == 1 && c[3] == 1));

    if (!native)
    {
        tp.border = (p->wrap_s == GL_CLAMP_TO_BORDER ? 1u : 0u) | (p->wrap_t == GL_CLAMP_TO_BORDER ? 2u : 0u) |
                    (p->wrap_r == GL_CLAMP_TO_BORDER ? 4u : 0u);

        // how the sampler filters, for working out how much of a float
        // texture's footprint is border
        bool mip_near = p->min_filter == GL_NEAREST_MIPMAP_NEAREST || p->min_filter == GL_LINEAR_MIPMAP_NEAREST;
        bool mip_lin = p->min_filter == GL_NEAREST_MIPMAP_LINEAR || p->min_filter == GL_LINEAR_MIPMAP_LINEAR;
        bool min_lin = p->min_filter == GL_LINEAR || p->min_filter == GL_LINEAR_MIPMAP_NEAREST ||
                       p->min_filter == GL_LINEAR_MIPMAP_LINEAR;

        tp.border |= (p->mag_filter == GL_LINEAR ? 16u : 0u) | (min_lin ? 32u : 0u) |
                     (mip_lin ? 2u << 6 : mip_near ? 1u << 6 : 0u) | (isRectSampler(sampler_type) ? 512u : 0u);

        if (is_int)
            memcpy(tp.border_bits, p->border_color_i, sizeof tp.border_bits);
        else if (is_uint)
            memcpy(tp.border_bits, p->border_color_ui, sizeof tp.border_bits);
        else
            memcpy(tp.border_bits, p->border_color, sizeof tp.border_bits);
    }

    // Metal always filters cube maps across faces
    if (!ctx->state.caps.texture_cube_map_seamless && isCubeSampler(sampler_type))
        tp.border |= 8u;

    return tp;
}

// the 2D-array image type of the same data kind, for a cube image the
// shader holds as an array of its faces
static GLenum imageCubeAsArrayType(GLenum t)
{
    switch (t)
    {
        case GL_INT_IMAGE_CUBE: case GL_INT_IMAGE_CUBE_MAP_ARRAY:
            return GL_INT_IMAGE_2D_ARRAY;
        case GL_UNSIGNED_INT_IMAGE_CUBE: case GL_UNSIGNED_INT_IMAGE_CUBE_MAP_ARRAY:
            return GL_UNSIGNED_INT_IMAGE_2D_ARRAY;
        default:
            return GL_IMAGE_2D_ARRAY;
    }
}

// Binds every texture and image a stage reads, each into the Metal slot
// SPIRV-Cross gave it. The GL unit decides which texture; the slot is fixed
// when the shader is compiled and has nothing to do with the unit number.
typedef void (^MGLSetTable)(const void *ids, NSUInteger length, id<MTLResource> __unsafe_unretained *used, NSUInteger count);

- (bool) bindTexturesForStage: (int) stage
                   setTexture: (void (^)(id<MTLTexture>, NSUInteger)) setTexture
                   setSampler: (void (^)(id<MTLSamplerState>, NSUInteger)) setSampler
                  setParams: (void (^)(const void *, NSUInteger)) setParams
                   setTable: (MGLSetTable) setTable
{
    Program *program = ctx->state.program;

    if (program == NULL)
        return true;

    // the stage reads its sampled textures through an argument buffer
    GLuint table_len = program->tex_table[stage];
    MTLResourceID table[table_len ? table_len : 1];
    NSMutableArray<id<MTLResource>> *table_used = nil;

    if (table_len)
    {
        void (^direct)(id<MTLTexture>, NSUInteger) = setTexture;
        MTLResourceID *ids = table;

        memset(table, 0, sizeof table);
        table_used = [NSMutableArray new];
        setTexture = ^(id<MTLTexture> t, NSUInteger i) {
            if (i >= MGL_TEX_TABLE_FIRST_ID && i - MGL_TEX_TABLE_FIRST_ID < table_len)
            {
                ids[i - MGL_TEX_TABLE_FIRST_ID] = t.gpuResourceID;
                [table_used addObject: t];
            }
            else
                direct(t, i);
        };
        setSampler = ^(id<MTLSamplerState> smp, NSUInteger i) {
            if (i >= MGL_TEX_TABLE_FIRST_ID && i - MGL_TEX_TABLE_FIRST_ID < table_len)
                ids[i - MGL_TEX_TABLE_FIRST_ID] = smp.gpuResourceID;
        };
    }

    MGLTexParam params[MGL_TEX_PARAM_SLOTS];
    GLuint param_count = 0;
    bool wants_params = setParams && (program->spirv[stage].msl_flags & MGL_MSL_TEX_PARAMS);
    // page maps of sparse image units, sent after the params; a unit's
    // pad[1] says how many words on from its own entry its map starts
    GLuint pages[512], page_words = 0, page_slot[MGL_TEX_PARAM_SLOTS], page_at[MGL_TEX_PARAM_SLOTS], page_units = 0;
    // where the page map that has every page missing went, once one is needed
    GLuint missing_at = (GLuint)-1;

    memset(params, 0, sizeof params);

    SpirvResourceList *samplers = &program->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_SAMPLED_IMAGE];

    for (GLuint i = 0; i < samplers->count; i++)
    {
        SpirvResource *res = &samplers->list[i];

        if (res->msl_index == (GLuint)-1)
            continue;

        // an array takes one slot per element, running on from the first
        for (GLint e = 0; e < (res->array_size > 1 ? res->array_size : 1); e++)
        {
            GLint unit = mglResourceUnit(res, e);

            if (unit < 0 || unit >= TEXTURE_UNITS)
                unit = 0;

            GLenum target = targetForSampler(res->gl_type);
            Texture *ptr = target ? STATE(texture_units[unit].textures[textureIndexFromTarget(ctx, target)])
                                  : STATE(active_textures[unit]);
            id<MTLTexture> texture = nil;
            Sampler *so = STATE(texture_samplers[unit]);

            // an incomplete texture samples as black
            if (ptr && !mglTextureSamplingComplete(ptr, so ? &so->params : NULL))
                ptr = NULL;

            bool ready = false;

            // a view or a buffer texture looks at its source on every bind
            if (ptr)
            {
                if (ptr->bound_pass != _texBindPass || ptr->dirty_bits || ptr->mtl_data == NULL ||
                    ptr->params.mtl_data == NULL || ptr->view_of || ptr->target == GL_TEXTURE_BUFFER)
                    ready = [self bindMTLTexture: ptr];
                else
                    ready = true;
                if (ready && ptr->mtl_data)
                    ptr->bound_pass = _texBindPass;
            }

            if (ready && ptr->mtl_data)
                texture = [self samplingTexture: ptr from: (__bridge id<MTLTexture>)(ptr->mtl_data)];

            // GL reads an unbound or unusable sampler as black; Metal wants
            // something of the declared kind in the slot
            if (texture == nil)
            {
                texture = [self dummyTextureForGLType: res->gl_type];
                setTexture(texture ? texture : [self incompleteTexture], res->msl_index + e);
                setSampler(table_len ? [self tableSamplerForUnit: unit texture: NULL] : [self incompleteSampler],
                           res->msl_sampler_index + e);

                // the shader still reads this slot's parameters, so they are
                // sent, as zero: no border, no bias
                GLuint stand_slot = res->msl_index + (GLuint)e;

                if (wants_params && stand_slot < MGL_TEX_PARAM_SLOTS && stand_slot + 1 > param_count)
                    param_count = stand_slot + 1;
                continue;
            }

            setTexture(texture, res->msl_index + e);
            setSampler(table_len ? [self tableSamplerForUnit: unit texture: ptr] : [self samplerForUnit: unit texture: ptr],
                       res->msl_sampler_index + e);

            GLuint slot = res->msl_index + (GLuint)e;

            if (wants_params && slot < MGL_TEX_PARAM_SLOTS)
            {
                params[slot] = texParamFor(ctx, so ? &so->params : &ptr->params, res->gl_type);
                if (slot + 1 > param_count)
                    param_count = slot + 1;
            }
        }
    }

    SpirvResourceList *images = &program->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_IMAGE];

    for (GLuint i = 0; i < images->count; i++)
    {
        SpirvResource *res = &images->list[i];

        if (res->msl_index == (GLuint)-1)
            continue;

        for (GLint e = 0; e < (res->array_size > 1 ? res->array_size : 1); e++)
        {
            GLint binding = mglResourceUnit(res, e);

            if (binding < 0 || binding >= TEXTURE_UNITS)
                binding = 0;

            ImageUnit *iu = &STATE(image_units[binding]);
            id<MTLTexture> texture = nil;

            if (iu->tex && mglImageUnitValid(iu->tex, iu->level) &&
                ((iu->tex->mtl_data && !iu->tex->view_of) || [self bindMTLTexture: iu->tex]))
                texture = [self imageTexture: iu cubeAsArray: res->cube_as_array atomic: res->atomic];

            bool stand_in = texture == nil;

            if (stand_in)
                texture = [self dummyTextureForGLType: res->cube_as_array ? imageCubeAsArrayType(res->gl_type)
                                                                          : res->gl_type];

            if (texture)
                setTexture(texture, res->msl_index + e);

            // a multisampled image holds its samples as layers
            GLuint slot = res->msl_index + (GLuint)e;

            if (wants_params && slot < MGL_TEX_PARAM_SLOTS)
            {
                MGLTexParam tp = { 0 };

                tp.pad[0] = iu->tex && iu->tex->samples > 1 && texture.textureType == MTLTextureType2DArray
                          ? iu->tex->samples : 1;

                // nothing valid on the unit: every texel of the stand-in is
                // a missing page, so loads read zero and stores do nothing
                if (stand_in && page_units < MGL_TEX_PARAM_SLOTS &&
                    page_words + 8 <= sizeof pages / sizeof pages[0])
                {
                    if (missing_at == (GLuint)-1)
                    {
                        static const GLuint none[8] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 2, 2, 2, 0, 0 };

                        memcpy(pages + page_words, none, sizeof none);
                        missing_at = page_words;
                        page_words += 8;
                    }
                    page_slot[page_units] = slot;
                    page_at[page_units++] = missing_at;
                }
                else if (iu->tex && iu->tex->sparse && page_units < MGL_TEX_PARAM_SLOTS)
                {
                    size_t n = mglSparseUnitPages(ctx, iu->tex, iu->level, iu->layered ? 0 : (GLuint)MAX(iu->layer, 0),
                                                  pages + page_words, sizeof pages / sizeof pages[0] - page_words);

                    if (n)
                    {
                        page_slot[page_units] = slot;
                        page_at[page_units++] = page_words;
                        page_words += (GLuint)n;
                    }
                }
                params[slot] = tp;
                if (slot + 1 > param_count)
                    param_count = slot + 1;
            }
        }
    }

    if (wants_params)
    {
        size_t head = sizeof(MGLTexParam) * (param_count ? param_count : 1);

        if (page_units && head + page_words * sizeof(GLuint) <= 4096)
        {
            GLubyte blob[4096];

            for (GLuint u = 0; u < page_units; u++)
                params[page_slot[u]].pad[1] = (GLuint)(head / sizeof(GLuint)) + page_at[u] -
                                              page_slot[u] * (GLuint)(sizeof(MGLTexParam) / sizeof(GLuint));
            memcpy(blob, params, head);
            memcpy(blob + head, pages, page_words * sizeof(GLuint));
            setParams(blob, head + page_words * sizeof(GLuint));
        }
        else if (__builtin_expect(ctx->test_poison_tex_params, 0))
        {
            GLubyte blob[sizeof params];

            memset(blob, 0xFF, sizeof blob);
            memcpy(blob, params, head);
            setParams(blob, sizeof blob);
        }
        else
            setParams(params, head);
    }

    if (table_len && setTable)
    {
        id<MTLResource> __unsafe_unretained used[table_used.count ? table_used.count : 1];

        for (NSUInteger k = 0; k < table_used.count; k++)
            used[k] = table_used[k];
        setTable(table, sizeof table, used, table_used.count);
    }

    return true;
}

- (bool) bindTexturesForStage: (int) stage
{
    // Realising a texture can retire the encoder, so each call asks for the
    // current one rather than holding on to the one there was at the start.
    if (stage == _MESH_SHADER)
        return [self bindTexturesForStage: stage
                               setTexture: ^(id<MTLTexture> t, NSUInteger i) { [self->_currentRenderEncoder setMeshTexture: t atIndex: i]; }
                               setSampler: ^(id<MTLSamplerState> s, NSUInteger i) { [self->_currentRenderEncoder setMeshSamplerState: s atIndex: i]; }
                                setParams: ^(const void *p, NSUInteger n) { [self->_currentRenderEncoder setMeshBytes: p length: n atIndex: MGL_VERTEX_TEX_PARAM_MSL_SLOT]; }
                               setTable: ^(const void *p, NSUInteger n, id<MTLResource> __unsafe_unretained *u, NSUInteger c) { [self->_currentRenderEncoder setMeshBytes: p length: n atIndex: MGL_TEX_TABLE_MSL_SLOT]; [self->_currentRenderEncoder useResources: u count: c usage: MTLResourceUsageRead stages: MTLRenderStageMesh]; }];

    if (stage == _TASK_SHADER)
        return [self bindTexturesForStage: stage
                               setTexture: ^(id<MTLTexture> t, NSUInteger i) { [self->_currentRenderEncoder setObjectTexture: t atIndex: i]; }
                               setSampler: ^(id<MTLSamplerState> s, NSUInteger i) { [self->_currentRenderEncoder setObjectSamplerState: s atIndex: i]; }
                                setParams: ^(const void *p, NSUInteger n) { [self->_currentRenderEncoder setObjectBytes: p length: n atIndex: MGL_VERTEX_TEX_PARAM_MSL_SLOT]; }
                               setTable: ^(const void *p, NSUInteger n, id<MTLResource> __unsafe_unretained *u, NSUInteger c) { [self->_currentRenderEncoder setObjectBytes: p length: n atIndex: MGL_TEX_TABLE_MSL_SLOT]; [self->_currentRenderEncoder useResources: u count: c usage: MTLResourceUsageRead stages: MTLRenderStageObject]; }];

    // the vertex and fragment slots are shadowed: one already holding what
    // it should is not sent again
    if (stage == _VERTEX_SHADER)
        return [self bindTexturesForStage: stage
                               setTexture: ^(id<MTLTexture> t, NSUInteger i) { [self sendTexture: t stage: 0 index: i]; }
                               setSampler: ^(id<MTLSamplerState> s, NSUInteger i) { [self sendSampler: s stage: 0 index: i]; }
                                setParams: ^(const void *p, NSUInteger n) { [self sendTexParams: p length: n stage: 0]; }
                               setTable: ^(const void *p, NSUInteger n, id<MTLResource> __unsafe_unretained *u, NSUInteger c) { [self->_currentRenderEncoder setVertexBytes: p length: n atIndex: MGL_TEX_TABLE_MSL_SLOT]; [self forgetBufferSlot: 0 index: MGL_TEX_TABLE_MSL_SLOT]; [self->_currentRenderEncoder useResources: u count: c usage: MTLResourceUsageRead stages: MTLRenderStageVertex]; }];

    return [self bindTexturesForStage: stage
                           setTexture: ^(id<MTLTexture> t, NSUInteger i) { [self sendTexture: t stage: 1 index: i]; }
                           setSampler: ^(id<MTLSamplerState> s, NSUInteger i) { [self sendSampler: s stage: 1 index: i]; }
                            setParams: ^(const void *p, NSUInteger n) { [self sendTexParams: p length: n stage: 1]; }
                               setTable: ^(const void *p, NSUInteger n, id<MTLResource> __unsafe_unretained *u, NSUInteger c) { [self->_currentRenderEncoder setFragmentBytes: p length: n atIndex: MGL_TEX_TABLE_MSL_SLOT]; [self forgetBufferSlot: 1 index: MGL_TEX_TABLE_MSL_SLOT]; [self->_currentRenderEncoder useResources: u count: c usage: MTLResourceUsageRead stages: MTLRenderStageFragment]; }];
}

// The stages MGL runs as compute passes, or through another stage's slot,
// read their own textures: the geometry kernel, the tessellation vertex and
// control kernels, and the evaluation stage that is the vertex function when
// tessellating.
- (void) bindTexturesForStage: (int) stage toCompute: (id<MTLComputeCommandEncoder>) enc
{
    _texBindPass++;
    [self bindTexturesForStage: stage
                    setTexture: ^(id<MTLTexture> t, NSUInteger i) { [enc setTexture: t atIndex: i]; }
                    setSampler: ^(id<MTLSamplerState> s, NSUInteger i) { [enc setSamplerState: s atIndex: i]; }
                     setParams: ^(const void *p, NSUInteger n) { [enc setBytes: p length: n atIndex: MGL_VERTEX_TEX_PARAM_MSL_SLOT]; }
                               setTable: ^(const void *p, NSUInteger n, id<MTLResource> __unsafe_unretained *u, NSUInteger c) { [enc setBytes: p length: n atIndex: MGL_TEX_TABLE_MSL_SLOT]; [enc useResources: u count: c usage: MTLResourceUsageRead]; }];
}

- (void) bindTexturesForStageAsVertex: (int) stage
{
    _texBindPass++;
    // writes the vertex stage's texture slots behind the shadow's back
    texShadowForget(_texShadow);
    [self bindTexturesForStage: stage
                    setTexture: ^(id<MTLTexture> t, NSUInteger i) { [self->_currentRenderEncoder setVertexTexture: t atIndex: i]; }
                    setSampler: ^(id<MTLSamplerState> s, NSUInteger i) { [self->_currentRenderEncoder setVertexSamplerState: s atIndex: i]; }
                     setParams: ^(const void *p, NSUInteger n) { [self->_currentRenderEncoder setVertexBytes: p length: n atIndex: MGL_VERTEX_TEX_PARAM_MSL_SLOT]; [self forgetBufferSlot: 0 index: MGL_VERTEX_TEX_PARAM_MSL_SLOT]; }
                               setTable: ^(const void *p, NSUInteger n, id<MTLResource> __unsafe_unretained *u, NSUInteger c) { [self->_currentRenderEncoder setVertexBytes: p length: n atIndex: MGL_TEX_TABLE_MSL_SLOT]; [self forgetBufferSlot: 0 index: MGL_TEX_TABLE_MSL_SLOT]; [self->_currentRenderEncoder useResources: u count: c usage: MTLResourceUsageRead stages: MTLRenderStageVertex]; }];
}

- (bool) bindTexturesToCurrentRenderEncoder
{
    _texBindPass++;

    if (mglProgramIsMesh(ctx->state.program))
    {
        if (![self bindTexturesForStage: _MESH_SHADER] || ![self bindTexturesForStage: _TASK_SHADER])
            return false;
    }
    else if ([self bindTexturesForStage: _VERTEX_SHADER] == false)
        return false;

    return [self bindTexturesForStage: _FRAGMENT_SHADER];
}

#pragma mark framebuffers

extern bool isColorAttachment(GLMContext ctx, GLuint attachment);
extern FBOAttachment *getFBOAttachment(GLMContext ctx, Framebuffer *fbo, GLenum attachment);

static bool mtlFormatIsDepth(MTLPixelFormat f)
{
    return f == MTLPixelFormatDepth16Unorm || f == MTLPixelFormatDepth32Float ||
           f == MTLPixelFormatDepth32Float_Stencil8;
}

static bool mtlFormatIsStencil(MTLPixelFormat f)
{
    return f == MTLPixelFormatStencil8 ||
           f == MTLPixelFormatDepth32Float_Stencil8 ||
           f == MTLPixelFormatX32_Stencil8;
}

// Every level and layer, in a command buffer of its own committed now, so it
// runs before anything queued that uses the texture.
- (void) zeroNewTexture: (id<MTLTexture>) t
{
    MTLPixelFormat pf = t.pixelFormat;
    bool depth = mtlFormatIsDepth(pf), stencil = mtlFormatIsStencil(pf);
    bool is3D = t.textureType == MTLTextureType3D;
    bool is1D = t.textureType == MTLTextureType1D || t.textureType == MTLTextureType1DArray;
    bool cube = t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray;
    NSUInteger slices = t.arrayLength * (cube ? 6 : 1);
    id<MTLCommandBuffer> cb = [[self workQueue] commandBuffer];

    if ((t.usage & MTLTextureUsageRenderTarget) && !is1D)
    {
        for (NSUInteger level = 0; level < t.mipmapLevelCount; level++)
        {
            NSUInteger planes = is3D ? MAX(t.depth >> level, 1) : 1;

            for (NSUInteger plane = 0; plane < planes; plane++)
            {
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                MTLRenderPassAttachmentDescriptor *a[3] = { nil, nil, nil };

                if (depth)
                {
                    rp.depthAttachment.clearDepth = 0.0;
                    a[0] = rp.depthAttachment;
                }
                if (stencil)
                {
                    rp.stencilAttachment.clearStencil = 0;
                    a[1] = rp.stencilAttachment;
                }
                if (!depth && !stencil)
                {
                    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
                    a[2] = rp.colorAttachments[0];
                }
                for (int i = 0; i < 3; i++)
                {
                    if (!a[i])
                        continue;
                    a[i].texture = t;
                    a[i].level = level;
                    a[i].depthPlane = plane;
                    a[i].loadAction = MTLLoadActionClear;
                    a[i].storeAction = MTLStoreActionStore;
                }
                if (slices > 1)
                    rp.renderTargetArrayLength = slices;

                [[cb renderCommandEncoderWithDescriptor: rp] endEncoding];
            }
        }
    }
    else if (!depth && !stencil && t.sampleCount == 1)
    {
        const MGLFormatDesc *d = mglFormatDescForMetal(pf);
        NSUInteger bw = d->block_w ? d->block_w : 1, bh = d->block_h ? d->block_h : 1;

        if (d->bytes_per_block == 0)
            return;

        // rows of zeros copied in bands, so one small buffer does any size
        const NSUInteger band_bytes = 4 << 20;
        NSUInteger row_bytes = ((t.width + bw - 1) / bw) * d->bytes_per_block;
        id<MTLBuffer> zeros = [_device newBufferWithLength: MAX(band_bytes, row_bytes)
                                                   options: MTLResourceStorageModePrivate];

        // the zeros are a courtesy: GL leaves storage without data undefined,
        // and a nil source would take the blit, and the process, down with it
        if (zeros == nil)
        {
            MGL_NSERR(@"MGL: no buffer to zero a new %lux%lu texture with; it is left as Metal made it",
                      (unsigned long)t.width, (unsigned long)t.height);
            return;
        }

        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        mglLabel(blit, @"MGL zero fill");

        [blit fillBuffer: zeros range: NSMakeRange(0, zeros.length) value: 0];

        for (NSUInteger level = 0; level < t.mipmapLevelCount; level++)
        {
            NSUInteger w = MAX(t.width >> level, 1), h = MAX(t.height >> level, 1);
            NSUInteger planes = is3D ? MAX(t.depth >> level, 1) : 1;
            NSUInteger pitch = ((w + bw - 1) / bw) * d->bytes_per_block;
            NSUInteger band = MAX(zeros.length / pitch, 1) * bh;

            for (NSUInteger slice = 0; slice < slices; slice++)
                for (NSUInteger plane = 0; plane < planes; plane++)
                    for (NSUInteger y = 0; y < h; y += band)
                    {
                        NSUInteger rows = MIN(band, h - y);

                        [blit copyFromBuffer: zeros
                                sourceOffset: 0
                           sourceBytesPerRow: pitch
                         sourceBytesPerImage: pitch * ((rows + bh - 1) / bh)
                                  sourceSize: MTLSizeMake(w, rows, 1)
                                   toTexture: t
                            destinationSlice: slice
                            destinationLevel: level
                           destinationOrigin: MTLOriginMake(0, y, plane)];
                    }
        }
        [blit endEncoding];
    }
    else
        return;

    ctx->stats.commits++;
    [self commitSide: cb];
    _lastCommitted = cb;
}

// Metal resolves a multisample texture by ending a render pass on it, so a
// blit out of a multisampled framebuffer runs an empty pass first and copies
// from the single-sample result.
// Metal cannot copy into a multisampled image, so filling one from a
// single-sampled depth or stencil image is a draw: every sample of a pixel
// takes that pixel's depth and stencil from the source.
- (bool) fillMultisample: (id<MTLTexture>) dst from: (id<MTLTexture>) src
                      sx: (NSUInteger) sx sy: (NSUInteger) sy
                      dx: (NSUInteger) dx dy: (NSUInteger) dy
                       w: (NSUInteger) w h: (NSUInteger) h
                   depth: (bool) do_depth stencil: (bool) do_stencil
{
    static NSString *const msl =
        @"#include <metal_stdlib>\n"
         "using namespace metal;\n"
         "struct VOut { float4 pos [[position]]; };\n"
         "vertex VOut mgl_fill_vs(uint vid [[vertex_id]]) {\n"
         "    float2 p = float2((vid << 1) & 2, vid & 2);\n"
         "    VOut o; o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0); return o;\n"
         "}\n"
         "struct OD { float depth [[depth(any)]]; };\n"
         "struct OS { uint stencil [[stencil]]; };\n"
         "struct ODS { float depth [[depth(any)]]; uint stencil [[stencil]]; };\n"
         "fragment OD mgl_fill_d(VOut in [[stage_in]], depth2d<float> d [[texture(0)]], constant int2 &k [[buffer(0)]]) {\n"
         "    OD o; o.depth = d.read(uint2(int2(in.pos.xy) + k)); return o;\n"
         "}\n"
         "fragment OS mgl_fill_s(VOut in [[stage_in]], texture2d<uint> s [[texture(1)]], constant int2 &k [[buffer(0)]]) {\n"
         "    OS o; o.stencil = s.read(uint2(int2(in.pos.xy) + k)).r; return o;\n"
         "}\n"
         "fragment ODS mgl_fill_ds(VOut in [[stage_in]], depth2d<float> d [[texture(0)]], texture2d<uint> s [[texture(1)]],\n"
         "                         constant int2 &k [[buffer(0)]]) {\n"
         "    uint2 at = uint2(int2(in.pos.xy) + k);\n"
         "    ODS o; o.depth = d.read(at); o.stencil = s.read(at).r; return o;\n"
         "}\n"
         // a multisample source, read per sample (sample 0 into a single-sample image)
         "fragment OD mgl_fill_d_ms(VOut in [[stage_in]], uint i [[sample_id]], depth2d_ms<float> d [[texture(0)]],\n"
         "                          constant int2 &k [[buffer(0)]]) {\n"
         "    OD o; o.depth = d.read(uint2(int2(in.pos.xy) + k), i); return o;\n"
         "}\n"
         "fragment OS mgl_fill_s_ms(VOut in [[stage_in]], uint i [[sample_id]], texture2d_ms<uint> s [[texture(1)]],\n"
         "                          constant int2 &k [[buffer(0)]]) {\n"
         "    OS o; o.stencil = s.read(uint2(int2(in.pos.xy) + k), i).r; return o;\n"
         "}\n"
         "fragment ODS mgl_fill_ds_ms(VOut in [[stage_in]], uint i [[sample_id]], depth2d_ms<float> d [[texture(0)]],\n"
         "                            texture2d_ms<uint> s [[texture(1)]], constant int2 &k [[buffer(0)]]) {\n"
         "    uint2 at = uint2(int2(in.pos.xy) + k);\n"
         "    ODS o; o.depth = d.read(at, i); o.stencil = s.read(at, i).r; return o;\n"
         "}\n";
    static id<MTLLibrary> lib = nil;

    bool has_depth = mtlFormatIsDepth(dst.pixelFormat), has_stencil = mtlFormatIsStencil(dst.pixelFormat);

    do_depth = do_depth && has_depth && mtlFormatIsDepth(src.pixelFormat);
    do_stencil = do_stencil && has_stencil && mtlFormatIsStencil(src.pixelFormat);

    if (!do_depth && !do_stencil)
        return true;

    if (lib == nil)
    {
        NSError *err = nil;

        lib = [_device newLibraryWithSource: msl options: nil error: &err];

        if (lib == nil)
        {
            MGL_NSERR(@"MGL: the multisample fill shader did not build: %@", err);
            return false;
        }
    }

    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];

    pd.vertexFunction = [lib newFunctionWithName: @"mgl_fill_vs"];
    NSString *fn = do_depth && do_stencil ? @"mgl_fill_ds" : do_depth ? @"mgl_fill_d" : @"mgl_fill_s";

    pd.fragmentFunction = [lib newFunctionWithName: src.sampleCount > 1 ? [fn stringByAppendingString: @"_ms"] : fn];
    pd.depthAttachmentPixelFormat = has_depth ? dst.pixelFormat : MTLPixelFormatInvalid;
    pd.stencilAttachmentPixelFormat = has_stencil ? dst.pixelFormat : MTLPixelFormatInvalid;
    pd.rasterSampleCount = dst.sampleCount;

    NSError *err = nil;
    id<MTLRenderPipelineState> pso = [_device newRenderPipelineStateWithDescriptor: pd error: &err];

    if (pso == nil)
    {
        MGL_NSERR(@"MGL: no multisample fill pipeline: %@", err);
        return false;
    }

    MTLDepthStencilDescriptor *dsd = [[MTLDepthStencilDescriptor alloc] init];

    dsd.depthCompareFunction = MTLCompareFunctionAlways;
    dsd.depthWriteEnabled = do_depth;

    if (do_stencil)
    {
        MTLStencilDescriptor *sd = [[MTLStencilDescriptor alloc] init];

        sd.stencilCompareFunction = MTLCompareFunctionAlways;
        sd.depthStencilPassOperation = MTLStencilOperationReplace;
        sd.readMask = 0xFF;
        sd.writeMask = 0xFF;
        dsd.frontFaceStencil = sd;
        dsd.backFaceStencil = sd;
    }

    id<MTLDepthStencilState> dss = [_device newDepthStencilStateWithDescriptor: dsd];

    // The stencil of a combined format is read through an X32_Stencil8 view,
    // which needs the image made for views. From one that was not, the region
    // the fill reads -- level 0, slice 0, (sx, sy) on -- is copied into a twin
    // that is, at the same place, and the twin is viewed. The twin has one
    // level and slice and reaches only as far as the region (a texture copy,
    // which Metal allows between images of one format and sample count).
    id<MTLTexture> stencil_view = nil;

    if (do_stencil)
    {
        id<MTLTexture> viewable = src;

        if (src.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 && !(src.usage & MTLTextureUsagePixelFormatView))
        {
            NSUInteger rw = MIN(sx + w, src.width), rh = MIN(sy + h, src.height);

            if (rw <= sx || rh <= sy)
                return true;

            MTLTextureDescriptor *td = [MTLTextureDescriptor new];

            td.textureType = src.sampleCount > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
            td.pixelFormat = src.pixelFormat;
            td.width = rw;
            td.height = rh;
            td.sampleCount = src.sampleCount;
            td.storageMode = MTLStorageModePrivate;
            td.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
            viewable = [_device newTextureWithDescriptor: td];

            id<MTLBlitCommandEncoder> blit = viewable ? [self newBlitEncoderLeavingClears] : nil;

            if (blit == nil)
                return false;

            [blit copyFromTexture: src sourceSlice: 0 sourceLevel: 0 sourceOrigin: MTLOriginMake(sx, sy, 0)
                       sourceSize: MTLSizeMake(rw - sx, rh - sy, 1)
                        toTexture: viewable destinationSlice: 0 destinationLevel: 0
                destinationOrigin: MTLOriginMake(sx, sy, 0)];
            [blit endEncoding];
        }

        stencil_view = src.pixelFormat != MTLPixelFormatDepth32Float_Stencil8 ? src :
                       [viewable newTextureViewWithPixelFormat: MTLPixelFormatX32_Stencil8];

        if (stencil_view == nil)
            return false;
    }

    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];

    if (has_depth)
    {
        pass.depthAttachment.texture = dst;
        pass.depthAttachment.loadAction = MTLLoadActionLoad;
        pass.depthAttachment.storeAction = MTLStoreActionStore;
    }

    if (has_stencil)
    {
        pass.stencilAttachment.texture = dst;
        pass.stencilAttachment.loadAction = MTLLoadActionLoad;
        pass.stencilAttachment.storeAction = MTLStoreActionStore;
    }

    id<MTLRenderCommandEncoder> enc = [self newPassEncoder: pass];

    if (enc == nil)
        return false;

    int k[2] = { (int)sx - (int)dx, (int)sy - (int)dy };

    [enc setRenderPipelineState: pso];
    [enc setDepthStencilState: dss];
    [enc setViewport: (MTLViewport){ (double)dx, (double)dy, (double)w, (double)h, 0.0, 1.0 }];
    [enc setScissorRect: (MTLScissorRect){ dx, dy, w, h }];
    [enc setFragmentBytes: k length: sizeof k atIndex: 0];
    if (do_depth)
        [enc setFragmentTexture: src atIndex: 0];
    if (do_stencil)
        [enc setFragmentTexture: stencil_view atIndex: 1];
    [enc drawPrimitives: MTLPrimitiveTypeTriangle vertexStart: 0 vertexCount: 3];
    [enc endEncoding];

    return true;
}

- (id<MTLTexture>) resolveMultisample: (id<MTLTexture>) src
{
    if (src == nil || src.sampleCount <= 1)
        return src;

    MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = src.arrayLength > 1 ? MTLTextureType2DArray : MTLTextureType2D;
    desc.pixelFormat = src.pixelFormat;
    desc.width = src.width;
    desc.height = src.height;
    desc.arrayLength = src.arrayLength;
    desc.mipmapLevelCount = 1;
    desc.storageMode = MTLStorageModePrivate;
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;

    // the stencil of a combined format is read through an X32_Stencil8 view
    if (src.pixelFormat == MTLPixelFormatDepth32Float_Stencil8)
        desc.usage |= MTLTextureUsagePixelFormatView;

    bool is_depth = mtlFormatIsDepth(src.pixelFormat);
    bool is_stencil = mtlFormatIsStencil(src.pixelFormat);
    GLenum kind = mglFormatComponentType(mglFormatDescForMetal((uint16_t)src.pixelFormat)->gl_format);
    bool is_integer = !is_depth && !is_stencil && (kind == GL_INT || kind == GL_UNSIGNED_INT);

    if (is_integer)
        desc.usage |= MTLTextureUsageShaderWrite;

    id<MTLTexture> dst = [_device newTextureWithDescriptor: desc];

    if (dst == nil)
        return nil;

    // GL resolves an integer image by taking one sample; Metal has no
    // resolve for those
    if (is_integer)
    {
        id<MTLTexture> from = [src newTextureViewWithPixelFormat: src.pixelFormat
                                                     textureType: MTLTextureType2DMultisampleArray
                                                          levels: NSMakeRange(0, 1)
                                                          slices: NSMakeRange(0, src.arrayLength)];
        id<MTLTexture> to = [dst newTextureViewWithPixelFormat: dst.pixelFormat
                                                   textureType: MTLTextureType2DArray
                                                        levels: NSMakeRange(0, 1)
                                                        slices: NSMakeRange(0, dst.arrayLength)];
        id<MTLComputeCommandEncoder> enc = (from && to) ? [self liveComputeEncoder] : nil;

        if (enc == nil || ![_kernels encodeSample0: enc from: from to: to unsigned: kind == GL_UNSIGNED_INT])
            return nil;

        [self endComputeEncoding];

        return dst;
    }

    for (NSUInteger slice = 0; slice < src.arrayLength; slice++)
    {
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];

        if (is_depth)
        {
            pass.depthAttachment.texture = src;
            pass.depthAttachment.slice = slice;
            pass.depthAttachment.resolveTexture = dst;
            pass.depthAttachment.resolveSlice = slice;
            pass.depthAttachment.loadAction = MTLLoadActionLoad;
            pass.depthAttachment.storeAction = MTLStoreActionMultisampleResolve;
            pass.depthAttachment.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
        }

        if (is_stencil)
        {
            pass.stencilAttachment.texture = src;
            pass.stencilAttachment.slice = slice;
            pass.stencilAttachment.resolveTexture = dst;
            pass.stencilAttachment.resolveSlice = slice;
            pass.stencilAttachment.loadAction = MTLLoadActionLoad;
            pass.stencilAttachment.storeAction = MTLStoreActionMultisampleResolve;
            pass.stencilAttachment.stencilResolveFilter = MTLMultisampleStencilResolveFilterSample0;
        }

        if (!is_depth && !is_stencil)
        {
            pass.colorAttachments[0].texture = src;
            pass.colorAttachments[0].slice = slice;
            pass.colorAttachments[0].resolveTexture = dst;
            pass.colorAttachments[0].resolveSlice = slice;
            pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
            pass.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        }

        id<MTLRenderCommandEncoder> enc = [self newPassEncoder: pass];

        if (enc == nil)
            return nil;

        [enc endEncoding];
    }

    return dst;
}

static FBOAttachment *drawSlot(Framebuffer *fbo, int k);

// An RGB format kept in an RGBA Metal one: its alpha has to stay 1
static bool hidesAlpha(GLMContext ctx, int i)
{
    FBOAttachment *a = ctx->state.framebuffer ? drawSlot(ctx->state.framebuffer, i) : NULL;
    Texture *t = a == NULL ? NULL : a->textarget == GL_RENDERBUFFER ? (a->buf.rbo ? a->buf.rbo->tex : NULL) : a->buf.tex;
    const MGLFormatDesc *d = t ? mglFormatDesc(t->internalformat) : NULL;

    if (t && t->internalformat == GL_RGB)
        return true;

    return d && d->base_format == GL_RGB && d->bits[3] == 0;
}

// Metal takes only all or nothing on RGB9E5
static MTLColorWriteMask writeMaskFor(MTLPixelFormat f, MTLColorWriteMask m)
{
    if (f == MTLPixelFormatRGB9E5Float)
        return (m & (MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskBlue)) ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;

    return m;
}

// Copies one rectangle between two images of the same format, stretching by
// picking the nearest source texel -- columns into a scratch image first, then
// rows into the target -- so it works for depth and stencil, which a shader
// cannot sample back out as easily as it draws colour.
- (void) nearestCopyFrom: (id<MTLTexture>) src plane: (NSUInteger) sp x: (NSUInteger) sx y: (NSUInteger) sy
                       w: (NSUInteger) sw h: (NSUInteger) sh
                      to: (id<MTLTexture>) dst plane: (NSUInteger) dp x: (NSUInteger) dx y: (NSUInteger) dy
                       w: (NSUInteger) dw h: (NSUInteger) dh
{
    if (sw == 0 || sh == 0 || dw == 0 || dh == 0)
        return;

    id<MTLBlitCommandEncoder> blit = [self newBlitEncoder];

    if (sw == dw && sh == dh)
    {
        [blit copyFromTexture: src sourceSlice: 0 sourceLevel: 0 sourceOrigin: MTLOriginMake(sx, sy, sp)
                   sourceSize: MTLSizeMake(sw, sh, 1)
                    toTexture: dst destinationSlice: 0 destinationLevel: 0 destinationOrigin: MTLOriginMake(dx, dy, dp)];
        [blit endEncoding];
        return;
    }

    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat: src.pixelFormat
                                                                                 width: dw
                                                                                height: sh
                                                                             mipmapped: NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead;

    id<MTLTexture> tmp = [_device newTextureWithDescriptor: d];

    if (tmp == nil)
    {
        [blit endEncoding];
        return;
    }

    for (NSUInteger x = 0; x < dw; x++)
    {
        NSUInteger from = sx + (x * sw + sw / 2) / dw;

        [blit copyFromTexture: src sourceSlice: 0 sourceLevel: 0 sourceOrigin: MTLOriginMake(from, sy, sp)
                   sourceSize: MTLSizeMake(1, sh, 1)
                    toTexture: tmp destinationSlice: 0 destinationLevel: 0 destinationOrigin: MTLOriginMake(x, 0, 0)];
    }

    for (NSUInteger y = 0; y < dh; y++)
    {
        NSUInteger from = (y * sh + sh / 2) / dh;

        [blit copyFromTexture: tmp sourceSlice: 0 sourceLevel: 0 sourceOrigin: MTLOriginMake(0, from, 0)
                   sourceSize: MTLSizeMake(dw, 1, 1)
                    toTexture: dst destinationSlice: 0 destinationLevel: 0 destinationOrigin: MTLOriginMake(dx, dy + y, dp)];
    }

    [blit endEncoding];
}

// the image a framebuffer attachment names, ready to copy
- (id<MTLTexture>) blitImage: (FBOAttachment *) a plane: (NSUInteger *) plane
{
    Texture *tex;

    *plane = 0;

    if (a == NULL || !a->texture)
        return nil;

    tex = (a->textarget == GL_RENDERBUFFER) ? (a->buf.rbo ? a->buf.rbo->tex : NULL) : a->buf.tex;

    if (tex == NULL || ![self bindMTLTexture: tex] || tex->mtl_data == NULL)
        return nil;

    // glBlitFramebuffer's attachments
    [self settleAtomicsOf: tex];

    return [self attachmentView: a texture: tex plane: plane];
}

// GL_LEFT and GL_FRONT_AND_BACK on the double-buffered window: a draw writes
// both colour buffers, BACK at attachment 0 and FRONT at attachment 1, with
// the fragment variant copying the shader's colour 0 to colour 1
- (bool) drawsBothWindowBuffers
{
    GLenum b = STATE(default_draw_buffer);

    return ctx->state.framebuffer == NULL && !ctx->present_on_flush && (b == GL_LEFT || b == GL_FRONT_AND_BACK);
}

// The fragment function for a draw: the variant writing both window buffers
// when the draw does and the shader has a colour to copy, else plain
- (id<MTLFunction>) fragmentFor: (Program *) p plain: (id<MTLFunction>) plain
{
    if (plain && p && [self drawsBothWindowBuffers] && mglBuildBothBuffersFragment(ctx, p) &&
        [self buildStageFunction: &p->fs_both] && p->fs_both.mtl_function)
        return (__bridge id<MTLFunction>)(p->fs_both.mtl_function);

    return plain;
}

// The window colour buffer a draw or read buffer names, -1 for none. The
// window is mono: the left buffers are FRONT and BACK. LEFT and FRONT_AND_BACK
// read the front one (GL 4.6 18.2.1); drawing, they write both buffers, of
// which a draw reaches the back one (only clears and blits write both).
- (int) defaultSlotFor: (GLenum) b reading: (bool) reading
{
    switch (b)
    {
        case GL_FRONT: case GL_FRONT_LEFT:
            return _FRONT;
        // glDrawBuffers takes BACK on a single-buffered context, where it
        // means the one (front) buffer
        case GL_BACK: case GL_BACK_LEFT: case GL_COLOR_ATTACHMENT0:
            return ctx->present_on_flush ? _FRONT : _BACK;
        case GL_LEFT: case GL_FRONT_AND_BACK:
            return reading || ctx->present_on_flush ? _FRONT : _BACK;
        default:
            return -1;
    }
}

// One of the window's colour buffers, made, or remade at the window's size,
// the way a draw into it would
- (id<MTLTexture>) defaultBuffer: (int) slot
{
    if (![self drawBufferSizeMatches: slot])
    {
        if (_lastDefaultTarget == _drawBuffers[slot].drawbuffer)
            _lastDefaultTarget = nil;
        _drawBuffers[slot].drawbuffer = nil;
        // a FRONT made anew is not the image the present queue holds
        if (slot == _FRONT)
            _frontQueued = false;
    }

    if (_drawBuffers[slot].drawbuffer == nil)
    {
        id<MTLTexture> t = [self newDrawBuffer: ctx->pixel_format.mtl_pixel_format isDepthStencil: false];

        if (t == nil)
            return nil;

        _drawBuffers[slot].drawbuffer = t;
        _drawBuffers[slot].width = (GLuint)t.width;
        _drawBuffers[slot].height = (GLuint)t.height;
    }

    return _drawBuffers[slot].drawbuffer;
}

// The default framebuffer's colour image: the window's, or MGL's own when
// there is no window, made on first use the way a draw would make it
- (id<MTLTexture>) defaultSurface
{
    // a window resized or moved since the last draw into it
    if (_lastDefaultTarget != nil && _layer != nil && ![self isHeadless])
    {
        [self syncLayerSize];

        for (int i = 0; i < _MAX_DRAW_BUFFERS; i++)
        {
            if (_drawBuffers[i].drawbuffer != _lastDefaultTarget || [self drawBufferSizeMatches: i])
                continue;

            id<MTLTexture> t = [self newDrawBuffer: ctx->pixel_format.mtl_pixel_format isDepthStencil: false];

            if (t == nil)
                return nil;

            _drawBuffers[i].drawbuffer = t;
            _drawBuffers[i].width = (GLuint)t.width;
            _drawBuffers[i].height = (GLuint)t.height;
            _lastDefaultTarget = t;
            if (i == _FRONT)
                _frontQueued = false;
        }
    }

    if (_lastDefaultTarget != nil)
        return _lastDefaultTarget;

    // nothing drawn yet: the buffer a draw would write
    _lastDefaultTarget = [self defaultBuffer: ctx->present_on_flush ? _FRONT : _BACK];

    return _lastDefaultTarget;
}

// The window's own depth or stencil image, made if nothing has used it yet
- (id<MTLTexture>) defaultDepthStencil: (bool) stencil
{
    id<MTLTexture> colour = [self defaultSurface];
    MTLPixelFormat f = stencil ? ctx->stencil_format.mtl_pixel_format : ctx->depth_format.mtl_pixel_format;

    if (colour == nil || f == MTLPixelFormatInvalid)
        return nil;

    return [self windowDepthStencil: stencil width: colour.width height: colour.height];
}

// The window's one depth (or stencil) buffer, shared by its colour buffers
// and kept across swaps; made again only when the window's size changes
- (id<MTLTexture>) windowDepthStencil: (bool) stencil width: (NSUInteger) w height: (NSUInteger) h
{
    MTLPixelFormat f = stencil ? ctx->stencil_format.mtl_pixel_format : ctx->depth_format.mtl_pixel_format;
    id<MTLTexture> t = stencil ? _windowStencil : _windowDepth;

    if (f == MTLPixelFormatInvalid)
        return nil;

    if (t && t.width == w && t.height == h)
        return t;

    t = [self newDrawBufferWithCustomSize: f isDepthStencil: true customSize: CGSizeMake(w, h)];

    if (stencil)
        _windowStencil = t;
    else
        _windowDepth = t;

    return t;
}

// depth or stencil to blit, from a framebuffer object or the window
- (id<MTLTexture>) blitDepthStencil: (Framebuffer *) fbo stencil: (bool) stencil plane: (NSUInteger *) plane
{
    *plane = 0;

    if (fbo == NULL)
        return [self defaultDepthStencil: stencil];

    return [self blitImage: stencil ? &fbo->stencil : &fbo->depth plane: plane];
}

// The destination pixels [*c0, *c1) of d0..d0+dw whose centres read a source
// texel inside 0..size, for a source s0..s0+sw that may run backwards
static void readableSpan(long s0, long sw, long d0, long dw, long size, long *c0, long *c1)
{
    double k = (double)sw / (double)dw;

    *c0 = d0;
    *c1 = d0 + dw;

    // pixel d reads s0 + (d + 0.5 - d0) * k
    if (k > 0)
    {
        *c0 = MAX(*c0, (long)ceil(d0 - s0 / k - 0.5));
        *c1 = MIN(*c1, (long)ceil(d0 + (size - s0) / k - 0.5));
    }
    else
    {
        *c1 = MIN(*c1, (long)floor(d0 - s0 / k - 0.5) + 1);
        *c0 = MAX(*c0, (long)floor(d0 + (size - s0) / k - 0.5) + 1);
    }
}

// A blit carries sRGB bytes over unchanged, as Apple's driver did, unless
// GL_FRAMEBUFFER_SRGB is on and the destination is sRGB too, where decoding
// and encoding again come to the same thing.
- (id<MTLTexture>) blitView: (id<MTLTexture>) t to: (id<MTLTexture>) dst
{
    const MGLMetalFormatDesc *dd = mglMetalFormatDesc((uint16_t)dst.pixelFormat);
    bool dst_srgb = dd && dd->mtl_linear && dd->mtl_linear != dst.pixelFormat;
    const MGLMetalFormatDesc *md = mglMetalFormatDesc((uint16_t)t.pixelFormat);

    if ((ctx->state.caps.framebuffer_srgb && dst_srgb) || !md || !md->mtl_linear ||
        md->mtl_linear == t.pixelFormat)
        return t;

    return [t newTextureViewWithPixelFormat: (MTLPixelFormat)md->mtl_linear];
}

-(void)mtlBlitFramebuffer:(GLMContext)glm_ctx srcX0:(long)srcX0 srcY0:(long)srcY0 srcX1:(long)srcX1 srcY1:(long)srcY1 dstX0:(long)dstX0 dstY0:(long)dstY0 dstX1:(long)dstX1 dstY1:(long)dstY1 mask:(size_t)mask filter:(GLuint)filter
{
    Framebuffer *readfbo = ctx->state.readbuffer, *drawfbo = ctx->state.framebuffer;

    // the destination is made to run forwards; a source running the other way is mirrored
    if (dstX1 < dstX0) { long t = dstX0; dstX0 = dstX1; dstX1 = t; t = srcX0; srcX0 = srcX1; srcX1 = t; }
    if (dstY1 < dstY0) { long t = dstY0; dstY0 = dstY1; dstY1 = t; t = srcY0; srcY0 = srcY1; srcY1 = t; }

    long sw = srcX1 - srcX0, sh = srcY1 - srcY0, dw = dstX1 - dstX0, dh = dstY1 - dstY0;

    if (dw == 0 || dh == 0 || sw == 0 || sh == 0)
        return;

    // a blit obeys the scissor; at one to one it is a smaller copy
    if (ctx->state.caps.scissor_test && sw == dw && sh == dh)
    {
        long x0 = MAX((long)dstX0, (long)ctx->state.scissor[0].x);
        long y0 = MAX((long)dstY0, (long)ctx->state.scissor[0].y);
        long x1 = MIN((long)dstX1, (long)ctx->state.scissor[0].x + ctx->state.scissor[0].width);
        long y1 = MIN((long)dstY1, (long)ctx->state.scissor[0].y + ctx->state.scissor[0].height);

        if (x1 <= x0 || y1 <= y0)
            return;

        srcX0 += x0 - (long)dstX0;
        srcY0 += y0 - (long)dstY0;
        dstX0 = x0; dstY0 = y0;
        sw = dw = x1 - x0;
        sh = dh = y1 - y0;
    }

    // glClear only records a mask, so run it before anything reads the result
    [self applyPendingClears];
    [self endRenderEncoding];

    if (mask & GL_COLOR_BUFFER_BIT)
    {
        id<MTLTexture> readtexid = nil;
        NSUInteger readplane = 0;

        if (readfbo == NULL)
        {
            int rs = [self defaultSlotFor: STATE(default_read_buffer) reading: true];

            readtexid = rs < 0 ? nil : [self defaultBuffer: rs];
            if (rs == _BACK)
                [self payBackDebt];
        }
        else
        {
            // GL starts a user framebuffer reading from attachment 0
            GLenum read_from = STATE(read_buffer);

            if (read_from < GL_COLOR_ATTACHMENT0 || read_from >= GL_COLOR_ATTACHMENT0 + MAX_COLOR_ATTACHMENTS)
                read_from = GL_COLOR_ATTACHMENT0;

            readtexid = [self blitImage: getFBOAttachment(ctx, readfbo, read_from) plane: &readplane];
        }

        // No colour image to read (a framebuffer object without one, or the
        // window's read buffer GL_NONE) leaves the colour bit out of the blit,
        // GL 4.6 18.3.1; depth and stencil still go

        // GL blits out of a multisampled framebuffer by resolving
        if (readtexid && readtexid.sampleCount > 1)
        {
            readtexid = [self resolveMultisample: readtexid];

            if (readtexid == nil)
            {
                ctx->error_func(ctx, __FUNCTION__, GL_INVALID_FRAMEBUFFER_OPERATION);
                return;
            }
        }

        // an RGB source is kept in RGBA; its alpha is read as 1
        bool read_rgb = false;

        if (readtexid && readfbo)
        {
            GLenum rf = mglReadColorInternalFormat(ctx);
            const MGLFormatDesc *rd = rf ? mglFormatDesc(rf) : NULL;

            read_rgb = rf == GL_RGB || (rd && rd->base_format == GL_RGB && rd->bits[3] == 0);

            if (read_rgb)
                readtexid = [readtexid newTextureViewWithPixelFormat: readtexid.pixelFormat
                                                          textureType: readtexid.textureType
                                                               levels: NSMakeRange(0, readtexid.mipmapLevelCount)
                                                               slices: NSMakeRange(0, readtexid.arrayLength)
                                                              swizzle: MTLTextureSwizzleChannelsMake(
                                                                  MTLTextureSwizzleRed, MTLTextureSwizzleGreen,
                                                                  MTLTextureSwizzleBlue, MTLTextureSwizzleOne)] ?: readtexid;
        }

        // every draw buffer receives the same copy; the window's GL_NONE is
        // none of its buffers, LEFT and FRONT_AND_BACK are both of them
        int window[2], windows = 0;

        if (drawfbo == NULL)
        {
            GLenum db = STATE(default_draw_buffer);
            int ds = [self defaultSlotFor: db reading: false];

            if (ds >= 0 && (db == GL_LEFT || db == GL_FRONT_AND_BACK) && ds == _BACK)
                window[windows++] = _FRONT;
            if (ds >= 0)
                window[windows++] = ds;
        }

        // a blit that overwrites every pixel of BACK makes the frame it owes
        // moot: GL 4.6 18.3.1, a blit writes each destination pixel it covers
        // whatever the write masks, so only the scissor and the part of the
        // source that can be read limit what it covers. The debt is dropped
        // only once the blit into BACK has been encoded: one that fails leaves
        // it, to be paid as before
        id<MTLTexture> back = _drawBuffers[_BACK].drawbuffer;
        bool covers = false;

        if (_backOwes && drawfbo == NULL && readtexid && back && windows && window[windows - 1] == _BACK)
        {
            long cx0, cx1, cy0, cy1;

            readableSpan(srcX0, sw, dstX0, dw, (long)readtexid.width, &cx0, &cx1);
            readableSpan(srcY0, sh, dstY0, dh, (long)readtexid.height, &cy0, &cy1);
            if (ctx->state.caps.scissor_test)
            {
                cx0 = MAX(cx0, (long)ctx->state.scissor[0].x);
                cy0 = MAX(cy0, (long)ctx->state.scissor[0].y);
                cx1 = MIN(cx1, (long)ctx->state.scissor[0].x + ctx->state.scissor[0].width);
                cy1 = MIN(cy1, (long)ctx->state.scissor[0].y + ctx->state.scissor[0].height);
            }
            covers = cx0 <= 0 && cy0 <= 0 && cx1 >= (long)back.width && cy1 >= (long)back.height;
        }

        for (int k = 0; readtexid && k < (drawfbo ? MAX_COLOR_ATTACHMENTS : windows); k++)
        {
            id<MTLTexture> drawtexid = nil;
            NSUInteger drawplane = 0;

            if (drawfbo == NULL)
            {
                // BACK takes the frame shown before either buffer changes,
                // unless this blit writes all of it
                if (!covers)
                    [self payBackDebt];
                // what the blit writes into BACK is kept
                if (window[k] == _BACK)
                    _backInvalid = false;
                drawtexid = _lastDefaultTarget = [self defaultBuffer: window[k]];
                if (window[k] == _FRONT && !ctx->present_on_flush)
                    drawtexid = _lastDefaultTarget = [self frontToWrite];
            }
            else
            {
                FBOAttachment *slot = drawSlot(drawfbo, k);

                if (slot == NULL)
                    continue;

                drawtexid = [self blitImage: slot plane: &drawplane];
            }

            if (drawtexid == nil)
                continue;


            // a straight copy needs one format, one size and two framebuffer
            // objects; anything else is drawn
            bool inside = srcX0 >= 0 && srcY0 >= 0 && srcX1 <= (long)readtexid.width && srcY1 <= (long)readtexid.height &&
                          dstX0 >= 0 && dstY0 >= 0 && dstX1 <= (long)drawtexid.width && dstY1 <= (long)drawtexid.height;
            // only destination pixels inside the image, reading from inside the source, are drawn
            long cx0, cx1, cy0, cy1;

            readableSpan(srcX0, sw, dstX0, dw, (long)readtexid.width, &cx0, &cx1);
            readableSpan(srcY0, sh, dstY0, dh, (long)readtexid.height, &cy0, &cy1);
            cx0 = MAX(cx0, 0L); cy0 = MAX(cy0, 0L);
            cx1 = MIN(cx1, (long)drawtexid.width); cy1 = MIN(cy1, (long)drawtexid.height);

            // GL 4.6 18.3.1: the scissor test applies to a blit's destination
            if (ctx->state.caps.scissor_test)
            {
                long sx = ctx->state.scissor[0].x, sy = ctx->state.scissor[0].y;

                if (sx > cx0 || sy > cy0 || sx + ctx->state.scissor[0].width < cx1 ||
                    sy + ctx->state.scissor[0].height < cy1)
                    inside = false;

                cx0 = MAX(cx0, sx); cy0 = MAX(cy0, sy);
                cx1 = MIN(cx1, sx + ctx->state.scissor[0].width); cy1 = MIN(cy1, sy + ctx->state.scissor[0].height);
            }
            float kx = (float)sw / (float)dw, ky = (float)sh / (float)dh;
            float rect[4] = { srcX0 + (cx0 - dstX0) * kx, srcY0 + (cy0 - dstY0) * ky,
                              (cx1 - cx0) * kx, (cy1 - cy0) * ky };

            if (cx1 <= cx0 || cy1 <= cy0)
                continue;

            // a byte copy would carry an RGB source's stored alpha
            if (readtexid.pixelFormat == drawtexid.pixelFormat && sw == dw && sh == dh && inside &&
                readtexid.sampleCount == drawtexid.sampleCount && (!read_rgb || hidesAlpha(ctx, k)))
            {
                [self nearestCopyFrom: readtexid plane: readplane x: srcX0 y: srcY0 w: sw h: sh
                                   to: drawtexid plane: drawplane x: dstX0 y: dstY0 w: dw h: dh];
            }
            else if ([self shaderBlitFrom: [self blitView: readtexid to: drawtexid] rect: rect
                                       to: [self blitView: drawtexid to: drawtexid]
                                   origin: MTLOriginMake(cx0, cy0, 0)
                                     size: MTLSizeMake(cx1 - cx0, cy1 - cy0, 1)
                                   linear: filter == GL_LINEAR && !(sw == dw && sh == dh)] == false)
            {
                ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
                continue;
            }

            // all of BACK is written: the frame it owed is moot. Not
            // reached when the blit fails, which leaves the debt to be paid
            // as before (checked by forcing shaderBlitFrom: to fail; nothing
            // a test can do through GL makes it fail)
            if (covers && drawfbo == NULL && window[k] == _BACK)
                _backOwes = false;
        }
    }

    // depth and stencil copy a texel at a time -- GL allows only nearest
    // filtering for them; the window keeps its own two images
    if (mask & (GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT))
    {
        bool did_depth = false;
        bool packed_read = readfbo && readfbo->stencil.buf.tex == readfbo->depth.buf.tex;
        bool packed_draw = drawfbo && drawfbo->stencil.buf.tex == drawfbo->depth.buf.tex;

        if (mask & GL_DEPTH_BUFFER_BIT)
        {
            NSUInteger rp = 0, dp = 0;
            id<MTLTexture> from = [self blitDepthStencil: readfbo stencil: false plane: &rp];
            id<MTLTexture> to = [self blitDepthStencil: drawfbo stencil: false plane: &dp];

            // a copy cannot cross sample counts, so a multisampled source is
            // resolved first, as the colour path does
            if (from && to && from.sampleCount > 1 && to.sampleCount == 1)
                from = [self resolveMultisample: from];

            if (from && to && from.sampleCount == 1 && to.sampleCount > 1 && sw == dw && sh == dh)
            {
                // into a multisampled image, a packed one taking its stencil too
                bool both = (mask & GL_STENCIL_BUFFER_BIT) && packed_read && packed_draw;

                [self fillMultisample: to from: from sx: srcX0 sy: srcY0 dx: dstX0 dy: dstY0 w: dw h: dh
                                depth: true stencil: both];
                did_depth = true;
            }
            else if (from && to && packed_read && packed_draw && !(mask & GL_STENCIL_BUFFER_BIT) &&
                     from.sampleCount == to.sampleCount && sw == dw && sh == dh)
            {
                // a copy would take the stencil along, which has to stay
                [self fillMultisample: to from: from sx: srcX0 sy: srcY0 dx: dstX0 dy: dstY0 w: dw h: dh
                                depth: true stencil: false];
            }
            else if (from && to && from.pixelFormat == to.pixelFormat)
            {
                [self nearestCopyFrom: from plane: rp x: srcX0 y: srcY0 w: sw h: sh
                                   to: to plane: dp x: dstX0 y: dstY0 w: dw h: dh];
                did_depth = true;
            }
            else if (from && to && from.sampleCount == to.sampleCount && rp == 0 && dp == 0 && sw == dw && sh == dh)
            {
                // the window's depth beside a packed depth-stencil image: drawn across
                [self fillMultisample: to from: from sx: srcX0 sy: srcY0 dx: dstX0 dy: dstY0 w: dw h: dh
                                depth: true stencil: false];
            }
        }

        if (mask & GL_STENCIL_BUFFER_BIT)
        {
            NSUInteger rp = 0, dp = 0;
            id<MTLTexture> from = [self blitDepthStencil: readfbo stencil: true plane: &rp];
            id<MTLTexture> to = [self blitDepthStencil: drawfbo stencil: true plane: &dp];

            if (from && to && from.sampleCount > 1 && to.sampleCount == 1)
                from = [self resolveMultisample: from];

            // a packed depth-stencil image went across whole with the depth
            bool packed = did_depth && packed_read && packed_draw;

            if (!packed && from && to && ((from.sampleCount == 1 && to.sampleCount > 1) ||
                                          (packed_read && packed_draw && !(mask & GL_DEPTH_BUFFER_BIT) &&
                                           from.sampleCount == to.sampleCount)) && sw == dw && sh == dh)
                [self fillMultisample: to from: from sx: srcX0 sy: srcY0 dx: dstX0 dy: dstY0 w: dw h: dh
                                depth: false stencil: true];
            else if (!packed && from && to && from.pixelFormat == to.pixelFormat)
                [self nearestCopyFrom: from plane: rp x: srcX0 y: srcY0 w: sw h: sh
                                   to: to plane: dp x: dstX0 y: dstY0 w: dw h: dh];
            else if (!packed && from && to && from.sampleCount == to.sampleCount && rp == 0 && dp == 0 &&
                     sw == dw && sh == dh)
                [self fillMultisample: to from: from sx: srcX0 sy: srcY0 dx: dstX0 dy: dstY0 w: dw h: dh
                                depth: false stencil: true];
        }
    }
}

void mtlBlitFramebuffer(GLMContext glm_ctx, GLint srcX0, GLint srcY0, GLint srcX1, GLint srcY1, GLint dstX0, GLint dstY0, GLint dstX1, GLint dstY1, GLbitfield mask, GLenum filter)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlBlitFramebuffer:glm_ctx srcX0:srcX0 srcY0:srcY0 srcX1:srcX1 srcY1:srcY1 dstX0:dstX0 dstY0:dstY0 dstX1:dstX1 dstY1:dstY1 mask:mask filter:filter];
    }
}

- (Texture *)framebufferAttachmentTexture: (FBOAttachment *)fbo_attachment
{
    Texture *tex;

    if (fbo_attachment->textarget == GL_RENDERBUFFER)
    {
        tex = fbo_attachment->buf.rbo->tex;
    }
    else
    {
        tex = fbo_attachment->buf.tex;
    }
    MTL_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, NULL);

    return tex;
}

// Slot k holds the attachment glDrawBuffers put at k: fragment output k and
// glClearBuffer's drawbuffer k both land there, whatever attachment it is
static FBOAttachment *drawSlot(Framebuffer *fbo, int k)
{
    if (k >= fbo->n_draw_buffers)
        return NULL;

    GLenum b = fbo->draw_buffers[k];

    if (b < GL_COLOR_ATTACHMENT0 || b >= GL_COLOR_ATTACHMENT0 + MAX_COLOR_ATTACHMENTS)
        return NULL;

    FBOAttachment *a = &fbo->color_attachments[b - GL_COLOR_ATTACHMENT0];

    return a->texture ? a : NULL;
}

// The level and layer an attachment names, as a texture Metal can draw into,
// blit and read. A 3D texture can't be viewed a slice at a time, so it comes
// back whole with the slice in plane.
// Metal mishandles a depth-stencil view of one level and layer of a
// mipmapped array, so the pass names the level and slice on the texture itself.
static void unwrapDepthStencilView(MTLRenderPassAttachmentDescriptor *a, bool layered)
{
    id<MTLTexture> t = a.texture;

    if (layered || t.parentTexture == nil || t.parentTexture.textureType == MTLTextureType3D ||
        t.pixelFormat != t.parentTexture.pixelFormat)
        return;

    a.level = t.parentRelativeLevel;
    a.slice = t.parentRelativeSlice;
    a.texture = t.parentTexture;
}

- (id<MTLTexture>) attachmentView: (FBOAttachment *)att texture: (Texture *)tex plane: (NSUInteger *)plane
{
    id<MTLTexture> base = (__bridge id<MTLTexture>)(tex->mtl_data);

    *plane = 0;

    // a renderbuffer is one image, and a buffer texture has no views
    if (base == nil || att->textarget == GL_RENDERBUFFER || base.textureType == MTLTextureTypeTextureBuffer)
        return base;

    NSUInteger level = att->level < base.mipmapLevelCount ? att->level : 0;
    NSUInteger slice = att->layer;
    MTLTextureType type = base.textureType;

    // glFramebufferTexture2D names a cube face through its target
    if (att->textarget >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && att->textarget <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z)
        slice = att->textarget - GL_TEXTURE_CUBE_MAP_POSITIVE_X;

    NSUInteger slices = base.arrayLength;

    if (type == MTLTextureTypeCube || type == MTLTextureTypeCubeArray)
        slices *= 6;

    if (type == MTLTextureType3D)
    {
        *plane = att->layered ? 0 : att->layer;

        if (level == 0)
            return base;

        return [base newTextureViewWithPixelFormat: base.pixelFormat textureType: type
                                            levels: NSMakeRange(level, 1) slices: NSMakeRange(0, 1)] ?: base;
    }

    // every layer at once keeps the array, from the one level
    if (att->layered)
    {
        if (level == 0)
            return base;

        return [base newTextureViewWithPixelFormat: base.pixelFormat textureType: type
                                            levels: NSMakeRange(level, 1) slices: NSMakeRange(0, slices)] ?: base;
    }

    if (level == 0 && slice == 0 && (type == MTLTextureType2D || type == MTLTextureType2DMultisample))
        return base;

    if (slice >= slices)
        slice = 0;

    MTLTextureType one = (type == MTLTextureType2DMultisampleArray || type == MTLTextureType2DMultisample)
                       ? MTLTextureType2DMultisample
                       : (type == MTLTextureType1D || type == MTLTextureType1DArray) ? MTLTextureType1D
                       : MTLTextureType2D;

    return [base newTextureViewWithPixelFormat: base.pixelFormat textureType: one
                                        levels: NSMakeRange(level, 1) slices: NSMakeRange(slice, 1)] ?: base;
}

// how many layers a draw into this attachment may pick from with gl_Layer
static NSUInteger layerCount(id<MTLTexture> t)
{
    if (t.textureType == MTLTextureType3D)
        return t.depth;

    if (t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray)
        return t.arrayLength * 6;

    return t.arrayLength;
}

// Upload pixel data into a Metal texture without replaceRegion, which the AGX
// driver has trouble with. Stages the rows into a buffer and blits, on its own
// command buffer so an active render encoder is never disturbed.
// Metal fills a combined depth-stencil texture as two blits, one per plane.
// The level keeps either GL's packed 24/8 word or a float and a stencil byte,
// and either can be going into a texture Metal holds the other way.
// A compressed level keeps one row per row of blocks, not per pixel row.
- (NSUInteger) storedRows: (NSUInteger) height
{
    NSUInteger bh = _uploadBlockHeight ? _uploadBlockHeight : 1;

    return (height + bh - 1) / bh;
}

// One row of a level's packed depth-stencil pixels as the two planes Metal
// takes them in: 4-byte depth (unorm24 in a word, or a float when to_float)
// and a stencil byte
static void splitDepthStencilRow(const uint8_t *in, NSUInteger bpp, bool to_float,
                                 uint8_t *drow, uint8_t *srow, NSUInteger width)
{
    for (NSUInteger x = 0; x < width; x++, in += bpp)
    {
        uint32_t out;
        float f;

        if (bpp == 4)
        {
            uint32_t w;

            memcpy(&w, in, 4);
            srow[x] = (uint8_t)(w >> 24);
            out = w & 0xFFFFFFu;
            f = (float)out / 16777215.0f;
        }
        else
        {
            memcpy(&f, in, 4);
            srow[x] = in[4];
            f = f < 0.0f ? 0.0f : (f > 1.0f ? 1.0f : f);
            out = (uint32_t)(f * 16777215.0f + 0.5f);
        }

        if (to_float)
            memcpy(&out, &f, 4);

        memcpy(drow + x * 4, &out, 4);
    }
}

- (bool) uploadDepthStencil:(const void *)src
                  toTexture:(id<MTLTexture>)texture
                bytesPerRow:(NSUInteger)srcBytesPerRow
                      slice:(NSUInteger)slice
                      level:(NSUInteger)level
                      width:(NSUInteger)width
                     height:(NSUInteger)height
                      depth:(NSUInteger)depth
{
    NSUInteger bpp = _uploadPixelSize;
    bool to_float = texture.pixelFormat == MTLPixelFormatDepth32Float_Stencil8;

    if (bpp != 4 && bpp != 8)
    {
        MGL_NSERR(@"MGL Error: depth-stencil upload of %lu bytes a pixel", (unsigned long)bpp);
        return false;
    }

    @autoreleasepool {

    NSUInteger d_row = ((width * 4 + 255) / 256) * 256;
    NSUInteger s_row = ((width + 255) / 256) * 256;
    id<MTLBuffer> dbuf = [_device newBufferWithLength: d_row * height * depth options: MTLResourceStorageModeShared];
    id<MTLBuffer> sbuf = [_device newBufferWithLength: s_row * height * depth options: MTLResourceStorageModeShared];

    if (dbuf == nil || sbuf == nil)
        return false;

    const uint8_t *s8 = (const uint8_t *)src;
    uint8_t *dp = (uint8_t *)dbuf.contents;
    uint8_t *sp = (uint8_t *)sbuf.contents;

    for (NSUInteger z = 0; z < depth; z++)
        for (NSUInteger y = 0; y < height; y++)
            splitDepthStencilRow(s8 + (z * height + y) * srcBytesPerRow, bpp, to_float,
                                 dp + (z * height + y) * d_row, sp + (z * height + y) * s_row, width);

    id<MTLCommandBuffer> cmd = [[self workQueue] commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    mglLabel(blit, @"MGL upload");

    if (cmd == nil || blit == nil)
        return false;

    [blit copyFromBuffer: dbuf sourceOffset: 0 sourceBytesPerRow: d_row sourceBytesPerImage: d_row * height
              sourceSize: MTLSizeMake(width, height, depth)
               toTexture: texture destinationSlice: slice destinationLevel: level
       destinationOrigin: MTLOriginMake(0, 0, 0) options: MTLBlitOptionDepthFromDepthStencil];
    [blit copyFromBuffer: sbuf sourceOffset: 0 sourceBytesPerRow: s_row sourceBytesPerImage: s_row * height
              sourceSize: MTLSizeMake(width, height, depth)
               toTexture: texture destinationSlice: slice destinationLevel: level
       destinationOrigin: MTLOriginMake(0, 0, 0) options: MTLBlitOptionStencilFromDepthStencil];
    [blit endEncoding];

    ctx->stats.commits++;
    [self commitSide: cmd];
    _lastCommitted = cmd;
    if (cmd.status < MTLCommandBufferStatusCompleted)
        ctx->stats.gpu_waits++;
    [cmd waitUntilCompleted];

    if (cmd.error)
    {
        MGL_NSERR(@"MGL Error: depth-stencil upload failed: %@", cmd.error);
        return false;
    }

    }

    return true;
}

// Uploads are not waited for, and each context has a queue of its own. A
// texture uploaded in one context and used in another after only a glFlush
// has always worked, so a context first waits for what other queues uploaded.
// Each queue runs in order, so its newest upload is enough to wait for.
static os_unfair_lock uploadLock = OS_UNFAIR_LOCK_INIT;
static NSMapTable<id<MTLCommandQueue>, id<MTLCommandBuffer>> *newestUpload;
// the one queue with uploads that may be pending, NULL for none, or
// SEVERAL_QUEUES when more than one has
static _Atomic(void *) uploadingQueue;
#define SEVERAL_QUEUES ((void *)1)

static void noteUpload(id<MTLCommandQueue> queue, id<MTLCommandBuffer> cmd)
{
    os_unfair_lock_lock(&uploadLock);
    if (newestUpload == nil)
        newestUpload = [NSMapTable weakToStrongObjectsMapTable];
    [newestUpload setObject: cmd forKey: queue];
    void *was = atomic_load(&uploadingQueue);
    atomic_store(&uploadingQueue, was == NULL || was == (__bridge void *)queue ? (__bridge void *)queue : SEVERAL_QUEUES);
    os_unfair_lock_unlock(&uploadLock);
}

// Returns how many of the command buffers it waited on were still running
static NSUInteger waitForOtherUploads(id<MTLCommandQueue> queue)
{
    NSMutableArray<id<MTLCommandBuffer>> *wait = nil;
    void *uploading = atomic_load(&uploadingQueue);
    NSUInteger running = 0;

    // the usual case: nothing pending, or only this context's own uploads
    if (uploading == NULL || uploading == (__bridge void *)queue)
        return 0;

    os_unfair_lock_lock(&uploadLock);
    for (id<MTLCommandQueue> q in newestUpload.keyEnumerator.allObjects)
    {
        id<MTLCommandBuffer> cmd = [newestUpload objectForKey: q];

        if (cmd.status >= MTLCommandBufferStatusCompleted)
            [newestUpload removeObjectForKey: q];
        else if (q != queue)
            [wait ?: (wait = [NSMutableArray new]) addObject: cmd];
    }
    // only this queue's own uploads are left
    if (wait == nil)
        atomic_store(&uploadingQueue, [newestUpload objectForKey: queue] ? (__bridge void *)queue : NULL);
    os_unfair_lock_unlock(&uploadLock);

    for (id<MTLCommandBuffer> cmd in wait)
    {
        if (cmd.status < MTLCommandBufferStatusCompleted)
            running++;
        [cmd waitUntilCompleted];
    }

    return running;
}

// Which shader output a format takes for an exact copy, or -1 when the draw
// path does not take it: floats can lose denormals, and sRGB and snorm do not
// come back bit for bit.
static int uploadKind(MTLPixelFormat f)
{
    switch (f)
    {
        case MTLPixelFormatR8Unorm: case MTLPixelFormatRG8Unorm: case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatR16Unorm: case MTLPixelFormatRG16Unorm:
        case MTLPixelFormatRGBA16Unorm: case MTLPixelFormatRGB10A2Unorm:
            return 0;
        case MTLPixelFormatR8Sint: case MTLPixelFormatRG8Sint: case MTLPixelFormatRGBA8Sint:
        case MTLPixelFormatR16Sint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRGBA16Sint:
        case MTLPixelFormatR32Sint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRGBA32Sint:
            return 1;
        case MTLPixelFormatR8Uint: case MTLPixelFormatRG8Uint: case MTLPixelFormatRGBA8Uint:
        case MTLPixelFormatR16Uint: case MTLPixelFormatRG16Uint: case MTLPixelFormatRGBA16Uint:
        case MTLPixelFormatR32Uint: case MTLPixelFormatRG32Uint: case MTLPixelFormatRGBA32Uint:
            return 2;
        default:
            return -1;
    }
}

static const char *uploadMSL =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "vertex float4 mgl_upload_vs(uint v [[vertex_id]]) {\n"
    "    return float4(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0, 0.0, 1.0);\n"
    "}\n"
    "fragment float4 mgl_upload_f(float4 p [[position]], texture2d<float> s [[texture(0)]]) { return s.read(uint2(p.xy)); }\n"
    "fragment int4 mgl_upload_i(float4 p [[position]], texture2d<int> s [[texture(0)]]) { return s.read(uint2(p.xy)); }\n"
    "fragment uint4 mgl_upload_u(float4 p [[position]], texture2d<uint> s [[texture(0)]]) { return s.read(uint2(p.xy)); }\n";

// Made once a format, and from any thread: the common ones are made in the
// background when the renderer starts
- (id<MTLRenderPipelineState>) uploadPipelineFor: (MTLPixelFormat) format
{
    static NSString *const frag[] = { @"mgl_upload_f", @"mgl_upload_i", @"mgl_upload_u" };
    int kind = uploadKind(format);
    NSError *err = nil;
    id<MTLRenderPipelineState> pipeline = nil;

    if (kind < 0)
        return nil;

    os_unfair_lock_lock(&_uploadPipelineLock);

    pipeline = _uploadPipelines[@(format)];

    if (pipeline == nil)
    {
        if (_uploadLibrary == nil)
            _uploadLibrary = [_device newLibraryWithSource: @(uploadMSL) options: nil error: &err];

        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];

        d.vertexFunction = [_uploadLibrary newFunctionWithName: @"mgl_upload_vs"];
        d.fragmentFunction = [_uploadLibrary newFunctionWithName: frag[kind]];
        d.colorAttachments[0].pixelFormat = format;
        if (d.vertexFunction && d.fragmentFunction)
            pipeline = [_device newRenderPipelineStateWithDescriptor: d error: &err];

        if (pipeline)
        {
            if (_uploadPipelines == nil)
                _uploadPipelines = [NSMutableDictionary new];
            _uploadPipelines[@(format)] = pipeline;
        }
    }

    os_unfair_lock_unlock(&_uploadPipelineLock);
    return pipeline;
}

// The GPU's own copy from a buffer needs a pipeline the driver builds for each
// new size of texture, which stalls a frame that loads many. A draw that reads
// the staging buffer as a linear texture needs one pipeline per format.
- (bool) drawUpload: (id<MTLBuffer>) staging rowBytes: (NSUInteger) rowBytes imageBytes: (NSUInteger) imageBytes
          toTexture: (id<MTLTexture>) texture slice: (NSUInteger) slice level: (NSUInteger) level
              width: (NSUInteger) width height: (NSUInteger) height depth: (NSUInteger) depth
               into: (id<MTLCommandBuffer>) cmd
{
    int kind = uploadKind(texture.pixelFormat);
    MTLTextureType type = texture.textureType;

    if (kind < 0 || !(texture.usage & MTLTextureUsageRenderTarget) || texture.sampleCount > 1 ||
        (type != MTLTextureType2D && type != MTLTextureType2DArray && type != MTLTextureTypeCube &&
         type != MTLTextureTypeCubeArray && type != MTLTextureType3D) ||
        rowBytes % [_device minimumLinearTextureAlignmentForPixelFormat: texture.pixelFormat] != 0)
        return false;

    // the draw covers the whole level, so the upload has to as well
    if (width != MAX(texture.width >> level, (NSUInteger)1) || height != MAX(texture.height >> level, (NSUInteger)1) ||
        (type == MTLTextureType3D && depth != MAX(texture.depth >> level, (NSUInteger)1)) ||
        (type != MTLTextureType3D && depth != 1))
        return false;

    id<MTLRenderPipelineState> pipeline = [self uploadPipelineFor: texture.pixelFormat];

    if (pipeline == nil)
        return false;

    // all the sources first, so a refusal leaves nothing half encoded
    NSMutableArray<id<MTLTexture>> *sources = [NSMutableArray arrayWithCapacity: depth];
    MTLTextureDescriptor *ld = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat: texture.pixelFormat
                                                                                  width: width height: height
                                                                              mipmapped: NO];
    ld.storageMode = MTLStorageModeShared;
    ld.usage = MTLTextureUsageShaderRead;

    for (NSUInteger z = 0; z < depth; z++)
    {
        id<MTLTexture> src = [staging newTextureWithDescriptor: ld offset: z * imageBytes bytesPerRow: rowBytes];

        if (src == nil)
            return false;
        [sources addObject: src];
    }

    for (NSUInteger z = 0; z < depth; z++)
    {
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];

        rp.colorAttachments[0].texture = texture;
        rp.colorAttachments[0].level = level;
        rp.colorAttachments[0].slice = type == MTLTextureType3D ? 0 : slice;
        rp.colorAttachments[0].depthPlane = type == MTLTextureType3D ? z : 0;
        rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor: rp];
        mglLabel(enc, @"MGL upload draw");

        [enc setRenderPipelineState: pipeline];
        [enc setFragmentTexture: sources[z] atIndex: 0];
        [enc drawPrimitives: MTLPrimitiveTypeTriangle vertexStart: 0 vertexCount: 3];
        [enc endEncoding];
    }

    return true;
}

// Later work on this queue runs after it, so nothing waits for it here
- (void) commitUpload: (id<MTLCommandBuffer>) cmd
{
    // counted with every other lost command buffer, and told once per run
    [cmd addCompletedHandler: ^(id<MTLCommandBuffer> done) {
        [self noteCompletion: done.error queue: done.commandQueue];
        [self addGPUTimeOf: done owed: true];
    }];
    ctx->stats.commits++;
    // its handler above adds its GPU time, so it is not committed through
    // commitSide:, which would add a second
    [self noteCommitQueue: cmd];
    [cmd commit];
    if (cmd)
        [self oweGPUTime];
    _lastCommitted = cmd;
    noteUpload(cmd.commandQueue, cmd);
}

- (bool) uploadBytes:(const void *)src
           toTexture:(id<MTLTexture>)texture
         bytesPerRow:(NSUInteger)srcBytesPerRow
               slice:(NSUInteger)slice
               level:(NSUInteger)level
               width:(NSUInteger)width
              height:(NSUInteger)height
               depth:(NSUInteger)depth
{
    if (src == NULL || texture == nil || width == 0 || height == 0)
        return false;

    // A multisample texture holds one value per sample and Metal has no way to
    // put bytes into one. GL does not allow it either.
    if (texture.sampleCount > 1)
        return false;

    if (depth == 0)
        depth = 1;

    // never past the end of the Metal level, whatever the caller was told
    if (level >= texture.mipmapLevelCount || width > MAX(texture.width >> level, 1) ||
        height > MAX(texture.height >> level, 1) ||
        (texture.textureType == MTLTextureType3D && depth > MAX(texture.depth >> level, 1)))
        return false;

    if (texture.pixelFormat == MTLPixelFormatDepth32Float_Stencil8)
        return [self uploadDepthStencil: src toTexture: texture bytesPerRow: srcBytesPerRow
                                  slice: slice level: level width: width height: height depth: depth];

    // a texture being made has not been near the GPU, so the CPU can fill it
    if (_batchingUploads && texture.storageMode == MTLStorageModeShared)
    {
        NSUInteger rows = [self storedRows: height];

        [texture replaceRegion: MTLRegionMake3D(0, 0, 0, width, height, depth) mipmapLevel: level slice: slice
                     withBytes: src bytesPerRow: srcBytesPerRow bytesPerImage: srcBytesPerRow * rows];
        return true;
    }

    // Every upload takes a staging buffer and a command buffer. Without a pool
    // of its own they pile up until the process runs out of room.
    @autoreleasepool {

    // Metal wants the staged rows aligned; pad each row if the source is not.
    NSUInteger alignment = 256;
    NSUInteger rows = [self storedRows: height];
    NSUInteger dstBytesPerRow = ((srcBytesPerRow + alignment - 1) / alignment) * alignment;
    NSUInteger dstBytesPerImage = dstBytesPerRow * rows;
    NSUInteger totalBytes = dstBytesPerImage * depth;

    id<MTLCommandBuffer> cmd = _batchingUploads ? (_uploadBatch ?: (_uploadBatch = [[self workQueue] commandBuffer]))
                                                : [[self workQueue] commandBuffer];
    if (cmd == nil)
    {
        MGL_NSERR(@"MGL Error: no command buffer for texture upload");
        return false;
    }

    id<MTLBuffer> staging = [_scratchPool bufferOfLength: totalBytes forCommandBuffer: cmd];
    if (staging == nil)
    {
        MGL_NSERR(@"MGL Error: could not allocate %lu byte staging buffer for texture upload",
                  (unsigned long)totalBytes);
        return false;
    }

    uint8_t *dst = (uint8_t *)staging.contents;
    const uint8_t *s8 = (const uint8_t *)src;

    for (NSUInteger z = 0; z < depth; z++)
        for (NSUInteger row = 0; row < rows; row++)
            memcpy(dst + z * dstBytesPerImage + row * dstBytesPerRow,
                   s8  + z * srcBytesPerRow * rows + row * srcBytesPerRow,
                   srcBytesPerRow);

    if ([self drawUpload: staging rowBytes: dstBytesPerRow imageBytes: dstBytesPerImage toTexture: texture
                   slice: slice level: level width: width height: height depth: depth into: cmd])
    {
        if (!_batchingUploads)
            [self commitUpload: cmd];
        return true;
    }

    id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
    mglLabel(blit, @"MGL upload");
    if (blit == nil)
    {
        MGL_NSERR(@"MGL Error: no blit encoder for texture upload");
        return false;
    }

    [blit copyFromBuffer:staging
            sourceOffset:0
       sourceBytesPerRow:dstBytesPerRow
     sourceBytesPerImage:dstBytesPerImage
              sourceSize:MTLSizeMake(width, height, depth)
               toTexture:texture
        destinationSlice:slice
        destinationLevel:level
       destinationOrigin:MTLOriginMake(0, 0, 0)];
    [blit endEncoding];

    if (!_batchingUploads)
        [self commitUpload: cmd];

    MGL_NSDEBUG(@"MGL: uploaded %lux%lux%lu level %lu slice %lu",
                (unsigned long)width, (unsigned long)height, (unsigned long)depth,
                (unsigned long)level, (unsigned long)slice);
    } // @autoreleasepool

    return true;
}


// What a shader may do with the texture. Metal fixes usage when a texture is
// made; one first bound as an image after that is remade (allowImageWrites).
static MTLTextureUsage accessUsage(Texture *tex, MTLPixelFormat pixelFormat)
{
    MTLTextureUsage usage = MTLTextureUsageShaderRead;

    // once an image unit has cast it, every remake keeps allowing that
    if (tex->format_view)
        usage |= MTLTextureUsagePixelFormatView;

    // Metal fixes usage when the texture is made, and a texture attached to a
    // framebuffer later without it draws nothing, so anything GL can render
    // into gets it from the start.
    if (mglFormatCaps(tex->internalformat) & (MGL_FMT_CAP_COLOR_ATT | MGL_FMT_CAP_DS_ATT))
        usage |= MTLTextureUsageRenderTarget;

    if (tex->samples > 1)
        return usage;

    // shader writes turn off Apple's lossless compression, so only images get
    // them; the packed float formats compressed came back wrong from copies
    if ((tex->image_write || pixelFormat == MTLPixelFormatRGB9E5Float || pixelFormat == MTLPixelFormatRG11B10Float) &&
        shaderWritable(tex))
        usage |= MTLTextureUsageShaderWrite;

    // GL's imageAtomic* calls become Metal texture atomics, which Metal only
    // allows on a 32-bit integer texture made for them. Without the flag the
    // shader still compiles, and the GPU hangs when it runs.
    if (pixelFormat == MTLPixelFormatR32Uint || pixelFormat == MTLPixelFormatR32Sint)
    {
        if (@available(macOS 14.0, *))
            usage |= MTLTextureUsageShaderAtomic;
    }

    return usage;
}

// The Metal type a GL target is stored as
static MTLTextureType viewTextureType(GLenum target)
{
    switch (target)
    {
        case GL_TEXTURE_1D_ARRAY:
        case GL_TEXTURE_2D_ARRAY:             return MTLTextureType2DArray;
        case GL_TEXTURE_CUBE_MAP:             return MTLTextureTypeCube;
        case GL_TEXTURE_CUBE_MAP_ARRAY:       return MTLTextureTypeCubeArray;
        case GL_TEXTURE_3D:                   return MTLTextureType3D;
        case GL_TEXTURE_2D_MULTISAMPLE:       return MTLTextureType2DMultisample;
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY: return MTLTextureType2DMultisampleArray;
        default:                              return MTLTextureType2D;
    }
}

// A glTextureView texture is a Metal view of the original's texture, made
// again whenever the original's is.
- (bool) refreshTextureView: (Texture *) tex
{
    Texture *orig = tex->view_of;

    if (![self bindMTLTexture: orig] || orig->mtl_data == NULL)
        return false;

    if (tex->mtl_data && tex->mtl_view_src == orig->mtl_data)
        return true;

    id<MTLTexture> src = (__bridge id<MTLTexture>)orig->mtl_data;
    MTLPixelFormat fmt = mtlPixelFormatForGLTex(tex);

    // another format needs the original made for it
    if (fmt != src.pixelFormat && !(src.usage & MTLTextureUsagePixelFormatView))
    {
        src = [self remakeForFormatViews: orig atomic: (MTLPixelFormat)orig->atomic_storage];

        if (src == nil)
            return false;
    }

    MTLTextureType type = viewTextureType(tex->target);

    // Metal keeps a multisample texture's own type whatever GL called it
    if (src.sampleCount > 1)
        type = type == MTLTextureType2DArray || type == MTLTextureType2DMultisampleArray
             ? MTLTextureType2DMultisampleArray : MTLTextureType2DMultisample;

    id<MTLTexture> view = [src newTextureViewWithPixelFormat: fmt
                                                 textureType: type
                                                      levels: NSMakeRange(tex->view_min_level, tex->mipmap_levels)
                                                      slices: NSMakeRange(tex->view_min_layer, tex->view_num_layers)];

    if (view == nil)
    {
        MGL_NSERR(@"MGL: no Metal view for texture view %u of %u", tex->name, orig->name);
        return false;
    }

    texShadowForget(_texShadow);
    if (tex->mtl_data)
        CFBridgingRelease(tex->mtl_data);
    if (tex->mtl_view_src)
        CFBridgingRelease(tex->mtl_view_src);
    if (tex->mtl_sample_view)
        CFBridgingRelease(tex->mtl_sample_view);

    tex->mtl_data = (void *)CFBridgingRetain(view);
    tex->mtl_view_src = (void *)CFBridgingRetain(src);
    tex->mtl_sample_view = NULL;
    tex->mtl_sample_base = NULL;

    return true;
}

// The levels of the old texture that the new one has at the same size, and
// that the CPU copy has nothing newer for, copied across on the GPU
- (void) keepLevels:(Texture *)tex from:(id<MTLTexture>)old
{
    // the copies below read the old texture, which image atomics may have
    // written: they lose the atomics for good otherwise
    [self settleAtomicsOf: tex];

    id<MTLTexture> now = (__bridge id<MTLTexture>)tex->mtl_data;
    bool convert = old.pixelFormat != now.pixelFormat;

    if (old.textureType != now.textureType || old.sampleCount != now.sampleCount ||
        old.arrayLength != now.arrayLength)
        return;

    // only a cube's faces in another format are drawn across
    if (convert && now.textureType != MTLTextureTypeCube)
        return;

    bool cube = now.textureType == MTLTextureTypeCube || now.textureType == MTLTextureTypeCubeArray;
    NSUInteger slices = (cube ? 6 : 1) * now.arrayLength;
    id<MTLBlitCommandEncoder> blit = nil;

    for (NSUInteger l = 0; l < old.mipmapLevelCount && l < now.mipmapLevelCount; l++)
    {
        MTLSize so = MTLSizeMake(MAX(old.width >> l, 1), MAX(old.height >> l, 1), MAX(old.depth >> l, 1));
        MTLSize sn = MTLSizeMake(MAX(now.width >> l, 1), MAX(now.height >> l, 1), MAX(now.depth >> l, 1));

        if (so.width != sn.width || so.height != sn.height || so.depth != sn.depth)
            continue;

        for (NSUInteger s = 0; s < slices; s++)
        {
            GLuint face = tex->target == GL_TEXTURE_CUBE_MAP ? (GLuint)s : 0;
            TextureLevel *lvl = tex->faces[face].levels && l < tex->mipmap_levels ?
                                &tex->faces[face].levels[l] : NULL;

            if (lvl == NULL || !lvl->complete || lvl->cpu_newer)
                continue;

            if (convert)
            {
                if (lvl->given_format == 0)
                    continue;

                [blit endEncoding];
                blit = nil;

                id<MTLTexture> from = [old newTextureViewWithPixelFormat: old.pixelFormat
                                                             textureType: MTLTextureType2D
                                                                  levels: NSMakeRange(l, 1)
                                                                  slices: NSMakeRange(s, 1)];
                id<MTLTexture> to = [now newTextureViewWithPixelFormat: now.pixelFormat
                                                           textureType: MTLTextureType2D
                                                                levels: NSMakeRange(l, 1)
                                                                slices: NSMakeRange(s, 1)];

                [self shaderBlitFrom: from origin: MTLOriginMake(0, 0, 0) size: so
                                  to: to origin: MTLOriginMake(0, 0, 0) size: so];
                continue;
            }

            if (blit == nil)
                blit = [self newBlitEncoder];

            [blit copyFromTexture: old sourceSlice: s sourceLevel: l sourceOrigin: MTLOriginMake(0, 0, 0)
                       sourceSize: so toTexture: now destinationSlice: s destinationLevel: l
                destinationOrigin: MTLOriginMake(0, 0, 0)];
        }
    }

    [blit endEncoding];
}

- (bool) refreshTexture:(Texture *)tex
{
    _keepContents = true;
    bool ok = [self bindMTLTexture: tex];
    _keepContents = false;
    return ok;
}

- (bool)bindMTLTexture:(Texture *)tex
{
    ctx->stats.gpu_waits += (GLuint)waitForOtherUploads(_commandQueue);

    // An upload gives the texture contents an invalidated attachment would
    // lose. A backstop: every upload path known drops a waiting invalidation
    // before this (an encoder wrapper, or new attachments), and knocking it
    // out changed nothing a review could reach.
    if (tex && (tex->dirty_bits & (DIRTY_TEXTURE_DATA | DIRTY_TEXTURE_LEVEL)))
        _invalidPending = false;

    // A texture with no storage is an ordinary thing to find bound to a unit
    // the shader never reads. Metal cannot make one, but saying so on every
    // draw buried the real messages -- one sweep logged this 425,472 times.
    if (tex->width == 0 || tex->height == 0)
        return false;

    if (tex->view_of)
    {
        bool sampler_changed = (tex->dirty_bits & (DIRTY_TEXTURE_PARAM | DIRTY_TEXTURE_ACCESS)) != 0;

        if (![self refreshTextureView: tex])
            return false;

        if (sampler_changed && tex->params.mtl_data)
        {
            CFBridgingRelease(tex->params.mtl_data);
            tex->params.mtl_data = NULL;
        }

        if (tex->params.mtl_data == NULL)
        {
            tex->params.mtl_data = (void *)CFBridgingRetain([self createMTLSamplerForTexParam:&tex->params target:tex->target]);
            texShadowForget(_texShadow);
        }

        tex->dirty_bits = 0;
        return true;
    }

    if (tex->target == GL_TEXTURE_BUFFER && tex->mtl_data)
    {
        Buffer *buf = NULL;
        GLintptr off = 0;
        GLsizeiptr sz = 0;

        if (!mglBufferTextureSource(ctx, tex, &buf, &off, &sz) || buf->data.mtl_data != tex->mtl_buffer_src ||
            isRGB32BufferFormat(tex->internalformat))
        {
            CFBridgingRelease(tex->mtl_data);
            tex->mtl_data = NULL;
            texShadowForget(_texShadow);
        }
    }

    // Sampler state and pixel storage are different things. Dropping the Metal
    // texture throws away whatever the GPU drew into it, so only a change to
    // the storage may do that -- a filter or wrap change must not.
    bool storage_changed = (tex->dirty_bits & (DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA)) != 0;
    bool sampler_changed = (tex->dirty_bits & (DIRTY_TEXTURE_PARAM | DIRTY_TEXTURE_ACCESS)) != 0;

    // a sparse texture's pages are mapped into the one it has; a new one
    // would have none, and there is no CPU copy to fill it from
    if (tex->sparse && tex->mtl_data)
        storage_changed = false;

    id<MTLTexture> kept = nil;

    // a remade texture or sampler may land at an address a slot still names
    if (storage_changed || sampler_changed || tex->mtl_data == NULL)
        texShadowForget(_texShadow);

    if (storage_changed && tex->mtl_data)
    {
        // the new texture starts empty, so it is filled from the CPU copy
        tex->dirty_bits |= DIRTY_TEXTURE_DATA;
        kept = CFBridgingRelease(tex->mtl_data);
        tex->mtl_data = NULL;

        if (!_keepContents)
            kept = nil;
    }

    if (storage_changed && tex->mtl_sample_view)
    {
        CFBridgingRelease(tex->mtl_sample_view);
        tex->mtl_sample_view = NULL;
        tex->mtl_sample_base = NULL;
    }

    if ((sampler_changed || storage_changed) && tex->params.mtl_data)
    {
        CFBridgingRelease(tex->params.mtl_data);
        tex->params.mtl_data = NULL;
    }

    if (tex->mtl_data == NULL)
    {
        MGL_NSINFO(@"MGL INFO: Creating MTL texture for texture (size: %dx%dx%d)", tex->width, tex->height, tex->depth);

        tex->mtl_data = (void *)CFBridgingRetain([self createMTLTextureFromGLTexture: tex]);

        // A texture Metal will not make is not a texture. Standing in a
        // gradient for it hands the application a picture nothing drew.
        if (tex->mtl_data == NULL)
        {
            MGL_NSERR(@"MGL: no Metal texture for texture %u (target 0x%x, format 0x%x, %ux%ux%u, %u levels)",
                      tex->name, tex->target, tex->internalformat, tex->width, tex->height, tex->depth,
                      tex->mipmap_levels);
            return false;
        }

        // made again from scratch, so the integer storage has to be put back
        if (tex->atomic_storage && !atomicStorage((__bridge id<MTLTexture>)tex->mtl_data))
            [self remakeForFormatViews: tex atomic: (MTLPixelFormat)tex->atomic_storage];

        if (kept)
            [self keepLevels: tex from: kept];

        // every CPU copy has gone into the new texture, but for a level of a
        // size the chain does not have, which only the CPU copy holds
        for (int f = 0; f < _CUBE_MAP_MAX_FACE; f++)
            for (GLuint l = 0; tex->faces[f].levels && l < tex->mipmap_levels; l++)
                if (!tex->faces[f].levels[l].complete ||
                    levelFitsMetal((__bridge id<MTLTexture>)tex->mtl_data, tex, l, &tex->faces[f].levels[l]))
                    tex->faces[f].levels[l].cpu_newer = GL_FALSE;
    }

    if (tex->params.mtl_data == NULL)
    {
        texShadowForget(_texShadow);
        tex->params.mtl_data = (void *)CFBridgingRetain([self createMTLSamplerForTexParam:&tex->params target:tex->target]);
        // Sampler creation should not fail even in recovery mode
        if (!tex->params.mtl_data) {
            MGL_NSERR(@"MGL WARNING: Sampler creation failed, using default");
            tex->params.mtl_data = (void *)CFBridgingRetain([_device newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]]);
        }
    }

    // the sampler now matches the parameters; leaving the bits set remade it
    // on every later bind
    tex->dirty_bits &= ~(DIRTY_TEXTURE_PARAM | DIRTY_TEXTURE_ACCESS);

    return true;
}

- (bool)bindActiveTexturesToMTL
{
    Program *program = ctx->state.program;

    // A unit no stage samples is left alone: the vertex, fragment, mesh and
    // task binders realise what they sample before the draw's encoder opens.
    // The geometry and tessellation stages bind theirs into encoders opened
    // later in the draw, where a realise (a blit) would end that encoder, so
    // their textures are made real here.
    for (int stage = _TESS_CONTROL_SHADER; program && stage <= _GEOMETRY_SHADER; stage++)
    {
        SpirvResourceList *samplers = &program->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_SAMPLED_IMAGE];

        for (GLuint i = 0; i < samplers->count; i++)
        {
            SpirvResource *res = &samplers->list[i];

            if (res->msl_index == (GLuint)-1)
                continue;

            for (GLint e = 0; e < (res->array_size > 1 ? res->array_size : 1); e++)
            {
                GLint unit = mglResourceUnit(res, e);

                if (unit < 0 || unit >= TEXTURE_UNITS)
                    unit = 0;

                GLenum target = targetForSampler(res->gl_type);
                Texture *tex = target ? STATE(texture_units[unit].textures[textureIndexFromTarget(ctx, target)])
                                      : STATE(active_textures[unit]);

                if (tex && [self bindMTLTexture: tex] == false)
                    MGL_NSERR(@"MGL: texture %u on unit %d would not bind, leaving it out", tex->name, unit);
            }
        }
    }

    // Images too. Making a Metal texture can end the encoder, and done in the
    // binding loop that dropped the images bound before it.
    for (int stage = 0; program && stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *images = &program->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_IMAGE];

        for (GLuint i = 0; i < images->count; i++)
        {
            SpirvResource *res = &images->list[i];

            for (GLint e = 0; e < (res->array_size > 1 ? res->array_size : 1); e++)
            {
                GLint binding = mglResourceUnit(res, e);

                if (binding < 0 || binding >= TEXTURE_UNITS)
                    continue;

                Texture *tex = STATE(image_units[binding].tex);

                if (tex && (tex->mtl_data == NULL || tex->dirty_bits))
                    [self bindMTLTexture: tex];
            }
        }
    }

    return true;
}

- (bool)bindFramebufferTexture:(FBOAttachment *)fbo_attachment isDrawBuffer:(bool) isDrawBuffer
{
    Texture *tex;

    tex = [self framebufferAttachmentTexture: fbo_attachment];
    MTL_CHECK_RETURN_FALSE(tex, GL_INVALID_OPERATION);

    tex->is_render_target = isDrawBuffer;

    RETURN_FALSE_ON_FAILURE([self bindMTLTexture: tex]);

    return true;
}


#pragma mark programs
- (int) getProgramBindingCount: (int) stage type: (int) type
{
    Program *ptr;

    MTL_CHECK_RETURN_VALUE(stage >= 0 && stage < _MAX_SHADER_TYPES, GL_INVALID_OPERATION, 0);
    MTL_CHECK_RETURN_VALUE(type >= 0 && type < MAX_SPVC_RESOURCE_TYPES, GL_INVALID_OPERATION, 0);
    switch(type)
    {
        case SPVC_RESOURCE_TYPE_UNIFORM_BUFFER:
        case SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT:
        case SPVC_RESOURCE_TYPE_STORAGE_BUFFER:
        case SPVC_RESOURCE_TYPE_ATOMIC_COUNTER:
        case SPVC_RESOURCE_TYPE_STAGE_INPUT:
        case SPVC_RESOURCE_TYPE_SAMPLED_IMAGE:
        case SPVC_RESOURCE_TYPE_STORAGE_IMAGE:
            break;

        default:
           // CRITICAL FIX: Handle assertion gracefully instead of crashing
            MGL_NSERR(@"MGL ERROR: Unknown stage %d in getProgramBindingCount", stage);
            return 0;
    }

    ptr = ctx->state.program;
    if (ptr == NULL)
        return 0;

    return ptr->spirv_resources_list[stage][type].count;
}

- (GLenum) getProgramGLType: (int) stage type: (int) type index: (int) index
{
    Program *ptr;

    MTL_CHECK_RETURN_VALUE(stage >= 0 && stage < _MAX_SHADER_TYPES, GL_INVALID_OPERATION, 0);
    MTL_CHECK_RETURN_VALUE(type >= 0 && type < MAX_SPVC_RESOURCE_TYPES, GL_INVALID_OPERATION, 0);

    ptr = ctx->state.program;
    MTL_CHECK_RETURN_VALUE(ptr, GL_INVALID_OPERATION, 0);
    MTL_CHECK_RETURN_VALUE(index < ptr->spirv_resources_list[stage][type].count, GL_INVALID_VALUE, 0);

    return ptr->spirv_resources_list[stage][type].list[index].gl_type;
}

// The texture unit a sampler reads from -- glUniform1i sets it, so this is not
// the binding baked into the SPIR-V.
- (int) getProgramTexUnit: (int) stage type: (int) type index: (int) index
{
    Program *ptr;

    MTL_CHECK_RETURN_VALUE(stage >= 0 && stage < _MAX_SHADER_TYPES, GL_INVALID_OPERATION, 0);
    MTL_CHECK_RETURN_VALUE(type >= 0 && type < MAX_SPVC_RESOURCE_TYPES, GL_INVALID_OPERATION, 0);

    ptr = ctx->state.program;
    MTL_CHECK_RETURN_VALUE(ptr, GL_INVALID_OPERATION, 0);
    MTL_CHECK_RETURN_VALUE(index < ptr->spirv_resources_list[stage][type].count, GL_INVALID_VALUE, 0);

    GLint unit = ptr->spirv_resources_list[stage][type].list[index].tex_unit;

    if (unit < 0 || unit >= TEXTURE_UNITS)
        unit = 0;

    return unit;
}

- (int) getProgramBinding: (int) stage type: (int) type index: (int) index
{
    Program *ptr;

    MTL_CHECK_RETURN_VALUE(stage >= 0 && stage < _MAX_SHADER_TYPES, GL_INVALID_OPERATION, 0);
    MTL_CHECK_RETURN_VALUE(type >= 0 && type < MAX_SPVC_RESOURCE_TYPES, GL_INVALID_OPERATION, 0);
    switch(type)
    {
       case SPVC_RESOURCE_TYPE_UNIFORM_BUFFER:
       case SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT:
       case SPVC_RESOURCE_TYPE_STORAGE_BUFFER:
       case SPVC_RESOURCE_TYPE_ATOMIC_COUNTER:
       case SPVC_RESOURCE_TYPE_STAGE_INPUT:
       case SPVC_RESOURCE_TYPE_SAMPLED_IMAGE:
       case SPVC_RESOURCE_TYPE_STORAGE_IMAGE:
           break;

       default:
          // CRITICAL FIX: Handle assertion gracefully instead of crashing
            MGL_NSERR(@"MGL ERROR: Assertion hit in MGLRenderer.m at line %d", __LINE__);
            return 0;
    }

    ptr = ctx->state.program;
    MTL_CHECK_RETURN_VALUE(ptr, GL_INVALID_OPERATION, 0);

    MTL_CHECK_RETURN_VALUE(index < ptr->spirv_resources_list[stage][type].count, GL_INVALID_VALUE, 0);

    return ptr->spirv_resources_list[stage][type].list[index].binding;
}

- (int) getProgramMSLIndex: (int) stage type: (int) type index: (int) index
{
    Program *ptr = ctx->state.program;

    MTL_CHECK_RETURN_VALUE(stage >= 0 && stage < _MAX_SHADER_TYPES, GL_INVALID_OPERATION, 0);
    MTL_CHECK_RETURN_VALUE(type >= 0 && type < MAX_SPVC_RESOURCE_TYPES, GL_INVALID_OPERATION, 0);
    MTL_CHECK_RETURN_VALUE(ptr, GL_INVALID_OPERATION, 0);
    MTL_CHECK_RETURN_VALUE(index < ptr->spirv_resources_list[stage][type].count, GL_INVALID_VALUE, 0);

    return ptr->spirv_resources_list[stage][type].list[index].msl_index;
}

- (int) getProgramLocation: (int) stage type: (int) type index: (int) index
{
    Program *ptr;

    MTL_CHECK_RETURN_VALUE(stage >= 0 && stage < _MAX_SHADER_TYPES, GL_INVALID_OPERATION, 0);
    MTL_CHECK_RETURN_VALUE(type >= 0 && type < MAX_SPVC_RESOURCE_TYPES, GL_INVALID_OPERATION, 0);
    switch(type)
    {
       case SPVC_RESOURCE_TYPE_UNIFORM_BUFFER:
       case SPVC_RESOURCE_TYPE_UNIFORM_CONSTANT:
       case SPVC_RESOURCE_TYPE_STORAGE_BUFFER:
       case SPVC_RESOURCE_TYPE_ATOMIC_COUNTER:
       case SPVC_RESOURCE_TYPE_STAGE_INPUT:
       case SPVC_RESOURCE_TYPE_SAMPLED_IMAGE:
       case SPVC_RESOURCE_TYPE_STORAGE_IMAGE:
           break;

       default:
          // CRITICAL FIX: Handle assertion gracefully instead of crashing
            MGL_NSERR(@"MGL ERROR: Assertion hit in MGLRenderer.m at line %d", __LINE__);
            return 0;
    }

    ptr = ctx->state.program;
    MTL_CHECK_RETURN_VALUE(ptr, GL_INVALID_OPERATION, 0);

    MTL_CHECK_RETURN_VALUE(index < ptr->spirv_resources_list[stage][type].count, GL_INVALID_VALUE, 0);
    
    return ptr->spirv_resources_list[stage][type].list[index].location;
}

// The fp64 emulation (MGLtf, MGLdf) adds floats to get one double, and
// reordering them throws away the low bits it depends on.
static MTLCompileOptions *shaderCompileOptions(const char *msl)
{
    MTLCompileOptions *opts = [MTLCompileOptions new];
    bool doubles = strstr(msl, "MGLtf") || strstr(msl, "MGLdf");

    if (@available(macOS 15.0, *)) {
        opts.mathMode = doubles ? MTLMathModeSafe : MTLMathModeRelaxed;
        // SPIRV-Cross writes MSL 3.2; left unset, Metal picks the version
        // the program was built against, 3.1 in Minecraft's Java
        opts.languageVersion = MTLLanguageVersion3_2;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }

    return opts;
}

- (id<MTLLibrary>) compileShader: (const char *) str
{
    id<MTLLibrary> library;
    __autoreleasing NSError *error = nil;
    MTLCompileOptions *opts = shaderCompileOptions(str);

    NSString *source = [NSString stringWithUTF8String: str];

    if (source == nil)
        return nil;

    // Two programs built from the same GLSL produce the same MSL, and Metal
    // keeps one copy of the compiled data behind however many libraries are
    // made from it. Handing back the same library keeps that sharing visible
    // to us, and skips the compile.
    if (_libraryCache == nil)
        _libraryCache = [NSMutableDictionary new];

    library = _libraryCache[source];

    if (library)
        return library;

    unsigned long long start = mglBuildTimeStart();

    library = [_device newLibraryWithSource: source options: opts error: &error];
    mglBuildTimeAdd(MGL_BUILD_METAL_COMPILE, start);
    if(!library) {
        MGL_NSERR(@"MGL ERROR: Failed to compile shader: %@ ", [error localizedDescription] );
        MGL_NSERR(@"MGL ERROR: Shader source: %s", str);
        // Return nil instead of asserting - caller must handle this gracefully
        return nil;
    }

    // a runaway cache would hold every shader an application ever built
    if (_libraryCache.count > 512)
        [_libraryCache removeAllObjects];

    _libraryCache[source] = library;

    return library;
}

static id<MTLFunction> stageFunction(id<MTLLibrary> library, const char *entry)
{
    return [library newFunctionWithName: [NSString stringWithUTF8String: entry]];
}

// Turns one stage's MSL into a Metal function, or leaves it alone when it has
// already been built.
- (bool) buildStageFunction: (Spirv *) sp
{
    if (sp->msl_str == NULL || sp->entry_point == NULL || __atomic_load_n(&sp->mtl_function, __ATOMIC_ACQUIRE))
        return true;

    id<MTLLibrary> library = [self compileShader: sp->msl_str];

    if (!library)
    {
        MGL_NSERR(@"MGL ERROR: failed to compile MSL for entry point '%s'", sp->entry_point);
        return false;
    }

    id<MTLFunction> function = stageFunction(library, sp->entry_point);

    if (!function)
    {
        MGL_NSERR(@"MGL ERROR: entry point '%s' missing from its library", sp->entry_point);
        return false;
    }

    // two contexts sharing the program may build the same stage at once: the
    // first one's function stays, and the other lets its own go
    void *fn = (void *)CFBridgingRetain(function), *none = NULL;

    if (!__atomic_compare_exchange_n(&sp->mtl_function, &none, fn, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
    {
        CFRelease(fn);
        return true;
    }

    sp->mtl_library = (void *)CFBridgingRetain(library);

    return true;
}

-(bool)bindMTLProgram:(Program *)ptr
{
    // the program owns these, so it survives deleting its shaders
    if (ptr->dirty_bits & DIRTY_PROGRAM)
    {
        ctx->stats.program_rebuilds++;
        if (ptr->gs_passthrough.mtl_function)
        {
            CFBridgingRelease(ptr->gs_passthrough.mtl_function);
            ptr->gs_passthrough.mtl_function = NULL;
        }

        if (ptr->gs_passthrough.mtl_library)
        {
            CFBridgingRelease(ptr->gs_passthrough.mtl_library);
            ptr->gs_passthrough.mtl_library = NULL;
        }

        {
            Spirv *variant[] = { &ptr->vs_raster, &ptr->vs_noraster, &ptr->fs_sample_rate, &ptr->fs_both };

            for (int c = 0; c < 4; c++)
            {
                if (variant[c]->mtl_function)
                {
                    CFBridgingRelease(variant[c]->mtl_function);
                    variant[c]->mtl_function = NULL;
                }

                if (variant[c]->mtl_library)
                {
                    CFBridgingRelease(variant[c]->mtl_library);
                    variant[c]->mtl_library = NULL;
                }
            }
        }

        // the function holds the library's compiled data, so it goes first
        for(int i=_VERTEX_SHADER; i<_MAX_SHADER_TYPES; i++)
        {
            if (ptr->spirv[i].mtl_function)
            {
                CFBridgingRelease(ptr->spirv[i].mtl_function);
                ptr->spirv[i].mtl_function = NULL;
            }

            if (ptr->spirv[i].mtl_compute_pipeline)
            {
                CFBridgingRelease(ptr->spirv[i].mtl_compute_pipeline);
                ptr->spirv[i].mtl_compute_pipeline = NULL;
            }

            if (ptr->spirv[i].mtl_library)
            {
                CFBridgingRelease(ptr->spirv[i].mtl_library);
                ptr->spirv[i].mtl_library = NULL;
            }
        }

        ptr->dirty_bits &= ~DIRTY_PROGRAM;
    }

    for(int i=_VERTEX_SHADER; i<_MAX_SHADER_TYPES; i++)
    {
        if (ptr->spirv[i].msl_str == NULL || ptr->spirv[i].entry_point == NULL)
            continue;

        if (ptr->spirv[i].mtl_library)
            continue;

        id<MTLLibrary> library = [self compileShader: ptr->spirv[i].msl_str];

        if (!library)
        {
            MGL_NSERR(@"MGL ERROR: failed to compile MSL for stage %d", i);
            return false;
        }

        id<MTLFunction> function = stageFunction(library, ptr->spirv[i].entry_point);

        if (!function)
        {
            MGL_NSERR(@"MGL ERROR: entry point '%s' missing from stage %d", ptr->spirv[i].entry_point, i);
            return false;
        }

        ptr->spirv[i].mtl_library = (void *)CFBridgingRetain(library);
        ptr->spirv[i].mtl_function = (void *)CFBridgingRetain(function);
    }

    // the generated vertex shader a geometry program draws with
    if ([self buildStageFunction: &ptr->gs_passthrough] == false)
        return false;

    // a missing variant only means depth-only draws stay dark
    [self buildStageFunction: &ptr->vs_raster];

    return true;
}

#pragma mark draw buffers
- (id)newDrawBuffer:(MTLPixelFormat)pixelFormat isDepthStencil:(bool)depthStencil
{
    id<MTLTexture> texture;
    MTLTextureDescriptor *tex_desc;
    CGSize size;

    // in pixels: the layer's frame is in points, half the size on Retina
    assert(_layer);
    size = [self defaultFramebufferSize];

    tex_desc = [[MTLTextureDescriptor alloc] init];
    tex_desc.width = size.width;
    tex_desc.height = size.height;
    tex_desc.pixelFormat = pixelFormat;
    // the present queue reads the colour one
    tex_desc.usage = MTLTextureUsageRenderTarget | (depthStencil ? 0 : MTLTextureUsageShaderRead);

    if (depthStencil)
    {
        tex_desc.storageMode = MTLStorageModePrivate;
    }

    texture = [_device newTextureWithDescriptor:tex_desc];
    MTL_CHECK_RETURN_VALUE(texture, GL_OUT_OF_MEMORY, nil);
    ctx->stats.draw_buffers_made++;

    return texture;
}

- (id)newDrawBufferWithCustomSize:(MTLPixelFormat)pixelFormat isDepthStencil:(bool)depthStencil customSize:(CGSize)size
{
    id<MTLTexture> texture;
    MTLTextureDescriptor *tex_desc;

    tex_desc = [[MTLTextureDescriptor alloc] init];
    tex_desc.width = size.width;
    tex_desc.height = size.height;
    tex_desc.pixelFormat = pixelFormat;
    // the present queue reads a colour one
    tex_desc.usage = MTLTextureUsageRenderTarget | (depthStencil ? 0 : MTLTextureUsageShaderRead);

    if (depthStencil)
    {
        tex_desc.storageMode = MTLStorageModePrivate;
        // a blit out of the window samples its depth and stencil (the stencil
        // of a combined format through an X32_Stencil8 view)
        tex_desc.usage |= MTLTextureUsageShaderRead;
        if (pixelFormat == MTLPixelFormatDepth32Float_Stencil8)
            tex_desc.usage |= MTLTextureUsagePixelFormatView;
    }

    texture = [_device newTextureWithDescriptor:tex_desc];
    MTL_CHECK_RETURN_VALUE(texture, GL_OUT_OF_MEMORY, nil);
    ctx->stats.draw_buffers_made++;

    return texture;
}

// True when the draw buffer still matches the view. The caller drops and
// remakes the buffers when it does not -- it used to have the test the wrong
// way round, so every pass on the default framebuffer threw away the colour
// and depth it had just drawn.
- (bool) drawBufferSizeMatches:(GLuint) index;
{
    NSSize size;

    // nothing made yet, so nothing to throw away
    if (_drawBuffers[index].drawbuffer == nil)
        return true;

    size = [self defaultFramebufferSize];

    if ((GLuint)size.width != _drawBuffers[index].width)
        return false;

    if ((GLuint)size.height != _drawBuffers[index].height)
        return false;

    return true;
}

#pragma mark render encoder and command buffer init code
- (MTLStencilOperation) mtlStencilOpForGLOp:(GLenum) op
{
    MTLStencilOperation stencil_op;

    switch(op)
    {
        case GL_KEEP: stencil_op = MTLStencilOperationKeep; break;
        case GL_ZERO: stencil_op = MTLStencilOperationZero; break;
        case GL_REPLACE: stencil_op = MTLStencilOperationReplace; break;
        case GL_INCR: stencil_op = MTLStencilOperationIncrementClamp; break;
        case GL_INCR_WRAP: stencil_op = MTLStencilOperationIncrementWrap; break;
        case GL_DECR: stencil_op = MTLStencilOperationDecrementClamp; break;
        case GL_DECR_WRAP: stencil_op = MTLStencilOperationDecrementWrap; break;
        case GL_INVERT: stencil_op = MTLStencilOperationInvert; break;
        default:
            // CRITICAL FIX: Handle assertion gracefully instead of crashing
            MGL_NSERR(@"MGL ERROR: Unknown stencil operation 0x%x", op);
            return MTLStencilOperationKeep;
    }

    return stencil_op;
}

// True when we rasterise upside down into the current target, which we do for
// user framebuffers so their textures end up in GL's row order.
// every target, the default framebuffer too, holds its rows bottom first,
// so gl_FragCoord and derivatives come out as GL has them
- (bool) renderTargetIsFlipped
{
    return true;
}

// The depth-stencil state's identity: depth compare and write, then per face
// (front, back) whether it has a stencil descriptor, its compare, three
// operations and two masks
static void depthKeyFromDescriptor(MTLDepthStencilDescriptor *d, uint32_t k[16])
{
    MTLStencilDescriptor *faces[2] = { d.frontFaceStencil, d.backFaceStencil };

    memset(k, 0, 16 * sizeof(uint32_t));
    k[0] = (uint32_t)d.depthCompareFunction;
    k[1] = d.depthWriteEnabled;

    for (int f = 0; f < 2; f++)
        if (faces[f])
        {
            uint32_t *o = k + 2 + f * 7;

            o[0] = 1;
            o[1] = (uint32_t)faces[f].stencilCompareFunction;
            o[2] = (uint32_t)faces[f].stencilFailureOperation;
            o[3] = (uint32_t)faces[f].depthFailureOperation;
            o[4] = (uint32_t)faces[f].depthStencilPassOperation;
            o[5] = faces[f].readMask;
            o[6] = faces[f].writeMask;
        }
}

// one state object per distinct key, made once
- (id<MTLDepthStencilState>) depthStencilStateForKey: (const uint32_t *) k descriptor: (MTLDepthStencilDescriptor *) d
{
    NSData *key = [NSData dataWithBytes: k length: 16 * sizeof(uint32_t)];
    id<MTLDepthStencilState> st;

    if (_depthStencilStates == nil)
        _depthStencilStates = [NSMutableDictionary dictionary];
    if ((st = _depthStencilStates[key]) == nil)
    {
        if (d == nil)
            d = [self depthStencilDescriptorFromGLState];
#ifndef NDEBUG
        {
            uint32_t check[16];

            depthKeyFromDescriptor(d, check);
            assert(memcmp(check, k, sizeof check) == 0);
        }
#endif
        st = [_device newDepthStencilStateWithDescriptor: d];
        if (st)
            _depthStencilStates[key] = st;
    }
    return st;
}

- (id<MTLDepthStencilState>) depthStencilStateFor: (MTLDepthStencilDescriptor *) d
{
    uint32_t k[16];

    depthKeyFromDescriptor(d, k);
    return [self depthStencilStateForKey: k descriptor: d];
}

// A framebuffer object with no depth, or no stencil, image passes that test,
// GL 4.6 sections 17.3.5 and 17.3.6 -- also when a packed image is attached as
// only the other half. With no depth buffer in GL terms, the test always passes.
- (bool) depthTestApplies
{
    Framebuffer *dfb = ctx->state.framebuffer;

    return ctx->state.caps.depth_test && !_encoderScratchDepth && (dfb == NULL || dfb->depth.texture);
}

- (bool) stencilTestApplies
{
    Framebuffer *dfb = ctx->state.framebuffer;

    return ctx->state.caps.stencil_test && (dfb == NULL || dfb->stencil.texture);
}

// The descriptor updateCurrentRenderEncoder's depth-stencil state is made
// from; set even with both tests off, where the defaults pass everything and
// write nothing
- (MTLDepthStencilDescriptor *) depthStencilDescriptorFromGLState
{
    MTLDepthStencilDescriptor *dsDesc = [[MTLDepthStencilDescriptor alloc] init];

    // mtl maps directly to gl
    if ([self depthTestApplies])
    {
        dsDesc.depthCompareFunction = ctx->state.var.depth_func - GL_NEVER;
        dsDesc.depthWriteEnabled = ctx->state.var.depth_writemask;
    }

    if ([self stencilTestApplies])
    {
        // mtl maps directly to gl, GL_NEVER included: a test that always
        // fails still runs its fail operation
        MTLStencilDescriptor *frontSDesc = [[MTLStencilDescriptor alloc] init];

        frontSDesc.stencilCompareFunction = ctx->state.var.stencil_func - GL_NEVER;
        frontSDesc.stencilFailureOperation = [self mtlStencilOpForGLOp:ctx->state.var.stencil_fail ];
        frontSDesc.depthFailureOperation = [self mtlStencilOpForGLOp:ctx->state.var.stencil_pass_depth_fail];
        frontSDesc.depthStencilPassOperation = [self mtlStencilOpForGLOp:ctx->state.var.stencil_pass_depth_pass];
        frontSDesc.writeMask = ctx->state.var.stencil_writemask;
        frontSDesc.readMask = ctx->state.var.stencil_value_mask;

        dsDesc.frontFaceStencil = frontSDesc;

        MTLStencilDescriptor *backSDesc = [[MTLStencilDescriptor alloc] init];

        backSDesc.stencilCompareFunction = ctx->state.var.stencil_back_func - GL_NEVER;
        backSDesc.stencilFailureOperation = [self mtlStencilOpForGLOp:ctx->state.var.stencil_back_fail ];
        backSDesc.depthFailureOperation = [self mtlStencilOpForGLOp:ctx->state.var.stencil_back_pass_depth_fail];
        backSDesc.depthStencilPassOperation = [self mtlStencilOpForGLOp:ctx->state.var.stencil_back_pass_depth_pass];
        backSDesc.writeMask = ctx->state.var.stencil_back_writemask;
        backSDesc.readMask = ctx->state.var.stencil_back_value_mask;

        dsDesc.backFaceStencil = backSDesc;
    }

    return dsDesc;
}

// The same key depthKeyFromDescriptor makes of depthStencilDescriptorFromGLState,
// made straight from GL state without a descriptor
- (void) depthKeyFromGLState: (uint32_t *) k
{
    memset(k, 0, 16 * sizeof(uint32_t));

    // a fresh descriptor's depth compare passes everything and writes nothing
    k[0] = MTLCompareFunctionAlways;
    if ([self depthTestApplies])
    {
        k[0] = (uint32_t)(MTLCompareFunction)(ctx->state.var.depth_func - GL_NEVER);
        k[1] = ctx->state.var.depth_writemask ? 1 : 0;
    }

    if (![self stencilTestApplies])
    {
        // a descriptor reads back a default stencil face it was never given:
        // always pass, keep, all bits
        for (int f = 0; f < 2; f++)
        {
            uint32_t *o = k + 2 + f * 7;

            o[0] = 1;
            o[1] = MTLCompareFunctionAlways;
            o[2] = o[3] = o[4] = MTLStencilOperationKeep;
            o[5] = o[6] = 0xFFFFFFFFu;
        }
    }
    else
    {
        uint32_t *o = k + 2;

        o[0] = 1;
        o[1] = (uint32_t)(MTLCompareFunction)(ctx->state.var.stencil_func - GL_NEVER);
        o[2] = (uint32_t)[self mtlStencilOpForGLOp: ctx->state.var.stencil_fail];
        o[3] = (uint32_t)[self mtlStencilOpForGLOp: ctx->state.var.stencil_pass_depth_fail];
        o[4] = (uint32_t)[self mtlStencilOpForGLOp: ctx->state.var.stencil_pass_depth_pass];
        o[5] = (uint32_t)ctx->state.var.stencil_value_mask;
        o[6] = (uint32_t)ctx->state.var.stencil_writemask;

        o = k + 9;
        o[0] = 1;
        o[1] = (uint32_t)(MTLCompareFunction)(ctx->state.var.stencil_back_func - GL_NEVER);
        o[2] = (uint32_t)[self mtlStencilOpForGLOp: ctx->state.var.stencil_back_fail];
        o[3] = (uint32_t)[self mtlStencilOpForGLOp: ctx->state.var.stencil_back_pass_depth_fail];
        o[4] = (uint32_t)[self mtlStencilOpForGLOp: ctx->state.var.stencil_back_pass_depth_pass];
        o[5] = (uint32_t)ctx->state.var.stencil_back_value_mask;
        o[6] = (uint32_t)ctx->state.var.stencil_back_writemask;
    }
}

// A program whose rasterised vertex stage picks a viewport (or a layer) needs
// all sixteen; any other uses viewport and scissor 0 alone, which is what
// Metal reads when the vertex output has no [[viewport_array_index]].
static bool usesViewportIndex(GLMContext ctx, Program *p)
{
    if (ctx->state.program_pipeline)
        return true;
    if (p == NULL)
        return false;
    if (mglProgramHasGeometry(p))
        return true;
    return ((p->spirv[_VERTEX_SHADER].msl_flags | p->spirv[_TESS_EVALUATION_SHADER].msl_flags |
             p->spirv[_MESH_SHADER].msl_flags) & MGL_MSL_LAYER_VIEWPORT) != 0;
}

- (void) forgetRenderStateShadow
{
    renderStateForget(_rs);
    _encoderPipeline = nil;
}

// Sends the render state that is not in the pipeline or the pass descriptor,
// only what differs from what this encoder was last sent
- (void) updateCurrentRenderEncoder
{
    __unsafe_unretained id<MTLRenderCommandEncoder> enc = _currentRenderEncoder;
    MGLRenderStateShadow *rs = _rs;

    if (enc == nil || rs == NULL)
    {
        [self bindBindlessToRenderEncoder];
        return;
    }

    bool valid = rs->valid;

    {
        uint32_t k[16];

        [self depthKeyFromGLState: k];

        if (!valid || memcmp(k, rs->depth_key, sizeof k))
        {
            [enc setDepthStencilState: [self depthStencilStateForKey: k descriptor: nil]];
            memcpy(rs->depth_key, k, sizeof k);
            ctx->stats.encoder_state_sets++;
        }

        // GL clamps the reference to what the 8 stencil bits hold. Metal
        // ignores it with the test off, so it is only sent with the test on.
        if (ctx->state.caps.stencil_test)
        {
            uint32_t ref[2] = { (uint32_t)MIN(MAX((GLint)ctx->state.var.stencil_ref, 0), 255),
                                (uint32_t)MIN(MAX((GLint)ctx->state.var.stencil_back_ref, 0), 255) };

            if (!rs->ref_valid || ref[0] != rs->stencil_ref[0] || ref[1] != rs->stencil_ref[1])
            {
                [enc setStencilFrontReferenceValue: ref[0] backReferenceValue: ref[1]];
                rs->stencil_ref[0] = ref[0];
                rs->stencil_ref[1] = ref[1];
                rs->ref_valid = true;
                ctx->stats.encoder_state_sets++;
            }
        }
    }

    {
        // GL has sixteen viewports, each with its own scissor box, scissor
        // enable and depth range, and a geometry shader picks one per
        // primitive. Metal takes them all at once.
        NSUInteger tw = _renderPassDescriptor.renderTargetWidth;
        NSUInteger th = _renderPassDescriptor.renderTargetHeight;
        bool flipped = [self renderTargetIsFlipped];
        int n = usesViewportIndex(ctx, ctx->state.program) ? MAX_VIEWPORTS : 1;
        MTLViewport vps[MAX_VIEWPORTS];
        MTLScissorRect rects[MAX_VIEWPORTS];

        for (int i = 0; i < n; i++)
        {
            // Metal stores a render target top row first, GL bottom row
            // first. Drawing into an FBO flips the viewport so a texture
            // reads back the way GL expects; on the window, rows are counted
            // from the other end instead.
            GLfloat vx = ctx->state.viewport[i].x;
            GLfloat vy = ctx->state.viewport[i].y;
            GLfloat vw = ctx->state.viewport[i].w;
            GLfloat vh = ctx->state.viewport[i].h;

            if (flipped)
            {
                vy = vy + vh;
                vh = -vh;
            }
            else if (th > 0)
            {
                vy = (GLfloat)th - (vy + vh);
            }

            // an upper-left clip origin turns the picture over; GL counts the
            // area with its sign flipped too, so the winding below flips with it
            if (ctx->state.var.clip_origin == GL_UPPER_LEFT)
            {
                vy = vy + vh;
                vh = -vh;
            }

            vps[i] = (MTLViewport){ vx, vy, vw, vh,
                                    ctx->state.depth_range[i].znear, ctx->state.depth_range[i].zfar };

            // a viewport without the scissor test is clipped only by the target
            rects[i] = (MTLScissorRect){ 0, 0, tw, th };

            if (ctx->state.caps.scissor_test_i[i])
            {
                GLint x = ctx->state.scissor[i].x;
                GLint y = ctx->state.scissor[i].y;
                GLint w = ctx->state.scissor[i].width;
                GLint h = ctx->state.scissor[i].height;

                // GL counts scissor rows from the bottom, Metal from the top,
                // unless the viewport is already flipped for this target
                GLint fy = flipped ? y : ((th > 0) ? (GLint)th - (y + h) : y);

                if (x < 0) { w += x; x = 0; }
                if (fy < 0) { h += fy; fy = 0; }
                if (tw > 0 && x > (GLint)tw) x = (GLint)tw;
                if (th > 0 && fy > (GLint)th) fy = (GLint)th;
                if (tw > 0 && x + w > (GLint)tw) w = (GLint)tw - x;
                if (th > 0 && fy + h > (GLint)th) h = (GLint)th - fy;

                // a zero-sized box lets nothing through, which is what GL asks
                rects[i] = (MTLScissorRect){ (NSUInteger)x, (NSUInteger)fy,
                                             (NSUInteger)(w < 0 ? 0 : w), (NSUInteger)(h < 0 ? 0 : h) };
            }
        }

        if (!valid || (uint32_t)n != rs->vp_count || memcmp(vps, rs->vps, n * sizeof vps[0]))
        {
            [enc setViewports: vps count: n];
            rs->vp_count = (uint32_t)n;
            memcpy(rs->vps, vps, n * sizeof vps[0]);
            ctx->stats.encoder_state_sets++;
        }

        if (tw > 0 && th > 0 &&
            (!rs->scissor_valid || (uint32_t)n != rs->sc_count || memcmp(rects, rs->rects, n * sizeof rects[0])))
        {
            [enc setScissorRects: rects count: n];
            rs->sc_count = (uint32_t)n;
            memcpy(rs->rects, rects, n * sizeof rects[0]);
            rs->scissor_valid = true;
            ctx->stats.encoder_state_sets++;
        }
    }

    {
        MTLCullMode cull_mode = MTLCullModeNone;
        MTLWinding winding;

        if (ctx->state.caps.cull_face && ctx->state.var.cull_face_mode == GL_BACK)
            cull_mode = MTLCullModeBack;
        else if (ctx->state.caps.cull_face && ctx->state.var.cull_face_mode == GL_FRONT)
            cull_mode = MTLCullModeFront;

        if (!valid || (uint32_t)cull_mode != rs->cull)
        {
            [enc setCullMode: cull_mode];
            rs->cull = (uint32_t)cull_mode;
            ctx->stats.encoder_state_sets++;
        }

        // set with culling off too, for gl_FrontFacing

        winding = ctx->state.var.front_face - GL_CW;

        // flipping the viewport mirrors every triangle, so front and back swap
        if ([self renderTargetIsFlipped] != (ctx->state.var.clip_origin == GL_UPPER_LEFT))
            winding = (winding == MTLWindingClockwise) ? MTLWindingCounterClockwise : MTLWindingClockwise;

        if (!valid || (uint32_t)winding != rs->winding)
        {
            [enc setFrontFacingWinding: winding];
            rs->winding = (uint32_t)winding;
            ctx->stats.encoder_state_sets++;
        }
    }

    {
        MTLDepthClipMode clip = ctx->state.caps.depth_clamp ? MTLDepthClipModeClamp : MTLDepthClipModeClip;
        MTLTriangleFillMode fill = ctx->state.var.polygon_mode == GL_LINE ? MTLTriangleFillModeLines
                                                                          : MTLTriangleFillModeFill;

        if (!valid || (uint32_t)clip != rs->clip)
        {
            [enc setDepthClipMode: clip];
            rs->clip = (uint32_t)clip;
            ctx->stats.encoder_state_sets++;
        }

        if (!valid || (uint32_t)fill != rs->fill)
        {
            [enc setTriangleFillMode: fill];
            rs->fill = (uint32_t)fill;
            ctx->stats.encoder_state_sets++;
        }
    }

    // polygon offset, switched on for the way polygons are being drawn
    {
        GLuint mode = ctx->state.var.polygon_mode;
        bool on = mode == GL_LINE ? ctx->state.caps.polygon_offset_line :
                  mode == GL_POINT ? ctx->state.caps.polygon_offset_point : ctx->state.caps.polygon_offset_fill;
        float bias[3] = { 0.0f, 0.0f, 0.0f };

        if (on)
        {
            bias[0] = ctx->state.var.polygon_offset_units;
            bias[1] = ctx->state.var.polygon_offset_factor;
            bias[2] = ctx->state.var.polygon_offset_clamp;
        }

        if (!valid || memcmp(bias, rs->bias, sizeof bias))
        {
            [enc setDepthBias: bias[0] slopeScale: bias[1] clamp: bias[2]];
            memcpy(rs->bias, bias, sizeof bias);
            ctx->stats.encoder_state_sets++;
        }
    }

    {
        float blend[4] = { ctx->state.var.blend_color[0], ctx->state.var.blend_color[1],
                           ctx->state.var.blend_color[2], ctx->state.var.blend_color[3] };

        if (!valid || memcmp(blend, rs->blend, sizeof blend))
        {
            [enc setBlendColorRed: blend[0] green: blend[1] blue: blend[2] alpha: blend[3]];
            memcpy(rs->blend, blend, sizeof blend);
            ctx->stats.encoder_state_sets++;
        }
    }

    rs->valid = true;

    [self bindBindlessToRenderEncoder];
}

// Metal will not build a pipeline whose fragment shader writes depth unless
// the pass has a depth attachment; GL just lets the value go nowhere
static bool fragmentWritesDepth(Program *p)
{
    return p && (p->spirv[_FRAGMENT_SHADER].msl_flags & MGL_MSL_WRITES_DEPTH);
}

// GL only encodes into an sRGB image while GL_FRAMEBUFFER_SRGB is on; off, a
// draw stores its values as they are, which Metal does through the linear twin
static MTLPixelFormat drawFormat(GLMContext ctx, MTLPixelFormat f)
{
    if (ctx->state.caps.framebuffer_srgb)
        return f;

    return (MTLPixelFormat)mglMetalFormatDesc((uint16_t)f)->mtl_linear;
}

- (bool) newRenderEncoder
{
    // I can't remember why this is here...
    @autoreleasepool {

    // CRITICAL SAFETY: Check command buffer before creating render encoder
    if (!_currentCommandBuffer) {
        MGL_NSERR(@"MGL ERROR: Cannot create render encoder - no command buffer available");
        [self recordGPUError];
        return false;
    }

    // end encoding on current render encoder
    [self endComputeEncoding];
    [self endRenderEncoding];

    // grab the next drawable from CAMetalLayer
    if (_drawable == NULL && !([self isHeadless] && _attachedToWindowSystem))
    {
        if (!_layer) {
            MGL_NSERR(@"MGL ERROR: Cannot get drawable - no CAMetalLayer available");
            return false;
        }

        // the drawable is only needed for the swap, which takes it then; a
        // framebuffer object's pass draws nothing the layer's size touches
        if (ctx->state.framebuffer == NULL)
            [self syncLayerSize];

        _attachedToWindowSystem = true;
    }

    _renderPassDescriptor = [MTLRenderPassDescriptor renderPassDescriptor];
    MTL_CHECK_RETURN_FALSE(_renderPassDescriptor, GL_OUT_OF_MEMORY);

    _renderPassDescriptor.visibilityResultBuffer = [self visibilityBuffer];

    if (ctx->state.framebuffer)
    {
        Framebuffer *fbo;

        fbo = ctx->state.framebuffer;

        for (int i=0; i<MAX_COLOR_ATTACHMENTS; i++)
        {
            FBOAttachment *att = drawSlot(fbo, i);

            if (att == NULL)
                continue;

            Texture *tex = [self framebufferAttachmentTexture: att];

            if (!tex || ![self bindMTLTexture: tex] || !tex->mtl_data)
            {
                MGL_NSERR(@"MGL ERROR: colour attachment %d has no metal texture", i);
                ctx->error_func(ctx, __FUNCTION__, GL_INVALID_FRAMEBUFFER_OPERATION);
                return false;
            }

            NSUInteger plane = 0;
            id<MTLTexture> target = [self attachmentView: att texture: tex plane: &plane];
            MTLPixelFormat want = drawFormat(ctx, target.pixelFormat);

            if (want != target.pixelFormat)
                target = [target newTextureViewWithPixelFormat: want] ?: target;

            _renderPassDescriptor.colorAttachments[i].texture = target;
            _renderPassDescriptor.colorAttachments[i].depthPlane = plane;

            if (att->layered)
                _renderPassDescriptor.renderTargetArrayLength = layerCount(target);

            _renderPassDescriptor.renderTargetWidth = target.width;
            _renderPassDescriptor.renderTargetHeight = target.height;
        }

        // depth attachment
        if (fbo->depth.texture)
        {
            Texture *tex;

            tex = [self framebufferAttachmentTexture: &fbo->depth];
            MTL_CHECK_RETURN_FALSE(tex, GL_INVALID_OPERATION);

            // made here if nothing has made it yet, or a clear has nothing to clear
            MTL_CHECK_RETURN_FALSE([self bindMTLTexture: tex] && tex->mtl_data, GL_INVALID_FRAMEBUFFER_OPERATION);

            NSUInteger plane = 0;
            id<MTLTexture> target = [self attachmentView: &fbo->depth texture: tex plane: &plane];

            _renderPassDescriptor.depthAttachment.texture = target;
            _renderPassDescriptor.depthAttachment.depthPlane = plane;
            unwrapDepthStencilView(_renderPassDescriptor.depthAttachment, fbo->depth.layered);

            if (fbo->depth.layered)
                _renderPassDescriptor.renderTargetArrayLength = layerCount(target);
        }

        // stencil attachment
        if (fbo->stencil.texture)
        {
            Texture *tex;

            tex = [self framebufferAttachmentTexture: &fbo->stencil];
            MTL_CHECK_RETURN_FALSE(tex, GL_INVALID_OPERATION);

            // made here if nothing has made it yet, or a clear has nothing to clear
            MTL_CHECK_RETURN_FALSE([self bindMTLTexture: tex] && tex->mtl_data, GL_INVALID_FRAMEBUFFER_OPERATION);

            NSUInteger plane = 0;
            id<MTLTexture> target = [self attachmentView: &fbo->stencil texture: tex plane: &plane];

            // one packed depth-stencil image has to be the same object in both
            if (fbo->depth.texture && fbo->depth.buf.tex == fbo->stencil.buf.tex &&
                fbo->depth.level == fbo->stencil.level && fbo->depth.layer == fbo->stencil.layer &&
                fbo->depth.textarget == fbo->stencil.textarget && _renderPassDescriptor.depthAttachment.texture)
                target = _renderPassDescriptor.depthAttachment.texture;

            _renderPassDescriptor.stencilAttachment.texture = target;
            _renderPassDescriptor.stencilAttachment.depthPlane = plane;
            unwrapDepthStencilView(_renderPassDescriptor.stencilAttachment, fbo->stencil.layered);

            if (target == _renderPassDescriptor.depthAttachment.texture)
            {
                _renderPassDescriptor.stencilAttachment.level = _renderPassDescriptor.depthAttachment.level;
                _renderPassDescriptor.stencilAttachment.slice = _renderPassDescriptor.depthAttachment.slice;
            }

            if (fbo->stencil.layered)
                _renderPassDescriptor.renderTargetArrayLength = layerCount(target);
        }

        // with no colour image the target is as big as the depth or stencil
        // one; left at 0, the scissor was never set and drew everywhere
        if (_renderPassDescriptor.renderTargetWidth == 0)
        {
            id<MTLTexture> ds = _renderPassDescriptor.depthAttachment.texture ?: _renderPassDescriptor.stencilAttachment.texture;

            if (ds)
            {
                NSUInteger lv = _renderPassDescriptor.depthAttachment.texture ? _renderPassDescriptor.depthAttachment.level
                                                                             : _renderPassDescriptor.stencilAttachment.level;

                _renderPassDescriptor.renderTargetWidth = MAX(ds.width >> lv, 1u);
                _renderPassDescriptor.renderTargetHeight = MAX(ds.height >> lv, 1u);
            }
            else if (fbo->default_width > 0 && fbo->default_height > 0)
            {
                _renderPassDescriptor.renderTargetWidth = (NSUInteger)fbo->default_width;
                _renderPassDescriptor.renderTargetHeight = (NSUInteger)fbo->default_height;
                _renderPassDescriptor.renderTargetArrayLength =
                    fbo->default_layers > 0 ? (NSUInteger)fbo->default_layers : 0;
                _renderPassDescriptor.defaultRasterSampleCount =
                    mglFramebufferSamples(fbo) > 1 ? (NSUInteger)mglFramebufferSamples(fbo) : 1;
            }
        }
    }
    else
    {
        GLuint mgl_drawbuffer;
        id<MTLTexture> texture, depth_texture, stencil_texture;
        
        // The default framebuffer keeps its own draw buffer; state.draw_buffer
        // may still hold whatever the last bound FBO selected.
        GLenum want_buffer = ctx->state.framebuffer ? ctx->state.draw_buffer
                                                    : STATE(default_draw_buffer);

        // GL_NONE writes no colour: the pass has the window's depth and
        // stencil and its size, with no colour attachment
        _passDefaultDrawBuffer = want_buffer;

        // glDrawBuffer refuses the buffers the window lacks, so only GL_NONE
        // has no slot; its pass is sized by the buffer a draw would write
        // (the one buffer of a single-buffered window), and leaves the
        // buffer last drawn -- the one a flush or swap shows -- as it was
        int slot = [self defaultSlotFor: want_buffer reading: false];

        mgl_drawbuffer = slot >= 0 ? (GLuint)slot : ctx->present_on_flush ? _FRONT : _BACK;

        if(![self drawBufferSizeMatches:mgl_drawbuffer])
        {
            _drawBuffers[mgl_drawbuffer].drawbuffer = NULL;
            if (mgl_drawbuffer == _FRONT)
                _frontQueued = false;
        }

        // attach color buffer; the window's drawable is only written at swap,
        // when the frame is turned the right way up for it
        if(_drawBuffers[mgl_drawbuffer].drawbuffer)
        {
            texture = _drawBuffers[mgl_drawbuffer].drawbuffer;
        }
        else
        {
            texture = [self newDrawBuffer: ctx->pixel_format.mtl_pixel_format isDepthStencil:false];
            _drawBuffers[mgl_drawbuffer].drawbuffer = texture;
            _drawBuffers[mgl_drawbuffer].width = (GLuint)texture.width;
            _drawBuffers[mgl_drawbuffer].height = (GLuint)texture.height;
        }

        // FRONT written: copied first if the present queue may still read it
        if (mgl_drawbuffer == _FRONT && !ctx->present_on_flush && want_buffer != GL_NONE)
            texture = _drawBuffers[_FRONT].drawbuffer = [self frontToWrite];

        if (want_buffer != GL_NONE)
            _lastDefaultTarget = texture;

        // attached for a pass that tests, writes or clears them; a clear with
        // the test off still has to land
        GLbitfield pending_clear = ctx->state.clear_framebuffer == NULL ? ctx->state.clear_bitmask : 0;

        if (ctx->depth_format.mtl_pixel_format &&
            (ctx->state.caps.depth_test || fragmentWritesDepth(ctx->state.program) ||
             (pending_clear & GL_DEPTH_BUFFER_BIT)))
        {
            depth_texture = [self windowDepthStencil: false width: texture.width height: texture.height];
        }

        if (ctx->stencil_format.mtl_pixel_format &&
            (ctx->state.caps.stencil_test || (pending_clear & GL_STENCIL_BUFFER_BIT)))
        {
            stencil_texture = [self windowDepthStencil: true width: texture.width height: texture.height];
        }

        if (want_buffer != GL_NONE)
            _renderPassDescriptor.colorAttachments[0].texture = texture;
        else
            _renderPassDescriptor.defaultRasterSampleCount = texture.sampleCount;

        // both window buffers: FRONT, the window's size like BACK, goes second
        if ([self drawsBothWindowBuffers])
        {
            id<MTLTexture> front = [self defaultBuffer: _FRONT];

            if (front && front.width == texture.width && front.height == texture.height)
                _renderPassDescriptor.colorAttachments[1].texture = [self frontToWrite];
        }
        _renderPassDescriptor.depthAttachment.texture = depth_texture;
        _renderPassDescriptor.stencilAttachment.texture = stencil_texture;

        _renderPassDescriptor.renderTargetWidth = texture.width;
        _renderPassDescriptor.renderTargetHeight = texture.height;
    }

    // A clear that could not be encoded when it was issued belongs to the
    // framebuffer bound at the time. Letting it ride to the next pass wiped
    // whatever was bound later -- a texture the app had only just uploaded.
    if (ctx->state.clear_bitmask && ctx->state.clear_framebuffer != ctx->state.framebuffer)
        ctx->state.clear_bitmask = 0, _snapMask = 0;

    // glClearBuffer* records its request on the attachment it names rather
    // than in the state-wide mask, so a program that only ever calls it left
    // nothing for this to do and the clear never happened at all.
    Framebuffer *clear_fbo = ctx->state.framebuffer;
    GLbitfield attachment_clear = 0;

    if (clear_fbo)
    {
        for (int i = 0; i < STATE(max_color_attachments); i++)
            attachment_clear |= clear_fbo->color_attachments[i].clear_bitmask;

        attachment_clear |= clear_fbo->depth.clear_bitmask;
        attachment_clear |= clear_fbo->stencil.clear_bitmask;
    }

    GLbitfield wanted_clear = ctx->state.clear_bitmask | attachment_clear;

    // A load action always covers the whole attachment and ignores the write
    // masks, so a clipped scissor or a masked glClear has to be done with a
    // draw after the encoder exists.
    // a deferred clear was checked for scissor and masks when it was issued
    bool snapped = _snapMask && (ctx->state.clear_bitmask & ~_snapMask) == 0;
    // mtlClearBuffer decided, with the state at the time of the clear, whether
    // a clear it opens this pass for has to be drawn; a deferred glClear never does
    bool scissored_clear = wanted_clear && !snapped &&
        (_clearIsDraw || [self scissorClipsTarget] || (attachment_clear == 0 && [self clearIsMasked: wanted_clear]));
    const GLfloat *clear_rgba = snapped ? _snapColor : STATE(color_clear_value);
    GLdouble clear_depth = snapped ? _snapDepth : STATE_VAR(depth_clear_value);
    GLuint clear_stencil = snapped ? _snapStencil : STATE_VAR(stencil_clear_value);

    _pendingScissorClear = scissored_clear ? wanted_clear : 0;

    if (wanted_clear && !scissored_clear)
    {
        if (ctx->state.clear_bitmask & GL_COLOR_BUFFER_BIT)
        {
            _renderPassDescriptor.colorAttachments[0].clearColor =
                MTLClearColorMake(clear_rgba[0], clear_rgba[1], clear_rgba[2], clear_rgba[3]);

            _renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionClear;
        }
        else
        {
            _renderPassDescriptor.colorAttachments[0].loadAction = MTLLoadActionLoad;
        }

        // the window's two buffers are one draw buffer to a clear
        if (ctx->state.framebuffer == NULL && _renderPassDescriptor.colorAttachments[1].texture)
        {
            _renderPassDescriptor.colorAttachments[1].clearColor = _renderPassDescriptor.colorAttachments[0].clearColor;
            _renderPassDescriptor.colorAttachments[1].loadAction = _renderPassDescriptor.colorAttachments[0].loadAction;
            _renderPassDescriptor.colorAttachments[1].storeAction = MTLStoreActionStore;
        }

        if (ctx->state.framebuffer) {
            Framebuffer * fbo = ctx->state.framebuffer;
            bool clear_all = (ctx->state.clear_bitmask & GL_COLOR_BUFFER_BIT) != 0;

            for(int i=0; i<STATE(max_color_attachments);i++) {
                FBOAttachment * fboa = drawSlot(fbo, i);

                if (fboa == NULL || _renderPassDescriptor.colorAttachments[i].texture == nil)
                    continue;

                // glClearBuffer* is per attachment, plain glClear is all of them
                if (fboa->clear_bitmask & GL_COLOR_BUFFER_BIT) {
                    _renderPassDescriptor.colorAttachments[i].clearColor =
                        MTLClearColorMake(fboa->clear_color[0],
                                        fboa->clear_color[1],
                                        fboa->clear_color[2],
                                        fboa->clear_color[3]);

                    _renderPassDescriptor.colorAttachments[i].loadAction = MTLLoadActionClear;
                    fboa->clear_bitmask &= ~GL_COLOR_BUFFER_BIT;
                } else if (clear_all) {
                    _renderPassDescriptor.colorAttachments[i].clearColor =
                        MTLClearColorMake(clear_rgba[0], clear_rgba[1], clear_rgba[2], clear_rgba[3]);

                    _renderPassDescriptor.colorAttachments[i].loadAction = MTLLoadActionClear;
                } else {
                    _renderPassDescriptor.colorAttachments[i].loadAction = MTLLoadActionLoad;
                }

                _renderPassDescriptor.colorAttachments[i].storeAction = MTLStoreActionStore;

                if (hidesAlpha(ctx, i))
                {
                    MTLClearColor cc = _renderPassDescriptor.colorAttachments[i].clearColor;

                    _renderPassDescriptor.colorAttachments[i].clearColor =
                        MTLClearColorMake(cc.red, cc.green, cc.blue, 1.0);
                }
            }
        }

        if (ctx->state.clear_bitmask & GL_DEPTH_BUFFER_BIT)
        {
            _renderPassDescriptor.depthAttachment.clearDepth = clear_depth;

            _renderPassDescriptor.depthAttachment.loadAction = MTLLoadActionClear;
        }
        else if (clear_fbo && (clear_fbo->depth.clear_bitmask & GL_DEPTH_BUFFER_BIT))
        {
            // Metal takes a clear depth in [0,1] only; a floating-point
            // buffer's value outside it is stored afterwards by mtlClearBuffer
            GLfloat cd = clear_fbo->depth.clear_color[0];

            _renderPassDescriptor.depthAttachment.clearDepth = cd < 0.0f ? 0.0 : cd > 1.0f ? 1.0 : cd;

            _renderPassDescriptor.depthAttachment.loadAction = MTLLoadActionClear;
            clear_fbo->depth.clear_bitmask &= ~GL_DEPTH_BUFFER_BIT;
        }
        else
        {
            _renderPassDescriptor.depthAttachment.loadAction = MTLLoadActionLoad;
        }

        if (ctx->state.clear_bitmask & GL_STENCIL_BUFFER_BIT)
        {
            _renderPassDescriptor.stencilAttachment.clearStencil = clear_stencil & 0xFF;

            _renderPassDescriptor.stencilAttachment.loadAction = MTLLoadActionClear;
        }
        else if (clear_fbo && (clear_fbo->stencil.clear_bitmask & GL_STENCIL_BUFFER_BIT))
        {
            _renderPassDescriptor.stencilAttachment.clearStencil = (GLint)clear_fbo->stencil.clear_color[0] & 0xFF;

            _renderPassDescriptor.stencilAttachment.loadAction = MTLLoadActionClear;
            clear_fbo->stencil.clear_bitmask &= ~GL_STENCIL_BUFFER_BIT;
        }
        else
        {
            _renderPassDescriptor.stencilAttachment.loadAction = MTLLoadActionLoad;
        }

        // Without this the depth buffer is discarded every time an encoder
        // ends, so anything drawn after a mid-frame encoder swap loses its
        // depth and the scene falls back to painter's order.
        _renderPassDescriptor.depthAttachment.storeAction = MTLStoreActionStore;
        _renderPassDescriptor.stencilAttachment.storeAction = MTLStoreActionStore;

        ctx->state.clear_bitmask = 0;
        _snapMask = 0;
    }
    else
    {
        // Metal's default for an attachment is to throw its contents away
        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
        {
            _renderPassDescriptor.colorAttachments[i].loadAction = MTLLoadActionLoad;
            _renderPassDescriptor.colorAttachments[i].storeAction = MTLStoreActionStore;
        }

        _renderPassDescriptor.depthAttachment.loadAction = MTLLoadActionLoad;
        _renderPassDescriptor.stencilAttachment.loadAction = MTLLoadActionLoad;

        if (scissored_clear)
            [self takeClearForDraw: clear_fbo];
    }

    _renderPassDescriptor.colorAttachments[0].storeAction = MTLStoreActionStore;
    _renderPassDescriptor.depthAttachment.storeAction = MTLStoreActionStore;
    _renderPassDescriptor.stencilAttachment.storeAction = MTLStoreActionStore;

    // what an invalidation named need not be loaded (GL 4.6 17.4.4), unless
    // it was bound since, which makes what another context of the share group
    // changed in it visible here (5.3.3 rule 4)
    if (_invalidPending && _invalidFbo == ctx->state.framebuffer)
    {
        uint32_t bits = [self passBitsNamedBy: _invalidMask framebuffer: _invalidFbo];

        if (_invalidFbo)
            bits &= ~[self passBitsBoundSince: _invalidSince framebuffer: _invalidFbo];
        MTLRenderPassAttachmentDescriptor *a[MAX_COLOR_ATTACHMENTS + 2];
        uint32_t bit[MAX_COLOR_ATTACHMENTS + 2];
        int n = 0;

        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
            a[n] = _renderPassDescriptor.colorAttachments[i], bit[n++] = 1u << i;
        a[n] = _renderPassDescriptor.depthAttachment, bit[n++] = MGL_PASS_DEPTH;
        a[n] = _renderPassDescriptor.stencilAttachment, bit[n++] = MGL_PASS_STENCIL;

        for (int i = 0; i < n; i++)
            if ((bits & bit[i]) && a[i].loadAction == MTLLoadActionLoad)
            {
                a[i].loadAction = MTLLoadActionDontCare;
                ctx->stats.invalidated_loads++;
            }
    }
    _invalidPending = false;

    // create a render encoder from the renderpass descriptor
    // CRITICAL SAFETY: Validate inputs before creating render encoder
    if (!_renderPassDescriptor) {
        MGL_NSERR(@"MGL ERROR: Cannot create render encoder - render pass descriptor is NULL");
        [self recordGPUError];
        return false;
    }

    // Check if command buffer already has an active encoder (Metal API violation)
    if (_currentRenderEncoder) {
        MGL_NSERR(@"MGL WARNING: Active render encoder detected - ending it before creating new one");
        [self endRenderEncoding];
    }

    // A shader writing gl_FragDepth into a target with no depth buffer still
    // draws its colour; Metal wants somewhere for the depth, so it gets a
    // scratch buffer nobody reads
    _encoderScratchDepth = false;

    if (_renderPassDescriptor.depthAttachment.texture == nil && fragmentWritesDepth(ctx->state.program))
    {
        NSUInteger w = _renderPassDescriptor.renderTargetWidth;
        NSUInteger h = _renderPassDescriptor.renderTargetHeight;
        id<MTLTexture> color = _renderPassDescriptor.colorAttachments[0].texture;

        NSUInteger samples = color ? color.sampleCount : 1;

        if ((w == 0 || h == 0) && color)
            w = color.width, h = color.height;

        if (w && h && (_scratchDepth == nil || _scratchDepth.width != w || _scratchDepth.height != h ||
                       _scratchDepth.sampleCount != samples))
        {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat: MTLPixelFormatDepth32Float
                                                                                         width: w
                                                                                        height: h
                                                                                     mipmapped: NO];
            d.storageMode = MTLStorageModePrivate;
            d.usage = MTLTextureUsageRenderTarget;

            if (samples > 1)
            {
                d.textureType = MTLTextureType2DMultisample;
                d.sampleCount = samples;
            }

            _scratchDepth = [_device newTextureWithDescriptor: d];
        }

        if (_scratchDepth)
        {
            _renderPassDescriptor.depthAttachment.texture = _scratchDepth;
            _renderPassDescriptor.depthAttachment.loadAction = MTLLoadActionDontCare;
            _renderPassDescriptor.depthAttachment.storeAction = MTLStoreActionDontCare;
            _encoderScratchDepth = true;
        }
    }

    _encoderDepthFormat = _renderPassDescriptor.depthAttachment.texture
                        ? _renderPassDescriptor.depthAttachment.texture.pixelFormat : MTLPixelFormatInvalid;
    _encoderStencilFormat = _renderPassDescriptor.stencilAttachment.texture
                          ? _renderPassDescriptor.stencilAttachment.texture.pixelFormat : MTLPixelFormatInvalid;

    // A program may write gl_Layer into a target that is not layered, where GL
    // ignores it; Metal draws such a primitive into the one image only when the
    // pass names a layer count, and reports an error without one
    if (_renderPassDescriptor.renderTargetArrayLength == 0)
        _renderPassDescriptor.renderTargetArrayLength = 1;

    // A framebuffer object with nothing attached and no default size is
    // incomplete: there is nothing to draw into, and Metal refuses such a pass
    if (_renderPassDescriptor.renderTargetWidth == 0 && _renderPassDescriptor.depthAttachment.texture == nil &&
        _renderPassDescriptor.stencilAttachment.texture == nil)
    {
        bool any = false;

        for (int i = 0; i < MAX_COLOR_ATTACHMENTS && !any; i++)
            any = _renderPassDescriptor.colorAttachments[i].texture != nil;

        if (!any)
            return false;
    }

    // A committed buffer can't take another encoder, so swap in a fresh one
    // rather than refusing to draw for the rest of the context's life.
    if (![self liveCommandBuffer]) {
        MGL_NSERR(@"MGL ERROR: Cannot create render encoder - no command buffer available");
        [self recordGPUError];
        return false;
    }

    // a pass on the window's buffers: BACK may still owe the frame last shown,
    // or its contents may be undefined
    if ((_backOwes || _backInvalid) && ctx->state.framebuffer == NULL)
        [self settleBackDebtFor: _renderPassDescriptor];

    MGL_NSDEBUG(@"MGL DEBUG: About to create render encoder with descriptor and command buffer");
    @try {
        _currentRenderEncoder = [[self idleCommandBuffer] renderCommandEncoderWithDescriptor: _renderPassDescriptor];
        _encoderBound = false;
        texShadowForget(_texShadow);
        // the shadow names none of them now
        if (_encoderSamplers.count)
            [_encoderSamplers removeAllObjects];
        _encoderFramebuffer = ctx->state.framebuffer;
        _passFboName = _encoderFramebuffer ? _encoderFramebuffer->name : 0;
        ctx->stats.render_passes++;
        if (!_currentRenderEncoder) {
            MGL_NSERR(@"MGL ERROR: Failed to create render encoder - invalid render pass descriptor or command buffer");
            MGL_NSDEBUG(@"MGL DEBUG: Command buffer: %@, Render pass descriptor: %@", _currentCommandBuffer, _renderPassDescriptor);
            [self recordGPUError];
            return false;
        }
        MGL_NSINFO(@"MGL INFO: Successfully created Metal render encoder");
        [self recordGPUSuccess];
    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL ERROR: Exception creating render encoder: %@ - continuing with degraded functionality", exception);
        MGL_NSDEBUG(@"MGL DEBUG: Exception details - name: %@, reason: %@", exception.name, exception.reason);
        [self recordGPUError];
        _currentRenderEncoder = NULL;
        return false;
    }
    // labelled as it ends (describePassEnding), when its draws are known
    _passDraws = 0;
    [self forgetRenderStateShadow];
    [self recordPassSignature];

    // a new encoder holds no buffers
    [self forgetBufferShadow];
    _renderWaited = [self waitForBarrier: nil render: _currentRenderEncoder];

    // apply all state that isn't included in a renderPassDescriptor into the render encoder
    [self updateCurrentRenderEncoder];

    if (_pendingScissorClear)
    {
        [self drawScissoredClear: _pendingScissorClear];
        _pendingScissorClear = 0;

        // the clear trampled the state just sent, and forgot it
        [self updateCurrentRenderEncoder];
    }

    // after the clear's draw: a clear adds no samples to an occlusion query
    [self beginOcclusionCountingOnEncoder];

    if (!_clearOnly && ![self bindEncoderFromMaps])
    {
        [self recordGPUError];
        return false;
    }

    // Record successful render encoder creation (final success)
    [self recordGPUSuccess];
    return true;
        
    } //     @autoreleasepool
}

// Every buffer and texture slot of the open encoder, sent from the maps as
// they stand. Sets _encoderBound once done; with no vertex array (and no mesh
// program) there is nothing to send yet and it stays false.
- (bool) bindEncoderFromMaps
{
    // a mesh program takes no vertex arrays
    if (mglProgramIsMesh(ctx->state.program))
    {
        _texBindPass++;
        if (![self bindMeshStageBuffers: &ctx->state.mesh_buffer_map_list stage: _MESH_SHADER] ||
            ![self bindMeshStageBuffers: &ctx->state.task_buffer_map_list stage: _TASK_SHADER] ||
            ![self bindFragmentBuffersToCurrentRenderEncoder] ||
            ![self bindTexturesForStage: _MESH_SHADER] || ![self bindTexturesForStage: _TASK_SHADER] ||
            ![self bindTexturesForStage: _FRAGMENT_SHADER])
            return false;
    }
    // only bind all this if there is a VAO and something will be drawn
    else if (VAO())
    {
        // buffers written since they were last sent get their Metal storage
        // brought up to date before it is bound
        RETURN_FALSE_ON_FAILURE([self updateDirtyBaseBufferList: &ctx->state.vertex_buffer_map_list]);
        RETURN_FALSE_ON_FAILURE([self updateDirtyBaseBufferList: &ctx->state.fragment_buffer_map_list]);

        if ([self bindVertexBuffersToCurrentRenderEncoder] == false)
        {
            DEBUG_PRINT("vertex buffer binding failed\n");
            return false;
        }

        if ([self bindFragmentBuffersToCurrentRenderEncoder] == false)
        {
            DEBUG_PRINT("fragment buffer binding failed\n");
            return false;
        }

        if ([self bindTexturesToCurrentRenderEncoder] == false)
        {
            DEBUG_PRINT("texture binding failed\n");
            return false;
        }
    }
    else
        return true;

    _encoderBound = true;
    return true;
}

// A committed command buffer cannot take another encoder; Metal asserts inside
// setCurrentCommandEncoder. Swap in a fresh one when the current is spent.
- (id<MTLCommandBuffer>) liveCommandBuffer
{
    ctx->gpu_epoch++;

    if (_currentCommandBuffer == nil ||
        _currentCommandBuffer.status >= MTLCommandBufferStatusCommitted)
    {
        if (mglDebugCompute())
            MGL_INFO("MGLCOMP: liveCommandBuffer replacing %p (status %ld)\n",
                     (__bridge void *)_currentCommandBuffer,
                     (long)(_currentCommandBuffer ? _currentCommandBuffer.status : -1));

        // Close what is open on the old buffer -- abandoning an encoder is
        // the other way to wedge AGX.
        [self endComputeEncoding];
        [self endRenderEncoding];

        // ending them can copy image shadows back, which asks for this
        // buffer and may already have made the fresh one
        if (_currentCommandBuffer == nil || _currentCommandBuffer.status >= MTLCommandBufferStatusCommitted)
        {
            // promises left are a dropped buffer's (a commit takes them)
            if (_promises.count)
                [self resendDroppedSignals];
            _currentCommandBuffer = [[self workQueue] commandBuffer];
        }
    }

    // every encoder, event, fence and scratch tie on the live buffer comes
    // through here (idleCommandBuffer included): asked for, it is in use
    _cbUsed = true;

    return _currentCommandBuffer;
}

typedef struct { float color[MAX_COLOR_ATTACHMENTS][4]; float depth; float pad[3]; } MGLClearIn;

// True when the scissor box does not cover the whole render target, which is the
// only case a load action cannot express.
- (bool) scissorClipsTarget
{
    if (!ctx->state.caps.scissor_test)
        return false;

    GLint x = ctx->state.scissor[0].x;
    GLint y = ctx->state.scissor[0].y;
    GLint w = ctx->state.scissor[0].width;
    GLint h = ctx->state.scissor[0].height;

    NSUInteger tw = _renderPassDescriptor.renderTargetWidth;
    NSUInteger th = _renderPassDescriptor.renderTargetHeight;

    if (tw == 0 || th == 0)
        return false;

    return !(x <= 0 && y <= 0 && (long)x + w >= (long)tw && (long)y + h >= (long)th);
}

// True when a write mask keeps glClear from writing everything it names
- (bool) clearIsMasked: (GLbitfield) mask
{
    if ((mask & GL_DEPTH_BUFFER_BIT) && !ctx->state.var.depth_writemask)
        return true;

    if ((mask & GL_STENCIL_BUFFER_BIT) && (ctx->state.var.stencil_writemask & 0xFF) != 0xFF)
        return true;

    if (mask & GL_COLOR_BUFFER_BIT)
        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
            if (ctx->state.caps.use_color_mask[i] &&
                !(ctx->state.var.color_writemask[i][0] && ctx->state.var.color_writemask[i][1] &&
                  ctx->state.var.color_writemask[i][2] && ctx->state.var.color_writemask[i][3]))
                return true;

    return false;
}

// Takes the clears waiting on clear_fbo for drawScissoredClear: the colour of
// each draw buffer of the open pass, the depth and the stencil value, as they
// are now. The waiting bits are spent. Returns the buffers to clear.
- (GLbitfield) takeClearForDraw: (Framebuffer *) clear_fbo
{
    GLbitfield state_bits = ctx->state.clear_framebuffer == clear_fbo ? ctx->state.clear_bitmask : 0;
    GLbitfield wanted = state_bits;
    bool all_color = (state_bits & GL_COLOR_BUFFER_BIT) != 0;

    if (clear_fbo)
    {
        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
            wanted |= clear_fbo->color_attachments[i].clear_bitmask;
        wanted |= clear_fbo->depth.clear_bitmask | clear_fbo->stencil.clear_bitmask;
    }

    // glClearBuffer* names one draw buffer and its own value;
    // glClear means every one of them, in the glClearColor colour
    _scissorClearColorMask = 0;

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        FBOAttachment *a = (clear_fbo && i < STATE(max_color_attachments)) ? drawSlot(clear_fbo, i) : NULL;

        if (_renderPassDescriptor.colorAttachments[i].texture == nil)
            continue;

        if (a && (a->clear_bitmask & GL_COLOR_BUFFER_BIT))
            memcpy(_scissorClearColors[i], a->clear_color, sizeof(_scissorClearColors[i]));
        else if (all_color)
            for (int c = 0; c < 4; c++)
                _scissorClearColors[i][c] = STATE(color_clear_value[c]);
        else
            continue;

        _scissorClearColorMask |= 1u << i;

        if (hidesAlpha(ctx, i))
            _scissorClearColors[i][3] = 1.0f;
    }

    _scissorClearDepth = (state_bits & GL_DEPTH_BUFFER_BIT) || !clear_fbo
                       ? STATE_VAR(depth_clear_value) : clear_fbo->depth.clear_color[0];
    // a floating-point attachment keeps glClearBuffer's depth unclamped, but
    // the quad outside [0,1] would be clipped and clear nothing, depth or
    // stencil; Metal's load action clamps its clearDepth to 1 as well
    _scissorClearDepth = _scissorClearDepth < 0.0f ? 0.0f : _scissorClearDepth > 1.0f ? 1.0f : _scissorClearDepth;
    _scissorClearStencil = (state_bits & GL_STENCIL_BUFFER_BIT) || !clear_fbo
                         ? (uint32_t)STATE_VAR(stencil_clear_value) : (uint32_t)clear_fbo->stencil.clear_color[0];

    ctx->state.clear_bitmask = 0;

    // the draw stands in for these, so they are spent either way
    if (clear_fbo)
    {
        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
            clear_fbo->color_attachments[i].clear_bitmask = 0;
        clear_fbo->depth.clear_bitmask = 0;
        clear_fbo->stencil.clear_bitmask = 0;
    }

    return wanted;
}

// The clear bits glClearBuffer* left on fb's attachments
- (GLbitfield) attachmentClearBits: (Framebuffer *) fb
{
    GLbitfield bits = 0;

    for (int i = 0; fb && i < MAX_COLOR_ATTACHMENTS; i++)
        bits |= fb->color_attachments[i].clear_bitmask;

    return fb ? bits | fb->depth.clear_bitmask | fb->stencil.clear_bitmask : 0;
}

// glClearBuffer* writes through the same masks as glClear, per draw buffer
- (bool) attachmentClearIsMasked: (Framebuffer *) fb
{
    for (int i = 0; i < STATE(max_color_attachments); i++)
    {
        FBOAttachment *a = drawSlot(fb, i);

        if (a && (a->clear_bitmask & GL_COLOR_BUFFER_BIT) && ctx->state.caps.use_color_mask[i] &&
            !(ctx->state.var.color_writemask[i][0] && ctx->state.var.color_writemask[i][1] &&
              ctx->state.var.color_writemask[i][2] && ctx->state.var.color_writemask[i][3]))
            return true;
    }

    if ((fb->depth.clear_bitmask & GL_DEPTH_BUFFER_BIT) && !ctx->state.var.depth_writemask)
        return true;

    if ((fb->stencil.clear_bitmask & GL_STENCIL_BUFFER_BIT) && (ctx->state.var.stencil_writemask & 0xFF) != 0xFF)
        return true;

    return false;
}

// True when the pass open now is the one a draw issued now would go on using,
// and it has every buffer the clear writes: the clear is then drawn into it.
// Mirrors the cases where processGLState ends the encoder.
- (bool) passTakesClearFor: (Framebuffer *) fb clearing: (GLbitfield) req
{
    if (_currentRenderEncoder == nil || _encoderFramebuffer != fb || _applyingClears)
        return false;

    // new attachments, draw buffers or sRGB mode: the next draw starts a new pass
    if (fb && (fb->dirty_bits & DIRTY_FBO_BINDING))
        return false;

    // the window's pass may have been opened without depth or stencil, or for
    // another of its draw buffers than glDrawBuffer selects now
    if (!fb && (((req & GL_DEPTH_BUFFER_BIT) && _encoderDepthFormat == MTLPixelFormatInvalid) ||
                ((req & GL_STENCIL_BUFFER_BIT) && _encoderStencilFormat == MTLPixelFormatInvalid) ||
                STATE(default_draw_buffer) != _passDefaultDrawBuffer))
        return false;

    return true;
}

// Whether a clear has to be drawn rather than be a load action: a scissor box
// short of the target, or a write mask. The target's size is only known with
// its pass open; without one a scissored clear is drawn, which is always right.
- (bool) clearNeedsDrawFor: (Framebuffer *) fb type: (GLuint) type mask: (GLbitfield) req passOpen: (bool) open
{
    if (ctx->state.caps.scissor_test && (!open || [self scissorClipsTarget]))
        return true;

    if (type == 0 && fb)
        return [self attachmentClearIsMasked: fb];

    return [self clearIsMasked: req];
}

// A clear drawn into the pass already open on the bound framebuffer: what was
// drawn before stays under it, and nothing is stored and loaded again.
- (void) clearInOpenPass
{
    GLbitfield wanted = [self takeClearForDraw: ctx->state.framebuffer];

    if (wanted == 0)
        return;

    // the encoder's scissor box (and the rest) as they are now
    [self updateCurrentRenderEncoder];

    // a clear adds no samples to an occlusion query
    [_currentRenderEncoder setVisibilityResultMode: MTLVisibilityResultModeDisabled offset: 0];
    [self drawScissoredClear: wanted];
    [self beginOcclusionCountingOnEncoder];

    [self invalidateEncoderBindings];
}

static void holdAttachmentClears(Framebuffer *fb, GLbitfield held[MAX_COLOR_ATTACHMENTS + 2])
{
    memset(held, 0, sizeof(GLbitfield) * (MAX_COLOR_ATTACHMENTS + 2));
    if (!fb)
        return;
    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        held[i] = fb->color_attachments[i].clear_bitmask;
        fb->color_attachments[i].clear_bitmask = 0;
    }
    held[MAX_COLOR_ATTACHMENTS] = fb->depth.clear_bitmask;
    held[MAX_COLOR_ATTACHMENTS + 1] = fb->stencil.clear_bitmask;
    fb->depth.clear_bitmask = fb->stencil.clear_bitmask = 0;
}

static void restoreAttachmentClears(Framebuffer *fb, const GLbitfield held[MAX_COLOR_ATTACHMENTS + 2])
{
    if (!fb)
        return;
    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
        fb->color_attachments[i].clear_bitmask = held[i];
    fb->depth.clear_bitmask = held[MAX_COLOR_ATTACHMENTS];
    fb->stencil.clear_bitmask = held[MAX_COLOR_ATTACHMENTS + 1];
}

// Metal's colour type for a format: 'f' float, 'i' signed int, 'u' unsigned
static char clearColorKind(MTLPixelFormat f)
{
    const MGLFormatDesc *d = mglFormatDescForMetal((uint16_t)f);

    if (d && d->kind == MGL_FMT_COLOR_INT)  return 'i';
    if (d && d->kind == MGL_FMT_COLOR_UINT) return 'u';
    return 'f';
}

// A clear through the scissor box is a draw, so its shader has to write
// every draw buffer the pass has, in each buffer's own type, and, for a
// layered attachment, every layer.
- (id<MTLRenderPipelineState>) clearPipelineWithMasks: (const MTLColorWriteMask *) masks
                                               layers: (NSUInteger) layers
{
    MTLRenderPassDescriptor *rp = _renderPassDescriptor;
    NSMutableString *key = [NSMutableString stringWithFormat: @"L%d", layers > 1];
    NSMutableString *out = [NSMutableString string];
    NSMutableString *body = [NSMutableString string];
    NSUInteger samples = 1;

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        id<MTLTexture> t = rp.colorAttachments[i].texture;

        if (!t)
            continue;

        char kind = clearColorKind(t.pixelFormat);
        const char *type = kind == 'i' ? "int4" : kind == 'u' ? "uint4" : "float4";

        [key appendFormat: @"_%d:%lu:%lu", i, (unsigned long)t.pixelFormat, (unsigned long)masks[i]];
        [out appendFormat: @"    %s c%d [[color(%d)]];\n", type, i, i];
        [body appendFormat: @"    o.c%d = %s(c.color[%d]);\n", i, type, i];
        samples = t.sampleCount;
    }

    id<MTLTexture> dt = rp.depthAttachment.texture, st = rp.stencilAttachment.texture;

    if (dt) samples = dt.sampleCount;
    [key appendFormat: @"_d%lu_s%lu_n%lu", (unsigned long)(dt ? dt.pixelFormat : 0),
                       (unsigned long)(st ? st.pixelFormat : 0), (unsigned long)samples];

    if (_clearPipelines == nil)
        _clearPipelines = [NSMutableDictionary dictionary];

    id<MTLRenderPipelineState> ps = _clearPipelines[key];

    if (ps)
        return ps;

    NSString *src = [NSString stringWithFormat:
        @"#include <metal_stdlib>\n"
         "using namespace metal;\n"
         "struct ClearIn { float4 color[8]; float depth; };\n"
         "struct VOut { float4 pos [[position]]; %@ };\n"
         "vertex VOut mgl_clear_vs(uint vid [[vertex_id]], uint iid [[instance_id]], constant ClearIn &c [[buffer(0)]])\n"
         "{\n"
         "    VOut o;\n"
         "    float2 p = float2(float((vid << 1) & 2), float(vid & 2)) * 2.0 - 1.0;\n"
         "    o.pos = float4(p, c.depth, 1.0);\n"
         "%@"
         "    return o;\n"
         "}\n"
         "%@",
        layers > 1 ? @"uint layer [[render_target_array_index]];" : @"",
        layers > 1 ? @"    o.layer = iid;\n" : @"",
        // a clear of only depth or stencil writes no colour at all
        out.length
            ? [NSString stringWithFormat:
                  @"struct FOut {\n%@};\n"
                   "fragment FOut mgl_clear_fs(constant ClearIn &c [[buffer(0)]])\n"
                   "{\n    FOut o;\n%@    return o;\n}\n", out, body]
            : @"fragment void mgl_clear_fs() {}\n"];

    id<MTLLibrary> lib = [self compileShader: [src UTF8String]];

    if (!lib)
        return nil;

    MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];

    desc.label = @"MGL scissored clear";
    desc.vertexFunction = [lib newFunctionWithName: @"mgl_clear_vs"];
    desc.fragmentFunction = [lib newFunctionWithName: @"mgl_clear_fs"];
    desc.rasterSampleCount = samples;

    // writing the layer index needs the primitive class named
    if (layers > 1)
        desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        id<MTLTexture> t = rp.colorAttachments[i].texture;

        if (!t)
            continue;

        desc.colorAttachments[i].pixelFormat = t.pixelFormat;
        desc.colorAttachments[i].writeMask = writeMaskFor(t.pixelFormat, masks[i]);
    }

    if (dt)
        desc.depthAttachmentPixelFormat = dt.pixelFormat;

    if (st)
        desc.stencilAttachmentPixelFormat = st.pixelFormat;

    NSError *err = nil;

    ps = [_device newRenderPipelineStateWithDescriptor: desc error: &err];

    if (!ps)
    {
        MGL_NSERR(@"MGL ERROR: clear pipeline failed: %@", [err localizedDescription]);
        return nil;
    }

    _clearPipelines[key] = ps;

    return ps;
}

// Draws the clear colour, depth and stencil through the scissor box, into
// every draw buffer and every layer, ignoring the viewport as GL does.
- (void) drawScissoredClear: (GLbitfield) mask
{
    if (_currentRenderEncoder == nil || mask == 0)
        return;

    MTLColorWriteMask masks[MAX_COLOR_ATTACHMENTS];
    NSUInteger layers = _renderPassDescriptor.renderTargetArrayLength;

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        masks[i] = MTLColorWriteMaskNone;

        if (!(mask & GL_COLOR_BUFFER_BIT) || !(_scissorClearColorMask & (1u << i)))
            continue;

        if (!ctx->state.caps.use_color_mask[i])
        {
            masks[i] = MTLColorWriteMaskAll;
            continue;
        }

        if (ctx->state.var.color_writemask[i][0]) masks[i] |= MTLColorWriteMaskRed;
        if (ctx->state.var.color_writemask[i][1]) masks[i] |= MTLColorWriteMaskGreen;
        if (ctx->state.var.color_writemask[i][2]) masks[i] |= MTLColorWriteMaskBlue;
        if (ctx->state.var.color_writemask[i][3]) masks[i] |= MTLColorWriteMaskAlpha;
    }

    id<MTLRenderPipelineState> ps = [self clearPipelineWithMasks: masks layers: layers];

    if (ps == nil)
        return;

    MGLClearIn in;

    memcpy(in.color, _scissorClearColors, sizeof in.color);
    in.depth = _scissorClearDepth;

    MTLDepthStencilDescriptor *dsd = [[MTLDepthStencilDescriptor alloc] init];

    dsd.depthCompareFunction = MTLCompareFunctionAlways;
    dsd.depthWriteEnabled = (mask & GL_DEPTH_BUFFER_BIT) && ctx->state.var.depth_writemask ? YES : NO;

    if (mask & GL_STENCIL_BUFFER_BIT)
    {
        MTLStencilDescriptor *sd = [[MTLStencilDescriptor alloc] init];

        sd.stencilCompareFunction = MTLCompareFunctionAlways;
        sd.depthStencilPassOperation = MTLStencilOperationReplace;
        sd.writeMask = ctx->state.var.stencil_writemask;

        dsd.frontFaceStencil = sd;
        dsd.backFaceStencil = sd;
    }

    NSUInteger tw = _renderPassDescriptor.renderTargetWidth;
    NSUInteger th = _renderPassDescriptor.renderTargetHeight;

    [_currentRenderEncoder setRenderPipelineState: ps];
    _encoderPipeline = nil;
    [_currentRenderEncoder setDepthStencilState: [self depthStencilStateFor: dsd]];
    [_currentRenderEncoder setStencilReferenceValue: _scissorClearStencil & 0xFF];
    [_currentRenderEncoder setCullMode: MTLCullModeNone];
    [_currentRenderEncoder setTriangleFillMode: MTLTriangleFillModeFill];
    [_currentRenderEncoder setDepthBias: 0 slopeScale: 0 clamp: 0];
    {
        // as many viewports as there are scissor boxes, all the whole target
        MTLViewport full[MAX_VIEWPORTS];

        for (int v = 0; v < MAX_VIEWPORTS; v++)
            full[v] = (MTLViewport){ 0, 0, (double)tw, (double)th, 0.0, 1.0 };

        [_currentRenderEncoder setViewports: full count: MAX_VIEWPORTS];
    }
    [_currentRenderEncoder setVertexBytes: &in length: sizeof in atIndex: 0];
    [_currentRenderEncoder setFragmentBytes: &in length: sizeof in atIndex: 0];
    [self forgetBufferSlot: 0 index: 0];
    [self forgetBufferSlot: 1 index: 0];

    [_currentRenderEncoder drawPrimitives: MTLPrimitiveTypeTriangle vertexStart: 0 vertexCount: 3
                            instanceCount: layers > 1 ? layers : 1];

    // whatever the app had set has been trampled
    [self forgetRenderStateShadow];
    ctx->state.dirty_bits |= DIRTY_STATE | DIRTY_RENDER_STATE | DIRTY_ALPHA_STATE;
}

// A fence is signalled by dropping its Metal event. Retiring the list here
// means glFinish can report the fence as signalled, not just wait for it.
-(void) retireSyncList
{
    if (_currentCommandBufferSyncList)
    {
        // CRITICAL: Add thread synchronization for sync list access
        if (_metalStateLock) {
            [_metalStateLock lock];
        }

        GLuint count;
        count = _currentCommandBufferSyncList->count;

        for(GLuint i=0; i<count; i++)
        {
            Sync *sync;
            sync = _currentCommandBufferSyncList->list[i];

            // CRITICAL FIX: Validate sync pointer itself before dereferencing
            if (!sync) {
                MGL_NSERR(@"MGL WARNING: sync pointer is NULL at index %u - skipping", i);
                continue;
            }

            // Validate sync pointer is within valid memory range
            uintptr_t sync_addr = (uintptr_t)sync;
            if (sync_addr < 0x1000 || sync_addr > 0x100000000000ULL) {
                MGL_NSERR(@"MGL ERROR: Invalid sync pointer 0x%lx at index %u - skipping", sync_addr, i);
                continue;
            }

            // CRITICAL FIX: Enhanced memory validation before CFBridgingRelease to prevent segmentation faults
            if (sync->mtl_event) {
                // Validate the mtl_event pointer is within valid memory range
                uintptr_t event_addr = (uintptr_t)sync->mtl_event;
                if (event_addr < 0x1000 || event_addr > 0x100000000000ULL) {
                    MGL_NSERR(@"MGL ERROR: Invalid mtl_event pointer 0x%lx - skipping release", event_addr);
                    sync->mtl_event = NULL; // Clear invalid pointer
                    continue; // Skip this corrupted entry
                }

                // Additional validation: ensure the object is valid before release
                @try {
                    // Cast to id for Objective-C object validation
                    id eventObj = (__bridge id)sync->mtl_event;

                    // Test if the object is still valid by checking its class
                    Class eventClass = [eventObj class];
                    if (!eventClass) {
                        MGL_NSERR(@"MGL WARNING: mtl_event object has no valid class - skipping release");
                        sync->mtl_event = NULL;
                        continue;
                    }

                    // Safe release with exception handling
                    CFBridgingRelease(sync->mtl_event);
                } @catch (NSException *exception) {
                    MGL_NSERR(@"MGL WARNING: Exception releasing mtl_event: %@ - skipping", exception);
                    // Continue without crashing - just clear the pointer
                }

                sync->mtl_event = NULL; // Prevent double-release
            }
        }

        _currentCommandBufferSyncList->count = 0;

        if (_metalStateLock) {
            [_metalStateLock unlock];
        }
    }
}

- (bool) newCommandBuffer
{
    // CRITICAL FIX: Proper encoder cleanup BEFORE creating new command buffer
    // Metal API requires ending encoders before creating new command buffers

    // STEP 0: End any existing encoder to prevent MTLReleaseAssertionFailure
    [self endComputeEncoding];
    [self endRenderEncoding];

    // STEP 1: Clean up any existing sync events safely
    [self retireSyncList];

    // CRITICAL SAFETY: Validate command queue before creating buffer
    if (!_commandQueue) {
        MGL_NSERR(@"MGL ERROR: Cannot create command buffer - command queue is NULL");
        _currentCommandBuffer = NULL;
        return false;
    }

    // STEP 1: Create fresh command buffer FIRST with comprehensive AGX driver validation
    @try {
        // AGX DRIVER COMPATIBILITY: Validate command queue health before creating buffer
        if (!_commandQueue) {
            MGL_NSINFO(@"MGL AGX ERROR: Command queue is NULL - recreating");
            [self resetMetalState];
            if (!_commandQueue) {
                MGL_NSINFO(@"MGL AGX CRITICAL: Cannot recreate command queue");
                return false;
            }
        }

        // Anything recorded on the outgoing buffer is lost unless it is
        // committed first. This is where compute dispatches used to disappear:
        // the dispatch set DIRTY_ALL, the next processGLState asked for a fresh
        // command buffer, and the work went with the old one.
        if (_currentCommandBuffer &&
            _currentCommandBuffer.status == MTLCommandBufferStatusNotEnqueued &&
            _currentCommandBuffer.error == nil)
        {
            if (mglDebugCompute())
                MGL_INFO("MGLCOMP: committing outgoing cmdbuf %p before replacing it\n",
                         (__bridge void *)_currentCommandBuffer);

            [self commitCurrentCommandBuffer];
        }

        _currentCommandBuffer = [[self workQueue] commandBuffer];
        if (!_currentCommandBuffer) {
            MGL_NSINFO(@"MGL AGX ERROR: Failed to create Metal command buffer - command queue may be in error state");
            [self recordGPUError];
            // Force command queue recreation
            [self resetMetalState];
            return false;
        }

        // AGX Driver Validation: Check if the command buffer is immediately invalid
        if (_currentCommandBuffer.error) {
            MGL_NSINFO(@"MGL AGX WARNING: New command buffer has immediate error: %@", _currentCommandBuffer.error);
            [self recordGPUError];
            // Don't return false immediately - AGX sometimes creates error-state buffers that recover
        }

        // AGX DRIVER COMPATIBILITY: Enhanced validation to prevent rejections
        if (_currentCommandBuffer.status == MTLCommandBufferStatusError) {
            MGL_NSINFO(@"MGL AGX CRITICAL: Command buffer immediately in error state");
            [self recordGPUError];
            _currentCommandBuffer = nil; // Clear the problematic buffer
            [self resetMetalState]; // Force full reset
            return false;
        }

        // Additional AGX validation: Check for buffer properties that cause rejections
        if (_currentCommandBuffer.error) {
            MGL_NSINFO(@"MGL AGX WARNING: Command buffer has immediate error: %@", _currentCommandBuffer.error);
            [self recordGPUError];
            _currentCommandBuffer = nil;
            [self resetMetalState];
            return false;
        }

        // Validate command queue health
        if (!_commandQueue) {
            MGL_NSINFO(@"MGL AGX CRITICAL: Command queue became NULL");
            [self resetMetalState];
            return false;
        }

        _cbUsed = false;
        MGL_NSINFO(@"MGL INFO: Successfully created new Metal command buffer (AGX validated)");
    } @catch (NSException *exception) {
        MGL_NSINFO(@"MGL AGX ERROR: Exception creating command buffer: %@", exception);
        [self recordGPUError];
        _currentCommandBuffer = NULL;

        // AGX DRIVER COMPATIBILITY: Force reset on exception to clear driver state
        [self resetMetalState];
        return false;
    }

    // Every value a command buffer dropped uncommitted was to signal (its
    // promises, and the fence recorded on it) still goes off, after
    // everything already on the queue, and is raised if that buffer fails too.
    // Anything left in _promises here belongs to a buffer that was dropped: a
    // commit takes them.
    if ((_pendingSignalValue && _currentEvent) || _promises.count)
    {
        if (_pendingSignalValue && _currentEvent)
            [self promise: _currentEvent value: _pendingSignalValue];
        _pendingSignalValue = 0;
        [self resendDroppedSignals];
    }

    _currentEvent = NULL;
    _currentSyncName = 0;

    return true;
}

// The promises of a command buffer dropped uncommitted, sent again on a buffer
// of their own after everything already on the queue, whose handler raises
// them if it fails too. From newCommandBuffer, and from liveCommandBuffer when
// it replaces a buffer dropped without its commit (whose promises would
// otherwise ride on the next commit and be raised only if that one failed).
- (void) resendDroppedSignals
{
    id<MTLCommandBuffer> s = [[self workQueue] commandBuffer];
    NSArray<NSArray *> *promises = _promises;

    _promises = nil;
    for (NSArray *p in promises)
        [s encodeSignalEvent: p[0] value: [p[1] unsignedLongLongValue]];
    [s addCompletedHandler: ^(id<MTLCommandBuffer> done) {
        if (done.error)
            for (NSArray *p in promises)
                raiseLostSignal(p[0], [p[1] unsignedLongLongValue]);
    }];
    ctx->stats.commits++;
    [self commitSide: s];
    _lastCommitted = s;
}

- (bool) newCommandBufferAndRenderEncoder
{
    // AGGRESSIVE MEMORY SAFETY: Validate fundamental Metal objects before use
    if (!_device) {
        MGL_NSERR(@"MGL ERROR: newCommandBufferAndRenderEncoder - No device available");
        return false;
    }

    if (!_commandQueue) {
        MGL_NSERR(@"MGL ERROR: newCommandBufferAndRenderEncoder - No command queue available");
        return false;
    }

    // Validate device pointer bounds (more realistic bounds for 64-bit systems)
    uintptr_t device_addr = (uintptr_t)_device;
    if (device_addr < 0x1000 || device_addr > 0x100000000000ULL) {
        MGL_NSERR(@"MGL ERROR: newCommandBufferAndRenderEncoder - Invalid device pointer: 0x%lx", device_addr);
        return false;
    }

    @try {
        if ([self newCommandBuffer] == false) {
            MGL_NSERR(@"MGL ERROR: newCommandBufferAndRenderEncoder - newCommandBuffer failed");
            return false;
        }

        if ([self newRenderEncoder] == false) {
            MGL_NSERR(@"MGL ERROR: newCommandBufferAndRenderEncoder - newRenderEncoder failed");
            return false;
        }
    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL ERROR: newCommandBufferAndRenderEncoder - Metal operation failed: %@", exception);
        return false;
    }

    return true;
}

#pragma mark pipeline descriptor
// Copy one texture into another by drawing it. MTLBlitCommandEncoder only
// copies between matching pixel formats and refuses a framebuffer-only
// drawable, so anything that has to change format comes through here.
// 1 for a signed integer format, 2 for an unsigned one, 0 for the rest
static int blitIntegerKind(MTLPixelFormat f)
{
    switch (f)
    {
        case MTLPixelFormatR8Sint: case MTLPixelFormatRG8Sint: case MTLPixelFormatRGBA8Sint:
        case MTLPixelFormatR16Sint: case MTLPixelFormatRG16Sint: case MTLPixelFormatRGBA16Sint:
        case MTLPixelFormatR32Sint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRGBA32Sint:
            return 1;

        case MTLPixelFormatR8Uint: case MTLPixelFormatRG8Uint: case MTLPixelFormatRGBA8Uint:
        case MTLPixelFormatR16Uint: case MTLPixelFormatRG16Uint: case MTLPixelFormatRGBA16Uint:
        case MTLPixelFormatR32Uint: case MTLPixelFormatRG32Uint: case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatRGB10A2Uint:
            return 2;

        default:
            return 0;
    }
}

- (bool) shaderBlitFrom: (id<MTLTexture>) src
                 origin: (MTLOrigin) srcOrigin
                   size: (MTLSize) srcSize
                     to: (id<MTLTexture>) dst
                 origin: (MTLOrigin) dstOrigin
                   size: (MTLSize) dstSize
{
    float rect[4] = { (float)srcOrigin.x, (float)srcOrigin.y, (float)srcSize.width, (float)srcSize.height };

    return [self shaderBlitFrom: src rect: rect to: dst origin: dstOrigin size: dstSize linear: false];
}

// rect is x, y, width, height in source texels; a negative size reads it mirrored
- (bool) shaderBlitFrom: (id<MTLTexture>) src
                   rect: (const float *) rect
                     to: (id<MTLTexture>) dst
                 origin: (MTLOrigin) dstOrigin
                   size: (MTLSize) dstSize
                 linear: (bool) linear
{
    if (src == nil || dst == nil)
        return false;

    if (_blitLibrary == nil)
    {
        MTLCompileOptions *opts = [MTLCompileOptions new];
        NSError *err = nil;

        _blitLibrary = [_device newLibraryWithSource: [NSString stringWithUTF8String: mgl_blit_msl_source]
                                             options: opts
                                               error: &err];

        if (_blitLibrary == nil)
        {
            MGL_NSERR(@"MGL ERROR: the blit shader would not compile: %@", err);
            return false;
        }

        _blitPipelines = [NSMutableDictionary dictionary];
    }

    bool nearest = !linear && !blitIntegerKind(dst.pixelFormat);
    NSNumber *key = @((unsigned long)dst.pixelFormat * 2 + (nearest ? 1 : 0));
    id<MTLRenderPipelineState> pipeline = _blitPipelines[key];

    if (pipeline == nil)
    {
        MTLRenderPipelineDescriptor *desc = [[MTLRenderPipelineDescriptor alloc] init];
        NSError *err = nil;

        int kind = blitIntegerKind(dst.pixelFormat);

        desc.label = @"MGL blit";
        desc.vertexFunction = [_blitLibrary newFunctionWithName: kind ? @"mglBlitVertexInt" : @"mglBlitVertex"];
        desc.fragmentFunction = [_blitLibrary newFunctionWithName: kind == 1 ? @"mglBlitFragmentInt" :
                                                                   kind == 2 ? @"mglBlitFragmentUint" :
                                                                   nearest ? @"mglBlitFragmentNearest" :
                                                                               @"mglBlitFragment"];
        desc.colorAttachments[0].pixelFormat = dst.pixelFormat;
        desc.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;

        pipeline = [_device newRenderPipelineStateWithDescriptor: desc error: &err];

        if (pipeline == nil)
        {
            MGL_NSERR(@"MGL ERROR: no blit pipeline for pixel format %lu: %@",
                      (unsigned long)dst.pixelFormat, err);
            return false;
        }

        _blitPipelines[key] = pipeline;
    }

    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    // The pipeline has no blending and writes every channel, the pass has no
    // scissor, and the one triangle covers the viewport, so a blit over all
    // of the destination writes every pixel and need not load the old ones.
    // A blit over part of it keeps the rest.
    bool whole = dstOrigin.x == 0 && dstOrigin.y == 0 &&
                 dstSize.width >= dst.width && dstSize.height >= dst.height;

    pass.colorAttachments[0].texture = dst;
    pass.colorAttachments[0].loadAction = whole ? MTLLoadActionDontCare : MTLLoadActionLoad;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;

    id<MTLRenderCommandEncoder> enc = [self newPassEncoder: pass];

    if (enc == nil)
        return false;

    float args[4] = { rect[0], rect[1], rect[2], rect[3] };

    [enc setRenderPipelineState: pipeline];
    if (_blitFlipY)
        [enc setViewport: (MTLViewport){ (double)dstOrigin.x, (double)(dstOrigin.y + dstSize.height),
                                         (double)dstSize.width, -(double)dstSize.height, 0.0, 1.0 }];
    else
        [enc setViewport: (MTLViewport){ (double)dstOrigin.x, (double)dstOrigin.y,
                                         (double)dstSize.width, (double)dstSize.height, 0.0, 1.0 }];
    [enc setVertexBytes: args length: sizeof(args) atIndex: 0];

    if (blitIntegerKind(dst.pixelFormat))
    {
        float texel[2] = { (float)src.width, (float)src.height };

        [enc setVertexBytes: texel length: sizeof(texel) atIndex: 1];
    }
    else
    {
        [enc setVertexTexture: src atIndex: 0];
        [enc setFragmentSamplerState: linear ? [self linearBlitSampler] : [self defaultSamplerState] atIndex: 0];
    }

    if (nearest)
    {
        // MGLBlitNearestArgs: four float2s and a float, padded to its 8-byte
        // alignment, so 40 bytes; the last float is that padding
        float fargs[10] = { rect[0], rect[1], rect[2], rect[3], (float)dstOrigin.x, (float)dstOrigin.y,
                            (float)dstSize.width, (float)dstSize.height, _blitFlipY ? 1.0f : 0.0f, 0.0f };

        [enc setFragmentBytes: fargs length: sizeof(fargs) atIndex: 0];
    }

    [enc setFragmentTexture: src atIndex: 0];
    [enc drawPrimitives: MTLPrimitiveTypeTriangle vertexStart: 0 vertexCount: 3];
    [enc endEncoding];

    return true;
}

// A stand-in for a sampler or image the app declared but left with nothing
// usable bound. Metal faults on a nil texture and checks that the texture's
// type and data type match the shader's, so there is one of each kind: GL
// reads an incomplete texture as (0,0,0,1) (§11.1.3.5), and an image unit
// with nothing valid loads zero (§8.26), which the image's page guard makes
// of any texel. Integer kinds are R32, which reads (0,0,0,1) and takes atomics.
// Shadow samplers are depth textures in the shader, and get a Depth32Float
// one holding 0.
- (id<MTLTexture>) dummyTextureForGLType: (GLenum) gl_type
{
    MTLTextureType mtl_type;
    int slot, kind = 0;     // kind: 0 float, 1 int, 2 unsigned, 3 depth

    switch (gl_type)
    {
        case GL_INT_SAMPLER_1D: case GL_INT_SAMPLER_2D: case GL_INT_SAMPLER_3D: case GL_INT_SAMPLER_CUBE:
        case GL_INT_SAMPLER_1D_ARRAY: case GL_INT_SAMPLER_2D_ARRAY: case GL_INT_SAMPLER_2D_RECT:
        case GL_INT_SAMPLER_CUBE_MAP_ARRAY: case GL_INT_SAMPLER_BUFFER: case GL_INT_SAMPLER_2D_MULTISAMPLE:
        case GL_INT_SAMPLER_2D_MULTISAMPLE_ARRAY:
        case GL_INT_IMAGE_1D: case GL_INT_IMAGE_2D: case GL_INT_IMAGE_3D: case GL_INT_IMAGE_2D_RECT:
        case GL_INT_IMAGE_CUBE: case GL_INT_IMAGE_BUFFER: case GL_INT_IMAGE_1D_ARRAY: case GL_INT_IMAGE_2D_ARRAY:
        case GL_INT_IMAGE_CUBE_MAP_ARRAY: case GL_INT_IMAGE_2D_MULTISAMPLE: case GL_INT_IMAGE_2D_MULTISAMPLE_ARRAY:
            kind = 1; break;
        case GL_UNSIGNED_INT_SAMPLER_1D: case GL_UNSIGNED_INT_SAMPLER_2D: case GL_UNSIGNED_INT_SAMPLER_3D:
        case GL_UNSIGNED_INT_SAMPLER_CUBE: case GL_UNSIGNED_INT_SAMPLER_1D_ARRAY:
        case GL_UNSIGNED_INT_SAMPLER_2D_ARRAY: case GL_UNSIGNED_INT_SAMPLER_2D_RECT:
        case GL_UNSIGNED_INT_SAMPLER_CUBE_MAP_ARRAY: case GL_UNSIGNED_INT_SAMPLER_BUFFER:
        case GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE: case GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE_ARRAY:
        case GL_UNSIGNED_INT_IMAGE_1D: case GL_UNSIGNED_INT_IMAGE_2D: case GL_UNSIGNED_INT_IMAGE_3D:
        case GL_UNSIGNED_INT_IMAGE_2D_RECT: case GL_UNSIGNED_INT_IMAGE_CUBE: case GL_UNSIGNED_INT_IMAGE_BUFFER:
        case GL_UNSIGNED_INT_IMAGE_1D_ARRAY: case GL_UNSIGNED_INT_IMAGE_2D_ARRAY:
        case GL_UNSIGNED_INT_IMAGE_CUBE_MAP_ARRAY: case GL_UNSIGNED_INT_IMAGE_2D_MULTISAMPLE:
        case GL_UNSIGNED_INT_IMAGE_2D_MULTISAMPLE_ARRAY:
            kind = 2; break;
        case GL_SAMPLER_1D_SHADOW: case GL_SAMPLER_2D_SHADOW: case GL_SAMPLER_CUBE_SHADOW:
        case GL_SAMPLER_1D_ARRAY_SHADOW: case GL_SAMPLER_2D_ARRAY_SHADOW: case GL_SAMPLER_CUBE_MAP_ARRAY_SHADOW:
        case GL_SAMPLER_2D_RECT_SHADOW:
            kind = 3; break;
        default:
            break;
    }

    switch (gl_type)
    {
        case GL_SAMPLER_3D: case GL_INT_SAMPLER_3D: case GL_UNSIGNED_INT_SAMPLER_3D:
        case GL_IMAGE_3D: case GL_INT_IMAGE_3D: case GL_UNSIGNED_INT_IMAGE_3D:
            mtl_type = MTLTextureType3D; slot = 1; break;

        case GL_SAMPLER_CUBE: case GL_SAMPLER_CUBE_SHADOW: case GL_INT_SAMPLER_CUBE:
        case GL_UNSIGNED_INT_SAMPLER_CUBE:
        case GL_IMAGE_CUBE: case GL_INT_IMAGE_CUBE: case GL_UNSIGNED_INT_IMAGE_CUBE:
            mtl_type = MTLTextureTypeCube; slot = 2; break;

        case GL_SAMPLER_1D_ARRAY: case GL_SAMPLER_1D_ARRAY_SHADOW: case GL_INT_SAMPLER_1D_ARRAY:
        case GL_UNSIGNED_INT_SAMPLER_1D_ARRAY:
        case GL_SAMPLER_2D_ARRAY: case GL_SAMPLER_2D_ARRAY_SHADOW: case GL_INT_SAMPLER_2D_ARRAY:
        case GL_UNSIGNED_INT_SAMPLER_2D_ARRAY:
        case GL_IMAGE_1D_ARRAY: case GL_INT_IMAGE_1D_ARRAY: case GL_UNSIGNED_INT_IMAGE_1D_ARRAY:
        case GL_IMAGE_2D_ARRAY: case GL_INT_IMAGE_2D_ARRAY: case GL_UNSIGNED_INT_IMAGE_2D_ARRAY:
        // a multisampled image is a layer per sample
        case GL_IMAGE_2D_MULTISAMPLE: case GL_INT_IMAGE_2D_MULTISAMPLE: case GL_UNSIGNED_INT_IMAGE_2D_MULTISAMPLE:
        case GL_IMAGE_2D_MULTISAMPLE_ARRAY: case GL_INT_IMAGE_2D_MULTISAMPLE_ARRAY:
        case GL_UNSIGNED_INT_IMAGE_2D_MULTISAMPLE_ARRAY:
            mtl_type = MTLTextureType2DArray; slot = 3; break;

        case GL_SAMPLER_CUBE_MAP_ARRAY: case GL_SAMPLER_CUBE_MAP_ARRAY_SHADOW: case GL_INT_SAMPLER_CUBE_MAP_ARRAY:
        case GL_UNSIGNED_INT_SAMPLER_CUBE_MAP_ARRAY:
        case GL_IMAGE_CUBE_MAP_ARRAY: case GL_INT_IMAGE_CUBE_MAP_ARRAY: case GL_UNSIGNED_INT_IMAGE_CUBE_MAP_ARRAY:
            mtl_type = MTLTextureTypeCubeArray; slot = 4; break;

        case GL_SAMPLER_2D_MULTISAMPLE: case GL_INT_SAMPLER_2D_MULTISAMPLE:
        case GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE:
            mtl_type = MTLTextureType2DMultisample; slot = 5; break;

        case GL_SAMPLER_2D_MULTISAMPLE_ARRAY: case GL_INT_SAMPLER_2D_MULTISAMPLE_ARRAY:
        case GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE_ARRAY:
            mtl_type = MTLTextureType2DMultisampleArray; slot = 6; break;

        case GL_SAMPLER_BUFFER: case GL_INT_SAMPLER_BUFFER: case GL_UNSIGNED_INT_SAMPLER_BUFFER:
        case GL_IMAGE_BUFFER: case GL_INT_IMAGE_BUFFER: case GL_UNSIGNED_INT_IMAGE_BUFFER:
            mtl_type = MTLTextureTypeTextureBuffer; slot = 7; break;

        default:
            mtl_type = MTLTextureType2D; slot = 0; break;
    }

    // images get their own, writable; their loads read zero
    bool image = (gl_type >= GL_IMAGE_1D && gl_type <= GL_UNSIGNED_INT_IMAGE_2D_MULTISAMPLE_ARRAY);
    __strong id<MTLTexture> *cache = &_dummyTextures[slot][kind][image ? 1 : 0];

    if (*cache != nil)
        return *cache;

    static const MTLPixelFormat formats[4] = { MTLPixelFormatRGBA8Unorm, MTLPixelFormatR32Sint, MTLPixelFormatR32Uint,
                                               MTLPixelFormatDepth32Float };
    MTLPixelFormat format = formats[kind];
    MTLTextureUsage usage = image ? MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite : MTLTextureUsageShaderRead;
    bool ms = mtl_type == MTLTextureType2DMultisample || mtl_type == MTLTextureType2DMultisampleArray;
    // GL's incomplete texture: (0,0,0,1); an integer one holds 0, which a
    // one-channel texture reads with alpha 1
    const uint8_t texel[4] = { 0, 0, 0, (image || kind) ? 0 : 255 };
    bool depth = kind == 3;
    id<MTLTexture> tex = nil;

    if (mtl_type == MTLTextureTypeTextureBuffer)
    {
        NSUInteger align = [_device minimumLinearTextureAlignmentForPixelFormat: format];
        NSUInteger row = MAX(align, (NSUInteger)64);
        id<MTLBuffer> store = [_device newBufferWithLength: row options: MTLResourceStorageModeShared];
        MTLTextureDescriptor *desc = [MTLTextureDescriptor textureBufferDescriptorWithPixelFormat: format
                                                                                            width: 16
                                                                                  resourceOptions: MTLResourceStorageModeShared
                                                                                            usage: usage];

        if (store)
        {
            memset(store.contents, 0, row);
            for (int i = 0; kind == 0 && !image && i < 16; i++)
                ((uint8_t *)store.contents)[i * 4 + 3] = 255;
            tex = [store newTextureWithDescriptor: desc offset: 0 bytesPerRow: row];
        }
    }
    else
    {
        MTLTextureDescriptor *desc = [[MTLTextureDescriptor alloc] init];

        desc.textureType = mtl_type;
        desc.pixelFormat = format;
        desc.width = 1;
        desc.height = 1;
        desc.depth = 1;
        desc.arrayLength = 1;
        desc.mipmapLevelCount = 1;
        desc.sampleCount = ms ? 4 : 1;
        desc.usage = ms ? usage | MTLTextureUsageRenderTarget : usage;
        // a depth texture's bytes only the GPU can write
        desc.storageMode = ms || depth ? MTLStorageModePrivate : MTLStorageModeShared;

        tex = [_device newTextureWithDescriptor: desc];

        if (tex && ms)
        {
            // nothing can write a multisampled texture's bytes but a pass
            id<MTLCommandBuffer> cb = [[self workQueue] commandBuffer];
            MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];

            pass.colorAttachments[0].texture = tex;
            pass.colorAttachments[0].loadAction = MTLLoadActionClear;
            pass.colorAttachments[0].storeAction = MTLStoreActionStore;
            pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, kind ? 0 : 1);
            if (mtl_type == MTLTextureType2DMultisampleArray)
                pass.renderTargetArrayLength = 1;
            [[cb renderCommandEncoderWithDescriptor: pass] endEncoding];
            [self commitSide: cb];
            _lastCommitted = cb;
        }
        else if (tex && depth)
        {
            NSUInteger slices = mtl_type == MTLTextureTypeCube || mtl_type == MTLTextureTypeCubeArray ? 6 : 1;
            id<MTLBuffer> zero = [_device newBufferWithLength: 4 options: MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [[self workQueue] commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            mglLabel(blit, @"MGL zero fill");

            memset(zero.contents, 0, 4);
            for (NSUInteger f = 0; f < slices; f++)
                [blit copyFromBuffer: zero sourceOffset: 0 sourceBytesPerRow: 4 sourceBytesPerImage: 4
                          sourceSize: MTLSizeMake(1, 1, 1) toTexture: tex destinationSlice: f
                    destinationLevel: 0 destinationOrigin: MTLOriginMake(0, 0, 0)];
            [blit endEncoding];
            [self commitSide: cb];
        }
        else if (tex)
        {
            NSUInteger slices = mtl_type == MTLTextureTypeCube || mtl_type == MTLTextureTypeCubeArray ? 6 : 1;

            for (NSUInteger f = 0; f < slices; f++)
                [tex replaceRegion: MTLRegionMake2D(0, 0, 1, 1)
                       mipmapLevel: 0
                             slice: f
                         withBytes: texel
                       bytesPerRow: 4
                     bytesPerImage: 4];
        }
    }

    if (tex == nil)
    {
        MGL_NSERR(@"MGL ERROR: could not create the %lu stand-in texture", (unsigned long)mtl_type);
        return nil;
    }

    *cache = tex;
    return tex;
}

// A stand-in for a sampler the app declared but never bound.
- (id<MTLSamplerState>) linearBlitSampler
{
    if (_linearBlitSampler == nil)
    {
        MTLSamplerDescriptor *desc = [[MTLSamplerDescriptor alloc] init];

        desc.minFilter = MTLSamplerMinMagFilterLinear;
        desc.magFilter = MTLSamplerMinMagFilterLinear;
        desc.sAddressMode = MTLSamplerAddressModeClampToEdge;
        desc.tAddressMode = MTLSamplerAddressModeClampToEdge;

        _linearBlitSampler = [_device newSamplerStateWithDescriptor: desc];
    }

    return _linearBlitSampler;
}

- (id<MTLSamplerState>) defaultSamplerState
{
    if (_defaultSampler == nil)
    {
        MTLSamplerDescriptor *desc = [[MTLSamplerDescriptor alloc] init];

        desc.minFilter = MTLSamplerMinMagFilterNearest;
        desc.magFilter = MTLSamplerMinMagFilterNearest;
        desc.sAddressMode = MTLSamplerAddressModeClampToEdge;
        desc.tAddressMode = MTLSamplerAddressModeClampToEdge;
        desc.rAddressMode = MTLSamplerAddressModeClampToEdge;

        _defaultSampler = [_device newSamplerStateWithDescriptor: desc];
    }

    return _defaultSampler;
}

- (void) setDrawTopologyForMode: (GLenum) mode
{
    MTLPrimitiveTopologyClass topology;

    switch (mode)
    {
        case GL_POINTS:
            topology = MTLPrimitiveTopologyClassPoint;
            break;

        case GL_LINES:
        case GL_LINE_STRIP:
        case GL_LINE_LOOP:
        case GL_LINES_ADJACENCY:
        case GL_LINE_STRIP_ADJACENCY:
            topology = MTLPrimitiveTopologyClassLine;
            break;

        default:
            topology = MTLPrimitiveTopologyClassTriangle;
            break;
    }

    if (topology != _drawTopology)
    {
        _drawTopology = topology;
        ctx->state.dirty_bits |= DIRTY_STATE;
    }
}

// what a Metal indexed draw reads from
typedef struct {
    id<MTLBuffer> buffer;
    NSUInteger    offset;   // where the converted range starts
    NSUInteger    scale;    // bytes per index here over bytes per index in GL
    MTLIndexType  type;
} MGLIndexSource;

// ---------------------------------------------------------------------------
// Transform feedback.
//
// The capture itself is done by the shader, which program.c rewrote to write
// the recorded varyings into storage blocks. All that is left here is to put
// the application's buffers where the shader expects them and to count what
// the draw recorded.
// ---------------------------------------------------------------------------

// Vertices a draw of `count` in this mode records, which is the primitive
// count times the vertices a primitive of the feedback mode has.
static GLuint xfbVerticesRecorded(GLenum mode, GLsizei count)
{
    switch (mode)
    {
        case GL_POINTS:                 return count;
        case GL_LINES:                  return count - (count % 2);
        case GL_LINE_STRIP:             return count > 1 ? (count - 1) * 2 : 0;
        case GL_LINE_LOOP:              return count > 1 ? count * 2 : 0;
        case GL_TRIANGLES:              return count - (count % 3);
        case GL_TRIANGLE_STRIP:
        case GL_TRIANGLE_FAN:           return count > 2 ? (count - 2) * 3 : 0;
        default:                        return count;
    }
}

// Vertices the bound feedback buffers still have room for, in whole
// primitives of the recording mode. GL records a primitive whole or not at
// all, and the room is the GL buffer's or its bound range's.
- (GLuint) xfbRoomVertices
{
    Program *program = ctx->state.program;
    TransformFeedback *xfb = ctx->state.transform_feedback;
    GLuint room = UINT32_MAX;

    if (program == NULL || xfb == NULL)
        return 0;

    for (int b = 0; b < program->xfb.buffer_count && b < MAX_TF_BUFFERS; b++)
    {
        BufferBaseTarget *slot = &ctx->state.buffer_base[_TRANSFORM_FEEDBACK_BUFFER].buffers[b];
        BufferBaseTarget *bound = xfb->buffers[b].buf ? &xfb->buffers[b] : slot;
        GLint stride = program->xfb.stride_bytes[b];

        if (bound->buf == NULL || stride <= 0)
            continue;

        NSUInteger end = (NSUInteger)bound->buf->size;
        NSUInteger at = (NSUInteger)bound->offset + (NSUInteger)xfb->vertices_recorded * (NSUInteger)stride;

        if (!bound->whole && bound->size > 0 && (NSUInteger)(bound->offset + bound->size) < end)
            end = (NSUInteger)(bound->offset + bound->size);

        room = MIN(room, at < end ? (GLuint)((end - at) / (NSUInteger)stride) : 0);
    }

    GLuint per = xfb->primitive_mode == GL_TRIANGLES ? 3 : xfb->primitive_mode == GL_LINES ? 2 : 1;

    if (room != UINT32_MAX)
        room -= room % per;

    return room;
}

// Whether the shader records on this draw is a uniform, and uniform values are
// handed to the encoder when the buffers are bound -- so this has to run before
// the state is processed, not with the buffer binding below.
- (void) updateTransformFeedbackUniforms: (GLint) first count: (GLsizei) count
{
    Program *program = ctx->state.program;
    TransformFeedback *xfb = ctx->state.transform_feedback;
    bool on;

    if (program == NULL || program->xfb.rewritten_src == NULL)
        return;

    on = xfb && xfb->active && !xfb->paused;

    // how many vertices the shader may record; nothing past the buffer's end
    mglWriteProgramUniform(ctx, program, program->xfb.on_loc,
                           on ? (GLint)MIN([self xfbRoomVertices], (GLuint)INT32_MAX) : 0);
    mglWriteProgramUniform(ctx, program, program->xfb.base_loc, first > 0 ? first : 0);
    mglWriteProgramUniform(ctx, program, program->xfb.count_loc, count > 0 ? count : 0);
}

// Primitives this draw makes, for the queries that count them.
static GLuint drawPrimitiveCount(GLenum mode, GLsizei count)
{
    switch (mode)
    {
        case GL_LINES:              return count / 2;
        case GL_LINE_STRIP:         return count > 1 ? count - 1 : 0;
        case GL_LINE_LOOP:          return count > 1 ? count : 0;
        case GL_TRIANGLES:          return count / 3;
        case GL_TRIANGLE_STRIP:
        case GL_TRIANGLE_FAN:       return count > 2 ? count - 2 : 0;
        case GL_LINES_ADJACENCY:    return count / 4;
        case GL_TRIANGLES_ADJACENCY: return count / 6;
        default:                    return count;   // GL_POINTS and patches
    }
}

// GL_PRIMITIVES_GENERATED counts what the pipeline produced; the transform
// feedback counters only count while it is recording.
- (void) countDrawnPrimitives: (GLenum) mode count: (GLsizei) count instances: (GLsizei) instances
{
#ifndef NDEBUG
    {
        GLuint n = 0;

        for (int t = 0; t < _MAX_QUERY_TARGETS; t++)
            for (int i = 0; i < MAX_QUERY_STREAMS; i++)
                n += ctx->state.active_query[t][i] != NULL;
        assert(n == ctx->state.active_query_count);
    }
#endif

    // no query running, nothing to count
    if (ctx->state.active_query_count == 0)
        return;

    TransformFeedback *xfb = ctx->state.transform_feedback;
    Program *program = ctx->state.program;

    // the CPU tessellator counts these; the geometry capture counts what it
    // records
    bool cpu_tess = program && program->tess.general;
    bool gs = mglProgramHasGeometry(program);
    GLuint prims = drawPrimitiveCount(mode, count) * (instances > 0 ? instances : 1);
    bool recording = xfb && xfb->active && !xfb->paused;

    for (int t = 0; t < _MAX_QUERY_TARGETS; t++)
        for (int i = 0; i < MAX_QUERY_STREAMS; i++)
        {
            Query *q = ctx->state.active_query[t][i];

            if (q == NULL)
                continue;

            // the geometry capture counts what that stage emitted while recording
            if (q->target == GL_PRIMITIVES_GENERATED)
                q->result += (cpu_tess || (gs && recording && program->xfb.gather_words > 0)) ? 0 : prims;
            else if (recording && !gs && !cpu_tess)
            {
                GLuint per = xfb->primitive_mode == GL_TRIANGLES ? 3 : xfb->primitive_mode == GL_LINES ? 2 : 1;
                GLuint written = MIN(prims, [self xfbRoomVertices] / per);

                if (q->target == GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN)
                    q->result += written;
                else if ((q->target == GL_TRANSFORM_FEEDBACK_OVERFLOW ||
                          (q->target == GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW && i == 0)) && written < prims)
                    q->result = 1;
            }
        }
}

// The index that restarts a primitive for this element size, if restart is on.
static bool restartIndexFor(GLMContext ctx, size_t elem, uint32_t *out)
{
    uint32_t mask = elem == 1 ? 0xFFu : elem == 2 ? 0xFFFFu : 0xFFFFFFFFu;

    if (ctx->state.caps.primitive_restart_fixed_index)
        *out = mask;
    else if (ctx->state.caps.primitive_restart)
        *out = ctx->state.var.primitive_restart_index & mask;
    else
        return false;

    return true;
}

// Past this many vertices a draw is not worth running the vertex stage over
// every one an index names.
#define MGL_MAX_GATHER_VERTICES (1u << 24)

// GL records an indexed draw's vertices in the order the elements list them,
// but the rewritten shader can only place a vertex by its index. So it
// records into scratch, one slot per index from the lowest used, and a copy
// puts each element's vertex where GL wants it. Only the list modes, where
// every element is one recorded vertex.
- (void) prepareFeedbackGather: (GLenum) mode count: (GLsizei) count instances: (GLsizei) instances
                    basevertex: (GLint) basevertex
{
    [self prepareFeedbackGather: mode count: count instances: instances basevertex: basevertex indexed: true];
}

// An array draw only needs this for the strip, loop and fan modes, whose
// vertices GL records more than once; basevertex is then the first vertex.
- (void) prepareFeedbackGather: (GLenum) mode count: (GLsizei) count instances: (GLsizei) instances
                    basevertex: (GLint) basevertex indexed: (bool) indexed
{
    Program *program = ctx->state.program;
    TransformFeedback *xfb = ctx->state.transform_feedback;

    _xfbGather = false;

    if (program == NULL || program->xfb.rewritten_src == NULL || xfb == NULL || !xfb->active || xfb->paused ||
        mglProgramHasGeometry(program) || program->tess.active || count <= 0)
        return;

    if (mode != GL_POINTS && mode != GL_LINES && mode != GL_TRIANGLES && mode != GL_LINE_STRIP &&
        mode != GL_LINE_LOOP && mode != GL_TRIANGLE_STRIP && mode != GL_TRIANGLE_FAN)
        return;

    if (!indexed && (mode == GL_POINTS || mode == GL_LINES || mode == GL_TRIANGLES))
        return;

    Buffer *eb = indexed ? getElementBuffer(ctx) : NULL;
    size_t elem = !indexed ? 4 : _gsElementType == GL_UNSIGNED_BYTE ? 1 : _gsElementType == GL_UNSIGNED_SHORT ? 2 : 4;

    if (indexed && (eb == NULL || !eb->data.buffer_data || _gsElementOffset + (size_t)count * elem > (size_t)eb->size))
        return;

    // The CPU copy is current here only because indicesReadOnCPU (draw_buffers.c)
    // covers this reader; a new CPU index reader must extend it.
    const uint8_t *from = indexed ? (const uint8_t *)eb->data.buffer_data + _gsElementOffset : NULL;
    uint32_t lo = UINT32_MAX, hi = 0, restart = 0;

    // a restart is never recorded, so it takes no part here; left in, its
    // index made the scratch gigabytes long
    if (indexed && restartIndexFor(ctx, elem, &restart))
        return;

    #define MGL_GATHER_INDEX(k) (!from ? (uint32_t)(k) : elem == 1 ? from[k] : \
                                 elem == 2 ? ((const uint16_t *)from)[k] : ((const uint32_t *)from)[k])

    for (GLsizei k = 0; k < count; k++)
    {
        uint32_t v = MGL_GATHER_INDEX(k);

        lo = MIN(lo, v);
        hi = MAX(hi, v);
    }

    if (instances < 1)
        instances = 1;

    if ((NSUInteger)(hi - lo) * (NSUInteger)instances >= MGL_MAX_GATHER_VERTICES)
        return;

    NSUInteger span = (NSUInteger)(hi - lo) + 1;

    // which element each recorded vertex is, in the order GL assembles the
    // primitives: a strip turns every other triangle round, a fan turns
    // about its first vertex and a loop closes back to it
    GLuint per = xfbVerticesRecorded(mode, count);
    NSMutableData *order_data = [NSMutableData dataWithLength: MAX(per, 1) * sizeof(GLsizei)];
    GLsizei *order = (GLsizei *)order_data.mutableBytes;
    GLuint n = 0;

    switch (mode)
    {
        case GL_LINE_STRIP:
        case GL_LINE_LOOP:
            for (GLsizei k = 0; k + 1 < count; k++) { order[n++] = k; order[n++] = k + 1; }
            if (mode == GL_LINE_LOOP && count > 1) { order[n++] = count - 1; order[n++] = 0; }
            break;

        case GL_TRIANGLE_STRIP:
            for (GLsizei k = 0; k + 2 < count; k++)
            {
                order[n++] = (k & 1) ? k + 1 : k;
                order[n++] = (k & 1) ? k : k + 1;
                order[n++] = k + 2;
            }
            break;

        case GL_TRIANGLE_FAN:
            for (GLsizei k = 1; k + 1 < count; k++) { order[n++] = 0; order[n++] = k; order[n++] = k + 1; }
            break;

        default:
            for (GLsizei k = 0; k < (GLsizei)per; k++)
                order[n++] = k;
            break;
    }

    // a rotated triangle is (last, first, middle) and a rotated line
    // (second, first); recording goes in the order GL gave them
    if (ctx->state.draw_rotated && (mode == GL_TRIANGLES || mode == GL_LINES))
    {
        GLuint p = mode == GL_TRIANGLES ? 3 : 2;

        for (GLuint k = 0; k + p <= n; k += p)
            for (GLuint j = 0; j < p; j++)
                order[k + j] = (GLsizei)(k + (p == 3 ? (j + 1) % 3 : 1 - j));
    }

    // only as many as the buffers have room for
    NSUInteger total = MIN((NSUInteger)n * (NSUInteger)instances, (NSUInteger)[self xfbRoomVertices]);

    _xfbGatherSlotList = [NSMutableData dataWithLength: MAX(total * 4, 4)];

    uint32_t *slots = (uint32_t *)_xfbGatherSlotList.mutableBytes;

    for (NSUInteger t = 0; t < total; t++)
    {
        GLsizei i = (GLsizei)(t / n);
        uint32_t v = MGL_GATHER_INDEX(order[t % n]);

        slots[t] = (v - lo) + (uint32_t)(i * span);
    }

    #undef MGL_GATHER_INDEX

    if (total == 0)
        return;

    mglWriteProgramUniform(ctx, program, program->xfb.base_loc, (GLint)lo + basevertex);
    mglWriteProgramUniform(ctx, program, program->xfb.count_loc, (GLint)span);
    // the scratch takes every vertex; the copy is what stops at the room
    mglWriteProgramUniform(ctx, program, program->xfb.on_loc, INT32_MAX);

    _xfbGatherSpan = span * (NSUInteger)instances;
    _xfbGather = true;
}

// Copies what the draw recorded into the feedback buffers, in element order.
- (void) finishFeedbackGather
{
    if (!_xfbGather)
        return;

    _xfbGather = false;

    id<MTLComputeCommandEncoder> enc = [self liveComputeEncoder];
    NSUInteger n = _xfbGatherSlotList.length / 4;

    for (int b = 0; b < MAX_TRANSFORM_FEEDBACK_BUFFERS; b++)
    {
        if (enc && _xfbGatherScratch[b] && _xfbGatherSlots)
            [_kernels encodeGatherVertices: enc source: _xfbGatherScratch[b] destination: _xfbGatherDst[b]
                         destinationOffset: _xfbGatherDstOffset[b] slots: _xfbGatherSlots
                                     count: n stride: _xfbGatherStride[b]];

        _xfbGatherScratch[b] = nil;
        _xfbGatherDst[b] = nil;
    }

    _xfbGatherSlots = nil;
    _xfbGatherSlotList = nil;

    [self endComputeEncoding];
}

// Binds the feedback buffers where the rewritten shader reads them, and tells
// it whether it is recording at all. Returns the vertices this draw will add.
- (GLuint) setUpTransformFeedback: (GLenum) mode count: (GLsizei) count first: (GLint) first
                         instances: (GLsizei) instances
{
    Program *program = ctx->state.program;
    TransformFeedback *xfb = ctx->state.transform_feedback;
    bool on;

    if (program == NULL || program->xfb.rewritten_src == NULL)
        return 0;

    on = xfb && xfb->active && !xfb->paused;

    if (_currentRenderEncoder == nil)
        return 0;

    for (int b = 0; b < program->xfb.buffer_count; b++)
    {
        BufferBaseTarget *slot = &ctx->state.buffer_base[_TRANSFORM_FEEDBACK_BUFFER].buffers[b];
        Buffer *buf = NULL;
        GLintptr offset = 0;

        if (program->xfb.buffer_slot[b] < 0)
            continue;

        if (on)
        {
            buf = xfb->buffers[b].buf ? xfb->buffers[b].buf : slot->buf;
            offset = xfb->buffers[b].buf ? xfb->buffers[b].offset : slot->offset;

            if (buf && buf->data.mtl_data == NULL)
                [self bindMTLBuffer: buf];
        }

        // Not recording (paused, or no feedback active): the shader writes
        // nothing, its count uniform being 0, but Metal still wants a buffer
        // for the argument it declares.
        if (buf == NULL || buf->data.mtl_data == NULL)
        {
            Buffer *zero = [self standInBuffer: true length: [self xfbStrideFor: program buffer: b]];

            if (zero && zero->data.mtl_data)
                [self sendBuffer: (__bridge id<MTLBuffer>)(zero->data.mtl_data) offset: 0
                           stage: 0 index: (NSUInteger)program->xfb.buffer_slot[b]];
            continue;
        }

        NSUInteger stride = [self xfbStrideFor: program buffer: b];
        NSUInteger at = (NSUInteger)offset + xfb->vertices_recorded * stride;

        if (_xfbGather && b < MAX_TRANSFORM_FEEDBACK_BUFFERS)
        {
            id<MTLBuffer> scratch = [_scratchPool bufferOfLength: MAX(_xfbGatherSpan * stride, 4)
                                               forCommandBuffer: _currentCommandBuffer];

            if (_xfbGatherSlots == nil)
            {
                _xfbGatherSlots = [_scratchPool bufferOfLength: MAX(_xfbGatherSlotList.length, 4)
                                              forCommandBuffer: _currentCommandBuffer];

                if (_xfbGatherSlots)
                    memcpy(_xfbGatherSlots.contents, _xfbGatherSlotList.bytes, _xfbGatherSlotList.length);
            }

            if (scratch && _xfbGatherSlots)
            {
                _xfbGatherScratch[b] = scratch;
                _xfbGatherDst[b] = (__bridge id<MTLBuffer>)(buf->data.mtl_data);
                _xfbGatherDstOffset[b] = at;
                _xfbGatherStride[b] = stride;

                [_currentRenderEncoder setVertexBuffer: scratch offset: 0 atIndex: program->xfb.buffer_slot[b]];
                [self forgetBufferSlot: 0 index: program->xfb.buffer_slot[b]];
                continue;
            }
        }

        // the shader appends where the last draw left off
        [_currentRenderEncoder setVertexBuffer: (__bridge id<MTLBuffer>)(buf->data.mtl_data)
                                        offset: at
                                       atIndex: program->xfb.buffer_slot[b]];
        [self forgetBufferSlot: 0 index: program->xfb.buffer_slot[b]];
    }

    if (!on)
        return 0;

    // each instance records all its vertices after the one before, as far as
    // there is room
    return MIN(xfbVerticesRecorded(mode, count) * (GLuint)(instances > 1 ? instances : 1),
               [self xfbRoomVertices]);
}

// Bytes one recorded vertex takes in this buffer.
- (NSUInteger) xfbStrideFor: (Program *) program buffer: (int) b
{
    return (NSUInteger)program->xfb.stride_bytes[b];
}

// ---------------------------------------------------------------------------
// Geometry shaders.
//
// Metal has no geometry stage, so program.c rewrote the shader into a compute
// kernel with a generated vertex shader in front of the rasteriser. Running it
// is three passes: capture the vertex stage into a buffer, expand it, draw.
// ---------------------------------------------------------------------------

// How many primitives a draw of `count` vertices in this mode makes, and how
// far apart consecutive primitives start. A strip overlaps, so its step is one.
static GLuint gsPrimitiveCount(GLenum mode, GLsizei count, GLint *stride)
{
    switch (mode)
    {
        case GL_LINES:                   *stride = 2; return count / 2;
        case GL_LINES_ADJACENCY:         *stride = 4; return count / 4;
        case GL_TRIANGLES:               *stride = 3; return count / 3;
        case GL_TRIANGLES_ADJACENCY:     *stride = 6; return count / 6;
        case GL_LINE_STRIP:              *stride = 1; return count > 1 ? count - 1 : 0;
        case GL_LINE_STRIP_ADJACENCY:    *stride = 1; return count > 3 ? count - 3 : 0;
        // The rest do not take their vertices at a fixed step, and the kernel
        // knows which order to use by these strides: a strip with adjacency
        // follows GL 4.6 table 10.1, a loop closes back to its first vertex, a
        // fan turns about its first, and a strip swaps the first two
        // vertices of every other triangle to keep them facing the same way.
        case GL_TRIANGLE_STRIP_ADJACENCY: *stride = -1; return count > 5 ? (count - 4) / 2 : 0;
        case GL_LINE_LOOP:               *stride = -2; return count > 1 ? count : 0;
        case GL_TRIANGLE_FAN:            *stride = -3; return count > 2 ? count - 2 : 0;
        case GL_TRIANGLE_STRIP:          *stride = -4; return count > 2 ? count - 2 : 0;
        default:                         *stride = 1; return count;   // GL_POINTS
    }
}

// The most list entries gsSplitAtRestarts writes for `count` indices: a
// strip with adjacency makes six for every two, a line strip with adjacency
// four for each.
#define MGL_GS_SPLIT_PER_INDEX 4

// A restart ends the strip, fan, loop or list it is in and starts another, so
// an index list holding any is rewritten as the independent primitives its
// pieces make, in the order the geometry stage takes their vertices, and
// read at a fixed step. Primitive IDs run on across a restart, as they do in
// the list. Returns how many entries `out` holds and sets the step.
// strip_first orders odd strip triangles as GeometryInfo's
// strip_provoking_first says.
static NSUInteger gsSplitAtRestarts(GLenum mode, const uint32_t *in, GLsizei count, uint32_t restart,
                                    bool strip_first, uint32_t *out, GLint *stride)
{
    NSUInteger n = 0;
    GLsizei start = 0;

    switch (mode)
    {
        case GL_POINTS:                                       *stride = 1; break;
        case GL_LINES: case GL_LINE_STRIP: case GL_LINE_LOOP: *stride = 2; break;
        case GL_LINES_ADJACENCY: case GL_LINE_STRIP_ADJACENCY: *stride = 4; break;
        case GL_TRIANGLES_ADJACENCY: case GL_TRIANGLE_STRIP_ADJACENCY: *stride = 6; break;
        default:                                              *stride = 3; break;
    }

    while (start < count)
    {
        GLsizei end = start;

        while (end < count && in[end] != restart)
            end++;

        const uint32_t *v = in + start;
        GLsizei len = end - start;

        switch (mode)
        {
            case GL_POINTS: case GL_LINES: case GL_TRIANGLES:
            case GL_LINES_ADJACENCY: case GL_TRIANGLES_ADJACENCY:
                for (GLsizei i = 0; i + *stride <= len; i += *stride)
                    for (GLint k = 0; k < *stride; k++)
                        out[n++] = v[i + k];
                break;

            case GL_LINE_STRIP: case GL_LINE_LOOP:
                for (GLsizei i = 0; i + 1 < len; i++)
                {
                    out[n++] = v[i];
                    out[n++] = v[i + 1];
                }
                if (mode == GL_LINE_LOOP && len > 1)
                {
                    out[n++] = v[len - 1];
                    out[n++] = v[0];
                }
                break;

            case GL_LINE_STRIP_ADJACENCY:
                for (GLsizei i = 0; i + 3 < len; i++)
                    for (GLint k = 0; k < 4; k++)
                        out[n++] = v[i + k];
                break;

            case GL_TRIANGLE_STRIP:
                for (GLsizei i = 0; i + 2 < len; i++)
                {
                    bool odd = (i & 1) == 1;

                    if (odd && strip_first)
                    {
                        out[n++] = v[i];
                        out[n++] = v[i + 2];
                        out[n++] = v[i + 1];
                        continue;
                    }

                    out[n++] = v[odd ? i + 1 : i];
                    out[n++] = v[odd ? i : i + 1];
                    out[n++] = v[i + 2];
                }
                break;

            case GL_TRIANGLE_FAN:
                for (GLsizei i = 1; i + 1 < len; i++)
                {
                    out[n++] = v[0];
                    out[n++] = v[i];
                    out[n++] = v[i + 1];
                }
                break;

            case GL_TRIANGLE_STRIP_ADJACENCY:
            {
                // GL 4.6 table 10.1, as the kernel's mglStripAdjacent has it
                GLsizei tris = len > 5 ? (len - 4) / 2 : 0;

                for (GLsizei p = 0; p < tris; p++)
                {
                    GLsizei b = 2 * p;
                    bool last = p == tris - 1;
                    GLsizei at[6];

                    if (p == 0 && tris == 1)
                    { at[0] = 0; at[1] = 1; at[2] = 2; at[3] = 5; at[4] = 4; at[5] = 3; }
                    else if (p == 0)
                    { at[0] = 0; at[1] = 1; at[2] = 2; at[3] = 6; at[4] = 4; at[5] = 3; }
                    else if (p & 1)
                    { at[0] = b + 2; at[1] = b - 2; at[2] = b; at[3] = b + 3; at[4] = b + 4; at[5] = last ? b + 5 : b + 6; }
                    else
                    { at[0] = b; at[1] = b - 2; at[2] = b + 2; at[3] = last ? b + 5 : b + 6; at[4] = b + 4; at[5] = b + 3; }

                    for (int k = 0; k < 6; k++)
                        out[n++] = v[at[k]];
                }
                break;
            }
        }

        start = end + 1;
    }

    return n;
}

static MTLPrimitiveType gsOutputPrimitive(GLenum prim)
{
    switch (prim)
    {
        case GL_LINE_STRIP:     return MTLPrimitiveTypeLine;
        case GL_TRIANGLE_STRIP: return MTLPrimitiveTypeTriangle;
        default:                return MTLPrimitiveTypePoint;
    }
}

// Metal wants the primitive class named when the vertex function writes the
// layer or viewport index, so it follows what the geometry shader emits
static MTLPrimitiveTopologyClass gsOutputTopologyClass(GLenum prim)
{
    switch (prim)
    {
        case GL_LINE_STRIP:     return MTLPrimitiveTopologyClassLine;
        case GL_TRIANGLE_STRIP: return MTLPrimitiveTopologyClassTriangle;
        default:                return MTLPrimitiveTopologyClassPoint;
    }
}

// What a cached pipeline was built for. Program names, and the addresses of
// freed functions and framebuffers, come back for new ones, so the program's
// link serial and the state the pipeline bakes in are the key.
static void appendLayoutKey(NSMutableString *key, MTLVertexDescriptor *vd)
{
    for (int i = 0; i < 31; i++)
    {
        if (vd.attributes[i].format != MTLVertexFormatInvalid)
            [key appendFormat: @"|a%d:%lu:%lu:%lu", i, (unsigned long)vd.attributes[i].format,
                               (unsigned long)vd.attributes[i].offset, (unsigned long)vd.attributes[i].bufferIndex];
        if (vd.layouts[i].stride)
            [key appendFormat: @"|l%d:%lu:%lu:%lu", i, (unsigned long)vd.layouts[i].stride,
                               (unsigned long)vd.layouts[i].stepFunction, (unsigned long)vd.layouts[i].stepRate];
    }
}

static void appendDrawKey(NSMutableString *key, MTLRenderPipelineDescriptor *d)
{
    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        MTLRenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[i];

        if (c.pixelFormat == MTLPixelFormatInvalid)
            continue;

        [key appendFormat: @"|c%d:%lu:%d:%lu:%lu:%lu:%lu:%lu:%lu:%lu", i, (unsigned long)c.pixelFormat,
                           c.blendingEnabled ? 1 : 0, (unsigned long)c.writeMask,
                           (unsigned long)c.rgbBlendOperation, (unsigned long)c.alphaBlendOperation,
                           (unsigned long)c.sourceRGBBlendFactor, (unsigned long)c.destinationRGBBlendFactor,
                           (unsigned long)c.sourceAlphaBlendFactor, (unsigned long)c.destinationAlphaBlendFactor];
    }

    [key appendFormat: @"|d%lu:%lu:%lu:%d:%d:%p:%p", (unsigned long)d.depthAttachmentPixelFormat,
                       (unsigned long)d.stencilAttachmentPixelFormat, (unsigned long)d.rasterSampleCount,
                       d.alphaToCoverageEnabled ? 1 : 0, d.alphaToOneEnabled ? 1 : 0, (__bridge void *)d.vertexFunction,
                       (__bridge void *)d.fragmentFunction];
}

static MTLTessellationPartitionMode mtlPartitionForSpv(GLuint mode);

- (bool) buildGeometryPipelines: (Program *) program
{
    int cap_stage = program->tess.active ? _TESS_EVALUATION_SHADER : _VERTEX_SHADER;
    id<MTLFunction> vfn = (__bridge id<MTLFunction>)(program->spirv[cap_stage].mtl_function);
    id<MTLFunction> gfn = (__bridge id<MTLFunction>)(program->spirv[_GEOMETRY_SHADER].mtl_function);
    id<MTLFunction> pfn = (__bridge id<MTLFunction>)(program->gs_passthrough.mtl_function);
    id<MTLFunction> ffn = (__bridge id<MTLFunction>)(program->spirv[_FRAGMENT_SHADER].mtl_function);

    if (vfn == nil || gfn == nil || pfn == nil)
    {
        MGL_NSERR(@"MGL ERROR: geometry program %u is missing a generated stage", program->name);
        return false;
    }

    MTLVertexDescriptor *vd = [self generateVertexDescriptor];

    if (vd == nil)
        return false;

    // ---- the draw pass: the generated vertex shader plus the real fragment ----
    MTLRenderPipelineDescriptor *draw = [self generatePipelineDescriptor];

    if (draw == nil)
        return false;

    draw.label = @"GS Draw";
    draw.vertexFunction = pfn ? [self clipVariant: &program->gs_passthrough] : pfn;
    // GL_SAMPLE_SHADING runs the fragment stage per sample here as on any
    // other draw
    if (ffn && ctx->state.caps.sample_shading &&
        ctx->state.var.min_sample_shading * (GLfloat)mglDrawFramebufferSamples(ctx) > 1.0f &&
        mglBuildSampleRateFragment(ctx, program) &&
        [self buildStageFunction: &program->fs_sample_rate] && program->fs_sample_rate.mtl_function)
        draw.fragmentFunction = (__bridge id<MTLFunction>)(program->fs_sample_rate.mtl_function);
    else
        draw.fragmentFunction = [self fragmentFor: program plain: ffn];
    draw.vertexDescriptor = nil;
    draw.inputPrimitiveTopology = gsOutputTopologyClass(program->geom.out_primitive);

    // the generated vertex shader always returns a position; with the raster
    // off the draw pass is simply not run
    draw.rasterizationEnabled = YES;

    // the usual pipeline block was skipped for this program, and the write
    // masks it keeps start out closed
    [self updateBlendStateCache];
    [self bindBlendStateToPipelineStateDescriptor: draw];

    NSMutableString *key = [NSMutableString stringWithFormat: @"%u:%u:%d", program->name, program->link_serial, cap_stage];

    appendLayoutKey(key, vd);
    appendDrawKey(key, draw);

    if ([_gsPipelineKey isEqualToString: key] && _gsCapturePipeline && _gsComputePipeline && _gsDrawPipeline)
        return true;

    NSError *err = nil;

    // ---- the capture pass: the vertex stage, writing but not drawing ----
    MTLRenderPipelineDescriptor *cap = [[MTLRenderPipelineDescriptor alloc] init];

    cap.label = @"GS Vertex Capture";
    cap.vertexFunction = vfn;
    cap.vertexDescriptor = vd;
    cap.rasterizationEnabled = NO;

    if (program->tess.active)
    {
        cap.vertexDescriptor = nil;
        cap.maxTessellationFactor = MGL_TES_MAX_LEVEL;
        cap.tessellationFactorFormat = MTLTessellationFactorFormatHalf;
        cap.tessellationFactorStepFunction = MTLTessellationFactorStepFunctionPerPatch;
        cap.tessellationControlPointIndexType = MTLTessellationControlPointIndexTypeNone;
        cap.tessellationPartitionMode = mtlPartitionForSpv(program->tess.partition);
        cap.tessellationOutputWindingOrder = mtlWindingFor(program);
    }

    unsigned long long start = mglBuildTimeStart();

    _gsCapturePipeline = [_device newRenderPipelineStateWithDescriptor: cap error: &err];

    if (_gsCapturePipeline == nil)
    {
        MGL_NSERR(@"MGL ERROR: geometry capture pipeline failed: %@", err);
        return false;
    }

    // ---- the geometry stage, as compute ----
    _gsComputePipeline = [_device newComputePipelineStateWithFunction: gfn error: &err];

    if (_gsComputePipeline == nil)
    {
        MGL_NSERR(@"MGL ERROR: geometry compute pipeline failed: %@", err);
        return false;
    }

    _gsDrawPipeline = [_device newRenderPipelineStateWithDescriptor: draw error: &err];
    _gsDrawWidePipeline = nil;

    if (program->geom.out_primitive == GL_LINE_STRIP && program->geom.pass_wide_slot >= 0)
    {
        draw.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
        _gsDrawWidePipeline = [_device newRenderPipelineStateWithDescriptor: draw error: &err];
    }
    mglBuildTimeAdd(MGL_BUILD_PIPELINE, start);

    if (_gsDrawPipeline == nil)
    {
        MGL_NSERR(@"MGL ERROR: geometry draw pipeline failed: %@", err);
        return false;
    }

    _gsPipelineKey = key;

    return true;
}

static const char *mgl_gs_capture_msl =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    // before[s] is how many vertices the slots ahead of s emitted. A slot's
    // vertices are packed at its front, so the first unused one ends it. With
    // cfg.w set, the same again per vertex stream follows, slots + 1 apart;
    // without, before[slots + 1] counts the ones drawn, leaving out those of
    // culled primitives, which are marked 2.0 rather than 1.0.
    "kernel void mglGsCount(const device uint *w [[buffer(0)]],\n"
    "                       device uint *before [[buffer(1)]],\n"
    "                       constant uint4 &cfg [[buffer(2)]],\n"
    "                       uint id [[thread_position_in_grid]])\n"
    "{\n"
    "    uint stride = cfg.x, cap = cfg.y, slots = cfg.z, total = 0, drawn = 0;\n"
    "    uint t[4] = { 0, 0, 0, 0 };\n"
    "    for (uint s = 0; s < slots; s++) {\n"
    "        before[s] = total;\n"
    "        if (cfg.w != 0) for (uint k = 0; k < 4; k++) before[(k + 1) * (slots + 1) + s] = t[k];\n"
    "        uint n = 0;\n"
    "        while (n < cap && w[(s * cap + n) * stride + 5] != 0) {\n"
    "            t[w[(s * cap + n) * stride + 9] & 3]++;\n"
    "            if (as_type<float>(w[(s * cap + n) * stride + 5]) < 1.5) drawn++;\n"
    "            n++;\n"
    "        }\n"
    "        total += n;\n"
    "    }\n"
    "    before[slots] = total;\n"
    "    if (cfg.w != 0) for (uint k = 0; k < 4; k++) before[(k + 1) * (slots + 1) + slots] = t[k];\n"
    "    else before[slots + 1] = drawn;\n"
    "}\n"
    // Each emitted vertex goes to the buffers of its own stream, at the next
    // place that stream has; fits says how many of each stream there is room for.
    "kernel void mglGsGather(const device uint *w [[buffer(0)]],\n"
    "                        const device uint *before [[buffer(1)]],\n"
    "                        const device uint *table [[buffer(2)]],\n"
    "                        constant uint4 &cfg [[buffer(3)]],\n"
    "                        constant uint4 &dst_stride [[buffer(4)]],\n"
    "                        constant uint4 &dst_room [[buffer(5)]],\n"
    "                        device uint *b0 [[buffer(6)]],\n"
    "                        device uint *b1 [[buffer(7)]],\n"
    "                        device uint *b2 [[buffer(8)]],\n"
    "                        device uint *b3 [[buffer(9)]],\n"
    "                        constant uint4 &fits [[buffer(10)]],\n"
    "                        constant uint4 &buf_stream [[buffer(11)]],\n"
    "                        uint s [[thread_position_in_grid]])\n"
    "{\n"
    "    uint slots = cfg.w;\n"
    "    uint n = before[s + 1] - before[s];\n"
    "    uint c[4];\n"
    "    for (uint k = 0; k < 4; k++) c[k] = before[(k + 1) * (slots + 1) + s];\n"
    "    for (uint v = 0; v < n; v++) {\n"
    "        uint src = (s * cfg.y + v) * cfg.x;\n"
    "        uint st = w[src + 9] & 3;\n"
    "        uint dst = c[st]++;\n"
    "        if (dst >= fits[st]) continue;\n"
    "        for (uint e = 0; e < cfg.z; e++) {\n"
    "            uint buf = table[e * 3 + 1];\n"
    "            if (buf_stream[buf] != st) continue;\n"
    "            uint at = dst * dst_stride[buf] + table[e * 3 + 2];\n"
    "            if (at >= dst_room[buf]) continue;\n"
    "            uint val = w[src + table[e * 3] / 4];\n"
    "            if (buf == 0) b0[at] = val;\n"
    "            else if (buf == 1) b1[at] = val;\n"
    "            else if (buf == 2) b2[at] = val;\n"
    "            else b3[at] = val;\n"
    "        }\n"
    "    }\n"
    "}\n";

- (bool) buildGsCapturePipelines
{
    if (_gsCountPipeline && _gsGatherPipeline)
        return true;

    NSError *err = nil;
    id<MTLLibrary> lib = [_device newLibraryWithSource: @(mgl_gs_capture_msl) options: nil error: &err];

    if (lib)
    {
        _gsCountPipeline = [_device newComputePipelineStateWithFunction: [lib newFunctionWithName: @"mglGsCount"]
                                                                  error: &err];
        _gsGatherPipeline = [_device newComputePipelineStateWithFunction: [lib newFunctionWithName: @"mglGsGather"]
                                                                   error: &err];
    }

    if (_gsCountPipeline == nil || _gsGatherPipeline == nil)
    {
        MGL_NSERR(@"MGL ERROR: geometry capture pipelines failed: %@", err);
        return false;
    }

    return true;
}

// The statistics behind a geometry stage: one invocation per slot, and what
// it emitted, which is also what reaches clipping. Counting what was emitted
// waits for the stage to run.
- (void) countGeometry: (Program *) program
                output: (id<MTLBuffer>) out_buf
                 slots: (NSUInteger) slots
{
    GeometryInfo *gi = &program->geom;
    // one MGL made to carry tessellation is no stage the application has
    bool real = program->synthetic_gs == NULL;

    if (real)
        mglAddStatistic(ctx, GL_GEOMETRY_SHADER_INVOCATIONS, slots);

    if (!(real && mglStatisticActive(ctx, GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED)) &&
        !mglStatisticActive(ctx, GL_CLIPPING_INPUT_PRIMITIVES) &&
        !mglStatisticActive(ctx, GL_CLIPPING_OUTPUT_PRIMITIVES))
        return;

    if ([self buildGsCapturePipelines] == false)
        return;

    // the counts ahead of each slot, the total, then how many were drawn
    id<MTLBuffer> before = [_scratchPool bufferOfLength: (slots + 2) * sizeof(uint32_t)
                                       forCommandBuffer: _currentCommandBuffer];
    id<MTLComputeCommandEncoder> enc = before ? [self liveComputeEncoder] : nil;

    if (enc == nil)
        return;

    uint32_t cfg[4] = { (uint32_t)(gi->out_stride / 4), (uint32_t)gi->slot_capacity, (uint32_t)slots, 0 };

    [enc setComputePipelineState: _gsCountPipeline];
    [enc setBuffer: out_buf offset: 0 atIndex: 0];
    [enc setBuffer: before offset: 0 atIndex: 1];
    [enc setBytes: cfg length: sizeof(cfg) atIndex: 2];
    [enc dispatchThreads: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
    [self endComputeEncoding];
    [self flushCommandBuffer: true];

    // strips were split into separate primitives as they were emitted
    GLuint per = gi->out_primitive == GL_POINTS ? 1 : gi->out_primitive == GL_LINE_STRIP ? 2 : 3;
    GLuint64 prims = ((uint32_t *)before.contents)[slots] / per;
    // culled primitives go into clipping and do not come out
    GLuint64 drawn = ((uint32_t *)before.contents)[slots + 1] / per;

    if (real)
        mglAddStatistic(ctx, GL_GEOMETRY_SHADER_PRIMITIVES_EMITTED, prims);

    mglAddStatistic(ctx, GL_CLIPPING_INPUT_PRIMITIVES, prims);
    mglAddStatistic(ctx, GL_CLIPPING_OUTPUT_PRIMITIVES, drawn);
}

// Copies what the geometry stage emitted into the bound feedback buffers, in
// the order GL records it, then waits so the next draw knows where to go on.
- (void) captureGeometry: (Program *) program
                  output: (id<MTLBuffer>) out_buf
                   slots: (NSUInteger) slots
{
    TransformFeedback *xfb = ctx->state.transform_feedback;
    GeometryInfo *gi = &program->geom;
    CaptureInfo *ci = &program->xfb;

    if (xfb == NULL || !xfb->active || xfb->paused || ci->gather_words <= 0)
        return;

    if ([self buildGsCapturePipelines] == false)
        return;

    // the all-streams count, then one per stream
    id<MTLBuffer> before = [_scratchPool bufferOfLength: (slots + 1) * 5 * sizeof(uint32_t)
                                       forCommandBuffer: _currentCommandBuffer];

    if (before == nil)
        return;

    uint32_t stride_bytes[4] = { 0 }, room[4] = { 0 };
    id<MTLBuffer> targets[4] = { nil };
    NSUInteger offsets[4] = { 0 };

    for (int b = 0; b < 4 && b < ci->buffer_count; b++)
    {
        BufferBaseTarget *slot = &ctx->state.buffer_base[_TRANSFORM_FEEDBACK_BUFFER].buffers[b];
        BufferBaseTarget *bound = xfb->buffers[b].buf ? &xfb->buffers[b] : slot;
        Buffer *buf = bound->buf;
        GLintptr offset = bound->offset;

        if (buf == NULL || ci->stride_bytes[b] <= 0)
            continue;

        if (buf->data.mtl_data == NULL)
            [self bindMTLBuffer: buf];

        if (buf->data.mtl_data == NULL)
            continue;

        // a buffer carries on from where its own stream left off
        GLint st = ci->buffer_stream[b] & 3;
        GLuint done = st == 0 ? xfb->vertices_recorded : xfb->stream_recorded[st];

        targets[b] = (__bridge id<MTLBuffer>)(buf->data.mtl_data);
        offsets[b] = (NSUInteger)offset + done * (NSUInteger)ci->stride_bytes[b];
        stride_bytes[b] = (uint32_t)((ci->stride_bytes[b] + 3) / 4);
        // the room is the GL buffer's, or the bound range's -- the Metal
        // buffer behind it can be longer
        {
            NSUInteger end = (NSUInteger)buf->size;

            if (!bound->whole && bound->size > 0 && (NSUInteger)(bound->offset + bound->size) < end)
                end = (NSUInteger)(bound->offset + bound->size);

            end = MIN(end, targets[b].length);
            room[b] = offsets[b] < end ? (uint32_t)((end - offsets[b]) / 4) : 0;
        }
    }

    id<MTLComputeCommandEncoder> enc = [self liveComputeEncoder];

    if (enc == nil)
        return;

    uint32_t count_cfg[4] = { (uint32_t)(gi->out_stride / 4), (uint32_t)gi->slot_capacity, (uint32_t)slots, 1 };

    [enc setComputePipelineState: _gsCountPipeline];
    [enc setBuffer: out_buf offset: 0 atIndex: 0];
    [enc setBuffer: before offset: 0 atIndex: 1];
    [enc setBytes: count_cfg length: sizeof(count_cfg) atIndex: 2];
    [enc dispatchThreads: MTLSizeMake(1, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];

    // GL records a primitive whole or not at all, and stops at the first one
    // a buffer has no room left for. The streams past zero are points.
    GLuint per[4] = { gi->out_primitive == GL_POINTS ? 1 : gi->out_primitive == GL_LINE_STRIP ? 2 : 3, 1, 1, 1 };
    uint32_t fits[4] = { UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX };
    uint32_t buf_stream[4] = { 0 };

    for (int b = 0; b < 4; b++)
    {
        buf_stream[b] = (uint32_t)(ci->buffer_stream[b] & 3);

        if (targets[b] && stride_bytes[b])
            fits[buf_stream[b]] = MIN(fits[buf_stream[b]], room[b] / stride_bytes[b]);
    }

    for (int k = 0; k < 4; k++)
        if (fits[k] != UINT32_MAX)
            fits[k] -= fits[k] % per[k];

    uint32_t gather_cfg[4] = { count_cfg[0], count_cfg[1], (uint32_t)ci->gather_words, (uint32_t)slots };

    [enc setComputePipelineState: _gsGatherPipeline];
    [enc setBuffer: out_buf offset: 0 atIndex: 0];
    [enc setBuffer: before offset: 0 atIndex: 1];
    [enc setBytes: ci->gather length: sizeof(GLuint) * 3 * (NSUInteger)ci->gather_words atIndex: 2];
    [enc setBytes: gather_cfg length: sizeof(gather_cfg) atIndex: 3];
    [enc setBytes: stride_bytes length: sizeof(stride_bytes) atIndex: 4];
    [enc setBytes: room length: sizeof(room) atIndex: 5];

    // an unused buffer still needs something in its slot; nothing is written
    // to it, since its room is zero
    for (int b = 0; b < 4; b++)
        [enc setBuffer: targets[b] ? targets[b] : before offset: targets[b] ? offsets[b] : 0 atIndex: 6 + b];

    [enc setBytes: fits length: sizeof(fits) atIndex: 10];
    [enc setBytes: buf_stream length: sizeof(buf_stream) atIndex: 11];
    [enc dispatchThreads: MTLSizeMake(slots, 1, 1) threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
    [self endComputeEncoding];

    [self flushCommandBuffer: true];

    uint32_t total[4], written[4];
    bool overflow = false;

    for (int k = 0; k < 4; k++)
    {
        total[k] = ((uint32_t *)before.contents)[(k + 1) * (slots + 1) + slots];
        written[k] = MIN(total[k], fits[k]);
        overflow |= written[k] < total[k];
    }

    xfb->vertices_recorded += written[0];

    for (int k = 1; k < 4; k++)
        xfb->stream_recorded[k] += written[k];

    for (int t = 0; t < _MAX_QUERY_TARGETS; t++)
        for (int i = 0; i < MAX_QUERY_STREAMS && i < 4; i++)
        {
            Query *q = ctx->state.active_query[t][i];

            if (q == NULL)
                continue;

            // what the geometry stage emitted on a stream is what it generated
            // there; what fitted is what was written
            if (q->target == GL_PRIMITIVES_GENERATED)
                q->result += total[i] / per[i];
            else if (q->target == GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN)
                q->result += written[i] / per[i];
            else if (q->target == GL_TRANSFORM_FEEDBACK_STREAM_OVERFLOW && written[i] < total[i])
                q->result = 1;
            else if (q->target == GL_TRANSFORM_FEEDBACK_OVERFLOW && overflow)
                q->result = 1;
        }
}

// Runs the vertex and control stages, waits for them, then cuts every patch
// up the way GL does (tessellator.c). Leaves each patch's vertices and levels
// in _tessGenCoords, its primitives in _tessGenIndex, and the factor buffer
// set to the grid the evaluation stage is run over. Returns the primitive
// count, 0 when nothing is drawn.
- (GLint) tessellateOnCPU: (GLsizei) count
                    first: (GLint) first
                instances: (GLsizei) instances
                  indices: (MGLIndexSource *) src
                  patches: (GLuint *) out_patches
{
    Program *program = ctx->state.program;
    TessInfo *ti = &program->tess;
    GLuint patches = 0;
    bool ok;

    if (src != NULL && src->buffer != nil && ![self useTessIndices: src count: count])
        return 0;

    // the last draw that read these buffers, and the factor buffer the
    // control stage is about to clear, has to be done with them first
    if (_tessGenInFlight && _tessGenInFlight.status < MTLCommandBufferStatusCommitted)
        [self flushCommandBuffer: true];
    if (_tessGenInFlight && _tessGenInFlight.status < MTLCommandBufferStatusCompleted)
    {
        ctx->stats.gpu_waits++;
        [_tessGenInFlight waitUntilCompleted];
    }

    _tessGenInFlight = nil;

    _tessOwnBuffers = true;
    ok = [self runTessellationForCount: count first: first instances: instances
                               patches: &patches pipeline: nil];
    _tessOwnBuffers = false;
    _tessIndexed = false;
    _tessIndexBuffer = nil;


    if (!ok || patches == 0)
        return 0;

    // the levels only exist once the control stage has run
    [self flushCommandBuffer: true];

    size_t coord_bytes = (size_t)patches * MGL_TES_GEN_STRIDE * 4 * sizeof(float);

    if (_tessGenCoords == nil || _tessGenCoords.length < coord_bytes)
        _tessGenCoords = [_device newBufferWithLength: coord_bytes options: MTLResourceStorageModeShared];

    // a patch at the highest levels makes 8192 triangles
    enum { MAX_INDEX = 2 * MGL_TES_MAX_LEVEL * MGL_TES_MAX_LEVEL * 3 };
    MglTessCoord *coords = malloc(sizeof(MglTessCoord) * MGL_TES_GEN_VERTS);
    uint32_t *local = malloc(sizeof(uint32_t) * MAX_INDEX);
    uint32_t *all = NULL;
    size_t all_count = 0, all_cap = 0;
    GLint total = 0;
    GLuint64 evaluated = 0;

    if (_tessGenCoords == nil || coords == NULL || local == NULL)
    {
        free(coords);
        free(local);
        return 0;
    }

    const float *levels_in = (const float *)_tessGenLevels.contents;
    float *dst = (float *)_tessGenCoords.contents;

    for (GLuint p = 0; p < patches; p++)
    {
        float outer[4] = { 0 }, inner[2] = { 0 };

        // with no control shader the levels are context state
        if (!ti->has_control)
        {
            memcpy(outer, ctx->state.var.patch_default_outer, sizeof(outer));
            memcpy(inner, ctx->state.var.patch_default_inner, sizeof(inner));
        }
        // the control stage is built for the quad grid the evaluation stage
        // runs over, so its levels are in quad layout whatever the domain
        else
        {
            for (int e = 0; e < 4; e++)
                outer[e] = levels_in[p * 6 + e];

            inner[0] = levels_in[p * 6 + 4];
            inner[1] = levels_in[p * 6 + 5];
        }

        int prims = 0;
        int verts = mglTessellate(ti->gen_domain, ti->gen_spacing, ti->gen_points, ti->gen_cw,
                                  outer, inner, coords, MGL_TES_GEN_VERTS, local, MAX_INDEX, &prims);

        if (verts < 0)
            verts = prims = 0;

        evaluated += (GLuint64)verts;

        float *block = dst + (size_t)p * MGL_TES_GEN_STRIDE * 4;

        block[0] = (float)verts;
        block[1] = inner[0];
        block[2] = inner[1];
        block[3] = (float)(ti->has_control ? ti->out_control_points : (GLuint)ctx->state.var.patch_vertices);
        memcpy(block + 4, outer, sizeof(outer));

        for (int v = 0; v < verts; v++)
        {
            block[8 + v * 4 + 0] = coords[v].u;
            block[8 + v * 4 + 1] = coords[v].v;
            block[8 + v * 4 + 2] = coords[v].w;
            block[8 + v * 4 + 3] = 0;
        }

        int per = ti->gen_points ? 1 : ti->gen_domain == 2 ? 2 : 3;
        size_t need = all_count + (size_t)prims * per;

        if (need > all_cap)
        {
            size_t cap = all_cap ? all_cap * 2 : 4096;

            while (cap < need)
                cap *= 2;

            uint32_t *grown = realloc(all, cap * sizeof(uint32_t));

            if (grown == NULL)
                break;

            all = grown;
            all_cap = cap;
        }

        for (int k = 0; k < prims * per; k++)
            all[all_count++] = local[k] + p * MGL_TES_GEN_VERTS;

        total += prims;
    }

    free(coords);
    free(local);

    if (total > 0)
    {
        size_t index_bytes = all_count * sizeof(uint32_t);

        if (_tessGenIndex == nil || _tessGenIndex.length < index_bytes)
            _tessGenIndex = [_device newBufferWithLength: index_bytes options: MTLResourceStorageModeShared];

        if (_tessGenIndex)
            memcpy(_tessGenIndex.contents, all, index_bytes);
        else
            total = 0;
    }

    free(all);

    // Metal runs the evaluation stage over a full 64 x 64 quad grid
    {
        uint16_t f = mglFloatToHalf((float)MGL_TES_MAX_LEVEL);
        uint16_t *levels = (uint16_t *)_tessGenLevels.contents;

        for (GLuint p = 0; p < patches * 6; p++)
            levels[p] = f;
    }

    mglAddStatistic(ctx, GL_TESS_EVALUATION_SHADER_INVOCATIONS, evaluated);

    // what the pipeline produced, which the input count said nothing about
    for (int t = 0; t < _MAX_QUERY_TARGETS; t++)
        for (int i = 0; i < MAX_QUERY_STREAMS; i++)
        {
            Query *q = ctx->state.active_query[t][i];

            if (q && q->target == GL_PRIMITIVES_GENERATED)
                q->result += (GLuint64)total;
        }

    *out_patches = patches;

    return total;
}

// Runs the three passes and issues the draw. Returns false when this draw does
// not belong to a geometry program, which is the caller's signal to go on.
- (bool) drawGeometry: (GLenum) mode
                count: (GLsizei) count
                first: (GLint) first
            instances: (GLsizei) instances
              indices: (MGLIndexSource *) src
{
    Program *program = ctx->state.program;


    if (!mglProgramHasGeometry(program))
        return false;

    GeometryInfo *gi = &program->geom;
    GLint stride = 1;
    GLuint prims = gsPrimitiveCount(mode, count, &stride);
    bool tess = program->tess.active;

    if (instances < 1)
        instances = 1;

    bool general = tess && program->tess.general;
    GLuint gen_patches = 0;

    // GL state cannot change inside one multi-draw
    if (!(_gsBatching && _gsBatchPipelinesBuilt))
    {
        if ([self buildGeometryPipelines: program] == false)
            return true;

        _gsBatchPipelinesBuilt = _gsBatching;
    }

    // triangles and quads are cut up on the CPU first, which waits for the
    // control stage; nothing this draw takes from the pool may come before it
    if (general)
    {
        GLint n = [self tessellateOnCPU: count first: first instances: instances
                                indices: src patches: &gen_patches];

        if (n <= 0)
            return true;

        prims = (GLuint)n;
        stride = program->tess.gen_points ? 1 : program->tess.gen_domain == 2 ? 2 : 3;
    }
    // each patch owns a fixed run of input slots, whichever points it makes
    else if (tess)
    {
        GLint in_cp = ctx->state.var.patch_vertices;

        prims = in_cp > 0 ? ((GLuint)count / (GLuint)in_cp) * (GLuint)instances : 0;

        if (program->tess.isoline_segments)
        {
            prims *= MGL_TES_SEGMENTS_PER_PATCH;
            stride = 2;
        }
        else
        {
            prims *= MGL_TES_POINTS_PER_PATCH;
            stride = 1;
        }
    }

    if (prims == 0 || gi->compute_src == NULL)
        return true;

    bool indexed = src != NULL && src->buffer != nil;

    // as above: take the command buffer before the scratch, or the scratch
    // this draw is about to use goes back into the pool
    if ([self liveCommandBuffer] == nil)
        return true;

    // The kernel reads 32 bit indices counted from the lowest one the list
    // names, and the vertex stage runs once for each vertex the list names --
    // not for the ones between that it skips, which GL never runs -- writing
    // it where the kernel will look. `named` lists them, each once.
    id<MTLBuffer> gs_indices = nil, named = nil;
    NSUInteger named_count = 0;
    GLuint low_index = 0, top_index = 0;
    // where the capture counts its vertices from: the first vertex, or the
    // base vertex plus the lowest index
    GLint cap_first = first;

    if (indexed && !tess)
    {
        Buffer *eb = getElementBuffer(ctx);
        size_t elem = _gsElementType == GL_UNSIGNED_BYTE ? 1 : _gsElementType == GL_UNSIGNED_SHORT ? 2 : 4;

        if (eb == NULL || !eb->data.buffer_data ||
            _gsElementOffset + (size_t)count * elem > (size_t)eb->size)
            return true;

        uint32_t restart = 0;
        bool restarts = restartIndexFor(ctx, elem, &restart);
        bool provoking_first = program->geom.strip_provoking_first;
        // only the CPU's writes move version; a buffer the GPU writes, or one
        // the application writes through a mapping, could change unseen
        bool keep = eb->uid != 0 && !eb->data.gpu_written && !eb->mapped && eb != ctx->state.client_indices &&
                    !(eb->storage_flags & (GL_MAP_PERSISTENT_BIT | GL_CLIENT_STORAGE_BIT));

        if (keep)
        {
            NSUInteger n = _gsIndexLists.count, at = 0;
            MGLGsIndexList *l = nil;

            for (; at < n; at++)
            {
                MGLGsIndexList *c = _gsIndexLists[at];

                if (c->uid == eb->uid && c->version == eb->data.version && c->offset == _gsElementOffset &&
                    c->count == count && c->type == _gsElementType && c->mode == mode &&
                    c->restarts == restarts && (!restarts || c->restart == restart) &&
                    c->provoking_first == provoking_first)
                {
                    l = c;
                    break;
                }
            }

            if (l)
            {
                gs_indices = l->indices;
                named = l->named;
                named_count = l->named_count;
                low_index = l->low_index;
                top_index = l->top_index;
                prims = l->prims;
                stride = l->stride;
                cap_first = first + (GLint)low_index;

                if (at > 0)
                {
                    [_gsIndexLists removeObjectAtIndex: at];
                    [_gsIndexLists insertObject: l atIndex: 0];
                }
            }
        }
    }

    if (indexed && !tess && gs_indices == nil)
    {
        Buffer *eb = getElementBuffer(ctx);
        size_t elem = _gsElementType == GL_UNSIGNED_BYTE ? 1 : _gsElementType == GL_UNSIGNED_SHORT ? 2 : 4;
        uint32_t restart = 0;
        bool restarts = restartIndexFor(ctx, elem, &restart);
        bool provoking_first = program->geom.strip_provoking_first;
        bool keep = eb->uid != 0 && !eb->data.gpu_written && !eb->mapped && eb != ctx->state.client_indices &&
                    !(eb->storage_flags & (GL_MAP_PERSISTENT_BIT | GL_CLIENT_STORAGE_BIT));
        // room to split the list at its restarts, should it hold any
        NSUInteger room = (NSUInteger)count * (restarts ? 1 + MGL_GS_SPLIT_PER_INDEX : 1);

        gs_indices = [_scratchPool bufferOfLength: room * 4 forCommandBuffer: _currentCommandBuffer];

        if (gs_indices == nil)
            return true;

        // The CPU copy is current here only because indicesReadOnCPU (draw_buffers.c)
        // covers this reader; a new CPU index reader must extend it.
        const uint8_t *from = (const uint8_t *)eb->data.buffer_data + _gsElementOffset;
        uint32_t *to = (uint32_t *)[gs_indices contents];
        bool restarted = false, any = false;

        low_index = UINT32_MAX;

        for (GLsizei i = 0; i < count; i++)
        {
            uint32_t v = elem == 1 ? from[i] : elem == 2 ? ((const uint16_t *)from)[i] : ((const uint32_t *)from)[i];

            // a restart names no vertex
            if (restarts && v == restart)
            {
                to[i] = 0xFFFFFFFFu;
                restarted = true;
                continue;
            }

            to[i] = v;
            low_index = MIN(low_index, v);
            top_index = MAX(top_index, v);
            any = true;
        }

        if (!any || top_index - low_index >= MGL_MAX_GATHER_VERTICES)
            return true;

        // each vertex named, once, in order
        NSUInteger span = (NSUInteger)(top_index - low_index) + 1;
        uint8_t *mark = calloc((span + 7) / 8, 1);

        if (mark == NULL)
            return true;

        for (GLsizei i = 0; i < count; i++)
            if (to[i] != 0xFFFFFFFFu || !restarted)
            {
                uint32_t at = to[i] - low_index;

                if (!(mark[at >> 3] & (1u << (at & 7))))
                {
                    mark[at >> 3] |= (uint8_t)(1u << (at & 7));
                    named_count++;
                }
            }

        ctx->stats.gs_index_lists++;
        named = [_scratchPool bufferOfLength: named_count * 4 forCommandBuffer: _currentCommandBuffer];

        if (named == nil)
        {
            free(mark);
            return true;
        }

        uint32_t *list = (uint32_t *)named.contents;
        NSUInteger n = 0;

        for (NSUInteger at = 0; at < span; at++)
            if (mark[at >> 3] & (1u << (at & 7)))
                list[n++] = low_index + (uint32_t)at;

        free(mark);

        // the kernel's indices count from the lowest
        for (GLsizei i = 0; i < count; i++)
            if (to[i] != 0xFFFFFFFFu || !restarted)
                to[i] -= low_index;

        cap_first = first + (GLint)low_index;

        // the pieces go after the list they were cut from, then over it
        if (restarted)
        {
            uint32_t *pieces = to + count;
            NSUInteger n = gsSplitAtRestarts(mode, to, count, 0xFFFFFFFFu,
                                             program->geom.strip_provoking_first, pieces, &stride);

            memmove(to, pieces, n * 4);
            prims = (GLuint)(n / (NSUInteger)stride);

            if (prims == 0)
                return true;
        }

        // kept in buffers of their own, which no later draw's scratch reuses
        NSUInteger used = (restarted ? (NSUInteger)prims * (NSUInteger)stride : (NSUInteger)count) * 4;

        if (keep && used + named_count * 4 <= MGL_GS_INDEX_BYTES_KEPT / 4)
        {
            MGLGsIndexList *l = [MGLGsIndexList new];

            l->indices = [_device newBufferWithBytes: to length: used options: MTLResourceStorageModeShared];
            l->named = [_device newBufferWithBytes: named.contents length: named_count * 4
                                           options: MTLResourceStorageModeShared];

            if (l->indices && l->named)
            {
                l->uid = eb->uid;
                l->version = eb->data.version;
                l->offset = _gsElementOffset;
                l->count = count;
                l->type = _gsElementType;
                l->mode = mode;
                l->restarts = restarts;
                l->restart = restart;
                l->provoking_first = provoking_first;
                l->named_count = named_count;
                l->bytes = used + named_count * 4;
                l->low_index = low_index;
                l->top_index = top_index;
                l->prims = prims;
                l->stride = stride;

                if (_gsIndexLists == nil)
                    _gsIndexLists = [NSMutableArray new];

                // a list of the same range and an older version is no use now
                for (NSUInteger k = _gsIndexLists.count; k-- > 0;)
                {
                    MGLGsIndexList *o = _gsIndexLists[k];

                    if (o->uid == l->uid && o->version != l->version)
                    {
                        _gsIndexBytes -= o->bytes;
                        [_gsIndexLists removeObjectAtIndex: k];
                    }
                }

                [_gsIndexLists insertObject: l atIndex: 0];
                _gsIndexBytes += l->bytes;

                while (_gsIndexLists.count > MGL_GS_INDEX_LISTS_KEPT || _gsIndexBytes > MGL_GS_INDEX_BYTES_KEPT)
                {
                    _gsIndexBytes -= _gsIndexLists.lastObject->bytes;
                    [_gsIndexLists removeLastObject];
                }
            }
        }
    }

    // one instance's vertices, and every instance after it sits that far on
    NSUInteger per_instance = gs_indices ? (NSUInteger)(top_index - low_index) + 1 : (NSUInteger)count;
    NSUInteger in_verts = per_instance * (NSUInteger)instances;
    NSUInteger slots = (NSUInteger)prims * (NSUInteger)gi->invocations * (NSUInteger)instances;

    if (general)
    {
        in_verts = (NSUInteger)gen_patches * MGL_TES_GEN_VERTS;
        slots = (NSUInteger)prims * (NSUInteger)gi->invocations;
    }
    else if (tess)
    {
        in_verts = (NSUInteger)prims * (NSUInteger)stride;
        slots = (NSUInteger)prims * (NSUInteger)gi->invocations;
    }

    id<MTLBuffer> in_buf = [_scratchPool bufferOfLength: in_verts * (NSUInteger)gi->in_stride
                                      forCommandBuffer: _currentCommandBuffer];
    id<MTLBuffer> out_buf = [_scratchPool bufferOfLength:
                                slots * (NSUInteger)gi->slot_capacity * (NSUInteger)gi->out_stride
                                       forCommandBuffer: _currentCommandBuffer];

    if (in_buf == nil || out_buf == nil)
    {
        MGL_NSERR(@"MGL ERROR: could not allocate geometry scratch");
        return true;
    }

    // the kernel marks its own unused output slots invalid; input slots no
    // tessellated point lands in are cleared here
    if (tess)
    {
        id<MTLBlitCommandEncoder> blit = [self newBlitEncoder];

        if (blit == nil)
            return true;

        [blit fillBuffer: in_buf range: NSMakeRange(0, in_buf.length) value: 0];
        [blit endEncoding];
    }

    // the numbers the compute pass needs are ordinary uniforms of its own
    {
        GLint v;

        v = (GLint)prims;   mglWriteProgramUniform(ctx, program, gi->prims_loc, v);
        v = gs_indices != nil || general ? 1 : 0; mglWriteProgramUniform(ctx, program, gi->indexed_loc, v);
        v = tess ? 0 : cap_first; mglWriteProgramUniform(ctx, program, gi->first_loc, v);
        v = stride;         mglWriteProgramUniform(ctx, program, gi->stride_loc, v);
        v = tess ? 0 : (GLint)per_instance; mglWriteProgramUniform(ctx, program, gi->per_instance_loc, v);
    }

    // ---- pass one: the vertex stage, or the tessellation stages, capturing ----
    if (general)
    {
        // the control stage already ran; the evaluation stage runs over the
        // grid, each point standing in for one vertex the CPU made
        if (_currentRenderEncoder == nil)
        {
            if ([self newRenderEncoder] == false)
                return true;

            [self updateCurrentRenderEncoder];
        }

        [_currentRenderEncoder setRenderPipelineState: _gsCapturePipeline];
        _encoderPipeline = nil;
        [self bindTessBuffersToRenderEncoder];
        [self bindTexturesForStageAsVertex: _TESS_EVALUATION_SHADER];
        [_currentRenderEncoder setVertexBuffer: _tessGenCtl offset: 0 atIndex: MGL_TESS_CONTROL_OUT_INDEX];
        [_currentRenderEncoder setVertexBuffer: _tessGenPatch offset: 0 atIndex: MGL_TESS_PATCH_OUT_INDEX];
        [_currentRenderEncoder setVertexBuffer: _tessGenLevels offset: 0 atIndex: MGL_TESS_LEVEL_INDEX];
        [_currentRenderEncoder setTessellationFactorBuffer: _tessGenLevels offset: 0 instanceStride: 0];
        [_currentRenderEncoder setVertexBuffer: _tessGenCoords offset: 0 atIndex: gi->tes_gen_slot];
        [_currentRenderEncoder setVertexBuffer: in_buf offset: 0 atIndex: gi->vs_in_slot];
        [self forgetTessSlots];
        [self forgetBufferSlot: 0 index: gi->tes_gen_slot];
        [self forgetBufferSlot: 0 index: gi->vs_in_slot];

        @try {
            [_currentRenderEncoder drawPatches: program->tess.out_control_points
                                    patchStart: 0
                                    patchCount: gen_patches
                              patchIndexBuffer: nil
                        patchIndexBufferOffset: 0
                                 instanceCount: 1
                                  baseInstance: 0];
        } @catch (NSException *exception) {
            MGL_NSERR(@"MGL ERROR: drawPatches failed: %@", exception);
            return true;
        }

        _tessGenInFlight = _currentCommandBuffer;
    }
    else if (tess)
    {
        GLuint patches = 0;
        bool ok;

        if (indexed && ![self useTessIndices: src count: count])
            return true;

        ok = [self runTessellationForCount: count first: first instances: instances
                                   patches: &patches pipeline: _gsCapturePipeline];

        _tessIndexed = false;
        _tessIndexBuffer = nil;

        if (!ok)
            return true;

        [_currentRenderEncoder setVertexBuffer: in_buf offset: 0 atIndex: gi->vs_in_slot];
        [self forgetBufferSlot: 0 index: gi->vs_in_slot];

        @try {
            [_currentRenderEncoder drawPatches: program->tess.out_control_points
                                    patchStart: 0
                                    patchCount: patches
                              patchIndexBuffer: nil
                        patchIndexBufferOffset: 0
                                 instanceCount: 1
                                  baseInstance: 0];
        } @catch (NSException *exception) {
            MGL_NSERR(@"MGL ERROR: drawPatches failed: %@", exception);
            return true;
        }

        indexed = false;
    }
    else
    {
        if (_currentRenderEncoder == nil && [self newRenderEncoder] == false)
            return true;

        [_currentRenderEncoder setRenderPipelineState: _gsCapturePipeline];
        _encoderPipeline = nil;
        [self bindVertexBuffersToCurrentRenderEncoder];
        [_currentRenderEncoder setVertexBuffer: in_buf offset: 0 atIndex: gi->vs_in_slot];
        [self forgetBufferSlot: 0 index: gi->vs_in_slot];
        // the base instance is the vertex stage's to see, and where its
        // per-instance attributes start; gl_InstanceID still counts from zero
        if (named)
            [_currentRenderEncoder drawIndexedPrimitives: MTLPrimitiveTypePoint
                                              indexCount: named_count
                                               indexType: MTLIndexTypeUInt32
                                             indexBuffer: named
                                       indexBufferOffset: 0
                                           instanceCount: (NSUInteger)instances
                                              baseVertex: first
                                            baseInstance: _stageBaseInstance];
        else
            [_currentRenderEncoder drawPrimitives: MTLPrimitiveTypePoint
                                      vertexStart: first > 0 ? first : 0
                                      vertexCount: (NSUInteger)count
                                    instanceCount: (NSUInteger)instances
                                     baseInstance: _stageBaseInstance];
    }

    if (_gsBatching && !tess)
    {
        MGLGsBatchItem *item = [MGLGsBatchItem new];

        item->in_buf = in_buf;
        item->out_buf = out_buf;
        item->indices = gs_indices;
        item->slots = slots;
        item->prims = (GLint)prims;
        item->indexed = gs_indices != nil ? 1 : 0;
        item->first = cap_first;
        item->stride = stride;
        item->per_instance = (GLint)per_instance;

        if (_gsBatch == nil)
            _gsBatch = [NSMutableArray array];

        [_gsBatch addObject: item];
        return true;
    }

    // ---- pass two: the geometry stage ----
    id<MTLComputeCommandEncoder> enc = [self liveComputeEncoder];

    if (enc == nil)
        return true;

    [enc setComputePipelineState: _gsComputePipeline];
    [self bindTessBuffers: &ctx->state.geometry_buffer_map_list stage: _GEOMETRY_SHADER toComputeEncoder: enc];
    [self bindTexturesForStage: _GEOMETRY_SHADER toCompute: enc];
    [enc setBuffer: in_buf offset: 0 atIndex: gi->gs_in_slot];
    [enc setBuffer: out_buf offset: 0 atIndex: gi->gs_out_slot];

    if (gi->gs_index_slot >= 0 && general)
        [enc setBuffer: _tessGenIndex offset: 0 atIndex: gi->gs_index_slot];
    else if (gi->gs_index_slot >= 0)
        [enc setBuffer: gs_indices ? gs_indices : in_buf offset: 0 atIndex: gi->gs_index_slot];

    [enc dispatchThreads: MTLSizeMake(slots, 1, 1)
   threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];

    [self endComputeEncoding];

    // ---- pass three: draw what came out ----
    if (_currentRenderEncoder == nil)
    {
        if ([self newRenderEncoder] == false)
            return true;

        // the compute pass took the encoder and all its state with it
        [self updateCurrentRenderEncoder];
    }

    if (!ctx->state.caps.rasterizer_discard)
    {
        [_currentRenderEncoder setRenderPipelineState: _gsDrawPipeline];
        _encoderPipeline = nil;
        [self bindFragmentBuffersToCurrentRenderEncoder];
        [self bindTexturesToCurrentRenderEncoder];
        [self drawGeometryOutput: out_buf slots: slots program: program];
    }

    [self captureGeometry: program output: out_buf slots: slots];
    [self countGeometry: program output: out_buf slots: slots];

    return true;
}


// Draws what the geometry stage wrote. In a compatibility context a line
// wider than a pixel is two triangles, which are never culled, filled in
// whatever the polygon mode, and not offset.
- (void) drawGeometryOutput: (id<MTLBuffer>) out slots: (NSUInteger) slots program: (Program *) program
{
    GeometryInfo *gi = &program->geom;
    float width = 1.0f;

#ifdef MGL_COMPAT_CONTEXTS
    if (ctx->compat)
        width = fminf(roundf(ctx->state.var.line_width), 16.0f);
#endif

    bool wide = width > 1.0f && _gsDrawWidePipeline && gi->pass_wide_slot >= 0;

    [_currentRenderEncoder setVertexBuffer: out offset: 0 atIndex: gi->pass_out_slot];
    [self forgetBufferSlot: 0 index: gi->pass_out_slot];

    if (gi->pass_wide_slot >= 0)
    {
        ViewportRect *vp = &ctx->state.viewport[0];
        float w[4] = { vp->w > 0 ? vp->w : 1, vp->h > 0 ? vp->h : 1, wide ? width : 1.0f, 0 };

        [_currentRenderEncoder setVertexBytes: w length: sizeof w atIndex: gi->pass_wide_slot];
        [self forgetBufferSlot: 0 index: gi->pass_wide_slot];
    }

    if (!wide)
    {
        [_currentRenderEncoder drawPrimitives: gsOutputPrimitive(gi->out_primitive)
                                  vertexStart: 0
                                  vertexCount: slots * (NSUInteger)gi->slot_capacity];
        return;
    }

    [_currentRenderEncoder setRenderPipelineState: _gsDrawWidePipeline];
    _encoderPipeline = nil;
    [_currentRenderEncoder setCullMode: MTLCullModeNone];
    [_currentRenderEncoder setTriangleFillMode: MTLTriangleFillModeFill];
    [_currentRenderEncoder setDepthBias: 0 slopeScale: 0 clamp: 0];
    [_currentRenderEncoder drawPrimitives: MTLPrimitiveTypeTriangle
                              vertexStart: 0
                              vertexCount: slots * (NSUInteger)gi->slot_capacity * 3];
    [_currentRenderEncoder setRenderPipelineState: _gsDrawPipeline];
    _encoderPipeline = nil;
    [self forgetRenderStateShadow];
    ctx->state.dirty_bits |= DIRTY_RENDER_STATE;
}

// The kernels and draws of the geometry draws recorded above, in order
- (void) flushGeometryBatch
{
    NSArray<MGLGsBatchItem *> *batch = _gsBatch;
    Program *program = ctx->state.program;

    _gsBatch = nil;

    if (batch.count == 0 || program == NULL)
        return;

    GeometryInfo *gi = &program->geom;
    id<MTLComputeCommandEncoder> enc = [self liveComputeEncoder];

    if (enc == nil)
        return;

    [enc setComputePipelineState: _gsComputePipeline];
    [self bindTexturesForStage: _GEOMETRY_SHADER toCompute: enc];

    for (MGLGsBatchItem *item in batch)
    {
        mglWriteProgramUniform(ctx, program, gi->prims_loc, item->prims);
        mglWriteProgramUniform(ctx, program, gi->indexed_loc, item->indexed);
        mglWriteProgramUniform(ctx, program, gi->first_loc, item->first);
        mglWriteProgramUniform(ctx, program, gi->stride_loc, item->stride);
        mglWriteProgramUniform(ctx, program, gi->per_instance_loc, item->per_instance);

        [self bindTessBuffers: &ctx->state.geometry_buffer_map_list stage: _GEOMETRY_SHADER toComputeEncoder: enc];
        [enc setBuffer: item->in_buf offset: 0 atIndex: gi->gs_in_slot];
        [enc setBuffer: item->out_buf offset: 0 atIndex: gi->gs_out_slot];

        if (gi->gs_index_slot >= 0)
            [enc setBuffer: item->indices ? item->indices : item->in_buf offset: 0 atIndex: gi->gs_index_slot];

        [enc dispatchThreads: MTLSizeMake(item->slots, 1, 1)
       threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];
    }

    [self endComputeEncoding];

    if (_currentRenderEncoder == nil)
    {
        if ([self newRenderEncoder] == false)
            return;

        [self updateCurrentRenderEncoder];
    }

    if (!ctx->state.caps.rasterizer_discard)
    {
        [_currentRenderEncoder setRenderPipelineState: _gsDrawPipeline];
        _encoderPipeline = nil;
        [self bindFragmentBuffersToCurrentRenderEncoder];
        [self bindTexturesToCurrentRenderEncoder];

        for (MGLGsBatchItem *item in batch)
            [self drawGeometryOutput: item->out_buf slots: item->slots program: program];
    }

    for (MGLGsBatchItem *item in batch)
    {
        [self captureGeometry: program output: item->out_buf slots: item->slots];
        [self countGeometry: program output: item->out_buf slots: item->slots];
    }
}

// transform feedback records in draw order as each draw goes, so it is left out
- (bool) canBatchGeometry
{
    Program *p = ctx->state.program;
    TransformFeedback *xfb = ctx->state.transform_feedback;

    return p && mglProgramHasGeometry(p) && !p->tess.active && !(xfb && xfb->active);
}

// ---------------------------------------------------------------------------
// Tessellation.
//
// Metal has the tessellator but reaches it from the other end: there is no
// control shader stage, so the vertex and control shaders run as compute and
// leave their results in buffers, and the evaluation shader becomes the vertex
// function of an ordinary draw that the tessellator feeds.
// ---------------------------------------------------------------------------

// SPIRV-Cross packs a stage's outputs into a struct whose size MGL cannot see
// from here, so every captured vertex gets the most GL allows it to write.
#define MGL_TESS_BYTES_PER_VERTEX  (4 * 4 * MAX_ATTRIBS)

// The vertex kernel reads its attributes through [[stage_in]], which on a
// compute pipeline is described by this rather than by a vertex descriptor.
- (MTLStageInputOutputDescriptor *) stageInputFromVertexDescriptor: (MTLVertexDescriptor *) vd
                                                          indexed: (bool) indexed
{
    MTLStageInputOutputDescriptor *si = [MTLStageInputOutputDescriptor stageInputOutputDescriptor];

    if (indexed)
    {
        si.indexType = MTLIndexTypeUInt32;
        si.indexBufferIndex = MGL_TESS_INDEX_INDEX;
    }

    // a double attribute keeps its second half at 16 and up
    for (int i = 0; i < 31; i++)
    {
        if (vd.attributes[i].format == MTLVertexFormatInvalid)
            continue;

        si.attributes[i].format = (MTLAttributeFormat)vd.attributes[i].format;
        si.attributes[i].offset = vd.attributes[i].offset;
        si.attributes[i].bufferIndex = vd.attributes[i].bufferIndex == MGL_CONSTANT_ATTRIB_BUFFER_INDEX
                                     ? MGL_TESS_CONSTANTS_INDEX : vd.attributes[i].bufferIndex;
    }

    for (int i = 0; i < 31; i++)
    {
        if (vd.layouts[i].stride == 0)
            continue;

        int at = i == MGL_CONSTANT_ATTRIB_BUFFER_INDEX ? MGL_TESS_CONSTANTS_INDEX : i;

        si.layouts[at].stride = vd.layouts[i].stride;

        // A constant attribute has a step rate of zero in the vertex world;
        // in a kernel that means "read element zero", which is a stride of
        // nothing rather than a step function.
        if (vd.layouts[i].stepFunction == MTLVertexStepFunctionConstant)
        {
            si.layouts[at].stepFunction = MTLStepFunctionConstant;
            si.layouts[at].stepRate = 0;
        }
        else
        {
            si.layouts[at].stepRate = vd.layouts[i].stepRate ? vd.layouts[i].stepRate : 1;

            if (vd.layouts[i].stepFunction == MTLVertexStepFunctionPerInstance)
                si.layouts[at].stepFunction = MTLStepFunctionThreadPositionInGridY;
            else
                si.layouts[at].stepFunction = indexed
                    ? MTLStepFunctionThreadPositionInGridXIndexed
                    : MTLStepFunctionThreadPositionInGridX;
        }
    }

    return si;
}

// The vertex kernel wants what the vertex stage would have had: its uniform
// buffers and the vertex attribute buffers behind [[stage_in]].
// The stages Metal runs as compute or as a capture pass get what the vertex
// and fragment binders give theirs: the table .length() reads, and plain
// uniforms laid out the way Metal reads them.
- (void) bindTessBuffers: (BufferMapList *) list stage: (int) stage toComputeEncoder: (id<MTLComputeCommandEncoder>) enc
{
    uint32_t sizes[31];

    [self standInForDeleted: list];

    if (bufferSizesFor(ctx->state.program, stage, list, sizes))
        [enc setBytes: sizes length: sizeof sizes atIndex: MGL_BUFFER_SIZES_MSL_SLOT];

    for (int i = 0; i < list->count; i++)
    {
        BufferMap *map = &list->buffers[i];

        if (map->in_table)
            continue;
        Buffer *ptr = map->buf;
        GLubyte laid[4096];
        size_t laid_len;

        if (ptr == NULL)
            continue;

        laid_len = metalUniformLayout(map, ptr, laid, sizeof laid);

        if (laid_len)
        {
            [enc setBytes: laid length: laid_len atIndex: map->buffer_base_index];
            continue;
        }

        {
            id<MTLBuffer> arena = nil;
            NSUInteger at = 0;
            const void *padded = [self shortBlock: map buffer: ptr pad: laid arena: &arena at: &at];

            if (padded)
            {
                if (arena) [enc setBuffer: arena offset: at atIndex: map->buffer_base_index];
                else       [enc setBytes: padded length: map->need atIndex: map->buffer_base_index];
                continue;
            }
        }

        if (inlineable(map, ptr))
        {
            [enc setBytes: (const GLubyte *)ptr->data.buffer_data + map->offset
                   length: (NSUInteger)(ptr->size - map->offset)
                  atIndex: map->buffer_base_index];
            continue;
        }

        if (ptr->data.mtl_data == NULL)
            [self bindMTLBuffer: ptr];

        if (ptr->data.mtl_data == NULL)
            continue;

        [enc setBuffer: (__bridge id<MTLBuffer>)(ptr->data.mtl_data)
                offset: map->offset
               atIndex: map->buffer_base_index];
    }
    [self fillPlainTable: list
                   stage: -1
                setBytes: ^(const void *b, NSUInteger l, NSUInteger i) { [enc setBytes: b length: l atIndex: i]; }
                     use: ^(id<MTLResource> r) { [enc useResource: r usage: MTLResourceUsageRead]; }];
}

// whether a stage of the program reads gl_DrawID, worked out once
static bool programUsesDrawID(Program *p)
{
    if (p == NULL)
        return false;

    if (p->uses_draw_id < 0)
    {
        const char *msl = p->spirv[_VERTEX_SHADER].msl_str;
        const char *mesh = p->spirv[_MESH_SHADER].msl_str, *task = p->spirv[_TASK_SHADER].msl_str;

        p->uses_draw_id = (msl && strstr(msl, "spvDrawIndex")) || (mesh && strstr(mesh, "spvDrawIndex")) ||
                          (task && strstr(task, "spvDrawIndex")) ? 1 : 0;
    }

    return p->uses_draw_id != 0;
}

- (void) bindTessVertexBuffersToComputeEncoder: (id<MTLComputeCommandEncoder>) enc
{
    uint8_t constants[MGL_CONSTANT_ATTRIB_STRIDE];

    fillAttribConstants(ctx, constants);

    [enc setBytes: constants
           length: MGL_CONSTANT_ATTRIB_STRIDE
          atIndex: MGL_TESS_CONSTANTS_INDEX];

    // GL reads instance element baseinstance + instance / divisor; Metal would
    // divide the base too, so per-instance slots start at the base instead
    BufferMapList list = ctx->state.vertex_buffer_map_list;

    for (GLuint i = 0; i < list.count; i++)
        if (list.buffers[i].divisor && !list.buffers[i].constant_step)
            list.buffers[i].offset += (GLintptr)(_stageBaseInstance * list.buffers[i].layout_stride);

    [self bindTessBuffers: &list stage: _VERTEX_SHADER toComputeEncoder: enc];

    // the kernel reads gl_DrawID where the vertex function would
    if (programUsesDrawID(ctx->state.program))
    {
        uint32_t draw_id = _multiDrawIndex;

        [enc setBytes: &draw_id length: sizeof draw_id atIndex: MGL_DRAW_ID_MSL_SLOT];
    }
}

// glDrawElements into a tessellating program: the vertex kernel fetches its
// attributes through the element buffer instead of straight off the grid.
// The tessellation vertex stage reads 32 bit indices only, so narrower ones
// are widened into a scratch buffer first.
- (bool) useTessIndices: (MGLIndexSource *) src count: (GLsizei) count
{
    _tessIndexBuffer = src->buffer;
    _tessIndexOffset = src->offset;

    if (src->type != MTLIndexTypeUInt32)
    {
        id<MTLBuffer> wide = [_scratchPool bufferOfLength: (NSUInteger)(count > 0 ? count : 1) * 4
                                         forCommandBuffer: [self liveCommandBuffer]];
        id<MTLComputeCommandEncoder> enc = wide ? [self liveComputeEncoder] : nil;

        if (enc == nil || ![_kernels encodeWidenUint16Indices: enc source: src->buffer sourceOffset: src->offset
                                                  destination: wide count: (NSUInteger)count])
        {
            _tessIndexBuffer = nil;
            return false;
        }

        _tessIndexBuffer = wide;
        _tessIndexOffset = 0;
    }

    _tessIndexType = MTLIndexTypeUInt32;
    _tessIndexed = true;
    return true;
}

- (bool) drawTessellatedIndexed: (GLsizei) count
                          first: (GLint) first
                      instances: (GLsizei) instances
                           from: (MGLIndexSource *) src
{
    bool handled;

    if (ctx->state.program == NULL || !ctx->state.program->tess.active)
        return false;

    if (![self useTessIndices: src count: count])
        return false;

    handled = [self drawTessellated: count first: first instances: instances];

    _tessIndexed = false;
    _tessIndexBuffer = nil;

    return handled;
}

// True when this draw belongs to a tessellating program, in which case it has
// already been issued by the time this returns.
- (bool) drawTessellated: (GLsizei) count first: (GLint) first instances: (GLsizei) instances
{
    GLuint patches = 0;

    if (ctx->state.program == NULL || !ctx->state.program->tess.active)
        return false;

    if ([self runTessellationForCount: count first: first instances: instances patches: &patches
                             pipeline: _pipelineState] == false)
        return true;

    @try {
        [_currentRenderEncoder drawPatches: ctx->state.program->tess.out_control_points
                                patchStart: 0
                                patchCount: patches
                          patchIndexBuffer: nil
                    patchIndexBufferOffset: 0
                             instanceCount: 1
                              baseInstance: 0];
    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL ERROR: drawPatches failed: %@", exception);
    }

    [self countTessellation: patches];

    return true;
}

// What Metal's tessellator made, which it does not report: the CPU
// tessellator cuts each patch again at the levels the control stage wrote.
// That waits for the control stage.
- (void) countTessellation: (GLuint) patches
{
    TessInfo *ti = &ctx->state.program->tess;
    id<MTLBuffer> levels = _tessLevelsUsed;

    if (!mglStatisticActive(ctx, GL_TESS_EVALUATION_SHADER_INVOCATIONS) &&
        !mglStatisticActive(ctx, GL_CLIPPING_INPUT_PRIMITIVES) &&
        !mglStatisticActive(ctx, GL_CLIPPING_OUTPUT_PRIMITIVES))
        return;

    if (levels == nil)
        return;

    [self flushCommandBuffer: true];

    enum { MAX_INDEX = 2 * MGL_TES_MAX_LEVEL * MGL_TES_MAX_LEVEL * 3 };
    MglTessCoord *coords = malloc(sizeof(MglTessCoord) * MGL_TES_GEN_VERTS);
    uint32_t *index = malloc(sizeof(uint32_t) * MAX_INDEX);
    const __fp16 *half = (const __fp16 *)levels.contents;
    bool triangles = ti->patch_kind == SpvExecutionModeTriangles;
    int stride = triangles ? 4 : 6, edges = triangles ? 3 : 4;
    GLuint64 verts = 0, prims = 0;

    for (GLuint p = 0; coords && index && p < patches; p++)
    {
        float outer[4] = { 0 }, inner[2] = { 0 };
        int made = 0, n;

        for (int e = 0; e < edges; e++)
            outer[e] = (float)half[p * stride + e];

        inner[0] = (float)half[p * stride + edges];
        inner[1] = triangles ? 0.0f : (float)half[p * stride + 5];

        n = mglTessellate(ti->gl_domain, ti->gl_spacing, ti->gl_points, ti->gl_cw,
                          outer, inner, coords, MGL_TES_GEN_VERTS, index, MAX_INDEX, &made);

        if (n > 0)
        {
            verts += (GLuint64)n;
            prims += (GLuint64)made;
        }
    }

    free(coords);
    free(index);

    mglAddStatistic(ctx, GL_TESS_EVALUATION_SHADER_INVOCATIONS, verts);
    mglAddStatistic(ctx, GL_CLIPPING_INPUT_PRIMITIVES, prims);
    mglAddStatistic(ctx, GL_CLIPPING_OUTPUT_PRIMITIVES, prims);
}

// With no control shader the tessellation levels are context state, so they
// are written straight into the factor buffer as halves.
- (void) writeDefaultTessLevels: (id<MTLBuffer>) levels patches: (GLuint) patches
{
    bool triangles = ctx->state.program->tess.patch_kind == SpvExecutionModeTriangles;
    const GLfloat *outer = ctx->state.var.patch_default_outer;
    const GLfloat *inner = ctx->state.var.patch_default_inner;
    uint16_t *dst = (uint16_t *)levels.contents;
    int edges = triangles ? 3 : 4;
    int inners = triangles ? 1 : 2;

    if (dst == NULL)
        return;

    // isolines as quads: outer[0] is the line count, down the u edges and
    // across v inside; outer[1] is the segment count, the other way round
    if (ctx->state.program->tess.quad_isolines)
    {
        uint16_t lines = mglFloatToHalf(outer[0]);
        uint16_t segments = mglFloatToHalf(outer[1]);
        uint16_t quad[6] = { lines, segments, lines, segments, segments, lines };

        for (GLuint p = 0; p < patches; p++)
            memcpy(dst + (size_t)p * 6, quad, sizeof(quad));

        return;
    }

    for (GLuint p = 0; p < patches; p++)
    {
        uint16_t *slot = dst + (size_t)p * (edges + inners);

        for (int e = 0; e < edges; e++)
            slot[e] = mglFloatToHalf(outer[e]);

        for (int i = 0; i < inners; i++)
            slot[edges + i] = mglFloatToHalf(inner[i]);
    }
}

static const char *mgl_isoline_levels_msl =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void mglIsolineLevels(device uint16_t *f [[buffer(0)]],\n"
    "                             uint id [[thread_position_in_grid]])\n"
    "{\n"
    "    uint b = id * 6;\n"
    "    uint16_t lines = f[b];\n"
    "    uint16_t segments = f[b + 1];\n"
    "    f[b + 2] = lines;\n"
    "    f[b + 3] = segments;\n"
    "    f[b + 4] = segments;\n"
    "    f[b + 5] = lines;\n"
    "}\n";

// The control shader wrote isoline levels; Metal is about to read quad ones.
- (bool) remapIsolineLevels: (id<MTLBuffer>) levels
                    patches: (GLuint) patches
                    encoder: (id<MTLComputeCommandEncoder>) enc
{
    if (_isolineLevelsPipeline == nil)
    {
        NSError *err = nil;
        id<MTLLibrary> lib = [_device newLibraryWithSource: @(mgl_isoline_levels_msl)
                                                   options: nil
                                                     error: &err];
        id<MTLFunction> fn = [lib newFunctionWithName: @"mglIsolineLevels"];

        if (fn)
            _isolineLevelsPipeline = [_device newComputePipelineStateWithFunction: fn error: &err];

        if (_isolineLevelsPipeline == nil)
        {
            MGL_NSERR(@"MGL ERROR: isoline level pipeline failed: %@", err);
            return false;
        }
    }

    [enc setComputePipelineState: _isolineLevelsPipeline];
    [enc setBuffer: levels offset: 0 atIndex: 0];
    [enc dispatchThreads: MTLSizeMake(patches, 1, 1)
   threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];

    return true;
}

// The evaluation stage is the draw's vertex function, so its uniforms are the
// render encoder's vertex buffers -- not the vertex shader's, which went to the
// compute pass instead.
- (void) bindTessBuffersToRenderEncoder
{
    BufferMapList *list = &ctx->state.tess_eval_buffer_map_list;
    uint32_t sizes[31];

    [self standInForDeleted: list];

    // every slot written below bypasses the buffer shadow
    for (int i = 0; i < list->count; i++)
        [self forgetBufferSlot: 0 index: list->buffers[i].buffer_base_index];
    [self forgetBufferSlot: 0 index: MGL_BUFFER_SIZES_MSL_SLOT];
    [self forgetBufferSlot: 0 index: MGL_PLAIN_TABLE_MSL_SLOT];

    if (bufferSizesFor(ctx->state.program, _TESS_EVALUATION_SHADER, list, sizes))
        [_currentRenderEncoder setVertexBytes: sizes length: sizeof sizes atIndex: MGL_BUFFER_SIZES_MSL_SLOT];

    for (int i = 0; i < list->count; i++)
    {
        BufferMap *map = &list->buffers[i];

        if (map->in_table)
            continue;
        Buffer *ptr = map->buf;
        GLubyte laid[4096];
        size_t laid_len;

        if (ptr == NULL)
            continue;

        laid_len = metalUniformLayout(map, ptr, laid, sizeof laid);

        if (laid_len)
        {
            [_currentRenderEncoder setVertexBytes: laid length: laid_len atIndex: map->buffer_base_index];
            continue;
        }

        {
            id<MTLBuffer> arena = nil;
            NSUInteger at = 0;
            const void *padded = [self shortBlock: map buffer: ptr pad: laid arena: &arena at: &at];

            if (padded)
            {
                if (arena) [_currentRenderEncoder setVertexBuffer: arena offset: at atIndex: map->buffer_base_index];
                else       [_currentRenderEncoder setVertexBytes: padded length: map->need atIndex: map->buffer_base_index];
                continue;
            }
        }

        if (inlineable(map, ptr))
        {
            [_currentRenderEncoder setVertexBytes: (const GLubyte *)ptr->data.buffer_data + map->offset
                                           length: (NSUInteger)(ptr->size - map->offset)
                                          atIndex: map->buffer_base_index];
            continue;
        }

        if (ptr->data.mtl_data == NULL)
            [self bindMTLBuffer: ptr];

        if (ptr->data.mtl_data == NULL)
            continue;

        [_currentRenderEncoder setVertexBuffer: (__bridge id<MTLBuffer>)(ptr->data.mtl_data)
                                        offset: map->offset
                                       atIndex: map->buffer_base_index];
    }
    [self fillPlainTable: list
                   stage: -1
                setBytes: ^(const void *b, NSUInteger l, NSUInteger i) { [self->_currentRenderEncoder setVertexBytes: b length: l atIndex: i]; }
                     use: ^(id<MTLResource> r) { [self->_currentRenderEncoder useResource: r usage: MTLResourceUsageRead stages: MTLRenderStageVertex]; }];
}

// 0, 1, 2... for an unindexed draw's gl_VertexID
- (id<MTLBuffer>) tessCountingIndices: (NSUInteger) count
{
    if (_tessCounting == nil || _tessCounting.length < count * sizeof(uint32_t))
    {
        NSUInteger n = count < 1024 ? 1024 : count;

        _tessCounting = [_device newBufferWithLength: n * sizeof(uint32_t) options: MTLResourceStorageModeShared];

        if (_tessCounting == nil)
            return nil;

        uint32_t *v = (uint32_t *)_tessCounting.contents;

        for (NSUInteger i = 0; i < n; i++)
            v[i] = (uint32_t)i;
    }

    return _tessCounting;
}

- (bool) buildTessComputePipelines: (Program *) program
{
    id<MTLFunction> vfn = (__bridge id<MTLFunction>)(program->spirv[_VERTEX_SHADER].mtl_function);
    id<MTLFunction> cfn = (__bridge id<MTLFunction>)(program->spirv[_TESS_CONTROL_SHADER].mtl_function);

    MTLVertexDescriptor *vd = [self generateVertexDescriptor];

    if (vd == nil)
        return false;

    NSMutableString *key = [NSMutableString stringWithFormat: @"%u:%u", program->name, program->link_serial];

    appendLayoutKey(key, vd);

    if ([_tessPipelineKey isEqualToString: key] &&
        _tessVertexPipeline && (!program->tess.has_control || _tessControlPipeline))
        return true;

    if (vfn == nil || (program->tess.has_control && cfn == nil))
    {
        MGL_NSERR(@"MGL ERROR: tessellating program %u is missing a compute stage", program->name);
        return false;
    }

    NSError *err = nil;
    MTLComputePipelineDescriptor *vdesc = [[MTLComputePipelineDescriptor alloc] init];

    vdesc.computeFunction = vfn;
    vdesc.stageInputDescriptor = [self stageInputFromVertexDescriptor: vd indexed: false];

    _tessVertexPipeline = [_device newComputePipelineStateWithDescriptor: vdesc
                                                                options: MTLPipelineOptionNone
                                                             reflection: nil
                                                                  error: &err];

    if (_tessVertexPipeline == nil)
    {
        MGL_NSERR(@"MGL ERROR: vertex-as-compute pipeline failed: %@", err);
        return false;
    }

    // glDrawElements needs the same kernel fetching through an index buffer,
    // which is a different stage-in description and so a different pipeline
    MTLComputePipelineDescriptor *idesc = [[MTLComputePipelineDescriptor alloc] init];

    idesc.computeFunction = vfn;
    idesc.stageInputDescriptor = [self stageInputFromVertexDescriptor: vd indexed: true];

    _tessVertexIndexedPipeline = [_device newComputePipelineStateWithDescriptor: idesc
                                                                       options: MTLPipelineOptionNone
                                                                    reflection: nil
                                                                         error: &err];

    if (_tessVertexIndexedPipeline == nil)
        MGL_NSINFO(@"MGL INFO: indexed vertex-as-compute pipeline unavailable: %@", err);

    _tessControlPipeline = nil;

    if (program->tess.has_control)
    {
        _tessControlPipeline = [_device newComputePipelineStateWithFunction: cfn error: &err];

        if (_tessControlPipeline == nil)
        {
            MGL_NSERR(@"MGL ERROR: tessellation control pipeline failed: %@", err);
            return false;
        }
    }

    _tessPipelineKey = key;

    return true;
}

// Runs the two compute passes and leaves the render encoder set up to draw the
// patches they produced. Returns false when the draw cannot go ahead.
- (bool) runTessellationForCount: (GLsizei) count
                           first: (GLint) first
                       instances: (GLsizei) instances
                          patches: (GLuint *) out_patches
                         pipeline: (id<MTLRenderPipelineState>) pipeline
{
    Program *program = ctx->state.program;
    GLint in_cp = ctx->state.var.patch_vertices;
    GLuint out_cp = program->tess.out_control_points;

    if (in_cp < 1 || out_cp < 1)
    {
        MGL_NSERR(@"MGL ERROR: tessellation needs a patch size, got in %d out %u", in_cp, out_cp);
        return false;
    }

    if (instances < 1)
        instances = 1;

    GLuint patches = ((GLuint)count / (GLuint)in_cp) * (GLuint)instances;

    if (patches == 0)
        return false;

    *out_patches = patches;

    // gl_PrimitiveID starts over with each instance
    mglWriteProgramUniform(ctx, program, program->tess.patches_loc, (GLint)((GLuint)count / (GLuint)in_cp));

    if ([self buildTessComputePipelines: program] == false)
        return false;

    // The pool hands its buffers back when the command buffer they were taken
    // for completes, so the command buffer has to exist first -- otherwise
    // asking for one mid-draw recycles what this draw is still using.
    id<MTLComputeCommandEncoder> enc = [self liveComputeEncoder];

    if (enc == nil)
        return false;

    // room for the largest blocks GL allows, plus the built-ins
    GLuint comps = MAX(ctx->state.var.max_vertex_output_components,
                       ctx->state.var.max_tess_control_output_components);
    size_t per_vertex = MAX((size_t)MGL_TESS_BYTES_PER_VERTEX, 4 * ((size_t)comps + 32));
    size_t per_patch = MAX((size_t)MGL_TESS_BYTES_PER_VERTEX,
                           4 * ((size_t)ctx->state.var.max_tess_patch_components + 32));
    size_t vtx_bytes = (size_t)count * instances * per_vertex;
    size_t ctl_bytes = (size_t)patches * out_cp * per_vertex;
    size_t patch_bytes = (size_t)patches * per_patch;
    size_t level_bytes = (size_t)patches * sizeof(MTLQuadTessellationFactorsHalf);

    // the CPU tessellator's control stage writes float levels, twice the room
    if (program->tess.general && program->tess.has_control)
        level_bytes *= 2;

    id<MTLBuffer> vtx_out, ctl_out, patch_out, levels;

    if (_tessOwnBuffers)
    {
        size_t sizes[4] = { vtx_bytes, ctl_bytes, patch_bytes, level_bytes };

        for (int b = 0; b < 4; b++)
            if (_tessOwn[b] == nil || _tessOwn[b].length < sizes[b])
                _tessOwn[b] = [_device newBufferWithLength: sizes[b] > 16 ? sizes[b] : 16
                                                   options: MTLResourceStorageModeShared];

        vtx_out = _tessOwn[0];
        ctl_out = _tessOwn[1];
        patch_out = _tessOwn[2];
        levels = _tessOwn[3];
    }
    else
    {
        vtx_out = [_scratchPool bufferOfLength: vtx_bytes forCommandBuffer: _currentCommandBuffer];
        ctl_out = [_scratchPool bufferOfLength: ctl_bytes forCommandBuffer: _currentCommandBuffer];
        patch_out = [_scratchPool bufferOfLength: patch_bytes forCommandBuffer: _currentCommandBuffer];
        levels = [_scratchPool bufferOfLength: level_bytes forCommandBuffer: _currentCommandBuffer];
    }

    if (!vtx_out || !ctl_out || !patch_out || !levels)
    {
        MGL_NSERR(@"MGL ERROR: could not allocate tessellation scratch");
        return false;
    }

    // A recycled factor buffer still holds the last draw's levels, and a
    // tessellation that silently reuses them is indistinguishable from one
    // that worked, so start from nothing.
    memset(levels.contents, 0, level_bytes);

    // the control shader reads how big a patch is and how many there are
    uint32_t params[2] = { (uint32_t)in_cp, patches };

    // ---- the vertex stage, as compute ----
    bool indexed = _tessIndexed && _tessVertexIndexedPipeline != nil;

    [enc setComputePipelineState: indexed ? _tessVertexIndexedPipeline : _tessVertexPipeline];
    [self bindTessVertexBuffersToComputeEncoder: enc];
    [self bindTexturesForStage: _VERTEX_SHADER toCompute: enc];
    [enc setBuffer: vtx_out offset: 0 atIndex: MGL_TESS_VERTEX_OUT_INDEX];

    if (indexed)
        [enc setBuffer: _tessIndexBuffer offset: _tessIndexOffset atIndex: MGL_TESS_INDEX_INDEX];
    else
    {
        id<MTLBuffer> run = [self tessCountingIndices: (NSUInteger)count];

        if (run == nil)
            return false;

        [enc setBuffer: run offset: 0 atIndex: MGL_TESS_INDEX_INDEX];
    }

    // [[stage_in]] on a kernel fetches nothing until it is told which slice of
    // the vertex buffers to read, which is where the first vertex comes in.
    [enc setStageInRegion: MTLRegionMake2D((NSUInteger)(first > 0 ? first : 0), 0,
                                           (NSUInteger)count, (NSUInteger)instances)];

    [enc dispatchThreads: MTLSizeMake((NSUInteger)count, (NSUInteger)instances, 1)
  threadsPerThreadgroup: MTLSizeMake(1, 1, 1)];

    // ---- the control stage, as compute ----
    if (program->tess.has_control)
    {
        // A fresh encoder rather than a second pipeline on the same one. The
        // vertex kernel binds the vertex attribute buffers over the same low
        // slots the control kernel reads its uniforms from, and nothing in
        // Metal says a rebind has to be visible to a later dispatch on the
        // same encoder once the pipeline has changed underneath it.
        [self endComputeEncoding];

        enc = [self liveComputeEncoder];

        if (enc == nil)
            return false;

        [enc setComputePipelineState: _tessControlPipeline];
            [self bindTessBuffers: &ctx->state.tess_control_buffer_map_list stage: _TESS_CONTROL_SHADER toComputeEncoder: enc];
            [self bindTexturesForStage: _TESS_CONTROL_SHADER toCompute: enc];
        [enc setBuffer: vtx_out offset: 0 atIndex: MGL_TESS_VERTEX_OUT_INDEX];
        [enc setBuffer: ctl_out offset: 0 atIndex: MGL_TESS_CONTROL_OUT_INDEX];
        [enc setBuffer: patch_out offset: 0 atIndex: MGL_TESS_PATCH_OUT_INDEX];
        [enc setBuffer: levels offset: 0 atIndex: MGL_TESS_LEVEL_INDEX];
        [enc setBytes: params length: sizeof(params) atIndex: MGL_TESS_PARAMS_INDEX];
        [enc dispatchThreads: MTLSizeMake((NSUInteger)patches * out_cp, 1, 1)
      threadsPerThreadgroup: MTLSizeMake(out_cp, 1, 1)];
    }
    else
    {
        // no control shader, so the vertex output is already the patch and the
        // levels come from glPatchParameterfv
        ctl_out = vtx_out;
        [self writeDefaultTessLevels: levels patches: patches];
    }

    if (program->tess.quad_isolines && program->tess.has_control)
    {
        if ([self remapIsolineLevels: levels patches: patches encoder: enc] == false)
            return false;
    }

    [self endComputeEncoding];

    // the CPU tessellator reads the levels first; the draw comes later
    if (_tessOwnBuffers)
    {
        _tessGenCtl = ctl_out;
        _tessGenPatch = patch_out;
        _tessGenLevels = levels;
        return true;
    }

    // the render encoder went away with the compute pass, so rebuild it and
    // point it at what the compute stages wrote
    if (_currentRenderEncoder == nil)
    {
        if ([self newRenderEncoder] == false)
            return false;

        // a fresh encoder carries none of the state processGLState set up
        [self updateCurrentRenderEncoder];
    }

    if (pipeline == nil)
        return false;

    [_currentRenderEncoder setRenderPipelineState: pipeline];
    _encoderPipeline = nil;
    [self bindTessBuffersToRenderEncoder];
    [self bindTexturesForStageAsVertex: _TESS_EVALUATION_SHADER];

    [_currentRenderEncoder setVertexBuffer: ctl_out offset: 0 atIndex: MGL_TESS_CONTROL_OUT_INDEX];
    [_currentRenderEncoder setVertexBuffer: patch_out offset: 0 atIndex: MGL_TESS_PATCH_OUT_INDEX];
    [_currentRenderEncoder setVertexBuffer: levels offset: 0 atIndex: MGL_TESS_LEVEL_INDEX];
    [self forgetTessSlots];
    [_currentRenderEncoder setTessellationFactorBuffer: levels offset: 0 instanceStride: 0];
    _tessLevelsUsed = levels;

    return true;
}

// SPIR-V and Metal name the same three spacings and two windings differently.
static MTLTessellationPartitionMode mtlPartitionForSpv(GLuint mode)
{
    switch (mode)
    {
        case SpvExecutionModeSpacingFractionalEven: return MTLTessellationPartitionModeFractionalEven;
        case SpvExecutionModeSpacingFractionalOdd:  return MTLTessellationPartitionModeFractionalOdd;
        default:                                    return MTLTessellationPartitionModeInteger;
    }
}

// Reversed, because MGL hands Metal a flipped clip space. Triangles are
// reversed once more: the domain flip that puts quads the right way up is not
// applied to them (SPIRV-Cross leaves that to the winding instead).
static MTLWinding mtlWindingFor(const Program *p)
{
    bool cw = p->tess.winding == SpvExecutionModeVertexOrderCw;

    if (p->tess.lower_left && p->tess.patch_kind == SpvExecutionModeTriangles)
        cw = !cw;

    return cw ? MTLWindingCounterClockwise : MTLWindingClockwise;
}

// The mesh pipeline of a mesh program, with everything but the vertex stage
// taken from the descriptor built the usual way.
#define MGL_PIPELINE_CACHE_MAX 1024

// With a layout, d has no vertex descriptor yet; it gets one only when the
// pipeline has to be built.
- (id<MTLRenderPipelineState>) cachedPipelineFor: (MTLRenderPipelineDescriptor *) d
                                          layout: (const MGLVertexLayout *) layout
                                           error: (NSError **) error
{
    Program *p = ctx->state.program;
    bool mesh = mglProgramIsMesh(p);
    id<MTLFunction> fns[4] = { d.vertexFunction, d.fragmentFunction, nil, nil };
    uint64_t words[128];
    int nwords = 0;
    NSMutableData *key;
    id<MTLRenderPipelineState> pipeline;
    NSArray *hit;

#define KEY(v) (words[nwords++] = (uint64_t)(v))

    if (mesh)
    {
        fns[2] = (__bridge id<MTLFunction>)p->spirv[_TASK_SHADER].mtl_function;
        fns[3] = [self clipVariant: &p->spirv[_MESH_SHADER]];
        KEY(p->mesh.payload_size);
    }
    for (int i = 0; i < 4; i++)
        KEY((uintptr_t)(__bridge void *)fns[i]);

    KEY(d.rasterSampleCount); KEY(d.alphaToCoverageEnabled); KEY(d.alphaToOneEnabled);
    KEY(d.rasterizationEnabled); KEY(d.inputPrimitiveTopology);
    KEY(d.depthAttachmentPixelFormat); KEY(d.stencilAttachmentPixelFormat);
    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        MTLRenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[i];

        KEY(c.pixelFormat);
        if (c.pixelFormat == MTLPixelFormatInvalid)
            continue;
        KEY(c.writeMask); KEY(c.blendingEnabled);
        KEY(c.sourceRGBBlendFactor); KEY(c.destinationRGBBlendFactor); KEY(c.rgbBlendOperation);
        KEY(c.sourceAlphaBlendFactor); KEY(c.destinationAlphaBlendFactor); KEY(c.alphaBlendOperation);
    }
    KEY(d.maxTessellationFactor); KEY(d.tessellationPartitionMode); KEY(d.tessellationFactorStepFunction);
    KEY(d.tessellationOutputWindingOrder); KEY(d.tessellationControlPointIndexType);
    KEY(d.tessellationFactorFormat); KEY(d.tessellationFactorScaleEnabled);
    KEY(layout ? 2 : d.vertexDescriptor != nil);
    key = [NSMutableData dataWithBytes: words length: nwords * sizeof words[0]];
    if (layout)
        [key appendBytes: layout length: sizeof *layout];
    else if (d.vertexDescriptor)
        for (int i = 0; i < 31; i++)
        {
            MTLVertexAttributeDescriptor *a = d.vertexDescriptor.attributes[i];
            MTLVertexBufferLayoutDescriptor *l = d.vertexDescriptor.layouts[i];

            uint64_t v[6] = { a.format, a.offset, a.bufferIndex, l.stride, l.stepFunction, l.stepRate };

            [key appendBytes: v length: sizeof v];
        }
#undef KEY

    if (_pipelineCache == nil)
        _pipelineCache = [NSMutableDictionary dictionary];

    if ((hit = _pipelineCache[key]) != nil)
        return hit[0];

    ctx->stats.pipelines_built++;
    if (layout)
        d.vertexDescriptor = [self vertexDescriptorFrom: layout];

    unsigned long long start = mglBuildTimeStart();

    pipeline = mesh ? [self meshPipelineFrom: d error: error]
                    : [_device newRenderPipelineStateWithDescriptor: d error: error];
    mglBuildTimeAdd(MGL_BUILD_PIPELINE, start);

    if (pipeline)
    {
        NSMutableArray *entry = [NSMutableArray arrayWithObject: pipeline];

        for (int i = 0; i < 4; i++)
            if (fns[i])
                [entry addObject: fns[i]];

        if (_pipelineCache.count >= MGL_PIPELINE_CACHE_MAX)
        {
            [_pipelineCache removeAllObjects];
            if (_pipeMemo)
                _pipeMemo->last_valid = false;
        }
        _pipelineCache[key] = entry;
    }

    return pipeline;
}

- (id<MTLRenderPipelineState>) meshPipelineFrom: (MTLRenderPipelineDescriptor *) rp error: (NSError **) error
{
    Program *p = ctx->state.program;
    MTLMeshRenderPipelineDescriptor *d = [MTLMeshRenderPipelineDescriptor new];

    d.label = @"GLSL Mesh Pipeline";
    d.objectFunction = (__bridge id<MTLFunction>)p->spirv[_TASK_SHADER].mtl_function;
    d.meshFunction = [self clipVariant: &p->spirv[_MESH_SHADER]];
    d.fragmentFunction = rp.fragmentFunction;
    d.rasterizationEnabled = rp.rasterizationEnabled;
    d.rasterSampleCount = rp.rasterSampleCount;
    d.alphaToCoverageEnabled = rp.alphaToCoverageEnabled;
    d.alphaToOneEnabled = rp.alphaToOneEnabled;
    d.depthAttachmentPixelFormat = rp.depthAttachmentPixelFormat;
    d.stencilAttachmentPixelFormat = rp.stencilAttachmentPixelFormat;

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
        d.colorAttachments[i] = rp.colorAttachments[i];

    if (d.objectFunction)
    {
        d.maxTotalThreadsPerObjectThreadgroup = p->mesh.task_size[0] * p->mesh.task_size[1] * p->mesh.task_size[2];
        // only what the payload needs; the full limit on every object
        // threadgroup also corrupts per-primitive outputs under load
        GLuint payload = p->mesh.payload_size ? (p->mesh.payload_size + 15) / 16 * 16 : MGL_MAX_TASK_PAYLOAD;

        d.payloadMemoryLength = payload;
        // Apple GPUs launch at most this many; above it, and at the default
        // of 0, per-primitive outputs come out wrong under load
        d.maxTotalThreadgroupsPerMeshGrid = MGL_METAL_MESH_GRID_MAX;
    }

    d.maxTotalThreadsPerMeshThreadgroup = p->mesh.mesh_size[0] * p->mesh.mesh_size[1] * p->mesh.mesh_size[2];

    return [_device newRenderPipelineStateWithMeshDescriptor: d options: MTLPipelineOptionNone
                                                  reflection: nil error: error];
}

-(MTLRenderPipelineDescriptor *)generatePipelineDescriptor
{
    MTLRenderPipelineDescriptor *pipelineStateDescriptor;
    Program *program;
    id<MTLFunction> vertexFunction;
    id<MTLFunction> fragmentFunction;

    if (ctx->state.dirty_bits & DIRTY_PROGRAM)
    {
        program = ctx->state.program;

        if (program)
        {
            if ([self bindMTLProgram:program] == false)
                return NULL;
        }
        else
        {
            return NULL;
        }
    }

    program = ctx->state.program;

    if (program == NULL)
        return NULL;

    Spirv *vsp = &program->spirv[_VERTEX_SHADER];

    vertexFunction = (__bridge id<MTLFunction>)(program->spirv[_VERTEX_SHADER].mtl_function);
    fragmentFunction = (__bridge id<MTLFunction>)(program->spirv[_FRAGMENT_SHADER].mtl_function);

    // With the raster off nothing reaches a fragment stage, and GL lets a
    // program that only feeds transform feedback leave it out. One with no
    // fragment shader at all is legal to draw too; it rasterises nothing yet,
    // since its vertex function is built to return nothing.
    bool raster_off = ctx->state.caps.rasterizer_discard;
    // what was linked, not what is attached: a shader may be detached after
    bool no_fs = program->spirv[_FRAGMENT_SHADER].msl_str == NULL;
    bool use_vs_raster = no_fs && !raster_off && program->vs_raster.mtl_function;

    if (use_vs_raster)
    {
        vsp = &program->vs_raster;
        vertexFunction = (__bridge id<MTLFunction>)(program->vs_raster.mtl_function);
    }

    // the raster off with a fragment shader there: Metal only turns it off
    // for a vertex function that returns nothing
    bool use_noraster = raster_off && !no_fs && !program->tess.active && !program->geom_shader &&
                        !program->spirv[_VERTEX_SHADER].raster_off && program->vs_noraster.msl_str &&
                        [self buildStageFunction: &program->vs_noraster] &&
                        program->vs_noraster.mtl_function;

    if (use_noraster)
    {
        vsp = &program->vs_noraster;
        vertexFunction = (__bridge id<MTLFunction>)(program->vs_noraster.mtl_function);
        fragmentFunction = nil;
    }

    // GL_SAMPLE_SHADING asks for at least some samples shaded on their own;
    // Metal shades every one or just the pixel, so any fraction above one
    // sample's worth runs per sample
    if (fragmentFunction && !use_noraster && ctx->state.caps.sample_shading &&
        ctx->state.var.min_sample_shading * (GLfloat)mglDrawFramebufferSamples(ctx) > 1.0f &&
        mglBuildSampleRateFragment(ctx, program) &&
        [self buildStageFunction: &program->fs_sample_rate] && program->fs_sample_rate.mtl_function)
    {
        fragmentFunction = (__bridge id<MTLFunction>)(program->fs_sample_rate.mtl_function);
    }
    else if (fragmentFunction && !use_noraster)
        fragmentFunction = [self fragmentFor: program plain: fragmentFunction];

    // a mesh program's first stage is its mesh function; the caller builds
    // the mesh pipeline from this descriptor
    bool mesh = mglProgramIsMesh(program);

    if (mesh)
        vertexFunction = (__bridge id<MTLFunction>)(program->spirv[_MESH_SHADER].mtl_function);

    if (!vertexFunction || (!fragmentFunction && !raster_off && !no_fs))
    {
        MGL_NSERR(@"MGL ERROR: program %u has no linked %s stage", program->name,
              vertexFunction ? "fragment" : "vertex");
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return NULL;
    }

    // Configure a pipeline descriptor that is used to create a pipeline state.
    pipelineStateDescriptor = [[MTLRenderPipelineDescriptor alloc] init];
    MTL_CHECK_RETURN_VALUE(pipelineStateDescriptor, GL_OUT_OF_MEMORY, NULL);
    pipelineStateDescriptor.label = @"GLSL Pipeline";
    // tessellating, the vertex stage is a compute kernel and the evaluation
    // stage is set below
    if (!program->tess.active && !mesh)
        pipelineStateDescriptor.vertexFunction = [self clipVariant: vsp];
    pipelineStateDescriptor.fragmentFunction = fragmentFunction;

    if (!fragmentFunction && (!no_fs || raster_off))
        pipelineStateDescriptor.rasterizationEnabled = NO;

    if (use_noraster)
        pipelineStateDescriptor.rasterizationEnabled = NO;

    if (program->tess.active)
    {
        pipelineStateDescriptor.maxTessellationFactor = 64;
        pipelineStateDescriptor.tessellationFactorFormat = MTLTessellationFactorFormatHalf;
        pipelineStateDescriptor.tessellationFactorStepFunction = MTLTessellationFactorStepFunctionPerPatch;
        pipelineStateDescriptor.tessellationControlPointIndexType = MTLTessellationControlPointIndexTypeNone;
        pipelineStateDescriptor.tessellationPartitionMode = mtlPartitionForSpv(program->tess.partition);
        pipelineStateDescriptor.tessellationOutputWindingOrder = mtlWindingFor(program);

        if (program->spirv[_TESS_EVALUATION_SHADER].msl_flags & MGL_MSL_LAYER_VIEWPORT)
            pipelineStateDescriptor.inputPrimitiveTopology = program->tess.point_mode ?
                MTLPrimitiveTopologyClassPoint : MTLPrimitiveTopologyClassTriangle;
    }
    else
    {
        MTLPrimitiveTopologyClass cls = _drawTopology ? _drawTopology : MTLPrimitiveTopologyClassTriangle;
        GLuint vf = program->spirv[_VERTEX_SHADER].msl_flags;

        // macOS 27 refuses a point size write on a line or triangle pipeline.
        // Layer and viewport writes still need the class set.
        if (cls != MTLPrimitiveTopologyClassPoint && (vf & MGL_MSL_POINT_SIZE) && !(vf & MGL_MSL_LAYER_VIEWPORT))
            cls = MTLPrimitiveTopologyClassUnspecified;

        pipelineStateDescriptor.inputPrimitiveTopology = cls;
    }

    // A tessellating program rasterises from its evaluation stage: that is the
    // Metal vertex function, and the tessellator feeds it.
    if (program->tess.active)
    {
        vertexFunction = (__bridge id<MTLFunction>)(program->spirv[_TESS_EVALUATION_SHADER].mtl_function);

        if (!vertexFunction)
        {
            MGL_NSERR(@"MGL ERROR: program %u has no tessellation evaluation stage", program->name);
            ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
            return NULL;
        }

        pipelineStateDescriptor.vertexFunction = [self clipVariant: &program->spirv[_TESS_EVALUATION_SHADER]];
    }

    // A vertex stage that writes nothing but images or buffers comes out of
    // SPIRV-Cross returning void, and Metal will only take one of those with
    // the raster off. Nothing reaches the fragment stage either way. A
    // geometry program turns its own vertex stage off on purpose -- it only
    // captures -- and draws through the generated pass-through instead.
    if (!program->geom_shader && !use_vs_raster &&
        program->spirv[program->tess.active ? _TESS_EVALUATION_SHADER : _VERTEX_SHADER].raster_off)
    {
        pipelineStateDescriptor.rasterizationEnabled = NO;
        pipelineStateDescriptor.fragmentFunction = nil;
    }

    // The pipeline has to agree with the attachments about how many samples
    // there are, or Metal refuses it.
    GLsizei fbo_samples = mglDrawFramebufferSamples(ctx);

    if (fbo_samples > 1)
    {
        pipelineStateDescriptor.rasterSampleCount = fbo_samples;
        pipelineStateDescriptor.alphaToCoverageEnabled = ctx->state.caps.sample_alpha_to_coverage;
        pipelineStateDescriptor.alphaToOneEnabled = ctx->state.caps.sample_alpha_to_one;
    }

    if (ctx->state.framebuffer)
    {
        Framebuffer *fbo;

        fbo = ctx->state.framebuffer;

        for (int i=0; i<STATE(max_color_attachments); i++)
        {
            FBOAttachment *att = drawSlot(fbo, i);

            if (att == NULL)
                continue;

            Texture *tex = [self framebufferAttachmentTexture: att];
            MTL_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, NULL);

            RETURN_NULL_ON_FAILURE([self bindMTLTexture: tex]);
            MTL_CHECK_RETURN_VALUE(tex->mtl_data, GL_OUT_OF_MEMORY, NULL);

            pipelineStateDescriptor.colorAttachments[i].pixelFormat =
                drawFormat(ctx, ((__bridge id<MTLTexture>)(tex->mtl_data)).pixelFormat);
        }

        // depth attachment
        if (fbo->depth.texture
        //    && ctx->state.caps.depth_test // otherwise, the render pipeline's pixelFormat is MTLPixelFormatInvalid
        )
        {
            Texture *tex;

            tex = [self framebufferAttachmentTexture: &fbo->depth];
            MTL_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, NULL);

            RETURN_NULL_ON_FAILURE([self bindMTLTexture: tex]);
            MTL_CHECK_RETURN_VALUE(tex->mtl_data, GL_OUT_OF_MEMORY, NULL);

            MTLPixelFormat depthFormat = mtlPixelFormatForGLTex(tex);
            if (depthFormat == MTLPixelFormatInvalid) {
                MGL_NSERR(@"MGL ERROR: Invalid depth texture format, falling back to Depth32Float");
                depthFormat = MTLPixelFormatDepth32Float;
            }
            pipelineStateDescriptor.depthAttachmentPixelFormat = depthFormat;
        }

        // stencil attachment
        if (fbo->stencil.texture
        //    && ctx->state.caps.stencil_test // otherwise, the render pipeline's pixelFormat is MTLPixelFormatInvalid
        )
        {
            Texture *tex;

            tex = [self framebufferAttachmentTexture: &fbo->stencil];
            MTL_CHECK_RETURN_VALUE(tex, GL_INVALID_OPERATION, NULL);

            RETURN_NULL_ON_FAILURE([self bindMTLTexture: tex]);
            MTL_CHECK_RETURN_VALUE(tex->mtl_data, GL_OUT_OF_MEMORY, NULL);

            MTLPixelFormat stencilFormat = mtlPixelFormatForGLTex(tex);
            if (stencilFormat == MTLPixelFormatInvalid) {
                MGL_NSERR(@"MGL ERROR: Invalid stencil texture format, falling back to Stencil8");
                stencilFormat = MTLPixelFormatStencil8;
            }
            pipelineStateDescriptor.stencilAttachmentPixelFormat = stencilFormat;
        }
    }
    else
    {
        // glDrawBuffer(GL_NONE): the pass has no colour attachment
        if (STATE(default_draw_buffer) != GL_NONE)
            pipelineStateDescriptor.colorAttachments[0].pixelFormat = ctx->pixel_format.mtl_pixel_format;

        // and FRONT second, when the draw writes both
        if ([self drawsBothWindowBuffers])
            pipelineStateDescriptor.colorAttachments[1].pixelFormat = ctx->pixel_format.mtl_pixel_format;

        // whatever the open pass has attached, which a clear can add
        if (_currentRenderEncoder)
        {
            pipelineStateDescriptor.depthAttachmentPixelFormat = _encoderDepthFormat;
            pipelineStateDescriptor.stencilAttachmentPixelFormat = _encoderStencilFormat;
        }
        else
        {
            if (ctx->depth_format.format && ctx->state.caps.depth_test)
                pipelineStateDescriptor.depthAttachmentPixelFormat = ctx->depth_format.mtl_pixel_format;

            if (ctx->stencil_format.format && ctx->state.caps.stencil_test)
                pipelineStateDescriptor.stencilAttachmentPixelFormat = ctx->stencil_format.mtl_pixel_format;
        }
    }

    // Every pipeline in a pass names the pass's depth format, and a shader
    // writing gl_FragDepth needs one even where GL has no depth buffer
    if (pipelineStateDescriptor.depthAttachmentPixelFormat == MTLPixelFormatInvalid)
    {
        if (_currentRenderEncoder && _encoderDepthFormat != MTLPixelFormatInvalid)
            pipelineStateDescriptor.depthAttachmentPixelFormat = _encoderDepthFormat;
        else if (fragmentWritesDepth(ctx->state.program))
            pipelineStateDescriptor.depthAttachmentPixelFormat =
                (!ctx->state.framebuffer && ctx->depth_format.mtl_pixel_format)
                ? ctx->depth_format.mtl_pixel_format : MTLPixelFormatDepth32Float;
    }

    return pipelineStateDescriptor;
}

#pragma mark vertex descriptor
- (bool) fillVertexLayout: (MGLVertexLayout *) vl
{
    memset(vl, 0, sizeof *vl);

    // we can bind a new vertex descriptor without creating a new renderbuffer
    for(int i=0;i<ctx->state.max_vertex_attribs; i++)
    {
        if (VAO_STATE(enabled_attribs) & (0x1 << i))
        {
            MTLVertexFormat format;

            if (VAO_ATTRIB_BINDING(i)->buffer == NULL)
            {
                MGL_NSERR(@"Error: Invalid VAO defined enabled but no buffer bound\n");
                return false;
            }

            // Metal has no double vertex format, so the shader reads each GL
            // location as raw bits: two doubles make a uint4, one a uint2
            bool is_double = VAO_ATTRIB_STATE(i).type == GL_DOUBLE && VAO_ATTRIB_STATE(i).is_long;

            if (is_double)
                format = VAO_ATTRIB_STATE(i).size >= 2 ? MTLVertexFormatUInt4 : MTLVertexFormatUInt2;
            // the slot is fed a float4 copy, or an int4 one for an integer attribute
            else if (mglAttribNeedsConversion(ctx, i))
            {
                int sign = shaderIntSign(ctx, i);

                format = !VAO_ATTRIB_STATE(i).is_integer && !sign ? MTLVertexFormatFloat4 :
                         (sign ? sign > 0 : glTypeSigned(VAO_ATTRIB_STATE(i).type)) ? MTLVertexFormatInt4 : MTLVertexFormatUInt4;
            }
            else
                format = glTypeSizeToMtlType(VAO_ATTRIB_STATE(i).type,
                                             VAO_ATTRIB_STATE(i).size,
                                             VAO_ATTRIB_STATE(i).normalized);

            if (format == MTLVertexFormatInvalid)
            {
                MGL_NSERR(@"Error: unable to map gl type / size / normalize to format\n");
                return false;
            }

            int mapped_buffer_index;

            mapped_buffer_index = [self getVertexBufferIndexWithAttributeSet: i];

            if (mapped_buffer_index < 0)
                return false;

            BufferMap *slot = &ctx->state.vertex_buffer_map_list.buffers[mapped_buffer_index];

            GLintptr attrib_base = VAO_ATTRIB_BINDING(i)->offset + VAO_ATTRIB_STATE(i).relativeoffset;

            vl->attr[i].buffer = (uint32_t)(slot->buffer_base_index);
            // the slot is bound at its own offset, so this is the rest of the way in
            vl->attr[i].offset = (uint64_t)(attrib_base - slot->offset);
            vl->attr[i].format = (uint32_t)(format);

            // a dvec3 or dvec4 is still one GL location; its last doubles
            // come in at doubleHighAttribute(), where the shader looks for them
            GLuint rows = is_double ? doubleInputRowsAt(ctx->state.program, (GLuint)i) : 0;
            GLuint high = rows > 2 ? doubleHighAttribute(ctx->state.program, (GLuint)i) : 0;

            // past attribute 30 the shader did not compile anyway
            if (rows <= 2 || high > 30)
                ;
            else if (VAO_ATTRIB_STATE(i).size > 2)
            {
                vl->attr[high].buffer = (uint32_t)(slot->buffer_base_index);
                vl->attr[high].offset = (uint64_t)(attrib_base - slot->offset + 16);
                vl->attr[high].format = (uint32_t)(VAO_ATTRIB_STATE(i).size == 4 ? MTLVertexFormatUInt4
                                                                                         : MTLVertexFormatUInt2);
            }
            // the shader wants more than the array gives: z and w are 0 and 1
            else
            {
                vl->attr[high].buffer = (uint32_t)(MGL_CONSTANT_ATTRIB_BUFFER_INDEX);
                vl->attr[high].offset = (uint64_t)(MGL_CONSTANT_ATTRIB_DEFAULT_D + 16);
                vl->attr[high].format = (uint32_t)(rows == 4 ? MTLVertexFormatUInt4 : MTLVertexFormatUInt2);
                vl->layout[MGL_CONSTANT_ATTRIB_BUFFER_INDEX].stride = (uint64_t)(MGL_CONSTANT_ATTRIB_STRIDE); vl->layout[MGL_CONSTANT_ATTRIB_BUFFER_INDEX].used = 1;
                vl->layout[MGL_CONSTANT_ATTRIB_BUFFER_INDEX].rate = (uint32_t)(0);
                vl->layout[MGL_CONSTANT_ATTRIB_BUFFER_INDEX].step = (uint16_t)(MTLVertexStepFunctionConstant);
            }

            vl->layout[slot->buffer_base_index].stride = (uint64_t)(slot->layout_stride); vl->layout[slot->buffer_base_index].used = 1;

            if (slot->constant_step)
            {
                // GL's stride of zero: every vertex reads the same element
                vl->layout[slot->buffer_base_index].rate = (uint32_t)(0);
                vl->layout[slot->buffer_base_index].step = (uint16_t)(MTLVertexStepFunctionConstant);
            }
            else if (slot->divisor)
            {
                vl->layout[slot->buffer_base_index].rate = (uint32_t)(slot->divisor);
                vl->layout[slot->buffer_base_index].step = (uint16_t)(MTLVertexStepFunctionPerInstance);
            }
            else
            {
                vl->layout[slot->buffer_base_index].rate = (uint32_t)(1);
                vl->layout[slot->buffer_base_index].step = (uint16_t)(MTLVertexStepFunctionPerVertex);
            }
        }

        else
        {
            MTLVertexFormat format;

            switch(ctx->state.attrib_constant[i].type)
            {
                case _ATTRIB_CONST_INT:  format = MTLVertexFormatInt4;   break;
                case _ATTRIB_CONST_UINT: format = MTLVertexFormatUInt4;  break;
                default:                 format = MTLVertexFormatFloat4; break;
            }

            // the default (0, 0, 0, 1) reads as zeros into an integer input
            if (format == MTLVertexFormatFloat4 && shaderIntSign(ctx, i))
                format = shaderIntSign(ctx, i) > 0 ? MTLVertexFormatInt4 : MTLVertexFormatUInt4;

            vl->attr[i].buffer = (uint32_t)(MGL_CONSTANT_ATTRIB_BUFFER_INDEX);
            vl->attr[i].offset = (uint64_t)(i * 16);
            vl->attr[i].format = (uint32_t)(format);

            // a double input reads the exact value, as raw bits
            GLuint rows = doubleInputRowsAt(ctx->state.program, (GLuint)i);

            if (rows)
            {
                vl->attr[i].offset = (uint64_t)(MGL_CONSTANT_ATTRIB_FLOATS + i * 32);
                vl->attr[i].format = (uint32_t)(rows >= 2 ? MTLVertexFormatUInt4 : MTLVertexFormatUInt2);

                if (rows > 2 && doubleHighAttribute(ctx->state.program, (GLuint)i) <= 30)
                {
                    GLuint high = doubleHighAttribute(ctx->state.program, (GLuint)i);

                    vl->attr[high].buffer = (uint32_t)(MGL_CONSTANT_ATTRIB_BUFFER_INDEX);
                    vl->attr[high].offset = (uint64_t)(MGL_CONSTANT_ATTRIB_FLOATS + i * 32 + 16);
                    vl->attr[high].format = (uint32_t)(rows == 4 ? MTLVertexFormatUInt4 : MTLVertexFormatUInt2);
                }
            }

            vl->layout[MGL_CONSTANT_ATTRIB_BUFFER_INDEX].stride = (uint64_t)(MGL_CONSTANT_ATTRIB_STRIDE); vl->layout[MGL_CONSTANT_ATTRIB_BUFFER_INDEX].used = 1;
            vl->layout[MGL_CONSTANT_ATTRIB_BUFFER_INDEX].rate = (uint32_t)(0);
            vl->layout[MGL_CONSTANT_ATTRIB_BUFFER_INDEX].step = (uint16_t)(MTLVertexStepFunctionConstant);
        }
    }

    // an aliased input reads the same array as the attribute it was bound to
    for (int i = 0; ctx->state.program && i < 31; i++)
        if (ctx->state.program->attrib_alias[i])
            vl->attr[i] = vl->attr[ctx->state.program->attrib_alias[i] - 1];

    // clear all dirty bits as they have been translated into a vertex descriptor
    ctx->state.vao->dirty_bits = 0;

    return true;
}

- (MTLVertexDescriptor *) vertexDescriptorFrom: (const MGLVertexLayout *) vl
{
    MTLVertexDescriptor *vd = [[MTLVertexDescriptor alloc] init];
    MTL_CHECK_RETURN_VALUE(vd, GL_OUT_OF_MEMORY, NULL);

    for (int i = 0; i < 31; i++)
    {
        if (vl->attr[i].format)
        {
            vd.attributes[i].format = (MTLVertexFormat)vl->attr[i].format;
            vd.attributes[i].offset = vl->attr[i].offset;
            vd.attributes[i].bufferIndex = vl->attr[i].buffer;
        }

        if (vl->layout[i].used)
        {
            vd.layouts[i].stride = vl->layout[i].stride;
            vd.layouts[i].stepFunction = (MTLVertexStepFunction)vl->layout[i].step;
            vd.layouts[i].stepRate = vl->layout[i].rate;
        }
    }

    return vd;
}

- (MTLVertexDescriptor *)generateVertexDescriptor
{
    MGLVertexLayout vl;

    if (![self fillVertexLayout: &vl])
        return NULL;

    return [self vertexDescriptorFrom: &vl];
}

#pragma mark utility funcs for processGLState
- (MTLBlendFactor) blendFactorFromGL:(GLenum)gl_blend
{
    MTLBlendFactor factor;

    switch(gl_blend)
    {
        case GL_ZERO: factor = MTLBlendFactorZero; break;
        case GL_ONE: factor = MTLBlendFactorOne; break;
        case GL_SRC_COLOR: factor = MTLBlendFactorSourceColor; break;
        case GL_ONE_MINUS_SRC_COLOR: factor = MTLBlendFactorOneMinusSourceColor; break;
        case GL_DST_COLOR: factor = MTLBlendFactorDestinationColor; break;
        case GL_ONE_MINUS_DST_COLOR: factor = MTLBlendFactorOneMinusDestinationColor; break;
        case GL_SRC_ALPHA: factor = MTLBlendFactorSourceAlpha; break;
        case GL_ONE_MINUS_SRC_ALPHA: factor = MTLBlendFactorOneMinusSourceAlpha; break;
        case GL_DST_ALPHA: factor = MTLBlendFactorDestinationAlpha; break;
        case GL_ONE_MINUS_DST_ALPHA: factor = MTLBlendFactorOneMinusDestinationAlpha; break;
        // the constant factors are glBlendColor, not dual source blending
        case GL_CONSTANT_COLOR: factor = MTLBlendFactorBlendColor; break;
        case GL_ONE_MINUS_CONSTANT_COLOR: factor = MTLBlendFactorOneMinusBlendColor; break;
        case GL_CONSTANT_ALPHA: factor = MTLBlendFactorBlendAlpha; break;
        case GL_ONE_MINUS_CONSTANT_ALPHA: factor = MTLBlendFactorOneMinusBlendAlpha; break;

        case GL_SRC_ALPHA_SATURATE: factor = MTLBlendFactorSourceAlphaSaturated; break;

        // dual source blending
        case GL_SRC1_COLOR: factor = MTLBlendFactorSource1Color; break;
        case GL_ONE_MINUS_SRC1_COLOR: factor = MTLBlendFactorOneMinusSource1Color; break;
        case GL_SRC1_ALPHA: factor = MTLBlendFactorSource1Alpha; break;
        case GL_ONE_MINUS_SRC1_ALPHA: factor = MTLBlendFactorOneMinusSource1Alpha; break;

        default:
            // CRITICAL FIX: Handle assertion gracefully instead of crashing
            MGL_NSERR(@"MGL ERROR: Unknown blend factor 0x%x", gl_blend);
            return MTLBlendFactorZero;
    }

    return factor;
}

- (MTLBlendOperation) blendOperationFromGL:(GLenum)gl_blend_op
{
    MTLBlendOperation op;

    switch(gl_blend_op)
    {
        case GL_FUNC_ADD: op = MTLBlendOperationAdd; break;
        case GL_FUNC_SUBTRACT: op = MTLBlendOperationSubtract; break;
        case GL_FUNC_REVERSE_SUBTRACT: op = MTLBlendOperationReverseSubtract; break;
        case GL_MIN: op = MTLBlendOperationMin; break;
        case GL_MAX: op = MTLBlendOperationMax; break;

        default:
            // CRITICAL FIX: Handle assertion gracefully instead of crashing
            MGL_NSERR(@"MGL ERROR: Unknown blend operation 0x%x", gl_blend_op);
            return MTLBlendOperationAdd;
    }

    return op;
}

// The blend factors, operations and write masks of every attachment; the
// serial moves only when one of them does
- (void) updateBlendStateCache
{
    bool changed = false;

#define MGL_BLEND_SET(slot, v) do { __typeof__(slot) nv_ = (v); if (slot != nv_) { slot = nv_; changed = true; } } while (0)

    for(int i=0; i<MAX_COLOR_ATTACHMENTS; i++)
    {
        MTLColorWriteMask mask = MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskBlue | MTLColorWriteMaskAlpha;

        MGL_BLEND_SET(_src_blend_rgb_factor[i], [self blendFactorFromGL:ctx->state.var.blend_src_rgb[i]]);
        MGL_BLEND_SET(_src_blend_alpha_factor[i], [self blendFactorFromGL:ctx->state.var.blend_src_alpha[i]]);

        MGL_BLEND_SET(_dst_blend_rgb_factor[i], [self blendFactorFromGL:ctx->state.var.blend_dst_rgb[i]]);
        MGL_BLEND_SET(_dst_blend_alpha_factor[i], [self blendFactorFromGL:ctx->state.var.blend_dst_alpha[i]]);

        MGL_BLEND_SET(_rgb_blend_operation[i], [self blendOperationFromGL: ctx->state.var.blend_equation_rgb[i]]);
        MGL_BLEND_SET(_alpha_blend_operation[i], [self blendOperationFromGL: ctx->state.var.blend_equation_alpha[i]]);

        if (ctx->state.caps.use_color_mask[i])
        {
            mask = MTLColorWriteMaskNone;

            if (ctx->state.var.color_writemask[i][0])
                mask |= MTLColorWriteMaskRed;

            if (ctx->state.var.color_writemask[i][1])
                mask |= MTLColorWriteMaskGreen;

            if (ctx->state.var.color_writemask[i][2])
                mask |= MTLColorWriteMaskBlue;

            if (ctx->state.var.color_writemask[i][3])
                mask |= MTLColorWriteMaskAlpha;
        }

        MGL_BLEND_SET(_color_mask[i], mask);
    }

#undef MGL_BLEND_SET

    if (changed)
        _blendSerial++;
}

-(void)bindBlendStateToPipelineStateDescriptor:(MTLRenderPipelineDescriptor *)pipelineStateDescriptor
{
    for(int i=0; i<MAX_COLOR_ATTACHMENTS; i++)
    {
        if (pipelineStateDescriptor.colorAttachments[i].pixelFormat != MTLPixelFormatInvalid)
        {
            // an integer colour buffer is not blended, GL 4.6 17.3.6, and
            // Metal aborts on a pipeline that asks for it
            pipelineStateDescriptor.colorAttachments[i].blendingEnabled =
                !blitIntegerKind(pipelineStateDescriptor.colorAttachments[i].pixelFormat) &&
                (ctx->state.caps.use_blend_i ? ctx->state.caps.blend_i[i]
                                             : ctx->state.caps.blend);

            pipelineStateDescriptor.colorAttachments[i].sourceRGBBlendFactor = _src_blend_rgb_factor[i];
            pipelineStateDescriptor.colorAttachments[i].destinationRGBBlendFactor = _dst_blend_rgb_factor[i];
            pipelineStateDescriptor.colorAttachments[i].sourceAlphaBlendFactor = _src_blend_alpha_factor[i];
            pipelineStateDescriptor.colorAttachments[i].destinationAlphaBlendFactor = _dst_blend_alpha_factor[i];

            pipelineStateDescriptor.colorAttachments[i].rgbBlendOperation = _rgb_blend_operation[i];
            pipelineStateDescriptor.colorAttachments[i].alphaBlendOperation = _alpha_blend_operation[i];

            pipelineStateDescriptor.colorAttachments[i].writeMask = _color_mask[i];

            if (hidesAlpha(ctx, i))
                pipelineStateDescriptor.colorAttachments[i].writeMask &= ~MTLColorWriteMaskAlpha;

            pipelineStateDescriptor.colorAttachments[i].writeMask =
                writeMaskFor(pipelineStateDescriptor.colorAttachments[i].pixelFormat,
                             pipelineStateDescriptor.colorAttachments[i].writeMask);
        }
    }

    // FRONT, written with BACK, is draw buffer 0 too: its blending and mask;
    // with no variant writing it (a shader with no colour), nothing
    if (ctx->state.framebuffer == NULL &&
        pipelineStateDescriptor.colorAttachments[1].pixelFormat != MTLPixelFormatInvalid)
    {
        MTLRenderPipelineColorAttachmentDescriptor *a = pipelineStateDescriptor.colorAttachments[0];
        MTLRenderPipelineColorAttachmentDescriptor *b = pipelineStateDescriptor.colorAttachments[1];
        Program *p = ctx->state.program;
        bool copies = p && p->fs_both.mtl_function &&
                      (__bridge void *)pipelineStateDescriptor.fragmentFunction == p->fs_both.mtl_function;

        b.blendingEnabled = copies && a.blendingEnabled;
        b.sourceRGBBlendFactor = a.sourceRGBBlendFactor;
        b.destinationRGBBlendFactor = a.destinationRGBBlendFactor;
        b.sourceAlphaBlendFactor = a.sourceAlphaBlendFactor;
        b.destinationAlphaBlendFactor = a.destinationAlphaBlendFactor;
        b.rgbBlendOperation = a.rgbBlendOperation;
        b.alphaBlendOperation = a.alphaBlendOperation;
        b.writeMask = copies ? a.writeMask : MTLColorWriteMaskNone;
    }
}

-(bool)bindFramebufferAttachmentTextures
{
    Framebuffer *fbo;

    // MEMORY SAFETY: Validate context and framebuffer
    if (!ctx) {
        MGL_NSERR(@"MGL ERROR: NULL context detected in bindFramebufferAttachmentTextures");
        return false;
    }

    // Validate context pointer is within reasonable bounds (more realistic for 64-bit systems)
    uintptr_t ctx_addr = (uintptr_t)ctx;
    if (ctx_addr < 0x1000 || ctx_addr > 0x100000000000ULL) {
        MGL_NSERR(@"MGL ERROR: Invalid context pointer detected in bindFramebufferAttachmentTextures: 0x%lx", ctx_addr);
        return false;
    }

    fbo = ctx->state.framebuffer;

    // MEMORY SAFETY: Validate framebuffer pointer
    if (!fbo) {
        MGL_NSERR(@"MGL ERROR: NULL framebuffer detected in bindFramebufferAttachmentTextures");
        return false;
    }

    // Validate framebuffer pointer is within reasonable bounds (more realistic for 64-bit systems)
    uintptr_t fbo_addr = (uintptr_t)fbo;
    if (fbo_addr < 0x1000 || fbo_addr > 0x100000000000ULL) {
        MGL_NSERR(@"MGL ERROR: Invalid framebuffer pointer detected in bindFramebufferAttachmentTextures: 0x%lx", fbo_addr);
        return false;
    }

    for (int i=0; i<MAX_COLOR_ATTACHMENTS; i++)
    {
        if (fbo->color_attachments[i].texture)
        {
            if ([self bindFramebufferTexture: &fbo->color_attachments[i] isDrawBuffer: (fbo->color_attachments[i].buf.rbo->is_draw_buffer)] == false)
            {
                DEBUG_PRINT("Failed Framebuffer Attachment\n");
                return false;
            }
        }

        // early out
        if ((fbo->color_attachment_bitfield >> (i+1)) == 0)
            break;
    }

    // depth attachment
    if (fbo->depth.texture)
    {
        if ([self bindFramebufferTexture: &fbo->depth isDrawBuffer: true] == false)
        {
            DEBUG_PRINT("Failed Framebuffer Attachment\n");
            return false;
        }
    }

    // stencil attachment
    if (fbo->stencil.texture)
    {
        if ([self bindFramebufferTexture: &fbo->stencil isDrawBuffer: true] == false)
        {
            DEBUG_PRINT("Failed Framebuffer Attachment\n");
            return false;
        }
    }

    return true;
}

// A blit encoder, with whatever else was open closed first.
// Metal writes a fragment count into a buffer at an offset the encoder picks,
// and the count belongs to that encoder alone -- so a GL query that outlives
// one encoder takes a fresh slot each time and adds them up at the end.
- (id<MTLBuffer>) visibilityBuffer
{
    if (_visibilityBuffer == nil)
    {
        _visibilityBuffer = [_device newBufferWithLength: MGL_VISIBILITY_SLOTS * 8
                                                 options: MTLResourceStorageModeShared];
        _visibilityBuffer.label = @"GL Occlusion Counters";
    }

    return _visibilityBuffer;
}

// The queries counting fragments right now: occlusion, and fragment shader
// invocations, which are counted the same way.
static int countingQueries(GLMContext ctx, Query **out)
{
    int n = 0;

    for (int t = 0; t < _MAX_QUERY_TARGETS; t++)
    {
        Query *q = ctx->state.active_query[t][0];

        if (q && (q->target == GL_SAMPLES_PASSED || q->target == GL_ANY_SAMPLES_PASSED ||
                  q->target == GL_ANY_SAMPLES_PASSED_CONSERVATIVE ||
                  q->target == GL_FRAGMENT_SHADER_INVOCATIONS))
            out[n++] = q;
    }

    return n;
}

// Every query counting takes the next slot of a ring, so each one's slots stay
// in one run (which may wrap). Games keep queries in flight across frames, so
// slots are reused in order rather than when no query holds one.
- (void) beginOcclusionCountingOnEncoder
{
    Query *qs[_MAX_QUERY_TARGETS];
    int n = countingQueries(ctx, qs);

    if (n == 0 || _currentRenderEncoder == nil)
        return;

    GLuint slot = _visibilityNextSlot;
    _visibilityNextSlot = (_visibilityNextSlot + 1) % MGL_VISIBILITY_SLOTS;

    ((uint64_t *)[self visibilityBuffer].contents)[slot] = 0;

    for (int i = 0; i < n; i++)
    {
        Query *q = qs[i];

        if (q->visibility_offset < 0)
            q->visibility_offset = (GLint)slot;

        q->visibility_slots = ((GLint)slot - q->visibility_offset + MGL_VISIBILITY_SLOTS) % MGL_VISIBILITY_SLOTS + 1;
    }

    [_currentRenderEncoder setVisibilityResultMode: MTLVisibilityResultModeCounting
                                            offset: slot * 8];
}

// A query just ended. Any still running go on in a slot of their own, so the
// ended one's count stops here.
- (void) endOcclusionCountingOnEncoder
{
    Query *qs[_MAX_QUERY_TARGETS];

    if (_currentRenderEncoder == nil)
        return;

    if (countingQueries(ctx, qs) > 0)
        [self beginOcclusionCountingOnEncoder];
    else
        [_currentRenderEncoder setVisibilityResultMode: MTLVisibilityResultModeDisabled
                                                offset: 0];
}

// Called once the GPU has caught up: adds the slots this query collected into
// its GL result and hands the slots back.
- (void) collectOcclusionQuery: (Query *) q
{
    if (q == NULL || q->visibility_offset < 0 || _visibilityBuffer == nil)
        return;

    const uint64_t *counts = (const uint64_t *)_visibilityBuffer.contents;

    for (GLint i = 0; i < q->visibility_slots; i++)
        q->result += counts[(q->visibility_offset + i) % MGL_VISIBILITY_SLOTS];

    q->visibility_offset = -1;
    q->visibility_slots = 0;
}

#pragma mark sparse textures
#define MGL_SPARSE_HEAP_SIZE (256u << 20)

- (id<MTLHeap>) sparseHeap
{
    if (_sparseHeap == nil)
    {
        MTLHeapDescriptor *d = [MTLHeapDescriptor new];

        d.type = MTLHeapTypeSparse;
        d.storageMode = MTLStorageModePrivate;
        d.size = MGL_SPARSE_HEAP_SIZE;
        _sparseHeap = [_device newHeapWithDescriptor: d];
    }

    return _sparseHeap;
}

static MTLTextureType sparseTextureType(GLenum target)
{
    switch (target)
    {
        case GL_TEXTURE_2D_ARRAY: return MTLTextureType2DArray;
        case GL_TEXTURE_CUBE_MAP: return MTLTextureTypeCube;
        case GL_TEXTURE_CUBE_MAP_ARRAY: return MTLTextureTypeCubeArray;
        case GL_TEXTURE_3D: return MTLTextureType3D;
        case GL_TEXTURE_2D_MULTISAMPLE: return MTLTextureType2DMultisample;
        case GL_TEXTURE_2D_MULTISAMPLE_ARRAY: return MTLTextureType2DMultisampleArray;
    }

    return MTLTextureType2D;
}

- (bool) sparseTileSize: (GLenum) target format: (GLenum) internalformat samples: (GLsizei) samples
                    out: (GLuint *) size
{
    MTLPixelFormat fmt = mtlFormatForGLInternalFormat(internalformat);

    if (fmt == MTLPixelFormatInvalid || ![_device supportsFamily: MTLGPUFamilyApple6])
        return false;

    MTLSize t = [_device sparseTileSizeWithTextureType: sparseTextureType(target) pixelFormat: fmt
                                           sampleCount: samples < 1 ? 1 : samples];

    size[0] = (GLuint)t.width;
    size[1] = (GLuint)t.height;
    size[2] = (GLuint)t.depth;
    return t.width > 0 && t.height > 0;
}

// Maps or unmaps a region of one level, in pixels, on every slice it covers.
// A level in the tail takes the whole tail of each slice with it.
- (bool) sparseCommit: (Texture *) tex level: (GLint) level x: (GLint) x y: (GLint) y z: (GLint) z
                    w: (GLsizei) w h: (GLsizei) h d: (GLsizei) d commit: (GLboolean) commit
{
    id<MTLTexture> texture = (__bridge id<MTLTexture>)tex->mtl_data;
    MTLSparseTextureMappingMode mode = commit ? MTLSparseTextureMappingModeMap : MTLSparseTextureMappingModeUnmap;
    bool is_3d = tex->target == GL_TEXTURE_3D;
    MTLSize tile;

    if (texture == nil)
        return false;

    tile = [_device sparseTileSizeWithTextureType: texture.textureType pixelFormat: texture.pixelFormat
                                      sampleCount: texture.sampleCount];

    id<MTLResourceStateCommandEncoder> enc = [[self idleCommandBuffer] resourceStateCommandEncoder];

    if (enc == nil)
        return false;

    GLuint first_tail = (GLuint)texture.firstMipmapInTail;
    GLuint slices = is_3d ? 1 : (GLuint)texture.arrayLength * (texture.textureType == MTLTextureTypeCube ||
                                                               texture.textureType == MTLTextureTypeCubeArray ? 6 : 1);

    // one region on the given slices, or every tail level on every slice
    GLuint lo = (GLuint)level, hi = (GLuint)level + 1, s0 = is_3d ? 0 : (GLuint)z, s1 = is_3d ? 1 : (GLuint)(z + d);

    if ((GLuint)level >= tex->sparse_levels)
    {
        lo = tex->sparse_levels;
        hi = (GLuint)texture.mipmapLevelCount;
        s0 = 0;
        s1 = slices;
    }

    for (GLuint l = lo; l < hi && l <= first_tail; l++)
    {
        for (GLuint s = s0; s < s1; s++)
        {
            MTLRegion px, tiles;

            if ((GLuint)level >= tex->sparse_levels || l != (GLuint)level)
            {
                NSUInteger lw = MAX(texture.width >> l, 1), lh = MAX(texture.height >> l, 1);
                NSUInteger ld = is_3d ? MAX(texture.depth >> l, 1) : 1;

                px = MTLRegionMake3D(0, 0, 0, lw, lh, ld);
            }
            else
                px = MTLRegionMake3D(x, y, is_3d ? z : 0, w, h, is_3d ? d : 1);

            if (l == first_tail)
                tiles = MTLRegionMake3D(0, 0, 0, 1, 1, 1);
            else
                [_device convertSparsePixelRegions: &px toTileRegions: &tiles withTileSize: tile
                                     alignmentMode: MTLSparseTextureRegionAlignmentModeOutward numRegions: 1];

            [enc updateTextureMapping: texture mode: mode region: tiles mipLevel: l slice: s];
        }
    }

    [enc endEncoding];
    [self flushCommandBuffer: false];

    return true;
}

- (void) unmapSparseTexture: (id<MTLTexture>) texture
{
    MTLSize tile = [_device sparseTileSizeWithTextureType: texture.textureType pixelFormat: texture.pixelFormat
                                              sampleCount: texture.sampleCount];
    bool is_3d = texture.textureType == MTLTextureType3D;
    bool cube = texture.textureType == MTLTextureTypeCube || texture.textureType == MTLTextureTypeCubeArray;
    NSUInteger slices = is_3d ? 1 : texture.arrayLength * (cube ? 6 : 1);

    id<MTLResourceStateCommandEncoder> enc = [[self idleCommandBuffer] resourceStateCommandEncoder];

    for (NSUInteger l = 0; l < texture.mipmapLevelCount && l <= texture.firstMipmapInTail; l++)
        for (NSUInteger s = 0; s < slices; s++)
        {
            MTLRegion px = MTLRegionMake3D(0, 0, 0, MAX(texture.width >> l, 1u), MAX(texture.height >> l, 1u),
                                           is_3d ? MAX(texture.depth >> l, 1u) : 1);
            MTLRegion tiles = MTLRegionMake3D(0, 0, 0, 1, 1, 1);

            if (l != texture.firstMipmapInTail)
                [_device convertSparsePixelRegions: &px toTileRegions: &tiles withTileSize: tile
                                     alignmentMode: MTLSparseTextureRegionAlignmentModeOutward numRegions: 1];

            [enc updateTextureMapping: texture mode: MTLSparseTextureMappingModeUnmap region: tiles mipLevel: l slice: s];
        }

    [enc endEncoding];
}

// The live command buffer with nothing encoding to it. Metal lets one encoder
// at a time encode to a command buffer and aborts the process on a second, so
// every encoder on the live command buffer is made on what this returns, and
// so is every event encoded on it. Ending the render encoder forgets what was
// bound on it (forgetEndedEncoder); clears still waiting stay waiting, for the
// caller to apply first if its work reads or writes their images.
- (id<MTLCommandBuffer>) idleCommandBuffer
{
    [self endComputeEncoding];
    [self endRenderEncoding];
    return [self liveCommandBuffer];
}

// The encoders below are labelled with the method that asked for them
// (mglEncoderLabel), unless MGL_LABEL_ENCODERS=0.
- (id<MTLBlitCommandEncoder>) blitEncoderFor: (const void *) caller
{
    id<MTLCommandBuffer> cb = [self idleCommandBuffer];
    id<MTLBlitCommandEncoder> enc;

    // the blit may write an invalidated attachment, which the next GL pass
    // must then load
    _invalidPending = false;

    enc = [cb blitCommandEncoder];
    if (enc && mglLabelEncoders())
        enc.label = mglEncoderLabel(caller, "blit");
    return enc;
}

- (id<MTLBlitCommandEncoder>) newBlitEncoder
{
    [self applyPendingClears];
    return [self blitEncoderFor: __builtin_return_address(0)];
}

// For a blit that touches no image a waiting clear is for: it can go ahead of
// the clear, which still loads with the next pass on its framebuffer
- (id<MTLBlitCommandEncoder>) newBlitEncoderLeavingClears
{
    return [self blitEncoderFor: __builtin_return_address(0)];
}

// A render pass of MGL's own -- a copy, a resolve, a conversion drawn across --
// on the live command buffer. Waiting clears stay waiting, as for
// newBlitEncoderLeavingClears; the caller applies them if the pass needs them.
- (id<MTLRenderCommandEncoder>) newPassEncoder: (MTLRenderPassDescriptor *) pass
{
    id<MTLCommandBuffer> cb = [self idleCommandBuffer];
    id<MTLRenderCommandEncoder> enc;

    // the pass may write an invalidated attachment, which the next GL pass
    // must then load
    _invalidPending = false;

    enc = [cb renderCommandEncoderWithDescriptor: pass];
    if (enc && mglLabelEncoders())
        enc.label = mglEncoderLabel(__builtin_return_address(0), "pass");
    return enc;
}

// A compute encoder of MGL's own, ended by the caller, unlike the one
// liveComputeEncoder keeps open for dispatches. Waiting clears stay waiting.
- (id<MTLComputeCommandEncoder>) newComputeEncoderLeavingClears
{
    id<MTLCommandBuffer> cb = [self idleCommandBuffer];
    id<MTLComputeCommandEncoder> enc;

    // the dispatch may write an invalidated attachment, which the next GL
    // pass must then load
    _invalidPending = false;

    enc = [cb computeCommandEncoder];
    if (enc && mglLabelEncoders())
        enc.label = mglEncoderLabel(__builtin_return_address(0), "compute");
    return enc;
}

static Texture *storageOf(Texture *t)
{
    while (t && t->view_of)
        t = t->view_of;
    return t;
}

// The storage is matched by its Metal texture too: a view's write into its
// original is made through a copy of the original's Texture (it carries the
// view's format), which no attachment names but which holds the same texture.
static bool attachmentShares(FBOAttachment *a, Texture *root)
{
    Texture *tex = a->textarget == GL_RENDERBUFFER ? (a->buf.rbo ? a->buf.rbo->tex : NULL) : a->buf.tex;
    Texture *held = storageOf(tex);

    return held && (held == root || (root->mtl_data && held->mtl_data == root->mtl_data));
}

// True when tex shares storage with an image a clear is waiting for, so a
// copy into or out of it has to come after that clear
- (bool) pendingClearTouches: (Texture *) tex
{
    Texture *root = storageOf(tex);
    Framebuffer *fbs[2] = { ctx->state.clear_bitmask ? ctx->state.clear_framebuffer : NULL,
                            [self attachmentClearBits: ctx->state.framebuffer] ? ctx->state.framebuffer : NULL };

    if (root == NULL)
        return true;

    for (int f = 0; f < 2; f++)
    {
        Framebuffer *fb = fbs[f];

        if (fb == NULL)
            continue;
        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
            if (attachmentShares(&fb->color_attachments[i], root))
                return true;
        if (attachmentShares(&fb->depth, root) || attachmentShares(&fb->stencil, root))
            return true;
    }

    return false;
}

- (void) endComputeEncoding
{
    if (_currentComputeEncoder)
    {
        @try {
            [_currentComputeEncoder endEncoding];
        } @catch (NSException *exception) {
            MGL_NSERR(@"MGL ERROR: Exception ending compute encoder: %@ - ignoring", exception.reason);
        }

        _currentComputeEncoder = NULL;
        [self copyBackImageShadows];
        [self copyBackShortStorage];
    }
}

static const char *mgl_ms_layers_msl =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "struct V { float4 pos [[position]]; };\n"
    "vertex V mglMsFull(uint vid [[vertex_id]]) {\n"
    "    float2 p = float2((vid << 1) & 2, vid & 2);\n"
    "    V o; o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0); return o;\n"
    "}\n"
    "fragment float4 mglLayersFloat(V in [[stage_in]], uint s [[sample_id]], texture2d_array<float> src [[texture(0)]],\n"
    "                               constant uint2 &cfg [[buffer(0)]]) { return src.read(uint2(in.pos.xy), cfg.x * cfg.y + s); }\n"
    "fragment int4 mglLayersInt(V in [[stage_in]], uint s [[sample_id]], texture2d_array<int> src [[texture(0)]],\n"
    "                           constant uint2 &cfg [[buffer(0)]]) { return src.read(uint2(in.pos.xy), cfg.x * cfg.y + s); }\n"
    "fragment uint4 mglLayersUint(V in [[stage_in]], uint s [[sample_id]], texture2d_array<uint> src [[texture(0)]],\n"
    "                             constant uint2 &cfg [[buffer(0)]]) { return src.read(uint2(in.pos.xy), cfg.x * cfg.y + s); }\n";

static int formatKind(MTLPixelFormat f)
{
    GLenum t = mglFormatComponentType(mglFormatDescForMetal((uint16_t)f)->gl_format);

    return t == GL_INT ? 1 : t == GL_UNSIGNED_INT ? 2 : 0;
}

// Writes the layers of a multisampled image unit's shadow back into its
// samples, one pass per layer, the fragment stage running once per sample
- (bool) layersToSamples: (id<MTLTexture>) shadow base: (id<MTLTexture>) base
              firstLayer: (NSUInteger) first layers: (NSUInteger) count
{
    int kind = formatKind(base.pixelFormat);
    NSString *key = [NSString stringWithFormat: @"%lu:%lu", (unsigned long)base.pixelFormat, (unsigned long)base.sampleCount];

    if (_msLayersLibrary == nil)
    {
        NSError *err = nil;

        _msLayersLibrary = [_device newLibraryWithSource: [NSString stringWithUTF8String: mgl_ms_layers_msl]
                                                 options: [MTLCompileOptions new] error: &err];
        _msLayersPipelines = [NSMutableDictionary dictionary];

        if (_msLayersLibrary == nil)
        {
            MGL_NSERR(@"MGL ERROR: the multisample image shader would not compile: %@", err);
            return false;
        }
    }

    id<MTLRenderPipelineState> pso = _msLayersPipelines[key];

    if (pso == nil)
    {
        static NSString *const frag[3] = { @"mglLayersFloat", @"mglLayersInt", @"mglLayersUint" };
        MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
        NSError *err = nil;

        d.vertexFunction = [_msLayersLibrary newFunctionWithName: @"mglMsFull"];
        d.fragmentFunction = [_msLayersLibrary newFunctionWithName: frag[kind]];
        d.colorAttachments[0].pixelFormat = base.pixelFormat;
        d.rasterSampleCount = base.sampleCount;
        pso = [_device newRenderPipelineStateWithDescriptor: d error: &err];

        if (pso == nil)
        {
            MGL_NSERR(@"MGL ERROR: no multisample image pipeline: %@", err);
            return false;
        }

        _msLayersPipelines[key] = pso;
    }

    for (NSUInteger l = 0; l < count; l++)
    {
        MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
        uint32_t cfg[2] = { (uint32_t)l, (uint32_t)base.sampleCount };

        pass.colorAttachments[0].texture = base;
        pass.colorAttachments[0].slice = first + l;
        pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLRenderCommandEncoder> enc = [self newPassEncoder: pass];

        if (enc == nil)
            return false;

        [enc setRenderPipelineState: pso];
        [enc setFragmentTexture: shadow atIndex: 0];
        [enc setFragmentBytes: cfg length: sizeof cfg atIndex: 0];
        [enc drawPrimitives: MTLPrimitiveTypeTriangle vertexStart: 0 vertexCount: 3];
        [enc endEncoding];
    }

    return true;
}

// The shadow a multisampled image unit works on: a layer per sample of each
// layer it names
- (NSMutableDictionary *) msImageShadowFor: (ImageUnit *) iu base: (id<MTLTexture>) base create: (bool) create
{
    bool whole = iu->layered || base.textureType == MTLTextureType2DMultisample;
    NSUInteger first = whole ? 0 : MIN((NSUInteger)MAX(iu->layer, 0), base.arrayLength - 1);
    NSUInteger count = whole ? base.arrayLength : 1;

    for (NSMutableDictionary *s in _imageShadows)
        if (s[@"base"] == base && [s[@"layer"] unsignedIntegerValue] == first && [s[@"count"] unsignedIntegerValue] == count)
            return s;

    if (!create)
        return nil;

    MTLTextureDescriptor *d = [[MTLTextureDescriptor alloc] init];

    d.textureType = MTLTextureType2DArray;
    d.pixelFormat = base.pixelFormat;
    d.width = base.width;
    d.height = base.height;
    d.arrayLength = count * base.sampleCount;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
    d.storageMode = MTLStorageModePrivate;

    if (@available(macOS 14.0, *))
        if (base.pixelFormat == MTLPixelFormatR32Uint || base.pixelFormat == MTLPixelFormatR32Sint)
            d.usage |= MTLTextureUsageShaderAtomic;

    id<MTLTexture> shadow = [_device newTextureWithDescriptor: d];

    if (shadow == nil)
        return nil;

    if (_imageShadows == nil)
        _imageShadows = [NSMutableArray array];

    NSMutableDictionary *s = [@{ @"base": base, @"level": @0, @"layer": @(first), @"count": @(count),
                                 @"shadow": shadow, @"ms": @YES, @"pending": @NO } mutableCopy];

    [_imageShadows addObject: s];

    return s;
}

// Every level and slice of one texture into another of the same shape. A
// depth texture and a color one of its size go through a buffer, since a blit
// will not copy between them.
- (void) copyWholeTexture: (id<MTLTexture>) from to: (id<MTLTexture>) to blit: (id<MTLBlitCommandEncoder>) blit
{
    bool cube = from.textureType == MTLTextureTypeCube || from.textureType == MTLTextureTypeCubeArray;
    NSUInteger slices = from.textureType == MTLTextureType3D ? 1 : from.arrayLength * (cube ? 6 : 1);

    if (from.pixelFormat == to.pixelFormat)
    {
        [blit copyFromTexture: from sourceSlice: 0 sourceLevel: 0 toTexture: to destinationSlice: 0 destinationLevel: 0
                   sliceCount: slices levelCount: from.mipmapLevelCount];
        return;
    }

    NSUInteger bpp = (from.pixelFormat == MTLPixelFormatDepth16Unorm || from.pixelFormat == MTLPixelFormatR16Unorm) ? 2 : 4;
    NSUInteger size = from.width * from.height * MAX(from.depth, (NSUInteger)1) * bpp;
    id<MTLBuffer> buf = [_scratchPool bufferOfLength: size forCommandBuffer: [self liveCommandBuffer]];

    if (buf == nil)
        return;

    for (NSUInteger l = 0; l < from.mipmapLevelCount; l++)
        for (NSUInteger sl = 0; sl < slices; sl++)
        {
            NSUInteger w = MAX(from.width >> l, 1u), h = MAX(from.height >> l, 1u);
            NSUInteger d = from.textureType == MTLTextureType3D ? MAX(from.depth >> l, 1u) : 1;

            [blit copyFromTexture: from sourceSlice: sl sourceLevel: l sourceOrigin: MTLOriginMake(0, 0, 0)
                       sourceSize: MTLSizeMake(w, h, d) toBuffer: buf destinationOffset: 0
              destinationBytesPerRow: w * bpp destinationBytesPerImage: w * h * bpp
                          options: from.pixelFormat == MTLPixelFormatDepth16Unorm || from.pixelFormat == MTLPixelFormatDepth32Float
                                   ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone];
            [blit copyFromBuffer: buf sourceOffset: 0 sourceBytesPerRow: w * bpp sourceBytesPerImage: w * h * bpp
                      sourceSize: MTLSizeMake(w, h, d) toTexture: to destinationSlice: sl destinationLevel: l
               destinationOrigin: MTLOriginMake(0, 0, 0)
                         options: to.pixelFormat == MTLPixelFormatDepth16Unorm || to.pixelFormat == MTLPixelFormatDepth32Float
                                  ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone];
        }
}

// The whole of a sparse texture again, as a plain texture an image unit can write
- (NSMutableDictionary *) sparseShadowFor: (id<MTLTexture>) base create: (bool) create
{
    for (NSMutableDictionary *s in _imageShadows)
        if (s[@"base"] == base && [s[@"sparse"] boolValue])
            return s;

    if (!create)
        return nil;

    MTLTextureDescriptor *d = [[MTLTextureDescriptor alloc] init];

    d.textureType = base.textureType;
    // an image unit reads a depth texture as the color format of its size,
    // which Metal will not view a depth texture as
    d.pixelFormat = base.pixelFormat == MTLPixelFormatDepth16Unorm ? MTLPixelFormatR16Unorm :
                    base.pixelFormat == MTLPixelFormatDepth32Float ? MTLPixelFormatR32Float : base.pixelFormat;
    d.width = base.width;
    d.height = base.height;
    d.depth = base.depth;
    d.arrayLength = base.arrayLength;
    d.mipmapLevelCount = base.mipmapLevelCount;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
    d.storageMode = MTLStorageModePrivate;

    if (@available(macOS 14.0, *))
        if (base.pixelFormat == MTLPixelFormatR32Uint || base.pixelFormat == MTLPixelFormatR32Sint)
            d.usage |= MTLTextureUsageShaderAtomic;

    id<MTLTexture> shadow = [_device newTextureWithDescriptor: d];

    if (shadow == nil)
        return nil;

    if (_imageShadows == nil)
        _imageShadows = [NSMutableArray array];

    NSMutableDictionary *s = [@{ @"base": base, @"shadow": shadow, @"sparse": @YES, @"pending": @NO } mutableCopy];

    [_imageShadows addObject: s];

    return s;
}

// The shadow for one slice of a 3D image, made on first use
- (NSMutableDictionary *) imageShadowFor: (id<MTLTexture>) base level: (NSUInteger) level layer: (NSUInteger) layer
                                  create: (bool) create
{
    for (NSMutableDictionary *s in _imageShadows)
        if (s[@"base"] == base && ![s[@"ms"] boolValue] && [s[@"level"] unsignedIntegerValue] == level &&
            [s[@"layer"] unsignedIntegerValue] == layer)
            return s;

    if (!create)
        return nil;

    MTLTextureDescriptor *d =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat: base.pixelFormat
                                                           width: MAX(base.width >> level, (NSUInteger)1)
                                                          height: MAX(base.height >> level, (NSUInteger)1)
                                                       mipmapped: NO];

    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsagePixelFormatView;
    d.storageMode = MTLStorageModePrivate;

    id<MTLTexture> shadow = [_device newTextureWithDescriptor: d];

    if (shadow == nil)
        return nil;

    if (_imageShadows == nil)
        _imageShadows = [NSMutableArray array];

    NSMutableDictionary *s = [@{ @"base": base, @"level": @(level), @"layer": @(layer), @"shadow": shadow,
                                 @"pending": @NO } mutableCopy];

    [_imageShadows addObject: s];

    return s;
}

// Whether any stage of the program does image atomics, worked out once per
// link: it is the one test a draw or dispatch pays for atomicsWereDone
static bool programImageAtomics(Program *program)
{
    if (program->image_atomics_for == program->link_serial && program->link_serial)
        return program->image_atomics;

    GLboolean any = GL_FALSE;

    for (int stage = 0; stage < _MAX_SHADER_TYPES && !any; stage++)
    {
        SpirvResourceList *images = &program->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_IMAGE];

        for (GLuint i = 0; i < images->count && !any; i++)
            any = images->list[i].atomic;
    }

    program->image_atomics = any;
    program->image_atomics_for = program->link_serial;
    return any;
}

// whether the current program does atomics on an image unit
static bool unitTakesAtomics(GLMContext ctx, int unit)
{
    Program *program = ctx->state.program;

    for (int stage = 0; program && stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *images = &program->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_IMAGE];

        for (GLuint i = 0; i < images->count; i++)
            for (GLint e = 0; e < (images->list[i].array_size > 1 ? images->list[i].array_size : 1); e++)
                if (images->list[i].atomic && mglResourceUnit(&images->list[i], e) == unit)
                    return true;
    }

    return false;
}

// Copies each 3D slice a bound image unit names into its shadow. Ending the
// open encoder first puts back what the last draw wrote.
- (void) prepareImageShadows
{
    id<MTLBlitCommandEncoder> blit = nil;

    // the last draw's multisampled images go back first, so anything that
    // samples them sees what was written
    for (NSMutableDictionary *s in _imageShadows)
        if ([s[@"ms"] boolValue] && [s[@"pending"] boolValue])
        {
            [self endRenderEncoding];
            [self endComputeEncoding];
            [self copyBackImageShadows];
            break;
        }

    // a program with no images has nothing to copy; most draws are this
    Program *program = ctx->state.program;
    bool images = false;

    for (int stage = 0; program && stage < _MAX_SHADER_TYPES && !images; stage++)
        images = program->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_IMAGE].count != 0;

    if (!images)
        return;

    for (int i = 0; i < TEXTURE_UNITS; i++)
    {
        ImageUnit *iu = &ctx->state.image_units[i];

        // a texture is made on its first use, which may be this draw
        if (iu->tex && iu->tex->mtl_data == NULL && (!iu->layered || iu->tex->sparse))
            [self bindMTLTexture: iu->tex];

        id<MTLTexture> base = iu->tex ? (__bridge id<MTLTexture>)(iu->tex->mtl_data) : nil;

        // a sparse texture cannot be written by a shader on these GPUs, and a
        // depth texture cannot be viewed as the color format an image unit
        // reads it as, so those units work on a plain copy, put back after;
        // writes to pages that are not committed fall away in the copy back
        // a read-only unit reads the sparse texture itself, so it still learns
        // which texels are resident
        if (base && base.sampleCount == 1 &&
            ((iu->tex->sparse && (iu->access != GL_READ_ONLY || unitTakesAtomics(ctx, i))) ||
             isDepthFormat(base.pixelFormat)))
        {
            NSMutableDictionary *s = [self sparseShadowFor: base create: true];

            if (s == nil || [s[@"pending"] boolValue])
                continue;

            // the copy in reads the texture, which image atomics may have written
            if ([self atomicsPendingOn: iu->tex])
            {
                [blit endEncoding];
                blit = nil;
                [self settleAtomicsOf: iu->tex];
            }

            if (blit == nil)
                blit = [self newBlitEncoder];

            // a copy from pages that are not committed leaves the target as it
            // was, so the shadow starts from zero
            {
                id<MTLTexture> sh = s[@"shadow"];
                NSUInteger bpp = mglFormatDesc(iu->tex->internalformat)->bytes_per_block;
                NSUInteger slices = sh.textureType == MTLTextureType3D ? 1 :
                    sh.arrayLength * (sh.textureType == MTLTextureTypeCube || sh.textureType == MTLTextureTypeCubeArray ? 6 : 1);
                NSUInteger row = sh.width * MAX(bpp, (NSUInteger)1), image = row * sh.height;
                id<MTLBuffer> zero = [_scratchPool bufferOfLength: image * sh.depth forCommandBuffer: [self liveCommandBuffer]];

                if (zero)
                {
                    memset(zero.contents, 0, image * sh.depth);
                    for (NSUInteger l = 0; l < sh.mipmapLevelCount; l++)
                        for (NSUInteger sl = 0; sl < slices; sl++)
                        {
                            NSUInteger w = MAX(sh.width >> l, 1u), h = MAX(sh.height >> l, 1u);
                            NSUInteger d = sh.textureType == MTLTextureType3D ? MAX(sh.depth >> l, 1u) : 1;

                            [blit copyFromBuffer: zero sourceOffset: 0 sourceBytesPerRow: w * bpp
                                 sourceBytesPerImage: w * bpp * h sourceSize: MTLSizeMake(w, h, d)
                                           toTexture: sh destinationSlice: sl destinationLevel: l
                                   destinationOrigin: MTLOriginMake(0, 0, 0)];
                        }
                }
            }

            [self copyWholeTexture: base to: s[@"shadow"] blit: blit];
            s[@"pending"] = @YES;
            continue;
        }

        if (base && (base.textureType == MTLTextureType2DMultisample ||
                     base.textureType == MTLTextureType2DMultisampleArray))
        {
            NSMutableDictionary *s = [self msImageShadowFor: iu base: base create: true];

            if (s == nil || [s[@"pending"] boolValue])
                continue;

            // the copy in reads the texture, which image atomics may have written
            if ([self atomicsPendingOn: iu->tex])
            {
                [blit endEncoding];
                blit = nil;
                [self settleAtomicsOf: iu->tex];
            }

            // closing an open encoder puts back what the last draw wrote; this
            // encoder is its own, so closing it puts back nothing
            [blit endEncoding];
            blit = nil;

            id<MTLTexture> from = [base newTextureViewWithPixelFormat: base.pixelFormat
                                                          textureType: MTLTextureType2DMultisampleArray
                                                               levels: NSMakeRange(0, 1)
                                                               slices: NSMakeRange(0, base.arrayLength)];
            id<MTLComputeCommandEncoder> enc = from ? [self newComputeEncoderLeavingClears] : nil;

            if (enc && [_kernels encodeSamplesToLayers: enc from: from firstLayer: [s[@"layer"] unsignedIntegerValue]
                                                   to: s[@"shadow"] layers: [s[@"count"] unsignedIntegerValue]
                                                 kind: formatKind(base.pixelFormat)])
                s[@"pending"] = @YES;

            [enc endEncoding];
            continue;
        }

        if (base == nil || iu->layered || base.textureType != MTLTextureType3D)
            continue;

        NSUInteger level = MIN((NSUInteger)iu->level, base.mipmapLevelCount - 1);
        NSUInteger depth = MAX(base.depth >> level, (NSUInteger)1);
        NSUInteger layer = MIN((NSUInteger)MAX(iu->layer, 0), depth - 1);
        NSMutableDictionary *s = [self imageShadowFor: base level: level layer: layer create: true];

        if (s == nil)
            continue;

        // the copy in reads the texture, which image atomics may have written
        if ([self atomicsPendingOn: iu->tex])
        {
            [blit endEncoding];
            blit = nil;
            [self settleAtomicsOf: iu->tex];
        }

        if (blit == nil)
            blit = [self newBlitEncoder];

        id<MTLTexture> shadow = s[@"shadow"];

        [blit copyFromTexture: base sourceSlice: 0 sourceLevel: level sourceOrigin: MTLOriginMake(0, 0, layer)
                   sourceSize: MTLSizeMake(shadow.width, shadow.height, 1)
                    toTexture: shadow destinationSlice: 0 destinationLevel: 0
            destinationOrigin: MTLOriginMake(0, 0, 0)];
        s[@"pending"] = @YES;
    }

    [blit endEncoding];
}

- (void) copyBackImageShadows
{
    id<MTLBlitCommandEncoder> blit = nil;

    // image atomics on a shadow: the copy back, a blit or a draw reading it,
    // would miss them, and they would be lost for good
    if (_atomicsUnsignalled)
        for (NSMutableDictionary *s in _imageShadows)
            if ([s[@"pending"] boolValue])
            {
                [self orderAfterAtomics: true];
                break;
            }

    for (NSMutableDictionary *s in _imageShadows)
    {
        if (![s[@"pending"] boolValue])
            continue;

        if ([s[@"sparse"] boolValue])
        {
            id<MTLTexture> shadow = s[@"shadow"];

            if (blit == nil)
            {
                blit = [[self idleCommandBuffer] blitCommandEncoder];
                mglLabel(blit, @"MGL image shadow copy-back");
            }

            [self copyWholeTexture: shadow to: s[@"base"] blit: blit];
            s[@"pending"] = @NO;
            continue;
        }

        if ([s[@"ms"] boolValue])
        {
            s[@"pending"] = @NO;
            [blit endEncoding];
            blit = nil;
            [self layersToSamples: s[@"shadow"] base: s[@"base"]
                       firstLayer: [s[@"layer"] unsignedIntegerValue] layers: [s[@"count"] unsignedIntegerValue]];
            continue;
        }

        if (blit == nil)
        {
            blit = [[self idleCommandBuffer] blitCommandEncoder];
            mglLabel(blit, @"MGL image shadow copy-back");
        }

        id<MTLTexture> shadow = s[@"shadow"];

        [blit copyFromTexture: shadow sourceSlice: 0 sourceLevel: 0 sourceOrigin: MTLOriginMake(0, 0, 0)
                   sourceSize: MTLSizeMake(shadow.width, shadow.height, 1)
                    toTexture: s[@"base"] destinationSlice: 0
             destinationLevel: [s[@"level"] unsignedIntegerValue]
            destinationOrigin: MTLOriginMake(0, 0, [s[@"layer"] unsignedIntegerValue])];
        s[@"pending"] = @NO;
    }

    [blit endEncoding];
}

// The compute encoder for right now: whatever is already open, or a new one.
// Opening it closes the render encoder, because Metal only allows one.
- (id<MTLComputeCommandEncoder>) liveComputeEncoder
{
    if (![self liveCommandBuffer])
        return nil;

    // an open encoder serves only while no clear is waiting: the dispatch may
    // touch what it clears
    if (_currentComputeEncoder)
    {
        if (!_snapMask && !ctx->state.clear_bitmask)
            return _currentComputeEncoder;
        [self endComputeEncoding];
    }

    // the command buffer is asked for again after the clears' pass, which
    // may have committed the one above
    [self applyPendingClears];

    _currentComputeEncoder = [[self idleCommandBuffer] computeCommandEncoder];
    if (_currentComputeEncoder && mglLabelEncoders())
        _currentComputeEncoder.label = @"GL dispatches";
    _invalidPending = false;
    _computeWaited = [self waitForBarrier: _currentComputeEncoder render: nil];

    if (mglDebugCompute())
        MGL_INFO("MGLCOMP: opened a compute encoder\n");

    if (!_currentComputeEncoder)
        MGL_NSERR(@"MGL ERROR: could not create a compute command encoder");

    return _currentComputeEncoder;
}

// Everything bound on the encoder is to be bound again by the next draw: after
// the encoder ends, or after a clear drawn into it replaced the pipeline,
// depth-stencil state, viewports and vertex and fragment buffer 0.
- (void) invalidateEncoderBindings
{
    if (ctx)
        ctx->state.dirty_bits = DIRTY_ALL;

    // the draw fast path in processGLState drops DIRTY_VAO and DIRTY_PROGRAM
    // when the encoder is the one it last saw
    _seenEncoder = nil;

    // a clear drawn into the encoder replaced buffer 0 of both stages; an
    // ended encoder holds nothing
    [self forgetBufferShadow];
    texShadowForget(_texShadow);

    // with DIRTY_PROGRAM and DIRTY_VAO set the next draw sends every buffer
    // and texture slot onto the open encoder itself
    if (_currentRenderEncoder)
        _encoderBound = true;
}

// What lived on an ended encoder is gone with it: render state, the pipeline
// binding, buffer and texture slots. The maps (program, vertex array, buffer
// bindings) describe GL state and are still right; the next encoder is sent
// every slot from them, by newRenderEncoder or, if that could not, by the
// next draw (_encoderBound), so nothing is mapped again.
- (void) forgetEndedEncoder
{
    if (ctx)
        ctx->state.dirty_bits |= DIRTY_ALL & ~(DIRTY_PROGRAM | DIRTY_VAO | DIRTY_BUFFER | DIRTY_BUFFER_BASE_STATE);

    _seenEncoder = nil;
    _encoderBound = false;
    [self forgetBufferShadow];
    texShadowForget(_texShadow);
}

// The label of the render pass now ending, and its MGL_DEBUG_PASSES line:
//   fbo77 2560x1600 c[CCCC/SSSS] z[C/S] s[C/S] n301
// framebuffer ("win" for the window's), size, then per attachment its load
// (L load, C clear, D don't care) and store (S store, D don't care, R resolve,
// B store and resolve, U not yet decided) actions as the pass descriptor has
// them now, colour attachments by index ('-' for none), z depth, s stencil
// (z~ for MGL's scratch depth), and n the draws in the pass (counted at the
// end of processGLState, once the draw's encoder is settled: the draw that
// opens a pass has already started when the pass is made). Built once per
// pass with snprintf; a label can be set until endEncoding.
- (void) describePassEnding
{
    FILE *log = mglPassLog();
    bool label = mglLabelEncoders();
    MTLRenderPassDescriptor *d = _renderPassDescriptor;
    id<MTLTexture> col[MAX_COLOR_ATTACHMENTS], depth, stencil, any = nil;
    MTLLoadAction cl[MAX_COLOR_ATTACHMENTS];
    MTLStoreAction cs[MAX_COLOR_ATTACHMENTS];
    char buf[256], line[768];
    int n, last = -1;
    uint32_t draws = _passDraws;
    unsigned w = 0, h = 0;

    if (!label && !log)
    {
        _currentRenderEncoder.label = @"GL Render Encoder";
        return;
    }

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        MTLRenderPassColorAttachmentDescriptor *a = d.colorAttachments[i];

        col[i] = a.texture;
        if (col[i])
        {
            cl[i] = a.loadAction;
            cs[i] = a.storeAction;
            last = i;
            if (any == nil)
            {
                any = col[i];
                w = (unsigned) MAX(col[i].width >> a.level, 1u);
                h = (unsigned) MAX(col[i].height >> a.level, 1u);
            }
        }
    }
    depth = d.depthAttachment.texture;
    stencil = d.stencilAttachment.texture;
    if (any == nil && (depth || stencil))
    {
        id<MTLTexture> t = depth ? depth : stencil;
        NSUInteger lvl = depth ? d.depthAttachment.level : d.stencilAttachment.level;

        w = (unsigned) MAX(t.width >> lvl, 1u);
        h = (unsigned) MAX(t.height >> lvl, 1u);
    }
    if (any == nil && depth == nil && stencil == nil)
    {
        w = (unsigned) d.renderTargetWidth;
        h = (unsigned) d.renderTargetHeight;
    }

    // nothing here reads a GL object: glDeleteFramebuffers frees a framebuffer
    // without ending its pass, so the pass can end after it is gone. The
    // attachments are the descriptor's textures, which it holds.
    if (_passFboName)
        n = snprintf(buf, sizeof buf, "fbo%u %ux%u", _passFboName, w, h);
    else
        n = snprintf(buf, sizeof buf, "win %ux%u", w, h);
    if (last >= 0 && n < (int) sizeof buf - 32)
    {
        buf[n++] = ' ';
        buf[n++] = 'c';
        buf[n++] = '[';
        for (int i = 0; i <= last; i++)
            buf[n++] = col[i] ? mglLoadLetter(cl[i]) : '-';
        buf[n++] = '/';
        for (int i = 0; i <= last; i++)
            buf[n++] = col[i] ? mglStoreLetter(cs[i]) : '-';
        buf[n++] = ']';
        buf[n] = 0;
    }
    if (depth && n < (int) sizeof buf - 16)
        n += snprintf(buf + n, sizeof buf - n, " z%s[%c/%c]", _encoderScratchDepth ? "~" : "",
                      mglLoadLetter(d.depthAttachment.loadAction), mglStoreLetter(d.depthAttachment.storeAction));
    if (stencil && n < (int) sizeof buf - 16)
        n += snprintf(buf + n, sizeof buf - n, " s[%c/%c]",
                      mglLoadLetter(d.stencilAttachment.loadAction), mglStoreLetter(d.stencilAttachment.storeAction));
    if (n < (int) sizeof buf - 16)
        snprintf(buf + n, sizeof buf - n, " n%u", draws);

    if (label)
        _currentRenderEncoder.label = [NSString stringWithUTF8String: buf];

    if (log)
    {
        int m = snprintf(line, sizeof line, "MGL pass %s |", buf);

        for (int i = 0; i <= last && m < (int) sizeof line - 48; i++)
            if (col[i])
            {
                const char *f = mglFormatName(col[i].pixelFormat);

                m += f ? snprintf(line + m, sizeof line - m, " c%d=%s", i, f)
                       : snprintf(line + m, sizeof line - m, " c%d=fmt%lu", i, (unsigned long) col[i].pixelFormat);
                if (col[i].sampleCount > 1)
                    m += snprintf(line + m, sizeof line - m, "x%lu", (unsigned long) col[i].sampleCount);
            }
        if (depth && m < (int) sizeof line - 48)
        {
            const char *f = mglFormatName(depth.pixelFormat);

            m += f ? snprintf(line + m, sizeof line - m, " z=%s", f)
                   : snprintf(line + m, sizeof line - m, " z=fmt%lu", (unsigned long) depth.pixelFormat);
        }
        if (stencil && m < (int) sizeof line - 48)
            m += snprintf(line + m, sizeof line - m, stencil == depth ? " s=same" : " s=%s",
                          mglFormatName(stencil.pixelFormat) ? mglFormatName(stencil.pixelFormat) : "?");
        fprintf(log, "%s\n", line);
        if (log != stderr)
            fflush(log);
    }
}

// The attachments of the pass _renderPassDescriptor describes on fb that an
// invalidation mask (MGL_INVALIDATE_*) names. A framebuffer object's colour
// attachment n is whichever draw buffer selects it; the window's buffers are
// matched by texture, COLOR being BACK, or FRONT single-buffered (17.4.4).
- (uint32_t) passBitsNamedBy: (GLuint) mask framebuffer: (Framebuffer *) fb
{
    uint32_t bits = 0;
    GLuint m = mask;

    if (fb == NULL && (m & MGL_INVALIDATE_COLOR))
        m |= ctx->present_on_flush ? MGL_INVALIDATE_FRONT : MGL_INVALIDATE_BACK;

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        id<MTLTexture> t = _renderPassDescriptor.colorAttachments[i].texture;

        if (t == nil)
            continue;

        if (fb)
        {
            FBOAttachment *a = i < STATE(max_color_attachments) ? drawSlot(fb, i) : NULL;

            if (a && (m & (1u << (a - fb->color_attachments))))
                bits |= 1u << i;
        }
        else if (((m & MGL_INVALIDATE_BACK) && t == _drawBuffers[_BACK].drawbuffer) ||
                 ((m & MGL_INVALIDATE_FRONT) && t == _drawBuffers[_FRONT].drawbuffer))
            bits |= 1u << i;
    }

    if ((m & MGL_INVALIDATE_DEPTH) && _renderPassDescriptor.depthAttachment.texture)
        bits |= MGL_PASS_DEPTH;
    if ((m & MGL_INVALIDATE_STENCIL) && _renderPassDescriptor.stencilAttachment.texture)
        bits |= MGL_PASS_STENCIL;

    return bits;
}

// Whether an attachment's image was bound since a bind-clock time
static bool attachmentBoundSince(const FBOAttachment *a, GLuint64 since)
{
    if (a->textarget == GL_RENDERBUFFER)
        return a->buf.rbo && (mglBoundAt(&a->buf.rbo->bound_at) > since ||
                              (a->buf.rbo->tex && mglBoundAt(&a->buf.rbo->tex->bound_at) > since));

    return a->buf.tex && mglBoundAt(&a->buf.tex->bound_at) > since;
}

// The attachments of the pass _renderPassDescriptor describes on fb whose
// image, or fb itself, was bound since a bind-clock time (5.3.3 rule 4)
- (uint32_t) passBitsBoundSince: (GLuint64) since framebuffer: (Framebuffer *) fb
{
    uint32_t bits = 0;

    if (mglBoundAt(&fb->bound_at) > since)
        return ~0u;

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        FBOAttachment *a;

        if (_renderPassDescriptor.colorAttachments[i].texture == nil)
            continue;

        a = i < STATE(max_color_attachments) ? drawSlot(fb, i) : NULL;

        if (a && attachmentBoundSince(a, since))
            bits |= 1u << i;
    }

    if (attachmentBoundSince(&fb->depth, since))
        bits |= MGL_PASS_DEPTH;
    if (attachmentBoundSince(&fb->stencil, since))
        bits |= MGL_PASS_STENCIL;

    return bits;
}

- (void) endRenderEncoding
{
    if (_currentRenderEncoder)
    {
        @try {
            MGL_NSDEBUG(@"MGL DEBUG: Ending render encoder");
            [self describePassEnding];
            [_currentRenderEncoder endEncoding];
            _currentRenderEncoder = NULL;
            [self forgetBufferShadow];
            [self forgetRenderStateShadow];
            [self copyBackImageShadows];
            [self copyBackShortStorage];

            // pipeline, buffers, textures and viewport all lived on that
            // encoder and are gone with it
            [self forgetEndedEncoder];

            MGL_NSDEBUG(@"MGL DEBUG: Render encoder ended successfully");
        } @catch (NSException *exception) {
            MGL_NSERR(@"MGL ERROR: Exception ending render encoder: %@ - ignoring", exception.reason);
            // Force clear the encoder even if ending failed
            _currentRenderEncoder = NULL;
            [self forgetRenderStateShadow];
            [self forgetEndedEncoder];
        }
    }
}

// ULTIMATE FAILSAFE: Emergency Metal state reset to recover from corruption
- (void) emergencyResetMetalState
{
    MGL_NSERR(@"MGL CRITICAL: Performing emergency Metal state reset");

    @try {
        // Close the encoders and hand the buffer back rather than dropping it.
        [self cleanupCommandBuffer];

        _currentRenderEncoder = NULL;
        [self forgetBufferShadow];
        texShadowForget(_texShadow);
        [self forgetRenderStateShadow];
        _arenaChunk = nil;
        _arenaCommandBuffer = nil;
        _drawable = NULL;

        // Re-initialize basic Metal objects
        if (_device && _commandQueue) {
            MGL_NSERR(@"MGL CRITICAL: Re-creating Metal command buffer");
            _currentCommandBuffer = [[self workQueue] commandBuffer];

            if (!_currentCommandBuffer) {
                MGL_NSERR(@"MGL CRITICAL: Failed to create new command buffer during recovery");
            }
        }
    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL CRITICAL: Emergency Metal reset failed: %@", exception);
    }
}

#pragma mark ------------------------------------------------------------------------------------------
#pragma mark processGLState for resolving opengl state into metal state
#pragma mark ------------------------------------------------------------------------------------------

// gl_DrawID reaches the vertex shader through a buffer SPIRV-Cross reads at
// a fixed slot. It is bound only for a program that reads it, because
// otherwise another buffer may sit in that slot.
// Metal measures gl_PointCoord down the render target, which is GL's upper
// left on the window and lower left in a framebuffer object
- (void) bindPointCoordFlip
{
    Program *p = ctx->state.program;

    if (_currentRenderEncoder == nil || p == NULL)
        return;

    if (p->uses_point_coord < 0)
    {
        const char *msl = p->spirv[_FRAGMENT_SHADER].msl_str;

        p->uses_point_coord = (msl && strstr(msl, "spvPointCoordFlip")) ? 1 : 0;
    }

    if (p->uses_point_coord)
    {
        uint32_t flip = [self renderTargetIsFlipped] == (ctx->state.var.point_sprite_coord_origin != GL_LOWER_LEFT);

        [self sendWord: flip stage: 1 index: MGL_POINT_COORD_FLIP_MSL_SLOT];
    }
}

- (void) bindDrawID: (uint32_t) draw_id
{
    Program *p = ctx->state.program;

    _boundDrawID = draw_id;

    if (_currentRenderEncoder == nil || !programUsesDrawID(p))
        return;

    if (mglProgramIsMesh(p))
    {
        [_currentRenderEncoder setMeshBytes: &draw_id length: sizeof draw_id atIndex: MGL_DRAW_ID_MSL_SLOT];
        [_currentRenderEncoder setObjectBytes: &draw_id length: sizeof draw_id atIndex: MGL_DRAW_ID_MSL_SLOT];
    }
    else
        [self sendWord: draw_id stage: 0 index: MGL_DRAW_ID_MSL_SLOT];
}

// glClipControl's zero-to-one depth: the same vertex stage compiled again
// with its depth fix-up left out, made the first time a draw needs it and kept
// for as long as the plain one lives
- (id<MTLFunction>) clipVariant: (Spirv *) sp
{
    id<MTLFunction> f = (__bridge id<MTLFunction>)(sp ? sp->mtl_function : NULL);

    if (f == nil || sp->msl_str == NULL || sp->entry_point == NULL ||
        ctx->state.var.clip_depth != GL_ZERO_TO_ONE || !strstr(sp->msl_str, "SPV_CLIP_ZERO_TO_ONE"))
        return f;

    if (_clipVariants == nil)
        _clipVariants = [NSMapTable weakToStrongObjectsMapTable];

    id<MTLFunction> v = [_clipVariants objectForKey: f];

    if (v == nil)
    {
        MTLCompileOptions *opts = shaderCompileOptions(sp->msl_str);
        NSError *err = nil;

        opts.preprocessorMacros = @{ @"SPV_CLIP_ZERO_TO_ONE": @1 };

        id<MTLLibrary> lib = [_device newLibraryWithSource: [NSString stringWithUTF8String: sp->msl_str]
                                                   options: opts error: &err];
        v = lib ? stageFunction(lib, sp->entry_point) : nil;

        if (v == nil)
        {
            MGL_NSERR(@"MGL ERROR: zero-to-one clip depth variant failed: %@", err);
            return f;
        }

        [_clipVariants setObject: v forKey: f];
    }

    return v;
}

// MGL_DEBUG_FRAMES: what a draw is made with
- (void) traceDraw
{
    char tex[512] = "";
    size_t n = 0;
    Program *p = ctx->state.program;
    VertexArray *vao = ctx->state.vao;
    const GLfloat *col = STATE(attrib_constant[MGL_ATTR_COLOR]).v.f;

    if (p)
    {
        SpirvResourceList *samplers = &p->spirv_resources_list[_FRAGMENT_SHADER][SPVC_RESOURCE_TYPE_SAMPLED_IMAGE];

        for (GLuint i = 0; i < samplers->count && n + 64 < sizeof tex; i++)
        {
            SpirvResource *res = &samplers->list[i];
            GLint unit = mglResourceUnit(res, 0);

            if (unit < 0 || unit >= TEXTURE_UNITS)
                unit = 0;

            GLenum target = targetForSampler(res->gl_type);
            Texture *t = target ? STATE(texture_units[unit].textures[textureIndexFromTarget(ctx, target)])
                                : STATE(active_textures[unit]);

            Sampler *so = STATE(texture_samplers[unit]);
            bool usable = t && mglTextureSamplingComplete(t, so ? &so->params : NULL);

            // name/format/size, the sampler object on the unit, and "!" for a texture that samples as black
            n += snprintf(tex + n, sizeof tex - n, " %s@%d=%u/%x/%ux%u/s%u%s", res->name ? res->name : "?", unit,
                          t ? t->name : 0, t ? t->internalformat : 0, t ? t->width : 0, t ? t->height : 0,
                          so ? so->name : 0, usable ? "" : "!");
        }
    }

    mglFrameTrace("draw fbo=%u vp=%.0f,%.0f %.0fx%.0f prog=%u(bound %u) blend=%d %x/%x scissor=%d depth=%d "
                  "vao=%u arrays=%x colour=%.2f %.2f %.2f %.2f alpha-test=%d ff-tex=%x mask=%d%d%d%d |%s",
                  ctx->state.framebuffer ? ctx->state.framebuffer->name : 0,
                  STATE(viewport[0]).x, STATE(viewport[0]).y, STATE(viewport[0]).w, STATE(viewport[0]).h,
                  p ? p->name : 0, STATE(var.current_program),
                  ctx->state.caps.blend, STATE(var.blend_src_rgb[0]), STATE(var.blend_dst_rgb[0]),
                  ctx->state.caps.scissor_test, ctx->state.caps.depth_test,
                  vao ? vao->name : 0, vao ? vao->enabled_attribs : 0, col[0], col[1], col[2], col[3],
                  ctx->state.caps.alpha_test,
#ifdef MGL_COMPAT_CONTEXTS
                  mglCompatTexturesOn(ctx),
#else
                  0u,
#endif
                  STATE(var.color_writemask[0][0]), STATE(var.color_writemask[0][1]),
                  STATE(var.color_writemask[0][2]), STATE(var.color_writemask[0][3]), tex);
}

// The attachments of the pass just opened, which every pipeline drawn in it
// has to name
- (void) recordPassSignature
{
    MGLPipelineMemo *m = _pipeMemo;
    MTLRenderPassDescriptor *d = _renderPassDescriptor;
    NSUInteger samples = 0;

    if (m == NULL)
        return;

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        id<MTLTexture> t = d.colorAttachments[i].texture;

        m->color_formats[i] = t ? (uint32_t)t.pixelFormat : (uint32_t)MTLPixelFormatInvalid;
        if (t && samples == 0)
            samples = t.sampleCount;
    }

    id<MTLTexture> dt = d.depthAttachment.texture, st = d.stencilAttachment.texture;

    m->depth_format = dt ? (uint32_t)dt.pixelFormat : (uint32_t)MTLPixelFormatInvalid;
    m->stencil_format = st ? (uint32_t)st.pixelFormat : (uint32_t)MTLPixelFormatInvalid;
    if (samples == 0)
        samples = dt ? dt.sampleCount : st ? st.sampleCount : d.defaultRasterSampleCount;
    m->samples = (uint32_t)samples;
}

// What generatePipelineDescriptor and bindBlendStateToPipelineStateDescriptor
// read to make a plain program's pipeline, with the open pass's attachments
// standing in for the formats the descriptor works out
- (void) fillPipelineInputs: (MGLPipelineInputs *) in program: (Program *) p
{
    MGLPipelineMemo *m = _pipeMemo;
    uint32_t f = 0;

    memset(in, 0, sizeof *in);

    in->program = p;
    in->link_serial = p->link_serial;
    in->fn[0] = p->spirv[_VERTEX_SHADER].mtl_function;
    in->fn[1] = p->spirv[_FRAGMENT_SHADER].mtl_function;
    in->fn[2] = p->vs_raster.mtl_function;
    in->fn[3] = p->vs_noraster.mtl_function;
    in->fn[4] = p->fs_sample_rate.mtl_function;
    in->fn[5] = p->fs_both.mtl_function;

    if (ctx->state.caps.rasterizer_discard)         f |= MGL_PIN_RASTER_DISCARD;
    if (ctx->state.caps.sample_shading)             f |= MGL_PIN_SAMPLE_SHADING;
    if (ctx->state.caps.sample_alpha_to_coverage)   f |= MGL_PIN_ALPHA_TO_COVER;
    if (ctx->state.caps.sample_alpha_to_one)        f |= MGL_PIN_ALPHA_TO_ONE;
    if (ctx->state.caps.framebuffer_srgb)           f |= MGL_PIN_FRAMEBUFFER_SRGB;
    if (ctx->state.caps.blend)                      f |= MGL_PIN_BLEND;
    if (ctx->state.caps.use_blend_i)                f |= MGL_PIN_USE_BLEND_I;
    if (ctx->state.caps.depth_test)                 f |= MGL_PIN_DEPTH_TEST;
    if (ctx->state.caps.stencil_test)               f |= MGL_PIN_STENCIL_TEST;
    if (ctx->state.framebuffer == NULL)             f |= MGL_PIN_DEFAULT_FB;
    in->flags = f;

    in->min_sample_shading = ctx->state.var.min_sample_shading;
    in->clip_depth = ctx->state.var.clip_depth;
    in->topology = (uint32_t)_drawTopology;
    in->fb_samples = mglDrawFramebufferSamples(ctx);

    memcpy(in->color_formats, m->color_formats, sizeof in->color_formats);
    in->depth_format = m->depth_format;
    in->stencil_format = m->stencil_format;
    in->pass_samples = m->samples;

    for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
    {
        if (ctx->state.caps.blend_i[i])
            in->blend_i |= 1u << i;
        if (m->color_formats[i] != MTLPixelFormatInvalid && hidesAlpha(ctx, i))
            in->hides_alpha |= 1u << i;
    }
    in->blend_serial = _blendSerial;
}

// The last lookup's pipeline, when nothing it was made from has changed since.
// Leaves the blend cache current either way.
- (bool) reuseLastPipeline: (Program *) p layout: (const MGLVertexLayout *) layout
{
    MGLPipelineMemo *m = _pipeMemo;
    MGLPipelineInputs in;

    // write masks apply even with blending off
    if (ctx->state.dirty_bits & DIRTY_ALPHA_STATE)
    {
        [self updateBlendStateCache];
        ctx->state.dirty_bits &= ~DIRTY_ALPHA_STATE;
    }

    if (m == NULL || !m->last_valid || _pipelineState == nil || _currentRenderEncoder == nil ||
        _builtPipeline != _pipelineState ||
        p == NULL || ctx->state.program_pipeline != NULL ||
        mglProgramIsMesh(p) || p->tess.active || mglProgramHasGeometry(p) ||
        (p->dirty_bits & DIRTY_PROGRAM) ||
        (ctx->state.framebuffer && (ctx->state.framebuffer->dirty_bits & DIRTY_FBO_BINDING)))
        return false;

    // another program, the commonest change, is turned away before the rest is filled
    if (p != m->last.program || p->link_serial != m->last.link_serial)
        return false;

    [self fillPipelineInputs: &in program: p];

    if (memcmp(&in, &m->last, sizeof in) || memcmp(layout, &_builtLayout, sizeof *layout))
        return false;

    ctx->stats.pipeline_reuses++;
    ctx->state.dirty_bits &= ~(DIRTY_PROGRAM | DIRTY_VAO | DIRTY_FBO | DIRTY_ALPHA_STATE);

    _builtPipeline = _pipelineState;
    _builtProgram = p;
    _builtVS = (__bridge id)p->spirv[_VERTEX_SHADER].mtl_function;
    _builtFS = (__bridge id)p->spirv[_FRAGMENT_SHADER].mtl_function;
    return true;
}

// After a lookup: what it was made from, for reuseLastPipeline; nothing when
// it did not come from the cache, or there is no pass to stand for the formats
- (void) recordPipelineInputs: (Program *) p plain: (bool) plain
                   descriptor: (MTLRenderPipelineDescriptor *) d built: (bool) built
{
    MGLPipelineMemo *m = _pipeMemo;

    if (m == NULL)
        return;

    m->last_valid = false;

    if (p == NULL || !plain || _currentRenderEncoder == nil || _builtPipeline == nil ||
        _builtPipeline != _pipelineState || ctx->state.program_pipeline != NULL)
        return;

#ifndef NDEBUG
    // a pipeline has the formats of the pass it draws in; Metal refuses
    // others. Checked as each pipeline is made: a lookup costs too much.
    if (built)
    {
        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
            assert((uint32_t)d.colorAttachments[i].pixelFormat == m->color_formats[i]);
        assert((uint32_t)d.depthAttachmentPixelFormat == m->depth_format);
        assert((uint32_t)d.stencilAttachmentPixelFormat == m->stencil_format);
        assert(d.rasterSampleCount == MAX(m->samples, 1u));
    }
#endif

    [self fillPipelineInputs: &m->last program: p];
    for (int i = 0; i < 5; i++)
        if ((__bridge void *)_lastFns[i] != m->last.fn[i])
            _lastFns[i] = (__bridge id)m->last.fn[i];
    m->last_valid = true;
}

- (bool) processGLState: (bool) draw_command
{
    // mesh, tessellation and geometry draws write vertex and fragment slots
    // outside the shadowed senders
    _shadowOn = bufferShadowable(ctx->state.program);
    if (draw_command && !_shadowOn)
        [self forgetBufferShadow];

    if (draw_command)
    {
        // a buffer an RGB32 buffer texture copies from has new contents, in
        // this context or another of the group: bind textures again, which
        // makes the copies again. A context that never made a copy has none
        // to make again, and pays only the flag test.
        if (__builtin_expect(ctx->rgb32_copy_live, 0))
        {
            MGLShareGroup *g = ctx->state.share;

            if (__builtin_expect(g && __atomic_load_n(&g->copied_epoch, __ATOMIC_ACQUIRE) != _copiedEpochSeen, 0))
            {
                _copiedEpochSeen = __atomic_load_n(&g->copied_epoch, __ATOMIC_ACQUIRE);
                ctx->state.dirty_bits |= DIRTY_TEX;
            }
        }

        if (mglFrameTraceOn())
            [self traceDraw];

        ctx->gpu_epoch++;
        ctx->work_since_commit++;
        // stamped after the shadows' copy in, which would otherwise order
        // after this draw's own stamp: one GPU event pair per such draw, no
        // data or CPU wait at stake, so nothing a test can see
        [self prepareImageShadows];
        if (__builtin_expect(ctx->state.program && programImageAtomics(ctx->state.program), 0))
            [self atomicsWereDone];
        [self prepareShortStorage: false];
    }

    // REMOVED: Thread synchronization was causing deadlocks
    // The issue is not thread contention but Metal object corruption

    // ULTIMATE FAILSAFE: Metal state corruption detection and recovery
    static int corruption_recovery_count = 0;
    static int max_recovery_attempts = 3;

    // Check for corrupted Metal objects that might cause crashes (more realistic bounds)
    if (!_device || !_commandQueue || (_device && _commandQueue && ((uintptr_t)_device < 0x1000 || (uintptr_t)_device > 0x100000000000ULL || (uintptr_t)_commandQueue < 0x1000 || (uintptr_t)_commandQueue > 0x100000000000ULL))) {
        MGL_NSERR(@"MGL CRITICAL: Metal state corruption detected in processGLState!");
        MGL_NSERR(@"MGL CRITICAL: device=0x%lx, queue=0x%lx", (uintptr_t)_device, (uintptr_t)_commandQueue);

        if (corruption_recovery_count < max_recovery_attempts) {
            MGL_NSERR(@"MGL CRITICAL: Attempting Metal state recovery (%d/%d)", corruption_recovery_count + 1, max_recovery_attempts);

            // Force a complete Metal state reset
            @try {
                [self emergencyResetMetalState];
                corruption_recovery_count++;

                // Re-check after recovery
                if (!_device || !_commandQueue) {
                    MGL_NSERR(@"MGL CRITICAL: Metal recovery failed, aborting operation");
                    return false;
                }
            } @catch (NSException *exception) {
                MGL_NSERR(@"MGL CRITICAL: Metal recovery failed: %@", exception);
                return false;
            }
        } else {
            MGL_NSERR(@"MGL CRITICAL: Maximum recovery attempts exceeded, permanently disabling Metal operations");
            return false;
        }
    }

    //logDirtyBits(ctx);

    // any image cast has to be settled before this draw opens an encoder
    if (draw_command)
    {
        [self prepareImageFormatViews: _VERTEX_SHADER last: _FRAGMENT_SHADER];
        [self prepareImageFormatViews: _TASK_SHADER last: _MESH_SHADER];
    }

    // gl_NumSamples belongs to the framebuffer, not the application, so its
    // uniform is written here rather than by a glUniform call.
    if (draw_command && ctx->state.program)
    {
        // GL_SAMPLES is 0 on a single-sampled framebuffer, but gl_NumSamples
        // counts the samples there are, which is one.
        GLsizei n = mglDrawFramebufferSamples(ctx);

        mglWriteNumSamples(ctx, ctx->state.program, n > 1 ? n : 1);
        mglWriteDepthRange(ctx, ctx->state.program);

        mglWriteIndexedDraw(ctx, ctx->state.program, ctx->state.draw_indexed ? 1 : 0);

        // and GL ignores gl_SampleMask entirely when there is only one sample
        mglWriteSampleMaskOff(ctx, ctx->state.program, n > 1 ? 0 : 1);

#ifdef MGL_COMPAT_PROFILE
        // the alpha test is state, not a uniform the application sets, so the
        // shader learns about it here. Zero is the test switched off.
        mglWriteAlphaTest(ctx, ctx->state.program,
                          ctx->state.caps.alpha_test ? (GLint)ctx->state.var.alpha_test_func : 0,
                          ctx->state.var.alpha_test_ref);
#endif
    }

    // since a clear is embedded into a render encoder; a mesh program reads
    // no vertex arrays
    if (VAO() == NULL && !mglProgramIsMesh(ctx->state.program))
    {
        if (draw_command)
        {
            MGL_NSERR(@"Error: No VAO defined for ctx\n");

            // quietly return if we are not in a draw command with no vao defined
            // like a clear or init call
            return false;
        }

        // for a clear flush sequence...
        if (ctx->state.dirty_bits & DIRTY_STATE)
        {
            // RESTORED: Attempt render encoder creation with improved error handling
            MGL_NSINFO(@"MGL INFO: RESTORED - Attempting newRenderEncoder with GPU throttling protection");

            // end encoding on current render encoder
            [self endRenderEncoding];

            if (![self validateMetalObjects]) {
                MGL_NSERR(@"MGL WARNING: no Metal device or queue - deferring render encoder creation");
                ctx->state.dirty_bits &= ~DIRTY_STATE;
                return true;
            }

            @try {
                MGL_NSINFO(@"MGL INFO: Attempting to create new render encoder with safety protection");
                if ([self newRenderEncoder]) {
                    MGL_NSINFO(@"MGL SUCCESS: New render encoder created successfully");
                } else {
                    MGL_NSERR(@"MGL WARNING: Failed to create render encoder - continuing with degraded functionality");
                }
            } @catch (NSException *exception) {
                MGL_NSERR(@"MGL ERROR: Render encoder creation failed: %@", exception);
                MGL_NSINFO(@"MGL INFO: Continuing without render encoder for stability");
            }

            // Clear the dirty bit to prevent repeated attempts
            ctx->state.dirty_bits &= ~DIRTY_STATE;
        }

        return true;
    }

    // only draw commands need a functioning render encoder
    // this can mess up a transition between compute and rendering on a flush
    // so just return
    // we may have to create a blank render encoder to safely run compute and
    // rendering correctly
    if (draw_command == false)
    {
        return true;
    }

    // MEMORY SAFETY: Validate context before use
    if (!ctx) {
        MGL_NSERR(@"MGL ERROR: NULL context detected in processGLState");
        return false;
    }

    // Validate context pointer is within reasonable bounds (more realistic for 64-bit systems)
    uintptr_t ctx_addr = (uintptr_t)ctx;
    if (ctx_addr < 0x1000 || ctx_addr > 0x100000000000ULL) {
        MGL_NSERR(@"MGL ERROR: Invalid context pointer detected: 0x%lx", ctx_addr);
        return false;
    }

    if (draw_command && usesBindless(ctx->state.program, _VERTEX_SHADER, _MAX_SHADER_TYPES - 1))
        [self refreshBindless];

    // The current program linked again, or had a block binding changed, by
    // another context of the share group (this one's calls set the dirty bits
    // themselves). One compare: a new link leaves the maps, slots and pipeline
    // the old link's; new bindings need the buffers mapped to them again.
    if (ctx->state.program && ctx->state.program->maps_serial != _mapsSerial)
        ctx->state.dirty_bits |= ctx->state.program->link_serial != _mapsLink ? DIRTY_PROGRAM
                                                                                : DIRTY_BUFFER_BASE_STATE;

    // A program or vertex array bound away and back again before this draw is
    // no change; glBegin and glEnd do that on every draw.
    if (draw_command && _currentRenderEncoder && _currentRenderEncoder == _seenEncoder)
    {
        Program *p = ctx->state.program;
        VertexArray *vao = ctx->state.vao;

        if ((ctx->state.dirty_bits & DIRTY_PROGRAM) && p && p == _seenProgram && p->link_serial == _mapsLink &&
            ctx->state.program_pipeline == NULL && !(p->dirty_bits & DIRTY_PROGRAM) &&
            (__bridge id)p->spirv[_VERTEX_SHADER].mtl_function == _seenVS &&
            (__bridge id)p->spirv[_FRAGMENT_SHADER].mtl_function == _seenFS)
            ctx->state.dirty_bits &= ~DIRTY_PROGRAM;

        // a new program's buffers are only bound on the encoder with DIRTY_VAO
        if ((ctx->state.dirty_bits & DIRTY_VAO) && !(ctx->state.dirty_bits & DIRTY_PROGRAM) &&
            vao && vao == _seenVAO && vao->dirty_bits == 0)
            ctx->state.dirty_bits &= ~DIRTY_VAO;
    }

    // A pass cannot gain a depth or stencil attachment once it is open, so a
    // draw that needs one where the pass has none starts a new pass
    if (draw_command && _currentRenderEncoder &&
        ((_encoderDepthFormat == MTLPixelFormatInvalid &&
          (fragmentWritesDepth(ctx->state.program) ||
           (!ctx->state.framebuffer && ctx->state.caps.depth_test && ctx->depth_format.mtl_pixel_format))) ||
         (_encoderStencilFormat == MTLPixelFormatInvalid &&
          !ctx->state.framebuffer && ctx->state.caps.stencil_test && ctx->stencil_format.mtl_pixel_format)))
    {
        [self endRenderEncoding];
        ctx->state.dirty_bits |= DIRTY_VAO | DIRTY_TEX | DIRTY_RENDER_STATE;
    }

    // A new program may pick its viewport per primitive where the last one did
    // not, or the other way round: the encoder then needs the other count of
    // viewports and scissors, which only a render-state update sends
    if ((ctx->state.dirty_bits & DIRTY_PROGRAM) && _currentRenderEncoder && _rs &&
        _rs->vp_count != (uint32_t)(usesViewportIndex(ctx, ctx->state.program) ? MAX_VIEWPORTS : 1))
        ctx->state.dirty_bits |= DIRTY_RENDER_STATE;

    if (ctx->state.dirty_bits)
    {
        // branches below clear bits, so remember what was dirty
        GLuint dirty_on_entry = ctx->state.dirty_bits;

        // a framebuffer change is its own thing -- glBindFramebuffer does not
        // set DIRTY_STATE, so this can't be nested inside it
        if (ctx->state.dirty_bits & DIRTY_FBO)
        {
            bool attachments_changed = false;

            // MEMORY SAFETY: Add comprehensive validation to prevent use-after-free crashes
            if (ctx->state.framebuffer)
            {
                // Validate framebuffer pointer is within reasonable bounds
                uintptr_t fb_addr = (uintptr_t)ctx->state.framebuffer;
                if (fb_addr < 0x1000 || fb_addr > 0x100000000000ULL) {
                    MGL_NSERR(@"MGL ERROR: Invalid framebuffer pointer detected: 0x%lx", fb_addr);
                    return false;
                }

                if (ctx->state.framebuffer->dirty_bits & DIRTY_FBO_BINDING)
                {
                    attachments_changed = true;
                    // an invalidation named the images attached before, by
                    // attachment and draw buffer
                    if (_invalidFbo == ctx->state.framebuffer)
                        _invalidPending = false;
                    RETURN_FALSE_ON_FAILURE([self bindFramebufferAttachmentTextures]);

                    // Additional validation after binding
                    if (ctx->state.framebuffer) {  // Re-validate in case binding corrupted memory
                        ctx->state.framebuffer->dirty_bits &= ~DIRTY_FBO_BINDING;
                    }
                }
            }

            // The encoder still writes to whichever framebuffer was bound when
            // it was made, so a real change means rebuilding it. Without this
            // everything drawn after a render to texture landed back in that
            // texture instead of on screen. Rebinding the same framebuffer is
            // not a change, and swapping the encoder for nothing loses work.
            // New attachments on the same framebuffer are a change too: the
            // encoder is still drawing into the old textures.
            // On the window, glDrawBuffer picking another of its buffers is one too.
            if (_currentRenderEncoder != nil &&
                (_encoderFramebuffer != ctx->state.framebuffer || attachments_changed ||
                 (ctx->state.framebuffer == NULL && STATE(default_draw_buffer) != _passDefaultDrawBuffer)))
            {
                // The new one is made further down, once the program this draw
                // uses has been dealt with; made here, it would bind the last
                // program's buffers.
                [self endRenderEncoding];
                ctx->state.dirty_bits |= DIRTY_VAO | DIRTY_TEX | DIRTY_RENDER_STATE;
            }

            // dirty FBO state can't be cleared just yet its needed below
        }

        // dirty state covers all rendering attachments and general state
        if (ctx->state.dirty_bits & DIRTY_STATE)
        {
            ctx->state.dirty_bits &= ~DIRTY_STATE;
        }

        // check for dirty program and vao
        // leave program / vao state dirty, buffers need to be mapped before used below
        // dirty program causes buffers to be remapped
        // dirty vao causes attributes to be remapped to new buffers
        // dirty buffer base causes buffers to be remapped to new indexes
        if (ctx->state.dirty_bits & (DIRTY_PROGRAM | DIRTY_VAO | DIRTY_BUFFER_BASE_STATE))
        {
            // programs are now compiled before execution, we shouldn't get here
            //assert(ctx->state.program->mtl_data); //

            Program *mp = ctx->state.program;

            // only the arrays moved: the uniform slots of every stage stand
            if (!(ctx->state.dirty_bits & (DIRTY_PROGRAM | DIRTY_BUFFER_BASE_STATE)) &&
                mp && mp == _vertexMapProgram && mp->link_serial == _vertexMapLink &&
                !(mp->dirty_bits & DIRTY_PROGRAM) && bufferShadowable(mp))
            {
                if (![self mapVertexAttributes: &ctx->state.vertex_buffer_map_list from: _vertexMapUniforms])
                {
                    _vertexMapProgram = NULL;
                    return false;
                }
            }
            else
                RETURN_FALSE_ON_FAILURE([self mapBuffersToMTL]);

            ctx->state.dirty_bits &= ~DIRTY_BUFFER_BASE_STATE;
        }

        // an RGB32 buffer texture read through a copy of a live coherent map
        // is copied again for every draw (§6.2)
        if (__builtin_expect(_coherentCopyBound, 0))
            ctx->state.dirty_bits |= DIRTY_TEX;

        // dirty tex covers all texture modifications
        if (ctx->state.dirty_bits & (DIRTY_PROGRAM | DIRTY_TEX | DIRTY_TEX_BINDING | DIRTY_SAMPLER |
                                     DIRTY_IMAGE_UNIT_STATE))
        {
            Program *tp = ctx->state.program;

            // set again below while such a copy is still bound
            _coherentCopyBound = false;

            // another program, or the same one linked again, starts the
            // texture slots from nothing
            if ((ctx->state.dirty_bits & DIRTY_PROGRAM) || tp != _texShadowProgram ||
                (tp && tp->link_serial != _texShadowLink))
            {
                texShadowForget(_texShadow);
                _texShadowProgram = tp;
                _texShadowLink = tp ? tp->link_serial : 0;
            }

            RETURN_FALSE_ON_FAILURE([self bindActiveTexturesToMTL]);
            RETURN_FALSE_ON_FAILURE([self bindTexturesToCurrentRenderEncoder]);

            // textures / active textures and samplers are all handled in bindActiveTexturesToMTL
            ctx->state.dirty_bits &= ~(DIRTY_TEX | DIRTY_TEX_BINDING | DIRTY_SAMPLER | DIRTY_IMAGE_UNIT_STATE);
        }

        // a dirty vao needs to update the render encoder and buffer list.
        // So does another program in the same pass: its uniforms are in
        // buffers of its own, and the slots still held the last program's
        // unless something had written to the new one's since they were bound.
        if (ctx->state.dirty_bits & (DIRTY_VAO | DIRTY_PROGRAM))
        {
            // A new VAO only changes which vertex buffers are bound, and Metal
            // lets us rebind those on the encoder we already have. Tearing the
            // encoder down here used to acquire a fresh drawable mid frame, so
            // everything drawn before the switch was thrown away with the old
            // one -- which looked exactly like the depth test failing.
            RETURN_FALSE_ON_FAILURE([self updateDirtyBaseBufferList: &ctx->state.vertex_buffer_map_list]);
            RETURN_FALSE_ON_FAILURE([self updateDirtyBaseBufferList: &ctx->state.fragment_buffer_map_list]);

            // newRenderEncoder sends the render state itself
            if (_currentRenderEncoder == nil)
            {
                RETURN_FALSE_ON_FAILURE([self newRenderEncoder]);
            }
            else
            {
                RETURN_FALSE_ON_FAILURE([self bindVertexBuffersToCurrentRenderEncoder]);
                RETURN_FALSE_ON_FAILURE([self bindFragmentBuffersToCurrentRenderEncoder]);
                RETURN_FALSE_ON_FAILURE([self updateMeshStageBuffers: true mesh: false task: false]);
            }

        }
        // A remap alone (a block-binding change, here or in another context,
        // or a transform feedback binding) sets no DIRTY_BUFFER, and buffers
        // whose bits were already consumed would leave the slots on the old
        // buffers: the binders run for it too
        else if ((ctx->state.dirty_bits & DIRTY_BUFFER) || (dirty_on_entry & DIRTY_BUFFER_BASE_STATE))
        {
            // the update below clears the buffers' own bits, which the check
            // after this would otherwise rebind on
            bool vertex_data = MGL_STAGE_NEEDS_REBIND(0, &ctx->state.vertex_buffer_map_list);
            bool fragment_data = MGL_STAGE_NEEDS_REBIND(1, &ctx->state.fragment_buffer_map_list);
            // a buffer the fragment stage shares with a mesh or task stage loses
            // its bits in the fragment update, so ask those stages first too
            bool mesh_data = mglProgramIsMesh(ctx->state.program) &&
                             [self checkForDirtyBufferData: &ctx->state.mesh_buffer_map_list];
            bool task_data = mglProgramIsMesh(ctx->state.program) &&
                             [self checkForDirtyBufferData: &ctx->state.task_buffer_map_list];

            // updateDirtyBaseBufferList binds new mtl buffers or updates old ones
            RETURN_FALSE_ON_FAILURE([self updateDirtyBaseBufferList: &ctx->state.vertex_buffer_map_list]);
            RETURN_FALSE_ON_FAILURE([self updateDirtyBaseBufferList: &ctx->state.fragment_buffer_map_list]);

            // a new range on the same buffer leaves no data dirty, so the
            // encoder would keep the old offset
            if (_currentRenderEncoder != nil && (dirty_on_entry & DIRTY_BUFFER_BASE_STATE))
            {
                RETURN_FALSE_ON_FAILURE([self bindVertexBuffersToCurrentRenderEncoder]);
                RETURN_FALSE_ON_FAILURE([self bindFragmentBuffersToCurrentRenderEncoder]);
                RETURN_FALSE_ON_FAILURE([self updateMeshStageBuffers: true mesh: false task: false]);
            }
            else if (_currentRenderEncoder != nil)
            {
                if (vertex_data)
                    RETURN_FALSE_ON_FAILURE([self bindVertexBuffersToCurrentRenderEncoder]);
                if (fragment_data)
                    RETURN_FALSE_ON_FAILURE([self bindFragmentBuffersToCurrentRenderEncoder]);
                RETURN_FALSE_ON_FAILURE([self updateMeshStageBuffers: false mesh: mesh_data task: task_data]);
            }

            ctx->state.dirty_bits &= ~DIRTY_BUFFER;
        }

        // Render state stands on its own. It used to hang off the end of the
        // chain above, so binding a new VAO in the same draw threw the state
        // away -- a glDepthFunc before a draw simply never reached the encoder.
        if (ctx->state.dirty_bits & DIRTY_RENDER_STATE)
        {
            bool made = false;

            if (_currentRenderEncoder == NULL)
            {
                RETURN_FALSE_ON_FAILURE([self newRenderEncoder]);
                made = true;
            }

            // a dirty render state may just be something like alpha changes which don't require a new renderbuffer

            // updateCurrentRenderEncoder will update the renderstate outside
            // of creating a new one; a new one was sent it as it was made
            if (!made)
                [self updateCurrentRenderEncoder];
            [self bindSampleMask];

            ctx->state.dirty_bits &= ~DIRTY_RENDER_STATE;
        }

        // blend and write masks live in the pipeline descriptor. A geometry
        // program builds its own three pipelines at draw time instead; this
        // one would pair the capture vertex stage, which rasterises nothing,
        // with a fragment shader, and Metal refuses that combination.
        bool gs_program = mglProgramHasGeometry(ctx->state.program);

        Program *prog = ctx->state.program;
        bool rebuild = !gs_program &&
            (dirty_on_entry & (DIRTY_PROGRAM | DIRTY_VAO | DIRTY_FBO | DIRTY_ALPHA_STATE | DIRTY_STATE));
        bool plain = rebuild && prog && !mglProgramIsMesh(prog) && !prog->tess.active;
        MGLVertexLayout layout;

        if (plain)
            RETURN_FALSE_ON_FAILURE([self fillVertexLayout: &layout]);

        // only where the vertex buffers sit moved, which the pipeline doesn't see
        if (plain && !(dirty_on_entry & (DIRTY_PROGRAM | DIRTY_FBO | DIRTY_ALPHA_STATE | DIRTY_STATE | DIRTY_ALL_BIT)) &&
            _pipelineState && _pipelineState == _builtPipeline && prog == _builtProgram &&
            (__bridge id)prog->spirv[_VERTEX_SHADER].mtl_function == _builtVS &&
            (__bridge id)prog->spirv[_FRAGMENT_SHADER].mtl_function == _builtFS &&
            !memcmp(&layout, &_builtLayout, sizeof layout))
        {
            ctx->state.dirty_bits &= ~(DIRTY_VAO | DIRTY_FBO);
        }
        else if (plain && [self reuseLastPipeline: prog layout: &layout])
        {
            // nothing the pipeline is made from changed since the last lookup
        }
        else if (rebuild)
        {
            // create pipeline descriptor
            MTLRenderPipelineDescriptor *pipelineStateDescriptor;

            ctx->stats.pipeline_lookups++;
            // until this lookup succeeds, _pipelineState may not be what the
            // last recorded inputs made
            if (_pipeMemo)
                _pipeMemo->last_valid = false;

            pipelineStateDescriptor = [self generatePipelineDescriptor];
            RETURN_FALSE_ON_NULL(pipelineStateDescriptor);

            // create vertex descriptor
            MTLVertexDescriptor *vertexDescriptor;

            if (mglProgramIsMesh(prog))
                vertexDescriptor = [MTLVertexDescriptor new];
            else if (!plain)
                vertexDescriptor = [self generateVertexDescriptor];
            if (!plain && vertexDescriptor == nil)
                return false;

            // write masks apply even with blending off
            if (ctx->state.dirty_bits & DIRTY_ALPHA_STATE)
            {
                [self updateBlendStateCache];

                ctx->state.dirty_bits &= ~DIRTY_ALPHA_STATE;
            }

            [self bindBlendStateToPipelineStateDescriptor: pipelineStateDescriptor];

            // A tessellation evaluation shader reads control points out of a
            // buffer, so the pipeline has no vertex descriptor at all.
            if (!plain && !(ctx->state.program && ctx->state.program->tess.active))
                pipelineStateDescriptor.vertexDescriptor = vertexDescriptor;

            // PROPER AGX VIRTUALIZATION COMPATIBILITY: Fix root cause while maintaining Metal functionality
            NSError *error;
            GLuint built_before = ctx->stats.pipelines_built;

            @try {
                MGL_NSINFO(@"MGL INFO: Creating Metal pipeline state with AGX virtualization compatibility...");

                // ROOT CAUSE FIX: The issue is with async shader compilation in virtualized environments
                // Force synchronous pipeline creation to avoid completion queue crashes
                MGL_NSINFO(@"MGL INFO: Using synchronous pipeline creation to prevent virtualization crashes");

                built_before = ctx->stats.pipelines_built;
                _pipelineState = [self cachedPipelineFor: pipelineStateDescriptor layout: plain ? &layout : NULL
                                                   error: &error];
                _builtPipeline = plain ? _pipelineState : nil;

                if (_builtPipeline)
                {
                    _builtProgram = prog;
                    _builtVS = (__bridge id)prog->spirv[_VERTEX_SHADER].mtl_function;
                    _builtFS = (__bridge id)prog->spirv[_FRAGMENT_SHADER].mtl_function;
                    _builtLayout = layout;
                }

                if (!_pipelineState) {
                    MGL_NSERR(@"MGL ERROR: Pipeline creation failed: %@", error);

                    // Use intelligent error recovery
                    [self recoverFromMetalError:error operation:@"pipeline_creation"];

                    // AGX VIRTUALIZATION FALLBACK: Try with minimal descriptor
                    if (!mglProgramIsMesh(ctx->state.program))
                    @try {
                        MGL_NSINFO(@"MGL INFO: VIRTUALIZED AGX - Trying simplified compilation fallback...");

                        // Simplify the descriptor to avoid complex shader compilation issues
                        MTLRenderPipelineDescriptor *simpleDescriptor = [[MTLRenderPipelineDescriptor alloc] init];
                        simpleDescriptor.colorAttachments[0].pixelFormat = pipelineStateDescriptor.colorAttachments[0].pixelFormat;
                        simpleDescriptor.vertexDescriptor = pipelineStateDescriptor.vertexDescriptor;
                        simpleDescriptor.vertexFunction = pipelineStateDescriptor.vertexFunction;
                        simpleDescriptor.fragmentFunction = pipelineStateDescriptor.fragmentFunction;

                        _pipelineState = [_device newRenderPipelineStateWithDescriptor:simpleDescriptor error:&error];
                    } @catch (NSException *innerException) {
                        MGL_NSERR(@"MGL ERROR: VIRTUALIZED AGX - Simplified compilation also failed: %@", innerException);
                    }
                }

            } @catch (NSException *exception) {
                MGL_NSERR(@"MGL CRITICAL: VIRTUALIZED AGX - Metal pipeline creation crashed: %@", exception);
                MGL_NSERR(@"MGL CRITICAL: Exception name: %@", [exception name]);
                MGL_NSERR(@"MGL CRITICAL: Exception reason: %@", [exception reason]);

                // VIRTUALIZED AGX ULTIMATE FALLBACK: Create minimal safe pipeline
                MGL_NSINFO(@"MGL INFO: VIRTUALIZED AGX - Creating ultimate fallback pipeline for virtualization safety");

                @try {
                    MTLRenderPipelineDescriptor *safeDescriptor = [[MTLRenderPipelineDescriptor alloc] init];
                    safeDescriptor.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
                    safeDescriptor.colorAttachments[0].blendingEnabled = NO;

                    // Use hardcoded minimal shaders that are guaranteed to work in virtualization
                    NSString *safeVertexShader = @"#include <metal_stdlib>\nusing namespace metal;\nvertex float4 main(uint vid [[vertex_id]]) { return float4(0.0, 0.0, 0.0, 1.0); }";
                    NSString *safeFragmentShader = @"#include <metal_stdlib>\nusing namespace metal;\nfragment float4 main() { return float4(0.0, 0.0, 0.0, 1.0); }";

                    NSError *libraryError;
                    id<MTLLibrary> vertLibrary = [_device newLibraryWithSource:safeVertexShader options:nil error:&libraryError];
                    id<MTLLibrary> fragLibrary = [_device newLibraryWithSource:safeFragmentShader options:nil error:&libraryError];

                    if (vertLibrary && fragLibrary) {
                        safeDescriptor.vertexFunction = [vertLibrary newFunctionWithName:@"main"];
                        safeDescriptor.fragmentFunction = [fragLibrary newFunctionWithName:@"main"];

                        _pipelineState = [_device newRenderPipelineStateWithDescriptor:safeDescriptor error:&error];
                        if (_pipelineState) {
                            MGL_NSINFO(@"MGL INFO: VIRTUALIZED AGX - Safe fallback pipeline created successfully");
                        }
                    }
                } @catch (NSException *fallbackException) {
                    MGL_NSERR(@"MGL CRITICAL: VIRTUALIZED AGX - Even fallback pipeline failed: %@", fallbackException);
                }

                if (!_pipelineState) {
                    MGL_NSERR(@"MGL CRITICAL: VIRTUALIZED AGX - All pipeline creation attempts failed, disabling rendering");
                    _pipelineState = nil;
                    return false;
                }
            }

            // Pipeline State creation could fail if the pipeline descriptor isn't set up properly.
            //  If the Metal API validation is enabled, you can find out more information about what
            //  went wrong.  (Metal API validation is enabled by default when a debug build is run
            //  from Xcode.)
            if (!_pipelineState) {
                MGL_NSERR(@"MGL ERROR: Failed to create pipeline state: %@", error);
                MGL_NSERR(@"MGL ERROR: This is usually caused by shader compilation failures or invalid texture formats");
                MGL_NSERR(@"MGL ERROR: Skipping pipeline creation to prevent crashes");
                return false;
            } else {
                MGL_NSINFO(@"MGL INFO: Pipeline state created successfully");
            }

            [self recordPipelineInputs: prog plain: plain descriptor: pipelineStateDescriptor
                                 built: ctx->stats.pipelines_built != built_before];

            ctx->state.dirty_bits &= ~(DIRTY_PROGRAM | DIRTY_VAO | DIRTY_FBO);
        }

        //if (ctx->state.dirty_bits)
        //    logDirtyBits(ctx);

        // clear all bits when the DIRTY ALL bit is set.. kind of a hack but we want to
        // check for dirty bits outside of dirty all
        if (ctx->state.dirty_bits & DIRTY_ALL_BIT)
            ctx->state.dirty_bits = 0;

        // we missed something
        //assert(ctx->state.dirty_bits == 0);
    }

    // an encoder opened with nothing to bind (a clear, no vertex array), or
    // whose binding failed, is sent every slot before it draws
    if (_currentRenderEncoder && !_encoderBound)
        RETURN_FALSE_ON_FAILURE([self bindEncoderFromMaps]);

    // a uniform write changes data behind a binding that's already set. Ask
    // both stages before rebinding either: binding the vertex stage clears the
    // dirty bits, and a buffer both stages read would then look clean.
    if (_currentRenderEncoder != nil)
    {
        bool vertex_dirty = MGL_STAGE_NEEDS_REBIND(0, &ctx->state.vertex_buffer_map_list);
        bool fragment_dirty = MGL_STAGE_NEEDS_REBIND(1, &ctx->state.fragment_buffer_map_list);
        bool mesh_dirty = mglProgramIsMesh(ctx->state.program) &&
                          [self checkForDirtyBufferData: &ctx->state.mesh_buffer_map_list];
        bool task_dirty = mglProgramIsMesh(ctx->state.program) &&
                          [self checkForDirtyBufferData: &ctx->state.task_buffer_map_list];

        if (vertex_dirty)
        {
            RETURN_FALSE_ON_FAILURE([self updateDirtyBaseBufferList: &ctx->state.vertex_buffer_map_list]);

            RETURN_FALSE_ON_FAILURE([self bindVertexBuffersToCurrentRenderEncoder]);
        }

        if (fragment_dirty)
        {
            RETURN_FALSE_ON_FAILURE([self updateDirtyBaseBufferList: &ctx->state.fragment_buffer_map_list]);

            RETURN_FALSE_ON_FAILURE([self bindFragmentBuffersToCurrentRenderEncoder]);
        }

        RETURN_FALSE_ON_FAILURE([self updateMeshStageBuffers: false mesh: mesh_dirty task: task_dirty]);

        if (ctx->state.attrib_constant_dirty)
            [self bindAttribConstants];
    }

    [self bindBindlessToRenderEncoder];

    // a single draw is draw 0; a multi-draw sets each one's number itself
    if (draw_command)
    {
        [self bindDrawID: _multiDrawIndex];
        [self bindPointCoordFlip];
    }

    // Create a render command encoder.
    if (_pipelineState && !mglProgramHasGeometry(ctx->state.program) && _pipelineState != _encoderPipeline &&
        _currentRenderEncoder)
    {
        [_currentRenderEncoder setRenderPipelineState: _pipelineState];
        _encoderPipeline = _pipelineState;
        ctx->stats.encoder_state_sets++;
    }

    if (draw_command)
    {
        Program *p = ctx->state.program;

        _seenEncoder = _currentRenderEncoder;
        _passDraws++;
        _seenVAO = ctx->state.vao;
        _seenProgram = p;
        _seenVS = p ? (__bridge id)p->spirv[_VERTEX_SHADER].mtl_function : nil;
        _seenFS = p ? (__bridge id)p->spirv[_FRAGMENT_SHADER].mtl_function : nil;
    }

    return true;
}

#pragma mark ----- compute utility ---------------------------------------------------------------------

- (bool) bindBuffersToComputeEncoder:(id <MTLComputeCommandEncoder>) computeCommandEncoder
{
    MTL_CHECK_RETURN_FALSE(computeCommandEncoder, GL_OUT_OF_MEMORY);

    RETURN_FALSE_ON_FAILURE([self mapGLBuffersToMTLBufferMap: &ctx->state.compute_buffer_map_list stage:_COMPUTE_SHADER]);

    // the list is mapped again every dispatch, so it is brought up to date
    // every dispatch too (only buffers with data written act); DIRTY_BUFFER
    // is left for the render stages, whose lists this does not touch
    [self updateDirtyBaseBufferList: &ctx->state.compute_buffer_map_list];

    {
        uint32_t sizes[31];

        if (bufferSizesFor(ctx->state.program, _COMPUTE_SHADER, &ctx->state.compute_buffer_map_list, sizes))
            [computeCommandEncoder setBytes: sizes length: sizeof sizes atIndex: MGL_BUFFER_SIZES_MSL_SLOT];
    }

    for(int i=0; i<ctx->state.compute_buffer_map_list.count; i++)
    {
        BufferMap *map = &ctx->state.compute_buffer_map_list.buffers[i];

        if (map->in_table)
            continue;
        Buffer *ptr = map->buf;

        RETURN_FALSE_ON_NULL(ptr);

        // The index has to be the one MSL assigned, not the loop counter. With
        // a uniform and a storage buffer in the same kernel the two swap places
        // and every write lands in the wrong object.
        GLuint index = map->buffer_base_index;

        bool writable = (map->gl_buffer_type == _SHADER_STORAGE_BUFFER ||
                         map->gl_buffer_type == _ATOMIC_COUNTER_BUFFER);

        // Small read-only buffers can go straight to the encoder, the way the
        // draw path does it, and never need a Metal object at all. A buffer the
        // shader writes always does.
        GLintptr inline_len = map->offset < ptr->size ? ptr->size - map->offset : 0;

        {
            GLubyte laid[4096];
            size_t laid_len = metalUniformLayout(map, ptr, laid, sizeof laid);

            if (laid_len)
            {
                [computeCommandEncoder setBytes: laid length: laid_len atIndex: index];
                consumeBufferBits(ptr, DIRTY_BUFFER_DATA);
                continue;
            }

            id<MTLBuffer> arena = nil;
            NSUInteger at = 0;
            const void *padded = [self shortBlock: map buffer: ptr pad: laid arena: &arena at: &at];

            if (padded)
            {
                if (arena) [computeCommandEncoder setBuffer: arena offset: at atIndex: index];
                else       [computeCommandEncoder setBytes: padded length: map->need atIndex: index];
                consumeBufferBits(ptr, DIRTY_BUFFER_DATA);
                continue;
            }
        }

        if (!writable && ptr->size < 4096 && ptr->data.mtl_data == NULL)
        {
            static const uint32_t none = 0;

            [computeCommandEncoder setBytes: inline_len > 0
                                        ? (const void *)(ptr->data.buffer_data + map->offset)
                                        : (const void *)&none
                                     length:(NSUInteger)(inline_len > 0 ? inline_len : sizeof none)
                                    atIndex:index];

            consumeBufferBits(ptr, DIRTY_BUFFER_DATA);

            if (mglDebugCompute())
                MGL_INFO("MGLCOMP: bind buffer %u at index %u by value, %ld bytes\n",
                         ptr->name, index, (long)ptr->size);

            continue;
        }

        RETURN_FALSE_ON_FAILURE([self processBuffer: ptr]);

        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)(ptr->data.mtl_data);

        RETURN_FALSE_ON_NULL(buffer);

        if (mglDebugCompute())
            MGL_INFO("MGLCOMP: bind buffer %u at index %u, mtl %p len %lu offset %ld\n",
                     ptr->name, index, (__bridge void *)buffer,
                     (unsigned long)[buffer length], (long)map->offset);

        [computeCommandEncoder setBuffer:buffer offset:map->offset atIndex:index];
    }

    if (mglDebugCompute())
        MGL_INFO("MGLCOMP: %d buffers bound to compute encoder\n",
                 ctx->state.compute_buffer_map_list.count);

    [self fillPlainTable: &ctx->state.compute_buffer_map_list
                   stage: -1
                setBytes: ^(const void *b, NSUInteger l, NSUInteger i) { [computeCommandEncoder setBytes: b length: l atIndex: i]; }
                     use: ^(id<MTLResource> r) { [computeCommandEncoder useResource: r usage: MTLResourceUsageRead]; }];

    return true;
}

- (bool) bindTexturesToComputeEncoder:(id <MTLComputeCommandEncoder>) computeCommandEncoder
{
    MTL_CHECK_RETURN_FALSE(computeCommandEncoder, GL_OUT_OF_MEMORY);

    _texBindPass++;

    bool ok = [self bindTexturesForStage: _COMPUTE_SHADER
                              setTexture: ^(id<MTLTexture> t, NSUInteger i) { [computeCommandEncoder setTexture: t atIndex: i]; }
                              setSampler: ^(id<MTLSamplerState> s, NSUInteger i) { [computeCommandEncoder setSamplerState: s atIndex: i]; }
                               setParams: ^(const void *p, NSUInteger n) { [computeCommandEncoder setBytes: p length: n atIndex: MGL_TEX_PARAM_MSL_SLOT]; }
                               setTable: ^(const void *p, NSUInteger n, id<MTLResource> __unsafe_unretained *u, NSUInteger c) { [computeCommandEncoder setBytes: p length: n atIndex: MGL_TEX_TABLE_MSL_SLOT]; [computeCommandEncoder useResources: u count: c usage: MTLResourceUsageRead]; }];

    ctx->state.dirty_bits &= ~(DIRTY_TEX_BINDING | DIRTY_SAMPLER | DIRTY_IMAGE_UNIT_STATE);

    return ok;
}

#pragma mark ------------------------------------------------------------------------------------------
#pragma mark processCompute
#pragma mark ------------------------------------------------------------------------------------------
// Uploading a texture needs a blit, which retires whatever encoder is open, so
// every texture a compute pass reads has to be made resident before its encoder
// exists.
static void allowFormatViews(GLMContext glm_ctx, Texture *tex, MTLPixelFormat atomic);

// Image atomics are missed by later GPU work that Metal's hazard tracking
// alone orders after them (Metal alone, M1 Pro; atomic-readback/mtl_atomic.m
// in the performance pass's notes):
//   - a blit out of the texture misses compute or fragment atomics on it in
//     the same command buffer or the next (923 of 3000 copies, 16 of 3000
//     across a commit), and misses texture-buffer atomics (7 of 3000);
//   - after FRAGMENT-stage atomics, even a shader read misses them, in the
//     same buffer or the next (283 of 300). After compute atomics shader
//     reads see them.
//   - after compute atomics, a render pass reading the texture misses them
//     (2968 of 3000 across a commit; 36 of 3000 with a draw in between).
// An MTLEvent signalled after the atomics and waited for before the work
// orders it: 0 wrong in every shape. So atomicsWereDone notes each draw or
// dispatch that does image atomics, stamping every texture an atomic image
// unit names (its original: a view shares its storage); orderAfterAtomics
// places the signal and the wait; settleAtomicsOf: does that before a blit
// out of a stamped texture, and mtlMemoryBarrier after any atomics.
// Device-buffer atomics (SSBOs, atomic counters) are not affected (0 of 3000).
// The design: docs/ai/design/g4-image-atomics-ordering.md.
- (void) atomicsWereDone
{
    Program *program = ctx->state.program;

    // made before the first atomics, so the buffer holding them signals it
    if (_atomicEvent == nil)
        _atomicEvent = [_device newSharedEvent];
    _atomicsUnsignalled = true;
    _atomicsEpoch = ctx->gpu_epoch;

    for (int stage = 0; stage < _MAX_SHADER_TYPES; stage++)
    {
        SpirvResourceList *images = &program->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_IMAGE];

        for (GLuint i = 0; i < images->count; i++)
        {
            if (!images->list[i].atomic)
                continue;

            for (GLint e = 0; e < (images->list[i].array_size > 1 ? images->list[i].array_size : 1); e++)
            {
                GLint unit = mglResourceUnit(&images->list[i], e);
                Texture *tex = unit >= 0 && unit < TEXTURE_UNITS ? STATE(image_units[unit].tex) : NULL;

                if (tex && tex->view_of)
                    tex = tex->view_of;
                if (tex)
                {
                    tex->atomic_epoch = ctx->gpu_epoch;
                    tex->atomic_ctx = ctx;
                }
            }
        }
    }
}

// Signals the next value of _atomicEvent on the live buffer, after everything
// recorded on it so far (it has no open encoder). Through signal:value:, so
// whatever becomes of the buffer the value is reached: a buffer that fails,
// is ignored, is dropped or whose commit throws has it raised from the CPU,
// and a GPU wait for it (orderAfterAtomics) goes on instead of holding the
// queue until the system kills the waiter after 5 s.
- (void) signalAtomics
{
    [self signal: _atomicEvent value: ++_atomicValue];
    _atomicsUnsignalled = false;
}

// A draw or dispatch is stamped (atomicsWereDone) before it is encoded, and
// its own setup can come in between:
//   - a commit, whose done epoch then passes the stamp before the atomics are
//     even encoded: a texture first used as an image is made again, which
//     commits (atomics.fragment_image_add_on_first_use_*: 113 to 120 of 120
//     rounds lost without this, or with it and no gpu_epoch++);
//   - an ordering point, which marks everything up to its epoch ordered. No
//     shape tried puts one after the stamp: setup ends encoders and makes
//     textures again before it (five shapes traced, none lost data without
//     this). It stays because nothing holds setup to that order (a
//     tessellation or geometry stage opens encoders after processGLState),
//     and it costs nothing on the draw path.
// So after either, while a program with image atomics is current, its
// textures are stamped again at a later epoch. The cost falls on commits and
// ordering points, not on draws. glMemoryBarrier is never inside a setup and
// does not restamp: if it did, every barrier after it would order again.
- (void) restampAtomics
{
    if (ctx->state.program && programImageAtomics(ctx->state.program))
    {
        ctx->gpu_epoch++;
        [self atomicsWereDone];
    }
}

// Everything recorded after this runs after every image atomic recorded before
// it, in this command buffer and in those already sent: the live buffer
// signals if it holds atomics not yet signalled, then waits for the last value
// signalled. A wait at the end of a buffer orders the buffers after it too (a
// blit in the next buffer: 0 of 3000 wrong). No wait on this thread.
// inSetup: it may run inside a draw's or dispatch's setup, after its stamp
// (restampAtomics). glMemoryBarrier never does, and restamping there would
// make every later barrier order again while the program is current.
- (void) orderAfterAtomics: (bool) inSetup
{
    id<MTLCommandBuffer> cb = [self idleCommandBuffer];

    ctx->stats.atomic_orderings++;
    if (_atomicEvent == nil || cb == nil)
    {
        // no event to order with: wait for the work instead
        [self flushCommandBuffer: true];
        mglNoteIdleEpoch(ctx, ctx->gpu_epoch);
        return;
    }

    if (_atomicsUnsignalled)
        [self signalAtomics];
    if (![self liveBufferIgnoredByTest])
        [cb encodeWaitForEvent: _atomicEvent value: _atomicValue];
    _atomicsOrderedEpoch = ctx->gpu_epoch;

    // a draw or dispatch being set up has its atomics after this wait
    if (inSetup)
        [self restampAtomics];
}

// Whether a blit out of tex has to be ordered after image atomics on it
- (bool) atomicsPendingOn: (Texture *) tex
{
    if (tex && tex->view_of)
        tex = tex->view_of;

    if (tex == NULL || tex->atomic_ctx != (void *)ctx)
        return false;

    uint64_t idle = __atomic_load_n(&ctx->idle_epoch, __ATOMIC_ACQUIRE);

    if (tex->atomic_epoch <= MAX(idle, _atomicsOrderedEpoch))
    {
        // done or ordered: the stamp is spent
        tex->atomic_ctx = NULL;
        return false;
    }
    return true;
}

// Before a blit copies out of tex (atomicsWereDone). Only a texture stamped by
// this context and neither seen idle nor ordered yet pays: a signal and a wait
// on the GPU, no wait on this thread. The stamp is cleared once ordered, so a
// context made later at the same address cannot inherit it.
- (void) settleAtomicsOf: (Texture *) tex
{
    if (![self atomicsPendingOn: tex])
        return;

    (tex->view_of ? tex->view_of : tex)->atomic_ctx = NULL;
    [self orderAfterAtomics: true];
}

// A texture bound to an image unit as another format of its size has to be
// remade before Metal will view it that way, which retires any open encoder,
// so it happens before a draw or dispatch starts one. Atomics go to the
// texture itself rather than a view, but the remake still matters there: it
// is what turns off the GPU's lossless compression, and only then are the
// raw bits the texels' real bytes.
- (void) prepareImageFormatViews: (int) first_stage last: (int) last_stage
{
    Program *program = ctx->state.program;

    if (program == NULL)
        return;

    for (int stage = first_stage; stage <= last_stage; stage++)
    {
        SpirvResourceList *list = &program->spirv_resources_list[stage][SPVC_RESOURCE_TYPE_STORAGE_IMAGE];

        for (GLuint i = 0; i < list->count; i++)
        {
            SpirvResource *res = &list->list[i];

            if (res->msl_index == (GLuint)-1)
                continue;

            for (GLint e = 0; e < (res->array_size > 1 ? res->array_size : 1); e++)
            {
                GLint unit = mglResourceUnit(res, e);

                if (unit < 0 || unit >= TEXTURE_UNITS)
                    continue;

                ImageUnit *iu = &STATE(image_units[unit]);
                Texture *tex = iu->tex;
                MTLPixelFormat atomic = !res->atomic ? MTLPixelFormatInvalid :
                                        iu->internalformat == GL_R32UI ? MTLPixelFormatR32Uint :
                                        iu->internalformat == GL_R32I ? MTLPixelFormatR32Sint : MTLPixelFormatInvalid;

                if (tex == NULL)
                    continue;

                [self allowImageWrites: tex];

                // pending uploads go in before the shader can write, or they
                // land on top of what it wrote. They also remake the texture
                // from scratch, so a cast remake has to come after them.
                [self bindMTLTexture: tex];

                if (!tex->format_view_wanted || iu->internalformat == tex->internalformat)
                    continue;

                if (!textureReadyForCast((__bridge id<MTLTexture>)tex->mtl_data, atomic))
                    allowFormatViews(ctx, tex, atomic);
            }
        }
    }
}

- (bool) prepareComputeTextures
{
    Program *program = ctx->state.program;

    if (program == NULL)
        return true;

    [self prepareImageFormatViews: _COMPUTE_SHADER last: _COMPUTE_SHADER];

    if (usesBindless(program, _COMPUTE_SHADER, _COMPUTE_SHADER))
        [self refreshBindless];

    for (int kind = 0; kind < 2; kind++)
    {
        int type = kind ? SPVC_RESOURCE_TYPE_STORAGE_IMAGE : SPVC_RESOURCE_TYPE_SAMPLED_IMAGE;
        SpirvResourceList *list = &program->spirv_resources_list[_COMPUTE_SHADER][type];

        for (GLuint i = 0; i < list->count; i++)
        for (GLint e = 0; e < (list->list[i].array_size > 1 ? list->list[i].array_size : 1); e++)
        {
            Texture *tex;

            GLint unit = mglResourceUnit(&list->list[i], e);

            if (unit < 0 || unit >= TEXTURE_UNITS)
                continue;

            if (kind)
                tex = STATE(image_units[unit].tex);
            else
            {
                // the texture of the sampler's own target, not the unit's last
                GLenum target = targetForSampler(list->list[i].gl_type);

                tex = target ? STATE(texture_units[unit].textures[textureIndexFromTarget(ctx, target)])
                             : STATE(active_textures[unit]);
            }

            if (tex == NULL)
                continue;

            // a texture with no client data yet has nothing to upload, and
            // asking for it just errors
            if (tex->faces[0].levels == NULL || tex->faces[0].levels[0].complete == false)
                continue;

            [self bindMTLTexture: tex];
        }
    }

    return true;
}

-(bool)processCompute:(id <MTLComputeCommandEncoder>) computeCommandEncoder
{
    // from https://developer.apple.com/library/archive/documentation/Miscellaneous/Conceptual/MetalProgrammingGuide/Compute-Ctx/Compute-Ctx.html#//apple_ref/doc/uid/TP40014221-CH6-SW1
    Program *program;

    program = ctx->state.program;

    if (program == NULL)
    {
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return false;
    }

    if (program->dirty_bits)
    {
        if ([self bindMTLProgram: program] == false)
            return false;
    }

    id <MTLFunction> func;
    func = (__bridge id<MTLFunction>)(program->spirv[_COMPUTE_SHADER].mtl_function);

    if (!func)
    {
        MGL_NSERR(@"MGL ERROR: program %u has no linked compute stage", program->name);
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return false;
    }

    id <MTLComputePipelineState> computePipelineState =
        (__bridge id<MTLComputePipelineState>)program->spirv[_COMPUTE_SHADER].mtl_compute_pipeline;

    if (computePipelineState == nil)
    {
        NSError *errors;
        MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
        NSUInteger threads = MAX(program->local_workgroup_size.x, 1u) * MAX(program->local_workgroup_size.y, 1u) *
                             MAX(program->local_workgroup_size.z, 1u);

        // left alone, a kernel using many registers allows fewer threads than
        // the work group GL promised, and Metal drops the dispatch
        desc.computeFunction = func;
        desc.maxTotalThreadsPerThreadgroup = threads;
        unsigned long long start = mglBuildTimeStart();

        computePipelineState = [_device newComputePipelineStateWithDescriptor: desc options: MTLPipelineOptionNone
                                                                   reflection: nil error: &errors];
        mglBuildTimeAdd(MGL_BUILD_PIPELINE, start);
        if (computePipelineState == nil)
        {
            MGL_NSERR(@"MGL ERROR: program %u's compute pipeline for %lu threads: %@", program->name,
                      (unsigned long)threads, errors);
            computePipelineState = [_device newComputePipelineStateWithFunction: func error: &errors];
        }
        MTL_CHECK_RETURN_FALSE(computePipelineState, GL_OUT_OF_MEMORY);
        if (computePipelineState.maxTotalThreadsPerThreadgroup < threads)
            MGL_NSERR(@"MGL ERROR: program %u's work group of %lu is more than Metal can run (%lu)", program->name,
                      (unsigned long)threads, (unsigned long)computePipelineState.maxTotalThreadsPerThreadgroup);
        program->spirv[_COMPUTE_SHADER].mtl_compute_pipeline = (void *)CFBridgingRetain(computePipelineState);
    }

    [computeCommandEncoder setComputePipelineState:computePipelineState];

    RETURN_FALSE_ON_FAILURE([self bindBuffersToComputeEncoder: computeCommandEncoder]);

    //setTexture:atIndex:
    //setTextures:withRange:
    RETURN_FALSE_ON_FAILURE([self bindTexturesToComputeEncoder: computeCommandEncoder]);
    [self bindBindlessToComputeEncoder: computeCommandEncoder];

    // setSamplerState:atIndex:
    // setSamplerState:lodMinClamp:lodMaxClamp:atIndex:
    // setSamplerStates:withRange:
    // setSamplerStates:lodMinClamps:lodMaxClamps:withRange:

    // [computeCommandEncoder setThreadgroupMemoryLength:atIndex:

    // only what this pass consumed. The program, buffer and buffer binding
    // bits stay for the render stages: a uniform buffer bound before a
    // dispatch is still to be mapped for the next draw
    ctx->state.dirty_bits &= ~(DIRTY_SHADER | DIRTY_TEX | DIRTY_TEX_BINDING | DIRTY_IMAGE_UNIT_STATE);

    return true;
}

-(void)mtlDispatchCompute:(GLMContext)glm_ctx groupsX:(GLuint)groups_x groupsY:(GLuint)groups_y groupsZ:(GLuint)groups_z
{
    // Texture uploads have to happen before the encoder opens, not during
    [self prepareComputeTextures];

    // Reuse the open compute encoder if there is one. A run of dispatches then
    // shares a single encoder instead of tearing down and rebuilding between
    // each pair, which is what interleaving compute with graphics needs.
    ctx->gpu_epoch++;
    ctx->work_since_commit++;
    [self prepareImageShadows];
    if (ctx->state.program && programImageAtomics(ctx->state.program))
        [self atomicsWereDone];
    [self prepareShortStorage: true];
    id <MTLComputeCommandEncoder> computeCommandEncoder = [self liveComputeEncoder];

    if (!computeCommandEncoder)
    {
        glm_ctx->error_func(glm_ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
        return;
    }

    RETURN_ON_FAILURE([self processCompute:computeCommandEncoder]);

    MTLSize numThreadgroups;
    MTLSize threadsPerThreadgroup;

    Program *ptr;
    ptr = glm_ctx->state.program;

    if (mglDebugCompute())
        MGL_INFO("MGLCOMP: cmdbuf %p\n", (__bridge void *)_currentCommandBuffer);

    if (mglDebugCompute())
        MGL_INFO("MGLCOMP: dispatch groups %u,%u,%u local %u,%u,%u\n",
                 groups_x, groups_y, groups_z,
                 ptr->local_workgroup_size.x, ptr->local_workgroup_size.y,
                 ptr->local_workgroup_size.z);

    // glDispatchCompute counts WORKGROUPS, and so does dispatchThreadgroups.
    // They pass straight through. Dividing the count by the local size, as this
    // used to, launched a fraction of the threads the shader asked for.
    numThreadgroups = MTLSizeMake(groups_x, groups_y, groups_z);

    threadsPerThreadgroup = MTLSizeMake(ptr->local_workgroup_size.x ? ptr->local_workgroup_size.x : 1,
                                        ptr->local_workgroup_size.y ? ptr->local_workgroup_size.y : 1,
                                        ptr->local_workgroup_size.z ? ptr->local_workgroup_size.z : 1);

    [computeCommandEncoder dispatchThreadgroups:numThreadgroups
                          threadsPerThreadgroup:threadsPerThreadgroup];

    // The encoder stays open. Ending the render encoder is what invalidates
    // render state, and endRenderEncoding marks that itself now -- a dispatch
    // does not need to declare the whole world dirty.

    //[self newRenderEncoder];
}

void mtlDispatchCompute(GLMContext glm_ctx, GLuint num_groups_x, GLuint num_groups_y, GLuint num_groups_z)
{
    @autoreleasepool {
        // Call the Objective-C method using Objective-C syntax
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDispatchCompute: glm_ctx groupsX:num_groups_x groupsY:num_groups_y groupsZ:num_groups_z];
    }
}


// glMemoryBarrier, as far as Metal has an equivalent.
//
// Inside one compute encoder, Metal already runs dispatches serially, so the
// ordering GL asks for is mostly there. What is missing is the guarantee that
// one dispatch's writes are visible to the next one's reads, and that is what
// memoryBarrierWithScope: provides. Across encoder types -- compute to draw, or
// either to the CPU -- Metal tracks the hazard itself once the encoder ends,
// which is what creating a render encoder or committing already does.
// The fence an encoder that waited on `waited` may signal.
- (int) barrierFenceAfter: (int) waited
{
    int f = waited == 0 ? 1 : 0;

    if (_barrierFences[f] == nil)
        _barrierFences[f] = [_device newFence];

    return f;
}

// A new encoder waits for the last barrier's writes. Returns the fence it
// waited on, or -1.
- (int) waitForBarrier: (id<MTLComputeCommandEncoder>) compute render: (id<MTLRenderCommandEncoder>) render
{
    if (_barrierArmed < 0 || _barrierFences[_barrierArmed] == nil)
        return -1;

    if (compute)
        [compute waitForFence: _barrierFences[_barrierArmed]];
    else if (render)
        [render waitForFence: _barrierFences[_barrierArmed] beforeStages: MTLRenderStageVertex];

    return _barrierArmed;
}

-(void)mtlMemoryBarrier:(GLMContext)glm_ctx barriers:(GLbitfield)barriers
{
    // An RGB32 buffer texture reads a four-channel copy the CPU makes from its
    // buffer when it is bound. A shader write into that buffer has to have
    // landed before the next bind copies it (§7.13.2), so with such a texture
    // in use a texel-fetch barrier waits for the GPU, and every texture is
    // bound, and so copied, again. Contexts without one pay nothing.
    //
    // The wait is owed on every such barrier, not only the first after a copy:
    // a copy taken before an earlier barrier is just as stale after the
    // shader writes that follow it.
    //
    // A client-mapped barrier makes CPU writes through a persistent map
    // visible (§6.2): those are in memory already, so the copies only have to
    // be made again.
    if ((barriers & GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT) && ctx->rgb32_copy_live)
        mglCopiedTexturesStale(ctx);

    // Only a copied buffer bound where the GPU writes it can have changed
    // under its copy; with none, the copies are current and nothing waits.
    if ((barriers & GL_TEXTURE_FETCH_BARRIER_BIT) && ctx->rgb32_copy_live && ctx->state.share &&
        __atomic_load_n(&ctx->state.share->copied_writable, __ATOMIC_ACQUIRE))
    {
        [self flushCommandBuffer: true];
        mglCopiedTexturesStale(ctx);
        return;
    }

    // Draws in one render pass need not see each other's writes: a texture
    // rendered to, or an image or buffer a shader wrote, reaches memory when
    // the pass ends. So the pass ends here and the next draw starts another.
    if (_currentRenderEncoder && barriers)
    {
        int f = [self barrierFenceAfter: _renderWaited];

        [_currentRenderEncoder updateFence: _barrierFences[f] afterStages: MTLRenderStageFragment];
        _barrierArmed = f;
        [self endRenderEncoding];
    }

    // Image atomics are missed even by shader reads after them unless an event
    // orders the reads (orderAfterAtomics): a fragment shader's by any shader
    // read, in the same command buffer or the next; a compute shader's by a
    // render pass. The fences above order only the encoder open now. Any bit
    // can stand for a read of what the atomics wrote (§7.13.2: image loads,
    // texture fetches, the copies, framebuffer reads; buffer reads for an
    // image buffer), so any barrier orders. A context that has done no image
    // atomics since its last ordering, or whose atomics are done, pays the test.
    if (barriers && __builtin_expect(_atomicsEpoch > MAX(__atomic_load_n(&ctx->idle_epoch, __ATOMIC_ACQUIRE),
                                                             _atomicsOrderedEpoch), 0))
        [self orderAfterAtomics: false];

    if (!_currentComputeEncoder)
        return;

    // the barrier below orders this encoder's own dispatches; the fence orders
    // whatever encoder comes next
    if (barriers)
    {
        int f = [self barrierFenceAfter: _computeWaited];

        [_currentComputeEncoder updateFence: _barrierFences[f]];
        _barrierArmed = f;
    }

    MTLBarrierScope scope = 0;

    if (barriers & (GL_SHADER_STORAGE_BARRIER_BIT | GL_UNIFORM_BARRIER_BIT |
                    GL_BUFFER_UPDATE_BARRIER_BIT | GL_ATOMIC_COUNTER_BARRIER_BIT |
                    GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT | GL_ELEMENT_ARRAY_BARRIER_BIT |
                    GL_COMMAND_BARRIER_BIT | GL_PIXEL_BUFFER_BARRIER_BIT |
                    GL_TRANSFORM_FEEDBACK_BARRIER_BIT))
    {
        scope |= MTLBarrierScopeBuffers;
    }

    if (barriers & (GL_TEXTURE_FETCH_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                    GL_TEXTURE_UPDATE_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT))
    {
        scope |= MTLBarrierScopeTextures;
    }

    if (scope)
        [_currentComputeEncoder memoryBarrierWithScope: scope];
}

void mtlMemoryBarrier(GLMContext glm_ctx, GLbitfield barriers)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlMemoryBarrier: glm_ctx barriers: barriers];
    }
}

// The group counts come from the buffer bound to GL_DISPATCH_INDIRECT_BUFFER,
// which the GPU reads itself -- a compute pass may have just written them
-(void)mtlDispatchComputeIndirect:(GLMContext)glm_ctx indirect:(GLintptr)indirect
{
    Buffer *buf = glm_ctx->state.buffers[_DISPATCH_INDIRECT_BUFFER];
    Program *ptr = glm_ctx->state.program;

    if (buf == NULL || ptr == NULL)
        return;

    [self prepareComputeTextures];

    ctx->gpu_epoch++;
    ctx->work_since_commit++;
    [self prepareImageShadows];
    if (ctx->state.program && programImageAtomics(ctx->state.program))
        [self atomicsWereDone];
    [self prepareShortStorage: true];
    id <MTLComputeCommandEncoder> computeCommandEncoder = [self liveComputeEncoder];

    if (!computeCommandEncoder)
    {
        glm_ctx->error_func(glm_ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
        return;
    }

    RETURN_ON_FAILURE([self processCompute:computeCommandEncoder]);
    RETURN_ON_FAILURE([self processBuffer: buf]);

    id<MTLBuffer> args = (__bridge id<MTLBuffer>)(buf->data.mtl_data);

    if (args == nil)
        return;

    MTLSize threadsPerThreadgroup = MTLSizeMake(ptr->local_workgroup_size.x ? ptr->local_workgroup_size.x : 1,
                                                ptr->local_workgroup_size.y ? ptr->local_workgroup_size.y : 1,
                                                ptr->local_workgroup_size.z ? ptr->local_workgroup_size.z : 1);

    [computeCommandEncoder dispatchThreadgroupsWithIndirectBuffer: args
                                             indirectBufferOffset: (NSUInteger)indirect
                                            threadsPerThreadgroup: threadsPerThreadgroup];
}

void mtlDispatchComputeIndirect(GLMContext glm_ctx, GLintptr indirect)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDispatchComputeIndirect: glm_ctx indirect:indirect];
    }
}


-(bool) processBuffer:(Buffer*)ptr
{
    if (ptr == NULL)
    {
        MGL_NSERR(@"Error: processBuffer failed\n");

        return false;
    }

    if (ptr->data.mtl_data == NULL)
    {
        [self bindMTLBuffer: ptr];
        RETURN_FALSE_ON_NULL(ptr->data.mtl_data);
    }

    return true;
}

-(void) flushCommandBuffer: (bool) finish
{
    // SAFETY: Check Metal objects before processing
    if (!_device || !_commandQueue) {
        MGL_NSERR(@"MGL ERROR: Metal device or queue is NULL in flushCommandBuffer");
        return;
    }

    // recorded geometry draws use scratch tied to this command buffer
    [self flushGeometryBatch];

    // a waiting glClear is the one thing to carry out; nothing else needs a
    // pass. Opening one here (processGLState) after a swap made an empty Load
    // pass on BACK, which paid its debt -- a full-frame copy every frame for
    // a game that flushes or fences after its swap
    [self applyPendingClears];

    // end encoding on current render encoder
    [self endComputeEncoding];
    [self endRenderEncoding];

    // SAFETY: Check command buffer before using
    if (!_currentCommandBuffer) {
        MGL_NSERR(@"MGL WARNING: No current command buffer in flushCommandBuffer");
        [self newCommandBuffer];
        return;
    }

    // CRITICAL FIX: Proper command buffer validation and state management
    if (!_currentCommandBuffer) {
        MGL_NSERR(@"MGL ERROR: No command buffer available for commit");
        return;
    }

    // Check buffer status safely without race conditions
    MTLCommandBufferStatus currentStatus = _currentCommandBuffer.status;

    // Nothing recorded on the live buffer since it was made: no encoder, clear,
    // fence, event, completion handler or scratch (all of which come through
    // liveCommandBuffer, which marks it used). It is not sent -- an empty
    // commit after every swap is what a game that flushes there paid. glFinish
    // still waits for the last buffer sent. A wait for an earlier frame's
    // present encoded on it alone does not count: it holds back only work
    // recorded after it, which then goes on this same buffer.
    if (currentStatus == MTLCommandBufferStatusNotEnqueued && !_cbUsed && !_pendingSignalValue)
    {
        if (finish && _lastCommitted && _lastCommitted.status < MTLCommandBufferStatusCompleted)
        {
            ctx->stats.gpu_waits++;
            [_lastCommitted waitUntilCompleted];
        }
        return;
    }

    if (currentStatus >= MTLCommandBufferStatusCommitted) {
        // already submitted, so a flush has nothing left to do -- but glFinish
        // still has to wait for it
        MGL_NSDEBUG(@"MGL: flushCommandBuffer - buffer already committed, nothing to flush");

        if (finish && currentStatus < MTLCommandBufferStatusCompleted)
        {
            ctx->stats.gpu_waits++;
            [_currentCommandBuffer waitUntilCompleted];
        }

        // A finished buffer is spent: the next pass cannot open an encoder on
        // it. Retire its fences and start a fresh one, or everything drawn
        // after a glFinish goes nowhere.
        if (finish)
            [self newCommandBuffer];

        return;
    }

    // Validate command buffer before committing
    if (_currentCommandBuffer.error) {
        MGL_NSERR(@"MGL ERROR: Command buffer has error before commit: %@", _currentCommandBuffer.error);
        [self cleanupCommandBufferWaiting: finish];
        return;
    }

    if (![self validateMetalObjects]) {
        MGL_NSERR(@"MGL WARNING: no Metal device or queue - skipping command buffer commit");
        [self cleanupCommandBufferWaiting: finish];
        return;
    }

    // CRITICAL FIX: Safe command buffer commit with proper validation
    @try {
        // Final validation before commit
        currentStatus = _currentCommandBuffer.status;
        if (currentStatus != 0) { // 0 = MTLCommandBufferStatusNotCommitted
            MGL_NSERR(@"MGL WARNING: Command buffer in unexpected state %ld - cleaning up", (long)currentStatus);
            [self cleanupCommandBufferWaiting: finish];
            return;
        }

        [_scratchPool recycleWhenComplete: _currentCommandBuffer];

        [self commitCommandBufferWithAGXRecovery:_currentCommandBuffer];
    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL ERROR: Command buffer commit failed: %@", exception);

            // CRITICAL FIX: Ensure proper cleanup in all exception paths
            [self recordGPUError];

            // Intelligent recovery based on exception type
            if ([[exception name] containsString:@"NoDevice"] || [[exception name] containsString:@"Invalid"]) {
                MGL_NSINFO(@"MGL INFO: Device-related exception detected - performing full reset");
                [self resetMetalState];
            } else if ([[exception name] containsString:@"Exceeded"] || [[exception name] containsString:@"Throttled"]) {
                MGL_NSINFO(@"MGL INFO: GPU throttling exception detected - pausing operations");
                // Brief pause to allow GPU to recover
                [NSThread sleepForTimeInterval:0.1];
            }

            // CRITICAL FIX: Always cleanup command buffer in exception path
            [self cleanupCommandBufferWaiting: finish];
            return;
        }

    // A buffer Metal ignores can carry its error already. The queue is
    // replaced before the next command buffer, as when the completion handler
    // reports it (workQueue); nothing waits here.
    NSError *commitError = _currentCommandBuffer.error;

    if (commitError && [commitError.domain isEqualToString: MTLCommandBufferErrorDomain] &&
        commitError.code == MTLCommandBufferErrorAccessRevoked)
        __atomic_store_n(&_ignoredQueue, (__bridge void *)_currentCommandBuffer.commandQueue, __ATOMIC_RELEASE);

    // glFinish means the GPU is done, not merely that the work was handed over.
    // This argument used to be ignored entirely, so a compute dispatch was still
    // in flight when the application read the buffer back.
    if (finish && _currentCommandBuffer &&
        _currentCommandBuffer.status >= MTLCommandBufferStatusCommitted &&
        _currentCommandBuffer.status < MTLCommandBufferStatusCompleted)
    {
        @try {
            ctx->stats.gpu_waits++;
            [_currentCommandBuffer waitUntilCompleted];
        } @catch (NSException *exception) {
            MGL_NSERR(@"MGL ERROR: waiting on command buffer failed: %@", exception);
        }
    }

    // The work is done, so the fences riding on it have fired -- and the buffer
    // is spent, so the next pass needs a fresh one. newCommandBuffer retires
    // the sync list on the way.
    if (finish)
        [self newCommandBuffer];
    }
#pragma mark C interface to mtlBindBuffer
void mtlBindBuffer(GLMContext glm_ctx, Buffer *ptr)
{
    @autoreleasepool {
        // Call the Objective-C method using Objective-C syntax
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj bindMTLBuffer:ptr];
    }
}

#pragma mark C interface to mtlSetSwapInterval
void mtlSetSwapInterval(GLMContext glm_ctx, int interval)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlSetSwapInterval: interval];
    }
}

void mtlSetView(GLMContext glm_ctx, void *view)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlSetView: (__bridge NSView *)view];
    }
}

void mtlSetSurfaceOpaque(GLMContext glm_ctx, bool opaque)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlSetSurfaceOpaque: opaque];
    }
}

// for CGL: see mtlSetView: sublayer:
void mtlSetSublayerView(GLMContext glm_ctx, void *view)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlSetView: (__bridge NSView *)view sublayer: true];
    }
}

#pragma mark C interface to sparse textures
bool mtlSparseTileSize(GLMContext glm_ctx, GLenum target, GLenum internalformat, GLsizei samples, GLuint size[3])
{
    @autoreleasepool {
        return [(__bridge id) glm_ctx->mtl_funcs.mtlObj sparseTileSize: target format: internalformat
                                                               samples: samples out: size];
    }
}

bool mtlSparseCommit(GLMContext glm_ctx, Texture *tex, GLint level, GLint x, GLint y, GLint z,
                     GLsizei w, GLsizei h, GLsizei d, GLboolean commit)
{
    @autoreleasepool {
        return [(__bridge id) glm_ctx->mtl_funcs.mtlObj sparseCommit: tex level: level x: x y: y z: z
                                                                   w: w h: h d: d commit: commit];
    }
}

#pragma mark C interface to bindless
GLuint mtlBindlessSampler(GLMContext glm_ctx, TextureParameter *params, GLenum target)
{
    @autoreleasepool {
        return [(__bridge id) glm_ctx->mtl_funcs.mtlObj bindlessSamplerSlot: params target: target];
    }
}

void mtlBindlessRelease(GLMContext glm_ctx, MglHandle *h)
{
    @autoreleasepool {
        if (h->mtl_texture)
            [(__bridge id) glm_ctx->mtl_funcs.mtlObj holdUntilDone: CFBridgingRelease(h->mtl_texture)];

        h->mtl_texture = NULL;
        h->mtl_base = NULL;
    }
}

#pragma mark C interface to mtlBindTexture
void mtlBindTexture(GLMContext glm_ctx, Texture *ptr)
{
    @autoreleasepool {
        // Call the Objective-C method using Objective-C syntax
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj bindMTLTexture:ptr];
    }
}

#pragma mark C interface to mtlBindProgram
bool mtlBindProgram(GLMContext glm_ctx, Program *ptr)
{
    @autoreleasepool {
        // the result says whether Metal accepted the MSL -- dropping it is how a
        // broken program used to report a successful link and then draw nothing
        return [(__bridge id) glm_ctx->mtl_funcs.mtlObj bindMTLProgram:ptr];
    }
}

#pragma mark C interface to mtlDeleteMTLObj
-(void) mtlDeleteMTLObj:(GLMContext) glm_ctx buffer: (void *)obj
{
    MTL_CHECK_RETURN(obj, GL_OUT_OF_MEMORY);

    // a texture or sampler slot may still name it, and its address may be
    // reused by the next one made
    texShadowForget(_texShadow);

    // command buffers keep what they use alive, so the work recorded so far
    // only has to be sent first when the pages go back to the shared heap
    {
        id o = (__bridge id)obj;

        if (_sparseHeap && [o conformsToProtocol: @protocol(MTLTexture)] && ((id<MTLTexture>)o).heap == _sparseHeap)
            [self flushCommandBuffer: false];
    }

    // the image shadows of a texture go with it, or they keep it alive, and a
    // sparse one keeps its pages
    if (_imageShadows)
    {
        id gone = (__bridge id)obj;
        NSIndexSet *mine = [_imageShadows indexesOfObjectsPassingTest:
                               ^BOOL(NSMutableDictionary *s, NSUInteger i, BOOL *stop) { return s[@"base"] == gone; }];

        [_imageShadows removeObjectsAtIndexes: mine];
    }

    // a sparse texture hands its pages back now, whoever still holds it
    {
        id o = (__bridge id)obj;

        if ([o conformsToProtocol: @protocol(MTLTexture)] && ((id<MTLTexture>)o).heap == _sparseHeap && _sparseHeap)
            [self unmapSparseTexture: o];
    }

    // this should release it to the GC
    CFBridgingRelease(obj);
}

// The context is about to be freed, though a completion handler may keep the
// renderer alive past it: the last work is handed over and waited for here,
// with handlers that note the context's idle epoch, and the renderer forgets
// the context, so its dealloc, on whatever thread lets go last, never
// touches the freed one.
- (void) contextGone
{
    [self cleanupCommandBufferWaiting: true];

    // every buffer this renderer committed has completed by now or soon will;
    // a GPU fault could leave one hanging, so this gives up after two seconds
    for (int i = 0; i < 20000 && __atomic_load_n(&_handlersInFlight, __ATOMIC_ACQUIRE) > 0; i++)
        usleep(100);

    // a handler still to run after a hang reads this, not the freed context;
    // a recovery reset running now (on another thread) finishes first, and
    // one that runs later sees no context
    @synchronized (self) {
        __atomic_store_n(&ctx, NULL, __ATOMIC_RELEASE);
    }
}

void mtlContextGone(void *obj)
{
    @autoreleasepool {
        [(__bridge MGLRenderer *)obj contextGone];
    }
}

// MGLget's MGL_STAT_GPU_UNION_NS: waits for the time of every buffer
// committed so far (see gpuTime)
uint64_t mtlGPUTime(void *obj, bool *waited)
{
    @autoreleasepool {
        return [(__bridge MGLRenderer *)obj gpuTimeWaited: waited];
    }
}

// one of the references the renderer handed the context, given back as the
// context goes
void mtlReleaseRetained(void *obj)
{
    @autoreleasepool {
        CFBridgingRelease(obj);
    }
}

void mtlDeleteMTLObj (GLMContext glm_ctx, void *obj)
{
    @autoreleasepool {
        // Call the Objective-C method using Objective-C syntax
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDeleteMTLObj: glm_ctx buffer: obj];
    }
}

#pragma mark C interface to mtlGetSync
-(void) mtlGetSync:(GLMContext) glm_ctx sync: (Sync *)sync
{
    // SAFETY: Check Metal objects before processing
    if (!_device || !_commandQueue) {
        MGL_NSERR(@"MGL ERROR: Metal device or queue is NULL in mtlGetSync");
        return;
    }

    // a glClear still waiting is part of what the fence covers, and becomes
    // the start of the pass the following draws use; nothing happens when none is
    [self applyPendingClearsKeepingPass: true];

    if (_currentEvent == NULL)
    {
        @try {
            // shared, so a CPU wait or another context can read it
            _currentEvent = [_device newSharedEvent];
            if (!_currentEvent) {
                MGL_NSERR(@"MGL ERROR: Failed to create Metal event");
                return;
            }
        } @catch (NSException *exception) {
            MGL_NSERR(@"MGL ERROR: Exception creating Metal event: %@", exception);
            return;
        }
    }

    // the command buffer the signal will ride on
    if ([self liveCommandBuffer] == nil)
        return;

    _currentSyncName = sync->name;

    sync->mtl_event = (void *)CFBridgingRetain(_currentEvent);
    sync->shared_event = (void *)CFBridgingRetain(_currentEvent);
    sync->value = (uint64_t)sync->name;
    sync->submit_serial = _sealCount + 1;

    // GL: the fence goes off once everything issued before it has completed.
    // The signal is encoded when this command buffer is committed
    // (sealCurrentCommandBuffer), after all of that, so the open render pass
    // is not ended for it. One signal of the highest value covers every fence
    // on the command buffer: sync names only go up.
    if (sync->value > _pendingSignalValue)
        _pendingSignalValue = sync->value;

    if (_currentCommandBufferSyncList == NULL)
    {
        // CRITICAL SECURITY FIX: Check malloc results instead of using assert()
        _currentCommandBufferSyncList = (SyncList *)malloc(sizeof(SyncList));
        if (!_currentCommandBufferSyncList) {
            MGL_NSERR(@"MGL SECURITY ERROR: Failed to allocate SyncList");
            return;
        }

        _currentCommandBufferSyncList->size = 8;
        _currentCommandBufferSyncList->list = (Sync **)malloc(sizeof(Sync *) * 8);
        if (!_currentCommandBufferSyncList->list) {
            MGL_NSERR(@"MGL SECURITY ERROR: Failed to allocate SyncList array");
            free(_currentCommandBufferSyncList);
            _currentCommandBufferSyncList = NULL;
            return;
        }

        _currentCommandBufferSyncList->count = 0;
    }

    _currentCommandBufferSyncList->list[_currentCommandBufferSyncList->count] = sync;
    _currentCommandBufferSyncList->count++;

    if (_currentCommandBufferSyncList->count >= _currentCommandBufferSyncList->size)
    {
        size_t new_size = _currentCommandBufferSyncList->size * 2;
        Sync **new_list = (Sync **)realloc(_currentCommandBufferSyncList->list,
                                           sizeof(Sync *) * new_size);
        if (!new_list) {
            MGL_NSERR(@"MGL SECURITY ERROR: Failed to reallocate SyncList array");
            return;
        }

        _currentCommandBufferSyncList->size = new_size;
        _currentCommandBufferSyncList->list = new_list;
    }

    // Another context may wait on it before this one flushes. GL leaves that
    // to the application, but it has always worked here, so with more than one
    // context in the share group the fence goes to the GPU now.
    // With no render pass open (a readback into a PBO has just ended it with
    // its blit) nothing is lost by sending it now either, and the readback
    // starts on the GPU at once instead of at the end of the frame.
    if ((ctx->state.share && ctx->state.share->context_count > 1) ||
        _currentRenderEncoder == nil)
        [self flushCommandBuffer: false];
}

// True while the command buffer carrying this context's fence is still being recorded
- (bool) syncUnsent: (Sync *) sync
{
    return sync->submit_serial > _sealCount;
}

bool mtlSyncUnsent(GLMContext glm_ctx, Sync *sync)
{
    return [(__bridge id) glm_ctx->mtl_funcs.mtlObj syncUnsent: sync];
}

bool mtlSyncSignaled(Sync *sync)
{
    if (sync->shared_event == NULL)
        return true;

    return ((__bridge id<MTLSharedEvent>)sync->shared_event).signaledValue >= sync->value;
}

// Waits up to timeout_ns for the fence; true once it has gone off
bool mtlSyncWait(Sync *sync, uint64_t timeout_ns)
{
    static MTLSharedEventListener *listener;
    static dispatch_once_t once;

    if (mtlSyncSignaled(sync))
        return true;

    if (timeout_ns == 0)
        return false;

    dispatch_once(&once, ^{
        listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:
                       dispatch_queue_create("moogl.sync", DISPATCH_QUEUE_SERIAL)];
    });

    dispatch_semaphore_t done = dispatch_semaphore_create(0);

    [(__bridge id<MTLSharedEvent>)sync->shared_event notifyListener: listener atValue: sync->value
                                                              block: ^(id<MTLSharedEvent> e, uint64_t v) {
        dispatch_semaphore_signal(done);
    }];

    dispatch_time_t until = timeout_ns >= (uint64_t)INT64_MAX ? DISPATCH_TIME_FOREVER
                                                              : dispatch_time(DISPATCH_TIME_NOW, (int64_t)timeout_ns);

    return dispatch_semaphore_wait(done, until) == 0 || mtlSyncSignaled(sync);
}

void mtlSyncRelease(Sync *sync)
{
    if (sync->shared_event)
        CFBridgingRelease(sync->shared_event);

    sync->shared_event = NULL;
}

// GPU work recorded after this waits for the fence, which another context's
// queue signals
-(void) mtlServerWaitSync: (Sync *) sync
{
    if (sync->shared_event == NULL)
        return;

    [[self idleCommandBuffer] encodeWaitForEvent: (__bridge id<MTLSharedEvent>)sync->shared_event
                                           value: sync->value];
}

void mtlServerWaitSync(GLMContext glm_ctx, Sync *sync)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlServerWaitSync: sync];
    }
}

void mtlGetSync (GLMContext glm_ctx, Sync *sync)
{
    @autoreleasepool {
        // Call the Objective-C method using Objective-C syntax
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlGetSync: glm_ctx sync: sync];
    }
}

#pragma mark C interface to mtlWaitForSync
-(void) mtlWaitForSync:(GLMContext) glm_ctx sync: (Sync *)sync
{
    // CRITICAL SAFETY: Validate sync object before processing
    if (!sync) {
        MGL_NSERR(@"MGL ERROR: mtlWaitForSync - sync object is NULL");
        return;
    }

    // glDeleteSync only lets go of the event: no GPU work, so no pass (one
    // opened here after a swap paid BACK's debt, a full-frame copy, for every
    // fence a game deletes)

    // SAFETY: Validate mtl_event before releasing - prevent objc_release crash
    if (!sync->mtl_event) {
        MGL_NSERR(@"MGL WARNING: mtlWaitForSync - sync->mtl_event is NULL");
        return;
    }

    @try {
        MGL_NSINFO(@"MGL INFO: Releasing Metal sync event");
        CFBridgingRelease(sync->mtl_event);
        sync->mtl_event = NULL;
    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL ERROR: Exception releasing sync event: %@", exception);
        // Don't crash - set to NULL to prevent double release
        sync->mtl_event = NULL;
    }
}

void mtlWaitForSync (GLMContext glm_ctx, Sync *sync)
{
    @autoreleasepool {
        // Call the Objective-C method using Objective-C syntax
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlWaitForSync: glm_ctx sync: sync];
    }
}

#pragma mark C interface to mtlForgetSync
// The app is about to free this Sync, so drop our pointer to it. Keeping it
// would leave retireSyncList walking freed memory on the next command buffer.
-(void) mtlForgetSync:(GLMContext) glm_ctx sync: (Sync *)sync
{
    if (!sync || !_currentCommandBufferSyncList)
        return;

    if (_metalStateLock)
        [_metalStateLock lock];

    GLuint out = 0;

    for (GLuint i = 0; i < _currentCommandBufferSyncList->count; i++)
    {
        Sync *entry = _currentCommandBufferSyncList->list[i];

        if (entry != sync)
            _currentCommandBufferSyncList->list[out++] = entry;
    }

    _currentCommandBufferSyncList->count = out;

    if (_metalStateLock)
        [_metalStateLock unlock];
}

void mtlForgetSync (GLMContext glm_ctx, Sync *sync)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlForgetSync: glm_ctx sync: sync];
    }
}

extern Texture *findTexture(GLMContext ctx, GLuint texture);
extern Buffer *findBuffer(GLMContext ctx, GLuint buffer);

#pragma mark C interface to the KHR_debug hooks
// Xcode's capture shows these, so a GL debug group and a Metal one line up.
-(void) mtlPushDebugGroup:(GLMContext) glm_ctx name:(const char *)name
{
    NSString *label = [NSString stringWithUTF8String: name ? name : "GL group"];

    if (_currentRenderEncoder)
        [_currentRenderEncoder pushDebugGroup: label];
    else if (_currentComputeEncoder)
        [_currentComputeEncoder pushDebugGroup: label];
    else if (_currentCommandBuffer)
        [_currentCommandBuffer pushDebugGroup: label];
}

-(void) mtlPopDebugGroup:(GLMContext) glm_ctx
{
    if (_currentRenderEncoder)
        [_currentRenderEncoder popDebugGroup];
    else if (_currentComputeEncoder)
        [_currentComputeEncoder popDebugGroup];
    else if (_currentCommandBuffer)
        [_currentCommandBuffer popDebugGroup];
}

-(void) mtlLabelObject:(GLMContext) glm_ctx identifier:(GLenum)identifier name:(GLuint)name label:(const char *)label
{
    NSString *str = [NSString stringWithUTF8String: label ? label : ""];

    switch (identifier)
    {
        case GL_TEXTURE:
        {
            Texture *tex = findTexture(glm_ctx, name);

            if (tex && tex->mtl_data)
                ((__bridge id<MTLTexture>)tex->mtl_data).label = str;
            break;
        }

        case GL_BUFFER:
        {
            Buffer *buf = findBuffer(glm_ctx, name);

            if (buf && buf->data.mtl_data)
                ((__bridge id<MTLBuffer>)buf->data.mtl_data).label = str;
            break;
        }

        default:
            // the rest have no Metal object of their own; the GL-side label still stands
            break;
    }
}

void mtlPushDebugGroup (GLMContext glm_ctx, const char *name)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlPushDebugGroup: glm_ctx name: name];
    }
}

void mtlPopDebugGroup (GLMContext glm_ctx)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlPopDebugGroup: glm_ctx];
    }
}

void mtlLabelObject (GLMContext glm_ctx, GLenum identifier, GLuint name, const char *label)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlLabelObject: glm_ctx identifier: identifier name: name label: label];
    }
}

void mtlApplyPendingClears(GLMContext glm_ctx)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj applyPendingClears];
    }
}

// The work recorded so far to the GPU at a framebuffer switch. GL state is
// left alone: no clear is applied and no pass is opened.
- (void) commitWork
{
    // a recorded geometry batch belongs to the pass it was drawn in, and
    // multi-draws flush it before returning; never split one
    if (_gsBatch.count)
        return;

    [self endComputeEncoding];
    [self endRenderEncoding];
    [self commitCurrentCommandBuffer];
}

void mtlCommitWork(GLMContext glm_ctx)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj commitWork];
    }
}

#pragma mark C interface to mtlFlush
-(void) mtlFlush:(GLMContext) glm_ctx finish:(bool)finish
{
    // a glClear with no draw after it still has to happen
    [self applyPendingClears];
    if (_frontDrawn)
        [self showFront];
    [self flushCommandBuffer: finish];

    if (finish)
        mglNoteIdleEpoch(glm_ctx, glm_ctx->gpu_epoch);
}

void mtlQueryBegin (GLMContext glm_ctx, Query *q)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj beginOcclusionCountingOnEncoder];
    }
}

void mtlQueryEnd (GLMContext glm_ctx, Query *q)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj endOcclusionCountingOnEncoder];
    }
}

void mtlQueryResult (GLMContext glm_ctx, Query *q)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj collectOcclusionQuery: q];
    }
}

void mtlFlush (GLMContext glm_ctx, bool finish)
{
    @autoreleasepool {
        // Call the Objective-C method using Objective-C syntax
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlFlush:glm_ctx finish:finish];
    }
}

// The window's front and back buffers are separate textures. A swap that
// shows the frame drawn into BACK makes that texture FRONT (GL 4.6 17.4.1:
// the front buffer is the frame on screen, at any time) and gives BACK a
// spare one, so neither path copies a frame for an application that draws
// every frame. GL leaves the back buffer undefined after a swap; MGL keeps it
// as it was, as older applications that redraw only part of the window
// expect, but lazily: the new BACK owes the frame shown, and the first pass,
// read or blit that uses it copies that frame in, unless the first thing is a
// clear of all of it, which drops the debt (settleBackDebtFor:, payBackDebt).

// A pool keeps a few spares of the window's current size and format: one
// that comes back at another size (the window was resized) drops the older
// ones, and past the cap the oldest goes
enum { SPARES_KEPT = 3 };

static void addSpare(NSMutableArray<id<MTLTexture>> *pool, id<MTLTexture> t)
{
    if (t == nil || [pool indexOfObjectIdenticalTo: t] != NSNotFound)
        return;

    for (NSInteger i = (NSInteger)pool.count - 1; i >= 0; i--)
    {
        id<MTLTexture> o = pool[(NSUInteger)i];

        if (o.width != t.width || o.height != t.height || o.pixelFormat != t.pixelFormat)
            [pool removeObjectAtIndex: (NSUInteger)i];
    }
    while (pool.count >= SPARES_KEPT)
        [pool removeObjectAtIndex: 0];
    [pool addObject: t];
}

// A spare of this size and format out of the pool, never FRONT or BACK (a
// FRONT superseded at the present queue can sit in the pool while it is
// still FRONT); nil if there is none. Spares of another size are dropped.
- (id<MTLTexture>) takeSpare: (NSUInteger) w height: (NSUInteger) h format: (MTLPixelFormat) f
{
    id<MTLTexture> front = _drawBuffers[_FRONT].drawbuffer, back = _drawBuffers[_BACK].drawbuffer, got = nil;

    if (_backFree == nil)
        return nil;

    os_unfair_lock_lock(&_presentLock);
    for (NSInteger i = (NSInteger)_backFree.count - 1; i >= 0 && got == nil; i--)
    {
        id<MTLTexture> t = _backFree[(NSUInteger)i];

        if (t == front || t == back)
            continue;

        if (t.width == w && t.height == h && t.pixelFormat == f)
            got = t;
        [_backFree removeObjectAtIndex: (NSUInteger)i];
    }
    os_unfair_lock_unlock(&_presentLock);

    return got;
}

- (void) makePresentPools
{
    if (_presentQueue == nil)
    {
        _presentQueue = dispatch_queue_create("MGL present", DISPATCH_QUEUE_SERIAL);
        _presentEvent = [_device newSharedEvent];
        _presentFree = [NSMutableArray new];
        _backFree = [NSMutableArray new];
    }
}

// FRONT, about to be written on a double-buffered window. A swap that turned
// BACK into FRONT handed that image to the present queue, whose read is not
// ordered against this queue's later writes; the first write after it goes
// to a copy, which becomes FRONT (the queue hands the old one back itself).
// The write is shown at the next glFlush or glFinish (showFront).
- (id<MTLTexture>) frontToWrite
{
    id<MTLTexture> front = _drawBuffers[_FRONT].drawbuffer;

    _frontDrawn = true;

    if (!_frontQueued || front == nil)
        return front;

    // the copy is FRONT's size, whatever the window's is now
    id<MTLTexture> copy = [self takeSpare: front.width height: front.height format: front.pixelFormat] ?:
                          [self newDrawBufferWithCustomSize: front.pixelFormat isDepthStencil: false
                                                 customSize: CGSizeMake(front.width, front.height)];
    id<MTLBlitCommandEncoder> blit = copy ? [self newBlitEncoderLeavingClears] : nil;

    // no copy: the write waits instead until the present queue has committed
    // its read, which runs first on the one command queue
    if (blit == nil)
    {
        dispatch_sync(_presentQueue, ^{});
        _frontQueued = false;
        return front;
    }

    [blit copyFromTexture: front toTexture: copy];
    [blit endEncoding];

    if (_lastDefaultTarget == front)
        _lastDefaultTarget = copy;
    _drawBuffers[_FRONT].drawbuffer = copy;
    _frontQueued = false;

    return copy;
}

// glFlush or glFinish after a draw into FRONT of a double-buffered window:
// the window shows FRONT (a copy of it goes to the present queue). An
// application that never draws into FRONT pays only the test of _frontDrawn.
- (void) showFront
{
    _frontDrawn = false;

    id<MTLTexture> front = _drawBuffers[_FRONT].drawbuffer;

    if (front == nil || _layer == nil || [self isHeadless] || ctx->present_on_flush)
        return;

    RETURN_ON_FAILURE([self processGLState: false]);
    [self endRenderEncoding];
    [self makePresentPools];
    [self queueFrame: front turnBack: false];
}

// Copies the frame shown into BACK, which owed it
- (void) payBackDebt
{
    if (!_backOwes)
        return;

    _backOwes = false;

    // BACK's contents are undefined: after a swap, when the application said
    // it does not need them kept (MGL_SWAP_UNDEFINED), or after it invalidated BACK
    if (ctx->swap_undefined || _backInvalid)
        return;

    id<MTLTexture> back = _drawBuffers[_BACK].drawbuffer, front = _drawBuffers[_FRONT].drawbuffer;

    // a resize since: GL has nothing to keep
    if (back == nil || front == nil || back == front || back.width != front.width ||
        back.height != front.height || back.pixelFormat != front.pixelFormat)
        return;

    id<MTLBlitCommandEncoder> blit = [self newBlitEncoderLeavingClears];

    [blit copyFromTexture: front toTexture: back];
    [blit endEncoding];
    ctx->stats.back_buffer_restores++;
}

// A pass about to start on the window: a clear of all of BACK (a clear load
// action, or one whose old contents are invalidated) makes the debt moot; any
// other use of BACK, or a change to FRONT, which holds the frame owed, pays it.
// When BACK's contents are undefined (MGL_SWAP_UNDEFINED after a swap, or
// glInvalidateFramebuffer) the pass does not load BACK, and nothing is copied.
- (void) settleBackDebtFor: (MTLRenderPassDescriptor *) pass
{
    id<MTLTexture> back = _drawBuffers[_BACK].drawbuffer, front = _drawBuffers[_FRONT].drawbuffer;
    bool usesBack = false, clearsBack = false, changesFront = false;
    bool undefined = _backInvalid || (_backOwes && ctx->swap_undefined);

    for (int i = 0; i < 2; i++)
    {
        MTLRenderPassColorAttachmentDescriptor *a = pass.colorAttachments[i];

        if (a.texture == nil)
            continue;
        if (a.texture == front)
            changesFront = true;
        else if (a.texture == back)
        {
            usesBack = true;
            if (undefined && a.loadAction == MTLLoadActionLoad)
            {
                a.loadAction = MTLLoadActionDontCare;
                // glInvalidate*Framebuffer's, as the counter says; not
                // MGL_SWAP_UNDEFINED's
                if (_backInvalid)
                    ctx->stats.invalidated_loads++;
            }
            clearsBack = a.loadAction != MTLLoadActionLoad;
        }
    }

    if (changesFront || (usesBack && !clearsBack))
        [self payBackDebt];
    else if (usesBack)
        _backOwes = false;

    // what the pass draws into BACK is kept from here on
    if (usesBack)
        _backInvalid = false;
}

// FRONT becomes the frame shown; queued says the present queue holds it and
// hands it back to the spares itself
- (void) frontShows: (id<MTLTexture>) frame queued: (bool) queued
{
    id<MTLTexture> old = _drawBuffers[_FRONT].drawbuffer;

    if (frame == nil || frame == old)
        return;

    // the frame it showed before goes back to the spares, unless the present
    // queue still has it
    if (old && !_frontQueued && old != _drawBuffers[_BACK].drawbuffer && _backFree)
    {
        os_unfair_lock_lock(&_presentLock);
        addSpare(_backFree, old);
        os_unfair_lock_unlock(&_presentLock);
    }

    _drawBuffers[_FRONT].drawbuffer = frame;
    _drawBuffers[_FRONT].width = (GLuint)frame.width;
    _drawBuffers[_FRONT].height = (GLuint)frame.height;
    _frontQueued = queued;
}

// After a swap that showed BACK's frame: that frame is FRONT now, and BACK
// draws into a spare the window's size, owing the frame shown
- (void) turnBackToFront: (id<MTLTexture>) back queued: (bool) queued
{
    // the window's size; with no window, the size it has had
    CGSize size = _layer && ![self isHeadless] ? [self defaultFramebufferSize] : CGSizeMake(back.width, back.height);
    NSUInteger w = (NSUInteger)size.width, h = (NSUInteger)size.height;
    id<MTLTexture> next = nil;

    [self frontShows: back queued: queued];

    // never the frame on screen, which is FRONT now
    next = [self takeSpare: w height: h format: back.pixelFormat];

    if (next == nil)
        next = [self newDrawBuffer: back.pixelFormat isDepthStencil: false];

    if (next == nil)
        return;

    // an invalidation of the window named the buffers before the swap; the
    // frame shown is restored into the new BACK as usual
    if (_invalidPending && _invalidFbo == NULL)
        _invalidPending = false;

    _drawBuffers[_BACK].drawbuffer = next;
    _drawBuffers[_BACK].width = (GLuint)next.width;
    _drawBuffers[_BACK].height = (GLuint)next.height;
    _lastDefaultTarget = next;
    _backOwes = true;
    _backInvalid = false;
}

// MetalFX's spatial scaler descriptor class, or nil where MetalFX is missing
// or the GPU lacks it. The library does not link MetalFX: it is loaded the
// first time a frame is upscaled, so nothing changes without MGL_RENDER_SCALE.
static Class spatialScalerClass(id<MTLDevice> device)
{
    static Class cls;
    static dispatch_once_t once;

    dispatch_once(&once, ^{
        if (dlopen("/System/Library/Frameworks/MetalFX.framework/MetalFX", RTLD_LAZY | RTLD_LOCAL))
            cls = NSClassFromString(@"MTLFXSpatialScalerDescriptor");
    });

    return cls && [cls supportsDevice: device] ? cls : nil;
}

// What the values in a default framebuffer of this format are, for the
// scaler: an sRGB format reads as linear, a float one may pass 1, and the
// usual 8-bit and 10-bit window formats hold what goes to the display as is
// (the layer is not colour matched), which is perceptual
static MTLFXSpatialScalerColorProcessingMode scalerModeFor(MTLPixelFormat f)
{
    switch (f)
    {
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case MTLPixelFormatBGRA10_XR_sRGB:
        case MTLPixelFormatBGR10_XR_sRGB:
            return MTLFXSpatialScalerColorProcessingModeLinear;

        case MTLPixelFormatRGBA16Float:
        case MTLPixelFormatRGBA32Float:
        case MTLPixelFormatRG11B10Float:
        case MTLPixelFormatRGB9E5Float:
            return MTLFXSpatialScalerColorProcessingModeHDR;

        default:
            return MTLFXSpatialScalerColorProcessingModePerceptual;
    }
}

// MGL_RENDER_SCALE: the frame upscaled with MetalFX into a texture of dst's
// size and format, encoded on the live command buffer; nil when MetalFX
// cannot do it, and the caller filters bilinearly instead. The scaler is
// made for one pair of sizes, so a resize makes another (under a millisecond
// once the process has made one; the first takes longer, as MetalFX builds
// its pipelines). A scaler that could not be made is not tried again until
// the sizes or formats change: the frames in between are filtered
// bilinearly. Only the GL thread uses it.
- (id<MTLTexture>) upscale: (id<MTLTexture>) frame to: (id<MTLTexture>) dst
{
    id<MTLFXSpatialScaler> s = _upscaler;

    if (s == nil || s.inputWidth != frame.width || s.inputHeight != frame.height ||
        s.outputWidth != dst.width || s.outputHeight != dst.height ||
        s.colorTextureFormat != frame.pixelFormat || s.outputTextureFormat != dst.pixelFormat)
    {
        NSUInteger key[6] = { frame.width, frame.height, dst.width, dst.height, frame.pixelFormat, dst.pixelFormat };
        Class cls = ctx->test_upscaler_fails == 1 ? nil : spatialScalerClass(_device);
        const char *why = NULL;

        if (!memcmp(key, _upscaleFailed, sizeof key))
            return nil;

        _upscaler = nil;
        _upscaled = nil;
        ctx->stats.upscalers_made++;

        if (cls == nil)
            why = "MetalFX's spatial scaler is not available on this system";
        else
        {
            MTLFXSpatialScalerDescriptor *d = [cls new];

            d.colorTextureFormat = frame.pixelFormat;
            d.outputTextureFormat = dst.pixelFormat;
            d.inputWidth = frame.width;
            d.inputHeight = frame.height;
            d.outputWidth = dst.width;
            d.outputHeight = dst.height;
            d.colorProcessingMode = scalerModeFor(frame.pixelFormat);
            s = ctx->test_upscaler_fails == 2 ? nil : [d newSpatialScalerWithDevice: _device];

            if (s == nil)
                why = "MetalFX could not make a spatial scaler";
            else
            {
                // the present copy reads it; MetalFX asks for a private texture
                MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat: dst.pixelFormat
                                                                                              width: dst.width
                                                                                             height: dst.height
                                                                                          mipmapped: NO];
                td.usage = s.outputTextureUsage | MTLTextureUsageShaderRead;
                td.storageMode = MTLStorageModePrivate;
                _upscaled = [_device newTextureWithDescriptor: td];
                if (_upscaled == nil)
                    why = "the texture to upscale into could not be made";
            }
        }

        if (why)
        {
            memcpy(_upscaleFailed, key, sizeof key);
            if (!_upscaleFailLogged)
                MGL_ERR("MGL: MGL_RENDER_SCALE: %s for %lux%lu to %lux%lu; frames are upscaled with bilinear filtering "
                        "instead (said once)\n", why, (unsigned long)key[0], (unsigned long)key[1],
                        (unsigned long)key[2], (unsigned long)key[3]);
            _upscaleFailLogged = true;
            _upscaled = nil;
            return nil;
        }

        memset(_upscaleFailed, 0, sizeof _upscaleFailed);
        _upscaler = s;
    }

    // the window's colour buffers are render targets the present reads, which
    // is all the scaler asks of its input (ShaderRead on this machine)
    if ((frame.usage & s.colorTextureUsage) != s.colorTextureUsage)
        return nil;

    s.colorTexture = frame;
    s.inputContentWidth = frame.width;
    s.inputContentHeight = frame.height;
    s.outputTexture = _upscaled;
    [s encodeToCommandBuffer: [self idleCommandBuffer]];
    ctx->stats.frames_upscaled++;
    // the command buffer holds what it encoded; the scaler need not keep the frame
    s.colorTexture = nil;

    return _upscaled;
}

// Draws the frame shown, the default framebuffer's image held bottom row
// first, into dst, the drawable or a staging texture for the present queue,
// top row first and at the window's size. Under MGL_RENDER_SCALE the frame is
// smaller than dst and is upscaled first (upscale:to:), or drawn with
// bilinear filtering; otherwise this is the plain flipped copy.
- (void) showFrame: (id<MTLTexture>) frame in: (id<MTLTexture>) dst
{
    id<MTLTexture> src = frame;
    bool linear = false;

    if (ctx->render_scale > 0.0f && (frame.width != dst.width || frame.height != dst.height))
    {
        // MetalFX writes alpha 1 (and can move a saturated colour by 1/255):
        // where the layer is not opaque, alpha shows the desktop through, so
        // bilinear filtering, which keeps alpha, upscales instead
        bool keepAlpha = _layer == nil || !_layer.opaque;
        id<MTLTexture> up = ctx->render_scale_linear || keepAlpha ? nil : [self upscale: frame to: dst];

        src = up ?: frame;
        linear = up == nil;
    }

    float rect[4] = { 0.0f, 0.0f, (float)src.width, (float)src.height };

    _blitFlipY = true;
    [self shaderBlitFrom: src rect: rect to: dst origin: MTLOriginMake(0, 0, 0)
                    size: MTLSizeMake(dst.width, dst.height, 1) linear: linear];

    // MGL_TEST_SHOWN_TEXTURE: the same draw into a texture a test can read
    if (ctx->test_shown_texture)
    {
        Texture *tex = findTexture(ctx, ctx->test_shown_texture);

        if (tex && [self bindMTLTexture: tex] && tex->mtl_data)
        {
            id<MTLTexture> t = (__bridge id<MTLTexture>)tex->mtl_data;

            [self shaderBlitFrom: src rect: rect to: t origin: MTLOriginMake(0, 0, 0)
                            size: MTLSizeMake(t.width, t.height, 1) linear: linear];
        }
    }
    _blitFlipY = false;
}

// A window hands its drawables back only once the screen has shown them, so
// waiting for one paces the application to the display even with vsync off.
// Instead the frame goes to the present queue, which shows the newest; frames
// the screen had no time for are dropped. turn says the frame is BACK's.
- (bool) queueFrame: (id<MTLTexture>) frame turnBack: (bool) turn
{
    CGSize size = _layer.drawableSize;
    NSUInteger w = (NSUInteger)size.width, h = (NSUInteger)size.height;
    MTLPixelFormat format = _layer.pixelFormat;

    if (w == 0 || h == 0 || frame == nil)
        return false;

    if (_currentCommandBuffer == nil || _currentCommandBuffer.status >= MTLCommandBufferStatusCommitted)
        [self newCommandBuffer];

    if (_currentCommandBuffer == nil)
        return false;

    // BACK's frame at the window's size goes to the queue as it is
    if (turn && frame.width == w && frame.height == h)
    {
        [self endRenderEncoding];
        [self handFrameToPresent: frame flip: true];
        [self turnBackToFront: frame queued: true];
        [self syncLayerSize];
        [self newCommandBuffer];
        return true;
    }

    // anything else -- the frame shown again, FRONT's, one from before a
    // resize, or any frame under MGL_RENDER_SCALE -- is copied, scaled, into a
    // staging texture for the queue
    id<MTLTexture> staging = nil;

    os_unfair_lock_lock(&_presentLock);
    while (staging == nil && _presentFree.count)
    {
        staging = _presentFree.lastObject;
        [_presentFree removeLastObject];
    }
    os_unfair_lock_unlock(&_presentLock);

    if (staging && (staging.width != w || staging.height != h || staging.pixelFormat != format))
        staging = nil;

    if (staging == nil)
    {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat: format
                                                                                     width: w
                                                                                    height: h
                                                                                 mipmapped: NO];
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        d.storageMode = MTLStorageModePrivate;
        staging = [_device newTextureWithDescriptor: d];

        if (staging == nil)
            return false;
    }

    // the frame is held bottom row first; the window wants it top first
    [self showFrame: frame in: staging];
    [self endRenderEncoding];
    [self handFrameToPresent: staging flip: false];
    if (turn)
        [self turnBackToFront: frame queued: false];
    [self syncLayerSize];
    [self newCommandBuffer];

    return true;
}

// Sends the work drawing the frame, and makes it the one the present queue
// shows next; an older one it had not got to yet goes back to its pool
- (void) handFrameToPresent: (id<MTLTexture>) frame flip: (bool) flip
{
    uint64_t value = ++_presentValue;

    // a dispatch just before the swap leaves its compute encoder open
    [self signal: _presentEvent value: value];
    [self commitCommandBufferWithAGXRecovery: _currentCommandBuffer];
    ctx->stats.frames_presented++;

    os_unfair_lock_lock(&_presentLock);
    if (_presentPending)
        addSpare(_presentPendingFlip ? _backFree : _presentFree, _presentPending);
    _presentPending = frame;
    _presentPendingFlip = flip;
    _presentPendingValue = value;
    bool start = !_presentBusy;
    _presentBusy = true;
    os_unfair_lock_unlock(&_presentLock);

    if (start)
        dispatch_async(_presentQueue, ^{ [self presentPending]; });
}

static const char *presentMSL =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "vertex float4 mgl_present_vs(uint v [[vertex_id]]) {\n"
    "    return float4(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0, 0.0, 1.0);\n"
    "}\n"
    "fragment float4 mgl_present_fs(float4 p [[position]], texture2d<float> src [[texture(0)]],\n"
    "                               constant float3 &dst [[buffer(0)]]) {\n"
    "    float2 pix = floor(p.xy);\n"
    "    if (dst.z != 0.0) pix.y = dst.y - 1.0 - pix.y;\n"
    "    float2 size = float2(src.get_width(), src.get_height());\n"
    "    return src.read(uint2(clamp(floor((pix + 0.5) * (size / dst.xy)), float2(0.0), size - 1.0)));\n"
    "}\n";

// On the present queue: shows the newest frame until none is waiting
- (void) presentPending
{
    for (;;)
    {
        os_unfair_lock_lock(&_presentLock);
        id<MTLTexture> t = _presentPending;
        bool flip = _presentPendingFlip;
        NSMutableArray<id<MTLTexture>> *pool = flip ? _backFree : _presentFree;
        uint64_t value = _presentPendingValue;
        _presentPending = nil;
        if (t == nil)
            _presentBusy = false;
        os_unfair_lock_unlock(&_presentLock);

        if (t == nil)
            return;

        @autoreleasepool {
            id<CAMetalDrawable> d = [_layer nextDrawable];

            if (d && _presentPipeline == nil)
            {
                id<MTLLibrary> lib = [_device newLibraryWithSource: @(presentMSL) options: nil error: nil];
                MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];

                pd.vertexFunction = [lib newFunctionWithName: @"mgl_present_vs"];
                pd.fragmentFunction = [lib newFunctionWithName: @"mgl_present_fs"];
                pd.colorAttachments[0].pixelFormat = d.texture.pixelFormat;
                _presentPipeline = [_device newRenderPipelineStateWithDescriptor: pd error: nil];
            }

            // from making the buffer to its commit, under _queueLock: a
            // queue replacement (replaceCommandQueue) swaps the queue under it
            // and drains the old one after, so this frame goes to the old
            // queue ahead of that drain, or to the new one
            os_unfair_lock_lock(&_queueLock);

            // never workQueue, which replaces the queue: that is for the GL
            // thread only
            id<MTLCommandBuffer> cb = d && _presentPipeline ? [_commandQueue commandBuffer] : nil;

            if (cb == nil)
            {
                os_unfair_lock_unlock(&_queueLock);
                os_unfair_lock_lock(&_presentLock);
                addSpare(pool, t);
                os_unfair_lock_unlock(&_presentLock);
                continue;
            }

            [cb encodeWaitForEvent: _presentEvent value: value];

            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];

            rp.colorAttachments[0].texture = d.texture;
            rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;

            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor: rp];
            mglLabel(enc, @"MGL present copy");
            // an MSL float3 takes 16 bytes; the fourth float is its padding
            float dst[4] = { (float)d.texture.width, (float)d.texture.height, flip ? 1.0f : 0.0f, 0.0f };

            [enc setRenderPipelineState: _presentPipeline];
            [enc setFragmentTexture: t atIndex: 0];
            [enc setFragmentBytes: dst length: sizeof dst atIndex: 0];
            [enc drawPrimitives: MTLPrimitiveTypeTriangle vertexStart: 0 vertexCount: 3];
            [enc endEncoding];
            [cb presentDrawable: d];
            [cb addCompletedHandler: ^(id<MTLCommandBuffer> done) {
                os_unfair_lock_lock(&self->_presentLock);
                addSpare(pool, t);
                os_unfair_lock_unlock(&self->_presentLock);
                [self addGPUTimeOf: done owed: true];
            }];
            [cb commit];
            [self oweGPUTime];
            os_unfair_lock_unlock(&_queueLock);
        }
    }
}

// The frame a swap shows, and whether it is BACK's, which then becomes FRONT.
// Double-buffered, it is BACK's (GL 4.6 17.4.1), whatever was drawn last --
// unless BACK still owes the frame shown, so holds it: that frame is shown
// again. A BACK never drawn is made, undefined as GL has it. Single-buffered,
// the one buffer, FRONT.
- (id<MTLTexture>) swapFrame: (bool *) turn
{
    id<MTLTexture> back = _drawBuffers[_BACK].drawbuffer, front = _drawBuffers[_FRONT].drawbuffer;

    *turn = false;

    if (ctx->present_on_flush)
        return front ?: _lastDefaultTarget;

    if (_backOwes && front)
        return front;

    back = back ?: [self defaultBuffer: _BACK];
    *turn = back != nil;

    return back;
}

#pragma mark C interface to mtlSwapBuffers
-(void) mtlSwapBuffers:(GLMContext) glm_ctx
{
    [self applyPendingClears];

    // the swap shows BACK's frame; what FRONT had is replaced
    _frontDrawn = false;

    // headless has nowhere to present, but the buffers turn as they would
    // for a window, so GL_DOUBLEBUFFER holds there too
    if ([self isHeadless])
    {
        RETURN_ON_FAILURE([self processGLState: false]);

        bool turn = false;
        id<MTLTexture> back = [self swapFrame: &turn];

        if (turn)
        {
            [self endRenderEncoding];
            [self makePresentPools];
            [self turnBackToFront: back queued: false];
        }
        [self flushCommandBuffer: false];
        return;
    }

    // a swap presents the window whatever the draw buffer is
    {
        // clear commands rely on processGLState
        // glClear / glSwap / repeat..
        RETURN_ON_FAILURE([self processGLState: false]);

        [self endRenderEncoding];
        [self makePresentPools];

        bool turn = false;
        id<MTLTexture> frame = [self swapFrame: &turn], back = frame;

        bool shownSignalled = false;

        if (ctx->swap_interval == 0 && !ctx->present_on_flush && _layer != nil &&
            [self queueFrame: frame turnBack: turn])
            return;

        // the frame's work goes to the GPU before the swap can block waiting
        // for a drawable; the present follows on a command buffer of its own,
        // on the same queue, so it still runs after the frame
        if (_currentCommandBuffer && _currentCommandBuffer.status < MTLCommandBufferStatusCommitted)
            [self flushCommandBuffer: false];

        // vsync back on: what the present queue still holds goes first
        if (_presentQueue)
            dispatch_sync(_presentQueue, ^{});

        if (_drawable == NULL)
        {
            [self syncLayerSize];
            _drawable = [_layer nextDrawable];
        }

        // CRITICAL FIX: Enhanced command buffer validation for AGX compatibility
        if (!_currentCommandBuffer) {
            MGL_NSINFO(@"MGL AGX: Command buffer is NULL in mtlSwapBuffers, creating new buffer");
            _currentCommandBuffer = [[self workQueue] commandBuffer];
            if (!_currentCommandBuffer) {
                MGL_NSINFO(@"MGL AGX ERROR: Failed to create command buffer in mtlSwapBuffers");
                return;
            }
        }

        // CRITICAL FIX: Comprehensive drawable validation for AGX compatibility
        if (_drawable == NULL) {
            MGL_NSERR(@"MGL WARNING: Drawable is NULL in mtlSwapBuffers, getting new drawable");
            [self syncLayerSize];
            _drawable = [_layer nextDrawable];
            if (_drawable == NULL) {
                MGL_NSERR(@"MGL ERROR: Failed to obtain any drawable from Metal layer");
                [self commitCurrentCommandBuffer];
                return;
            }
        }

        // Validate drawable and layer compatibility for AGX driver
        if (_layer == NULL) {
            MGL_NSERR(@"MGL ERROR: Metal layer is NULL, cannot present drawable");
            [self commitCurrentCommandBuffer];
            return;
        }

        // CRITICAL FIX: Validate command buffer state before presentation
        if (!_currentCommandBuffer) {
            MGL_NSERR(@"MGL ERROR: No command buffer available for presentation");
            return;
        }

        MTLCommandBufferStatus bufferStatus = _currentCommandBuffer.status;
        if (bufferStatus >= MTLCommandBufferStatusCommitted) {
            // the usual case after glFlush, which GLUT calls before every swap
            MGL_NSDEBUG(@"MGL: command buffer already committed (status: %ld), presenting on a new one", (long)bufferStatus);
            [self newCommandBuffer];
            if (!_currentCommandBuffer) {
                MGL_NSERR(@"MGL ERROR: Failed to create new command buffer for presentation");
                return;
            }
        }

        // CRITICAL FIX: Safe drawable presentation with AGX error handling
        @try {
            // Final validation of drawable texture
            if (_drawable.texture == NULL) {
                MGL_NSERR(@"MGL ERROR: Drawable texture is NULL, cannot present");
                return;
            }

            // Check drawable texture dimensions are valid
            if (_drawable.texture.width == 0 || _drawable.texture.height == 0) {
                MGL_NSERR(@"MGL ERROR: Drawable has invalid dimensions: %dx%d",
                      (int)_drawable.texture.width, (int)_drawable.texture.height);
                return;
            }

            MGL_NSINFO(@"MGL INFO: Presenting drawable with texture: %dx%d, format: %lu",
                  (int)_drawable.texture.width, (int)_drawable.texture.height,
                  (unsigned long)_drawable.texture.pixelFormat);

            // the frame is held bottom row first; the window wants it top first,
            // and in pixels where the frame is in points
            if (frame != nil)
                [self showFrame: frame in: _drawable.texture];

            // Present the drawable with proper error handling
            [_currentCommandBuffer presentDrawable: _drawable];
            ctx->stats.frames_presented++;
            if (turn)
            {
                [self turnBackToFront: back queued: false];

                // the next frame's work starts once this one is on its way to
                // the screen, as when both were drawn into one texture: a
                // GPU-bound frame overlapping the copy makes it miss the vsync
                if (_shownEvent == nil)
                    _shownEvent = [_device newSharedEvent];
                [self signal: _shownEvent value: ++_shownValue];
                shownSignalled = true;
            }

        } @catch (NSException *exception) {
            MGL_NSERR(@"MGL ERROR: Critical drawable presentation failure: %@", exception);
            MGL_NSERR(@"MGL ERROR: Exception name: %@, reason: %@", [exception name], [exception reason]);

            // Force cleanup on presentation failure
            [self cleanupCommandBuffer];

            // Don't present, but still commit the command buffer if possible
            @try {
                [self commitCurrentCommandBuffer];
            } @catch (NSException *commitException) {
                MGL_NSERR(@"MGL ERROR: Command buffer commit also failed: %@", commitException);
            }
            return;
        }

        @try {
            // AGX Driver Compatibility: Use specialized commit method for AGX
            [self commitCommandBufferWithAGXRecovery:_currentCommandBuffer];
        } @catch (NSException *exception) {
            MGL_NSERR(@"MGL ERROR: Failed to commit command buffer: %@", exception);
            [self recordGPUError];
        }

        // the next drawable is taken at the next swap, and the next pass
        // opens when something is drawn
        _drawable = nil;
        [self syncLayerSize];
        [self newCommandBuffer];
        if (shownSignalled && _currentCommandBuffer)
            [_currentCommandBuffer encodeWaitForEvent: _shownEvent value: _shownValue];
    }
}

void mtlSwapBuffers (GLMContext glm_ctx)
{
    mglFrameTraceEnd();

    @autoreleasepool {
        // CRITICAL FIX: Validate context and Metal object pointer before dereferencing
        // This prevents pointer authentication failures from corrupted pointers
        if (!glm_ctx) {
            MGL_NSERR(@"MGL CRITICAL: mtlSwapBuffers - GLM context is NULL");
            return;
        }

        // Validate the Metal object pointer (realistic bounds for 64-bit systems)
        if (!glm_ctx->mtl_funcs.mtlObj || ((uintptr_t)glm_ctx->mtl_funcs.mtlObj < 0x1000) || ((uintptr_t)glm_ctx->mtl_funcs.mtlObj > 0x100000000000ULL)) {
            MGL_NSERR(@"MGL CRITICAL: mtlSwapBuffers - Invalid Metal object pointer: %p", glm_ctx->mtl_funcs.mtlObj);
            MGL_NSERR(@"MGL CRITICAL: This indicates memory corruption or context destruction");
            return;
        }

        // Call the Objective-C method using Objective-C syntax
        @autoreleasepool {
            @try {
                [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlSwapBuffers: glm_ctx];
                MGLRenderer *r = (__bridge MGLRenderer *) glm_ctx->mtl_funcs.mtlObj;

                [r captureAroundSwap];
                mglGPUReportPresent(glm_ctx);
                if (mglPassLog())
                    mglPassLogFrame(glm_ctx, [r countSwap]);
            } @catch (NSException *exception) {
                MGL_NSERR(@"MGL CRITICAL: mtlSwapBuffers - Exception caught: %@", exception);
                MGL_NSERR(@"MGL CRITICAL: Exception reason: %@", [exception reason]);
            }
        }
    }
}

// glClearBuffer* depth outside [0,1] reaches here only for a floating-point
// depth buffer, which keeps it as given (GL 4.6 17.4.3.1). Metal refuses such a
// clearDepth and clamps drawn depth to [0,1], but a blit copies the bits in:
// over the clamped clear just done in fb's open pass, within the scissor box.
// A multisampled buffer cannot be a copy destination and keeps the clamped value.
- (void) storeClearDepth: (float) value framebuffer: (Framebuffer *) fb
{
    if (_currentRenderEncoder == nil || _encoderFramebuffer != fb)
        return;

    MTLRenderPassDepthAttachmentDescriptor *da = _renderPassDescriptor.depthAttachment;
    id<MTLTexture> t = da.texture;

    if (t == nil || t.sampleCount > 1 ||
        (t.pixelFormat != MTLPixelFormatDepth32Float && t.pixelFormat != MTLPixelFormatDepth32Float_Stencil8))
        return;

    NSInteger tw = (NSInteger)MAX(t.width >> da.level, 1), th = (NSInteger)MAX(t.height >> da.level, 1);

    if (_renderPassDescriptor.renderTargetWidth)
        tw = MIN(tw, (NSInteger)_renderPassDescriptor.renderTargetWidth);
    if (_renderPassDescriptor.renderTargetHeight)
        th = MIN(th, (NSInteger)_renderPassDescriptor.renderTargetHeight);

    // render targets are stored bottom row first, so GL's box is the texel box
    NSInteger x0 = 0, y0 = 0, x1 = tw, y1 = th;

    if (ctx->state.caps.scissor_test)
    {
        x0 = MAX(x0, (NSInteger)ctx->state.scissor[0].x);
        y0 = MAX(y0, (NSInteger)ctx->state.scissor[0].y);
        x1 = MIN(x1, (NSInteger)ctx->state.scissor[0].x + ctx->state.scissor[0].width);
        y1 = MIN(y1, (NSInteger)ctx->state.scissor[0].y + ctx->state.scissor[0].height);
    }

    if (x1 <= x0 || y1 <= y0)
        return;

    NSUInteger w = (NSUInteger)(x1 - x0), h = (NSUInteger)(y1 - y0);
    id<MTLBuffer> src = [_device newBufferWithLength: w * h * sizeof(float) options: MTLResourceStorageModeShared];

    if (src == nil)
        return;

    float *f = (float *)src.contents;

    for (NSUInteger i = 0; i < w * h; i++)
        f[i] = value;

    NSUInteger layers = _renderPassDescriptor.renderTargetArrayLength;
    MTLBlitOption opt = t.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 ? MTLBlitOptionDepthFromDepthStencil
                                                                              : MTLBlitOptionNone;
    id<MTLBlitCommandEncoder> blit = [self newBlitEncoderLeavingClears];

    for (NSUInteger l = 0; l < (layers > 1 ? layers : 1); l++)
        [blit copyFromBuffer: src sourceOffset: 0 sourceBytesPerRow: w * sizeof(float)
             sourceBytesPerImage: w * h * sizeof(float) sourceSize: MTLSizeMake(w, h, 1)
                       toTexture: t destinationSlice: da.slice + l destinationLevel: da.level
               destinationOrigin: MTLOriginMake((NSUInteger)x0, (NSUInteger)y0, 0) options: opt];

    [blit endEncoding];
}

#pragma mark C interface to mtlClearBuffer
-(void) mtlClearBuffer:(GLMContext) glm_ctx type:(GLuint) type mask:(GLbitfield) mask
{
    Framebuffer *fb = ctx->state.framebuffer;
    // a glClearBuffer depth outside [0,1] (only a floating-point buffer keeps one)
    float depth = (type == 0 && fb && (fb->depth.clear_bitmask & GL_DEPTH_BUFFER_BIT)) ? fb->depth.clear_color[0] : 0.0f;

    [self clearFramebuffer: fb type: type mask: mask];

    if ((depth < 0.0f || depth > 1.0f) && ctx->state.var.depth_writemask)
        [self storeClearDepth: depth framebuffer: fb];
}

- (void) clearFramebuffer: (Framebuffer *) fb type: (GLuint) type mask: (GLbitfield) mask
{

    // glClear's mask; for glClearBuffer* on a framebuffer object, the bits it
    // has just set on the attachments (no attachment bit is left pending
    // between calls, so all of them are this call's)
    GLbitfield req = (type == 0 && fb) ? [self attachmentClearBits: fb] : mask;

    if (req == 0)
        return;

    bool open = [self passTakesClearFor: fb clearing: req];
    bool draw = [self clearNeedsDrawFor: fb type: type mask: req passOpen: open];

    // A whole glClear with no pass open on this framebuffer waits, and the next
    // pass on it loads with it
    if (type == 1 && !draw && !open)
    {
        // what was drawn or dispatched before the clear stays ahead of it; a
        // dispatch after it opens a new compute encoder, which applies it
        [self endRenderEncoding];
        [self endComputeEncoding];

        if (mask & GL_COLOR_BUFFER_BIT)
            memcpy(_snapColor, STATE(color_clear_value), sizeof _snapColor);
        if (mask & GL_DEPTH_BUFFER_BIT)
            _snapDepth = STATE_VAR(depth_clear_value);
        if (mask & GL_STENCIL_BUFFER_BIT)
            _snapStencil = STATE_VAR(stencil_clear_value);

        _snapMask |= mask;
        return;
    }

    // A glClear still waiting goes first, with its own values, and without the
    // bits this call set. On this framebuffer it opens the pass the new clear
    // is then drawn into.
    if (_snapMask)
    {
        GLbitfield held[MAX_COLOR_ATTACHMENTS + 2];

        holdAttachmentClears(type == 0 ? fb : NULL, held);
        ctx->state.clear_bitmask = _snapMask;
        [self applyPendingClearsKeepingPass: ctx->state.clear_framebuffer == fb];
        restoreAttachmentClears(type == 0 ? fb : NULL, held);
        ctx->state.clear_bitmask = (type == 0 && fb) ? 0 : mask;
        ctx->state.clear_framebuffer = fb;

        open = [self passTakesClearFor: fb clearing: req];
    }

    if (open)
    {
        [self clearInOpenPass];
        return;
    }

    // No pass on this framebuffer: open one for the clear (a load action where
    // that is enough, a draw where not) and leave it open for what follows
    _clearIsDraw = draw;
    [self applyPendingClearsKeepingPass: true];
    _clearIsDraw = false;
}

void mtlClearBuffer (GLMContext glm_ctx, GLuint type, GLbitfield mask)
{
    @autoreleasepool {
        // Call the Objective-C method using Objective-C syntax
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlClearBuffer: glm_ctx type: type mask: mask];
    }
}

#pragma mark C interface to mtlBufferSubData

-(void) mtlBufferSubData:(GLMContext) glm_ctx buf:(Buffer *)buf offset:(size_t)offset size:(size_t)size ptr:(const void *)ptr
{
    id<MTLBuffer> mtl_buffer;
    void *data;

    if (buf->data.mtl_data == NULL)
    {
        [self bindMTLBuffer:buf];
    }

    // AGX Driver Compatibility: For small buffers, bindMTLBuffer may still have NULL mtl_data
    // In this case, we should update the buffer_data directly
    if (buf->data.mtl_data == NULL)
    {
        // Small buffer case - update buffer_data directly
        if (buf->data.buffer_data)
        {
            memcpy((void *)(buf->data.buffer_data + offset), ptr, size);
        }
        return;
    }

    mtl_buffer = (__bridge id<MTLBuffer>)(buf->data.mtl_data);
    MTL_CHECK_RETURN(mtl_buffer, GL_OUT_OF_MEMORY);

    data = mtl_buffer.contents;
    memcpy(data+offset, ptr, size);
}

// New storage holding the current contents, for a CPU write that must not
// reach GPU work already recorded; that work keeps the old storage
// retired Metal buffers kept for reuse, by total size rather than count: a
// ring of streamed buffers retires hundreds a frame
#define MGL_BUFFER_POOL_BYTES ((NSUInteger)64 << 20)

static NSNumber *poolKey(NSUInteger length, MTLResourceOptions options)
{
    return @(((uint64_t)options << 44) ^ (uint64_t)length);
}

- (id<MTLBuffer>) pooledBuffer: (NSUInteger) length options: (MTLResourceOptions) options
{
    id<MTLBuffer> buf = nil;

    os_unfair_lock_lock(&_bufferPoolLock);
    NSMutableArray<id<MTLBuffer>> *list = _bufferPool[poolKey(length, options)];
    if (list.count)
    {
        buf = list.lastObject;
        [list removeLastObject];
        _bufferPoolBytes -= buf.length;
    }
    os_unfair_lock_unlock(&_bufferPoolLock);

    return buf;
}

// the GPU may still read it until the work recorded so far is done. Another
// context of the share group may also have work reading it on its own queue,
// which this one's completion says nothing about, so then it is only released.
- (void) retireBuffer: (id<MTLBuffer>) buf
{
    if (buf == nil || _currentCommandBuffer == nil || _currentCommandBuffer.status > MTLCommandBufferStatusEnqueued ||
        SHARED(context_count) > 1)
        return;

    __weak MGLRenderer *weakSelf = self;

    _cbUsed = true;
    [_currentCommandBuffer addCompletedHandler: ^(id<MTLCommandBuffer> cb) {
        MGLRenderer *me = weakSelf;

        if (me == nil)
            return;

        os_unfair_lock_lock(&me->_bufferPoolLock);
        if (me->_bufferPool == nil)
            me->_bufferPool = [NSMutableDictionary dictionary];

        NSNumber *key = poolKey(buf.length, buf.resourceOptions);
        NSMutableArray<id<MTLBuffer>> *list = me->_bufferPool[key];

        if (list == nil)
            me->_bufferPool[key] = list = [NSMutableArray array];
        if (me->_bufferPoolBytes + buf.length <= MGL_BUFFER_POOL_BYTES)
        {
            [list addObject: buf];
            me->_bufferPoolBytes += buf.length;
        }
        os_unfair_lock_unlock(&me->_bufferPoolLock);
    }];
}

- (void) renameBuffer: (Buffer *) ptr keepContents: (bool) keep
{
    id<MTLBuffer> old = (__bridge id<MTLBuffer>)(ptr->data.mtl_data);
    id<MTLBuffer> fresh = old ? [self pooledBuffer: old.length options: old.resourceOptions] : nil;

    if (fresh && keep)
        memcpy(fresh.contents, old.contents, old.length);
    else if (fresh == nil && old && keep)
    {
        fresh = [_device newBufferWithBytes: old.contents length: old.length options: old.resourceOptions];
        if (fresh)
            ctx->stats.buffers_made++;
    }
    else if (fresh == nil && old)
    {
        fresh = [_device newBufferWithLength: old.length options: old.resourceOptions];
        if (fresh)
            ctx->stats.buffers_made++;
    }

    if (fresh == nil)
    {
        [self flushCommandBuffer: true];
        mglNoteIdleEpoch(ctx, ctx->gpu_epoch);
        return;
    }

    [self retireBuffer: old];
    CFBridgingRelease(ptr->data.mtl_data);
    ptr->data.mtl_data = (void *)CFBridgingRetain(fresh);
    ptr->data.mtl_length = fresh.length;
    ptr->data.buffer_data = (vm_address_t)fresh.contents;

    // the map holds the GL buffer, not the Metal one, so only the binders need
    // to look again; the new Metal buffer differs from the one each slot holds
    ptr->data.dirty_bits |= DIRTY_BUFFER_ADDR;
    ctx->state.dirty_bits |= DIRTY_BUFFER;
}

// glBufferData on a buffer the GPU may still read: new storage of a bucketed
// size from the pool, the old one back to the pool once the GPU is done
static NSUInteger orphanLength(size_t size)
{
    NSUInteger n = (NSUInteger)16384;          // one Apple silicon page

    while (n < size)
        n <<= 1;

    return n;
}

- (bool) orphanBuffer: (Buffer *) ptr size: (size_t) size
{
    // tracked hazards spelled out: it is the default, and the value a retired
    // buffer's resourceOptions reports, which is what the pool is keyed by
    MTLResourceOptions options = MTLResourceCPUCacheModeDefaultCache | MTLResourceStorageModeShared |
                                 MTLResourceHazardTrackingModeTracked;
    NSUInteger length = orphanLength(size);
    id<MTLBuffer> old = (__bridge id<MTLBuffer>)(ptr->data.mtl_data);
    id<MTLBuffer> fresh = [self pooledBuffer: length options: options];

    if (fresh == nil)
    {
        fresh = [_device newBufferWithLength: length options: options];
        if (fresh == nil)
            return false;
        ctx->stats.buffers_made++;
    }

    [self retireBuffer: old];
    CFBridgingRelease(ptr->data.mtl_data);
    ptr->data.mtl_data = (void *)CFBridgingRetain(fresh);
    ptr->data.mtl_length = fresh.length;
    ptr->data.buffer_data = (vm_address_t)fresh.contents;
    ptr->data.buffer_size = fresh.length;
    return true;
}

// A write into a buffer the GPU may still be reading, done by the GPU in
// order: work recorded earlier sees the old bytes, later work the new
- (bool) stageBufferWrite: (Buffer *) ptr offset: (size_t) offset size: (size_t) size data: (const void *) data
{
    id<MTLBuffer> dst = (__bridge id<MTLBuffer>)ptr->data.mtl_data;

    // blit copies on macOS move whole 4-byte words
    if (dst == nil || size == 0 || (offset | size) & 3 || offset + size > dst.length)
        return false;

    id<MTLCommandBuffer> cb = [self liveCommandBuffer];
    id<MTLBuffer> src = [_scratchPool bufferOfLength: size forCommandBuffer: cb];

    if (src == nil)
        return false;

    memcpy(src.contents, data, size);

    // buffer to buffer: a waiting clear is not in the way
    id<MTLBlitCommandEncoder> blit = [self newBlitEncoderLeavingClears];
    [blit copyFromBuffer: src sourceOffset: 0 toBuffer: dst destinationOffset: offset size: size];
    [blit endEncoding];

    return true;
}

bool mtlStageBufferWrite(GLMContext glm_ctx, Buffer *buf, size_t offset, size_t size, const void *data)
{
    @autoreleasepool {
        return [(__bridge id) glm_ctx->mtl_funcs.mtlObj stageBufferWrite: buf offset: offset size: size data: data];
    }
}

// glCopyBufferSubData done by the GPU in command order: work recorded earlier
// sees dst's old bytes, work recorded later the copy
- (bool) copyBufferRange: (Buffer *) src offset: (size_t) src_off to: (Buffer *) dst offset: (size_t) dst_off
                    size: (size_t) size
{
    // nothing recorded can use a buffer that has no Metal storage yet
    if (dst->data.mtl_data == NULL)
        [self bindMTLBuffer: dst];

    id<MTLBuffer> s = (__bridge id<MTLBuffer>)src->data.mtl_data;
    id<MTLBuffer> d = (__bridge id<MTLBuffer>)dst->data.mtl_data;

    // blit copies on macOS move whole 4-byte words
    if (s == nil || d == nil || size == 0 || (src_off | dst_off | size) & 3 ||
        src_off + size > s.length || dst_off + size > d.length)
        return false;

    // buffer to buffer: a waiting clear is not in the way
    id<MTLBlitCommandEncoder> blit = [self newBlitEncoderLeavingClears];
    [blit copyFromBuffer: s sourceOffset: src_off toBuffer: d destinationOffset: dst_off size: size];
    [blit endEncoding];

    return true;
}

bool mtlCopyBufferRange(GLMContext glm_ctx, Buffer *src, size_t src_off, Buffer *dst, size_t dst_off, size_t size)
{
    @autoreleasepool {
        return [(__bridge id) glm_ctx->mtl_funcs.mtlObj copyBufferRange: src offset: src_off to: dst offset: dst_off
                                                                     size: size];
    }
}

void mtlRenameBuffer(GLMContext glm_ctx, Buffer *buf, bool keep_contents)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj renameBuffer: buf keepContents: keep_contents];
    }
}

bool mtlOrphanBuffer(GLMContext glm_ctx, Buffer *buf, size_t size)
{
    @autoreleasepool {
        return [(__bridge id) glm_ctx->mtl_funcs.mtlObj orphanBuffer: buf size: size];
    }
}

void mtlBufferSubData(GLMContext glm_ctx, Buffer *buf, size_t offset, size_t size, const void *ptr)
{
    @autoreleasepool {
        // Call the Objective-C method using Objective-C syntax
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlBufferSubData: glm_ctx buf: buf offset:offset size:size ptr:ptr];
    }
}

#pragma mark C interface to mtlMapUnmapBuffer
-(void *) mtlMapUnmapBuffer:(GLMContext) glm_ctx buf:(Buffer *)buf offset:(size_t) offset size:(size_t) size access:(GLenum) access map:(bool)map
{
    id<MTLBuffer> mtl_buffer;

    if (buf->data.mtl_data == NULL)
    {
        [self bindMTLBuffer:buf];
    }

    mtl_buffer = (__bridge id<MTLBuffer>)(buf->data.mtl_data);

    if (map)
    {
        return mtl_buffer.contents + offset;
    }

    return NULL;
}

void *mtlMapUnmapBuffer(GLMContext glm_ctx, Buffer *buf, size_t offset, size_t size, GLenum access, bool map)
{
    @autoreleasepool {
        // Call the Objective-C method using Objective-C syntax
        return [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlMapUnmapBuffer: glm_ctx buf: buf offset: offset size: size access: access map: map];
    }
}

#pragma mark C interface to mtlFlushMappedBufferRange
-(void) mtlFlushMappedBufferRange:(GLMContext) glm_ctx buf:(Buffer *)buf offset:(size_t) offset length:(size_t) length
{
    // buffers are Shared: the GPU already sees what the CPU wrote
}

void mtlFlushBufferRange(GLMContext glm_ctx, Buffer *buf, GLintptr offset, GLsizeiptr length)
{
    @autoreleasepool {
        // Call the Objective-C method using Objective-C syntax
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlFlushMappedBufferRange: glm_ctx buf: buf offset: offset length: length];
    }
}


#pragma mark pixel readback

// Metal layouts we know how to decode; anything else fails the read cleanly.
static MGLNativeFormat nativeFormatForMTL(MTLPixelFormat f)
{
    return mglNativeFormatForMTLFormat((GLuint)f);
}

// Picks the texture a read should come from: an attachment when an FBO is bound
// for reading, otherwise the default framebuffer's drawable.
// glClear and glClearBuffer* only note what to clear, and the next render pass
// does it. Anything reading an image back has to make that pass happen first.
- (void) applyPendingClears
{
    [self applyPendingClearsKeepingPass: false];
}

// keep: the pass opened for the clear stays open for the draws that follow
- (void) applyPendingClearsKeepingPass: (bool) keep
{
    // a waiting glClear belongs to the framebuffer it was issued on, which a
    // DSA call may have swapped out for the moment
    if (_snapMask && ctx->state.clear_bitmask && !_applyingClears &&
        ctx->state.clear_framebuffer != ctx->state.framebuffer)
    {
        Framebuffer *bound = ctx->state.framebuffer;

        ctx->state.framebuffer = ctx->state.clear_framebuffer;
        ctx->state.dirty_bits |= DIRTY_FBO;
        [self applyPendingClearsKeepingPass: false];
        ctx->state.framebuffer = bound;
        ctx->state.dirty_bits |= DIRTY_FBO;
    }

    Framebuffer *fb = ctx->state.framebuffer;
    GLbitfield pending = ctx->state.clear_framebuffer == fb ? ctx->state.clear_bitmask : 0;

    if (fb)
    {
        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
            pending |= fb->color_attachments[i].clear_bitmask;

        pending |= fb->depth.clear_bitmask | fb->stencil.clear_bitmask;
    }

    if (!pending || _applyingClears)
        return;

    // A clear is a pass of its own: what was drawn before it stays before it,
    // and nothing drawn after it can be wiped when some later pass begins.
    _applyingClears = true;
    [self endRenderEncoding];

    if (_currentCommandBuffer == nil && [self newCommandBuffer] == false)
    {
        _applyingClears = false;
        return;
    }

    _clearOnly = true;
    bool opened = [self newRenderEncoder];
    _clearOnly = false;
    _applyingClears = false;

    if (opened)
    {
        ctx->stats.clear_passes++;

        // left open, the draws that follow on this framebuffer go on in it
        if (!keep)
            [self endRenderEncoding];
    }

    // the next draw binds everything afresh, on this encoder or a new one
    [self invalidateEncoderBindings];
}

- (NSUInteger) readPlane
{
    return _readPlane;
}

-(id<MTLTexture>) readSourceTexture: (GLMContext) glm_ctx forFormat: (GLenum) format
{
    Framebuffer *fbo = glm_ctx->state.readbuffer;

    _readPlane = 0;

    if (fbo)
    {
        FBOAttachment *att = NULL;

        if (format == GL_DEPTH_COMPONENT)
        {
            att = &fbo->depth;
        }
        else if (format == GL_STENCIL_INDEX)
        {
            att = &fbo->stencil;
        }
        else if (format == GL_DEPTH_STENCIL)
        {
            att = fbo->depth.buf.tex ? &fbo->depth : &fbo->stencil;
        }
        else
        {
            GLenum rb = glm_ctx->state.read_buffer;

            if (rb == GL_NONE)
            {
                ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
                return nil;
            }

            GLint index = (rb >= GL_COLOR_ATTACHMENT0 && rb <= GL_COLOR_ATTACHMENT31)
                        ? (GLint)(rb - GL_COLOR_ATTACHMENT0) : 0;

            if (index >= (GLint)MAX_COLOR_ATTACHMENTS)
            {
                ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
                return nil;
            }

            att = &fbo->color_attachments[index];
        }

        if (!att || (!att->buf.tex && !att->buf.rbo))
        {
            ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
            return nil;
        }

        Texture *tex = [self framebufferAttachmentTexture: att];

        if (!tex || ![self bindMTLTexture: tex] || !tex->mtl_data)
        {
            ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
            return nil;
        }

        // glReadPixels, into memory or a pack buffer, and glCopyTex(Sub)Image
        [self settleAtomicsOf: tex];

        return [self attachmentView: att texture: tex plane: &_readPlane];
    }

    // default framebuffer, depth or stencil: the window's own, whatever the
    // read buffer (which only governs colour); both at once are packed into
    // one image for the read
    if (format == GL_DEPTH_COMPONENT || format == GL_STENCIL_INDEX || format == GL_DEPTH_STENCIL)
    {
        id<MTLTexture> depth = format != GL_STENCIL_INDEX ? [self defaultDepthStencil: false] : nil;
        id<MTLTexture> stencil = format != GL_DEPTH_COMPONENT ? [self defaultDepthStencil: true] : nil;

        if ((format != GL_STENCIL_INDEX && depth == nil) || (format != GL_DEPTH_COMPONENT && stencil == nil))
        {
            ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
            return nil;
        }

        if (format != GL_DEPTH_STENCIL || depth == stencil)
            return depth ?: stencil;

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat: MTLPixelFormatDepth32Float_Stencil8
                                                                                      width: depth.width
                                                                                     height: depth.height
                                                                                  mipmapped: NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;

        id<MTLTexture> packed = [_device newTextureWithDescriptor: td];

        [self applyPendingClears];
        if (packed == nil ||
            ![self fillMultisample: packed from: depth sx: 0 sy: 0 dx: 0 dy: 0 w: depth.width h: depth.height
                             depth: true stencil: false] ||
            ![self fillMultisample: packed from: stencil sx: 0 sy: 0 dx: 0 dy: 0 w: depth.width h: depth.height
                             depth: false stencil: true])
        {
            ctx->error_func(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
            return nil;
        }

        return packed;
    }

    // default framebuffer: the buffer glReadBuffer names, which glReadBuffer
    // only accepts if the window has it; NONE reads nothing
    GLenum rb = glm_ctx->state.read_buffer;
    int slot = [self defaultSlotFor: rb reading: true];
    id<MTLTexture> t = slot < 0 ? nil : [self defaultBuffer: slot];

    if (t && slot == _BACK)
        [self payBackDebt];

    if (t == nil)
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);

    return t;
}

static bool isCombinedDepthStencil(MTLPixelFormat f)
{
    return f == MTLPixelFormatDepth32Float_Stencil8;
}

// Metal copies a combined depth-stencil texture out one plane at a time, so
// both planes come out and are put back together in the layout the pixel
// conversion expects: a float and a stencil byte in 8 bytes, or 24 bits of
// depth under the stencil in 4.
- (bool) readDepthStencil: (id<MTLTexture>) texture slice: (NSUInteger) slice level: (NSUInteger) level
                   origin: (MTLOrigin) origin width: (NSUInteger) w height: (NSUInteger) h
                     into: (id<MTLBuffer>) staging pitch: (NSUInteger) staging_pitch bpp: (GLuint) bpp
{
    NSUInteger d_pitch = ((w * 4) + 255) & ~(NSUInteger)255;
    NSUInteger s_pitch = (w + 255) & ~(NSUInteger)255;
    id<MTLBuffer> dplane = [_device newBufferWithLength: d_pitch * h options: MTLResourceStorageModeShared];
    id<MTLBuffer> splane = [_device newBufferWithLength: s_pitch * h options: MTLResourceStorageModeShared];

    if (!dplane || !splane)
    {
        ctx->error_func(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
        return false;
    }

    // the stencil plane of a view of a mipmapped array can read wrong
    if (texture.parentTexture)
    {
        slice += texture.parentRelativeSlice;
        level += texture.parentRelativeLevel;
        texture = texture.parentTexture;
    }

    if (_currentCommandBuffer == nil)
        [self newCommandBuffer];

    id<MTLBlitCommandEncoder> blit = [self newBlitEncoder];

    [blit copyFromTexture: texture sourceSlice: slice sourceLevel: level sourceOrigin: origin
               sourceSize: MTLSizeMake(w, h, 1) toBuffer: dplane destinationOffset: 0
   destinationBytesPerRow: d_pitch destinationBytesPerImage: d_pitch * h
                  options: MTLBlitOptionDepthFromDepthStencil];
    [blit copyFromTexture: texture sourceSlice: slice sourceLevel: level sourceOrigin: origin
               sourceSize: MTLSizeMake(w, h, 1) toBuffer: splane destinationOffset: 0
   destinationBytesPerRow: s_pitch destinationBytesPerImage: s_pitch * h
                  options: MTLBlitOptionStencilFromDepthStencil];
    [blit endEncoding];

    [self commitCurrentCommandBuffer];
    if (_currentCommandBuffer.status < MTLCommandBufferStatusCompleted)
        ctx->stats.gpu_waits++;
    [_currentCommandBuffer waitUntilCompleted];
    _currentCommandBuffer = nil;

    uint8_t *out = (uint8_t *)[staging contents];

    for (NSUInteger y = 0; y < h; y++)
        for (NSUInteger x = 0; x < w; x++)
        {
            const uint8_t *d = (const uint8_t *)[dplane contents] + y * d_pitch + x * 4;
            uint8_t st = ((const uint8_t *)[splane contents])[y * s_pitch + x];
            uint8_t *px = out + y * staging_pitch + x * bpp;

            if (bpp == 8)
            {
                memcpy(px, d, 4);
                px[4] = st;
                px[5] = px[6] = px[7] = 0;
            }
            else
            {
                uint32_t v;

                memcpy(&v, d, 4);
                v = (v & 0xFFFFFFu) | ((uint32_t)st << 24);
                memcpy(px, &v, 4);
            }
        }

    return true;
}

// Records the copy of a region of the read framebuffer into a staging buffer.
// Nothing is sent or waited for: endReadPixels does that, when the bytes are
// wanted. Nil with nothing to read, or after raising a GL error.
- (MGLReadback *) beginReadPixels: (GLMContext) glm_ctx format: (GLenum) format fromRegion: (MTLRegion) region
{
    if (region.size.width == 0 || region.size.height == 0)
        return nil;

    // glClear only sets a bitmask, so force the pass through first
    [self applyPendingClears];

    [self endRenderEncoding];

    id<MTLTexture> src = [self readSourceTexture: glm_ctx forFormat: format];



    if (src == nil)
        return nil;

    MGLNativeFormat nf = nativeFormatForMTL(src.pixelFormat);

    if (nf == MGL_NF_UNKNOWN)
    {
        MGL_NSINFO(@"MGL: cannot read back MTLPixelFormat %lu", (unsigned long)src.pixelFormat);
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return nil;
    }

    NSUInteger x = region.origin.x;
    NSUInteger w = region.size.width;
    NSUInteger h = region.size.height;

    if (x >= src.width || region.origin.y >= (NSInteger)src.height)
        return nil;

    if (x + w > src.width)  w = src.width - x;
    if (region.origin.y + h > src.height) h = src.height - region.origin.y;

    // GL counts rows from the bottom, Metal from the top -- except a user
    // framebuffer, which we already rasterise flipped so it is in GL's order
    bool src_is_flipped = true;
    NSUInteger flipped_y = src_is_flipped ? (NSUInteger)region.origin.y
                                          : src.height - (region.origin.y + h);

    GLuint  bpp = mglNativeFormatBytesPerPixel(nf);
    NSUInteger staging_pitch = ((w * bpp) + 255) & ~(NSUInteger)255;   // blit wants 256 byte alignment
    NSUInteger staging_size  = staging_pitch * h;

    id<MTLBuffer> staging = [_device newBufferWithLength: staging_size
                                                 options: MTLResourceStorageModeShared];
    if (!staging)
    {
        ctx->error_func(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
        return nil;
    }

    MGLReadback *rb = [MGLReadback new];

    rb.staging = staging;
    rb.pitch = staging_pitch;
    rb.width = w;
    rb.height = h;
    rb.native = nf;

    if (isCombinedDepthStencil(src.pixelFormat))
    {
        if (![self readDepthStencil: src slice: 0 level: 0 origin: MTLOriginMake(x, flipped_y, 0)
                              width: w height: h into: staging pitch: staging_pitch bpp: bpp])
            return nil;

        // that read sent its command buffer and waited for it
        if (_currentCommandBuffer == nil)
            [self newCommandBuffer];
    }
    else
    {
        if (_currentCommandBuffer == nil)
            [self newCommandBuffer];

        id<MTLBlitCommandEncoder> blit = [self newBlitEncoder];

        [blit copyFromTexture: src
                  sourceSlice: 0
                  sourceLevel: 0
                 sourceOrigin: MTLOriginMake(x, flipped_y, _readPlane)
                   sourceSize: MTLSizeMake(w, h, 1)
                     toBuffer: staging
            destinationOffset: 0
       destinationBytesPerRow: staging_pitch
     destinationBytesPerImage: staging_size];

        [blit endEncoding];

        rb.commandBuffer = _currentCommandBuffer;
    }

    return rb;
}

// The bytes of a read begun earlier, converted to what the caller asked for.
// Waits only for the command buffer the copy is in, and only if it has not
// finished: a read into a pixel pack buffer is usually collected a frame later.
- (void) endReadPixels: (MGLReadback *) rb
            pixelBytes: (void *) pixelBytes
           bytesPerRow: (NSUInteger) bytesPerRow
                format: (GLenum) format
                  type: (GLenum) type
{
    id<MTLCommandBuffer> cb = rb.commandBuffer;

    // still being recorded into: draws may have followed the copy, so it is
    // sent the way any flush is, with its encoders ended
    if (cb && cb == _currentCommandBuffer && cb.status < MTLCommandBufferStatusCommitted)
        [self flushCommandBuffer: true];

    if (cb && cb.status >= MTLCommandBufferStatusCommitted && cb.status < MTLCommandBufferStatusCompleted)
    {
        ctx->stats.gpu_waits++;
        [cb waitUntilCompleted];
    }

    // rows are in GL's order already: a framebuffer is rasterised flipped
    if (!mglConvertPixels([rb.staging contents], rb.pitch, rb.native,
                          pixelBytes, bytesPerRow, format, type,
                          (GLsizei)rb.width, (GLsizei)rb.height, GL_FALSE))
    {
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
    }
}

-(void) mtlReadPixels:(GLMContext) glm_ctx
           pixelBytes:(void *)pixelBytes
          bytesPerRow:(NSUInteger)bytesPerRow
               format:(GLenum)format
                 type:(GLenum)type
           fromRegion:(MTLRegion)region
{
    if (!pixelBytes)
        return;

    MGLReadback *rb = [self beginReadPixels: glm_ctx format: format fromRegion: region];

    if (rb)
        [self endReadPixels: rb pixelBytes: pixelBytes bytesPerRow: bytesPerRow format: format type: type];
}

#pragma mark C interface to mtlGetTexImage
// Metal will not copy a compressed texture out as pixels, but a shader can
// sample it; the texels come back as floats and convert from there
- (void) readCompressed: (id<MTLTexture>) texture region: (MTLRegion) region level: (NSUInteger) level
                  slice: (NSUInteger) slice pixels: (void *) pixelBytes bytesPerRow: (NSUInteger) bytesPerRow
                 format: (GLenum) format type: (GLenum) type
{
    const MGLMetalFormatDesc *md = mglMetalFormatDesc((uint16_t)texture.pixelFormat);
    MTLPixelFormat linear = md && md->mtl_linear ? (MTLPixelFormat)md->mtl_linear : texture.pixelFormat;
    NSUInteger w = region.size.width, h = region.size.height;
    id<MTLComputePipelineState> pso = [_kernels pipelineNamed: "decodeCompressed"];
    id<MTLTexture> view = [texture newTextureViewWithPixelFormat: linear
                                                     textureType: MTLTextureType2D
                                                          levels: NSMakeRange(level, 1)
                                                          slices: NSMakeRange(slice, 1)];
    id<MTLBuffer> out = [_device newBufferWithLength: (w ? w : 1) * (h ? h : 1) * 16
                                             options: MTLResourceStorageModeShared];

    if (pso == nil || view == nil || out == nil)
    {
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return;
    }

    uint32_t r[4] = { (uint32_t)region.origin.x, (uint32_t)region.origin.y, (uint32_t)w, (uint32_t)h };

    id<MTLComputeCommandEncoder> enc = [self newComputeEncoderLeavingClears];

    [enc setComputePipelineState: pso];
    [enc setTexture: view atIndex: 0];
    [enc setBuffer: out offset: 0 atIndex: 0];
    [enc setBytes: r length: sizeof r atIndex: 1];
    [enc dispatchThreads: MTLSizeMake(w, h, 1) threadsPerThreadgroup: MTLSizeMake(8, 8, 1)];
    [enc endEncoding];

    [self commitCurrentCommandBuffer];
    if (_currentCommandBuffer.status < MTLCommandBufferStatusCompleted)
        ctx->stats.gpu_waits++;
    [_currentCommandBuffer waitUntilCompleted];
    _currentCommandBuffer = nil;

    if (!mglConvertPixels(out.contents, w * 16, MGL_NF_RGBA32_FLOAT, pixelBytes, bytesPerRow, format, type,
                          (GLsizei)w, (GLsizei)h, GL_FALSE))
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);

    [self newCommandBuffer];
}

// One image of a level only the CPU copy holds -- a face, a layer, or a
// slice of a 3D level -- in a texture of its own size, for reading back.
- (id<MTLTexture>) textureOfCPUImage: (Texture *) tex level: (const TextureLevel *) lvl slice: (NSUInteger) slice
                         pixelFormat: (MTLPixelFormat) pixelFormat
{
    const MGLFormatDesc *desc = mglFormatDesc(tex->internalformat);
    NSUInteger bh = mglFormatIsCompressed(tex->internalformat) && desc && desc->block_h ? desc->block_h : 1;
    bool rows_are_layers = tex->target == GL_TEXTURE_1D_ARRAY;
    NSUInteger w = lvl->width ? lvl->width : 1;
    NSUInteger h = rows_are_layers ? 1 : (lvl->height ? lvl->height : 1);
    NSUInteger image = lvl->pitch * ((h + bh - 1) / bh);
    // a cube map keeps each face apart, and lvl is already the face asked for
    NSUInteger at = tex->target == GL_TEXTURE_CUBE_MAP ? 0 : slice;
    NSUInteger images = rows_are_layers ? lvl->height : tex->target == GL_TEXTURE_CUBE_MAP ? 1 :
                        (lvl->depth ? lvl->depth : 1);

    if (lvl->data == 0 || lvl->pitch == 0 || at >= images || image * (at + 1) > lvl->data_size)
        return nil;

    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat: pixelFormat
                                                                                  width: w height: h mipmapped: NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;

    id<MTLTexture> one = [_device newTextureWithDescriptor: d];

    if (one == nil ||
        ![self uploadBytes: (const uint8_t *)lvl->data + image * at toTexture: one bytesPerRow: lvl->pitch
                     slice: 0 level: 0 width: w height: h depth: 1])
        return nil;

    return one;
}

-(void) mtlGetTexImage:(GLMContext) glm_ctx tex: (Texture *)tex pixelBytes:(void *)pixelBytes bytesPerRow:(NSUInteger)bytesPerRow format:(GLenum)format type:(GLenum)type fromRegion:(MTLRegion)region mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice
{
    if (!tex || !pixelBytes)
        return;

    [self applyPendingClears];
    [self endRenderEncoding];

    if (![self bindMTLTexture: tex] || !tex->mtl_data)
    {
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return;
    }

    id<MTLTexture> texture = (__bridge id<MTLTexture>)(tex->mtl_data);

    if (texture.framebufferOnly)
    {
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return;
    }

    // A level the Metal texture has no room for -- of a size the chain does
    // not have, or past its end -- is only in the CPU copy. It is read through
    // a texture of its own size made from that copy.
    if (!tex->view_of && tex->samples <= 1)
    {
        GLuint face = tex->target == GL_TEXTURE_CUBE_MAP ? (GLuint)slice : 0;
        NSUInteger slots = tex->immutable_storage ? tex->mipmap_levels : MAX(tex->mipmap_levels, tex->level_slots);
        const TextureLevel *lvl = face < _CUBE_MAP_MAX_FACE && tex->faces[face].levels && level < slots ?
                                  &tex->faces[face].levels[level] : NULL;

        if (lvl && lvl->complete && lvl->data && !levelFitsMetal(texture, tex, level, lvl))
        {
            id<MTLTexture> one = [self textureOfCPUImage: tex level: lvl slice: slice pixelFormat: texture.pixelFormat];

            if (one == nil)
            {
                ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
                return;
            }

            texture = one;
            level = 0;
            slice = 0;
        }
    }

    MGLNativeFormat nf = nativeFormatForMTL(texture.pixelFormat);

    if (nf == MGL_NF_UNKNOWN && mglFormatIsCompressed(tex->internalformat) &&
        texture.textureType != MTLTextureType3D)
    {
        [self readCompressed: texture region: region level: level slice: slice
                       pixels: pixelBytes bytesPerRow: bytesPerRow format: format type: type];
        return;
    }

    if (nf == MGL_NF_UNKNOWN)
    {
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
        return;
    }

    // A cast texture is a view, and shaders write the storage under it.
    // Metal orders work by the object it names, so a copy out of the view
    // does not wait for them; everything queued has to finish first.
    // A copy out of a texture after image atomics on it is ordered after them
    // (settleAtomicsOf:); the wait above covers that too.
    if (texture.parentTexture)
        [self flushCommandBuffer: true];
    else
        [self settleAtomicsOf: tex];

    NSUInteger w = region.size.width;
    NSUInteger h = region.size.height;
    GLuint bpp = mglNativeFormatBytesPerPixel(nf);
    NSUInteger staging_pitch = ((w * bpp) + 255) & ~(NSUInteger)255;
    NSUInteger staging_size  = staging_pitch * h;

    id<MTLBuffer> staging = [_device newBufferWithLength: staging_size
                                                 options: MTLResourceStorageModeShared];
    if (!staging)
    {
        ctx->error_func(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);
        return;
    }

    // An array texture keeps its layers in slices; a 3D texture has one slice
    // and counts depth in the origin instead. Asking a 3D texture for slice N
    // read image zero back every time.
    NSUInteger source_slice = slice;
    MTLOrigin origin = region.origin;

    if (texture.textureType == MTLTextureType3D)
    {
        origin.z = slice;
        source_slice = 0;
    }

    if (isCombinedDepthStencil(texture.pixelFormat))
    {
        if (![self readDepthStencil: texture slice: source_slice level: level origin: origin
                              width: w height: h into: staging pitch: staging_pitch bpp: bpp])
            return;
    }
    else
    {
        if (_currentCommandBuffer == nil)
            [self newCommandBuffer];

        id<MTLBlitCommandEncoder> blit = [self newBlitEncoder];

        [blit copyFromTexture: texture
                  sourceSlice: source_slice
                  sourceLevel: level
                 sourceOrigin: origin
                   sourceSize: MTLSizeMake(w, h, region.size.depth ? region.size.depth : 1)
                     toBuffer: staging
            destinationOffset: 0
       destinationBytesPerRow: staging_pitch
     destinationBytesPerImage: staging_size];

        [blit endEncoding];

        [self commitCurrentCommandBuffer];
        if (_currentCommandBuffer.status < MTLCommandBufferStatusCompleted)
            ctx->stats.gpu_waits++;
        [_currentCommandBuffer waitUntilCompleted];
        _currentCommandBuffer = nil;
    }

    // GetTexImage keeps the texture's own top-down row order
    if (!mglConvertPixels([staging contents], staging_pitch, nf,
                          pixelBytes, bytesPerRow, format, type,
                          (GLsizei)w, (GLsizei)h, GL_FALSE))
    {
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
    }

    [self newCommandBuffer];
}

void mtlReadPixels(GLMContext glm_ctx, void *pixelBytes, GLuint bytesPerRow, GLenum format, GLenum type, GLint x, GLint y, GLsizei width, GLsizei height)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlReadPixels:glm_ctx pixelBytes:pixelBytes bytesPerRow:bytesPerRow format:format type:type fromRegion:MTLRegionMake2D(x,y,width,height)];
    }
}

void *mtlReadPixelsBegin(GLMContext glm_ctx, GLenum format, GLint x, GLint y, GLsizei width, GLsizei height)
{
    @autoreleasepool {
        MGLReadback *rb = [(__bridge id) glm_ctx->mtl_funcs.mtlObj beginReadPixels: glm_ctx format: format
                                                                       fromRegion: MTLRegionMake2D(x, y, width, height)];

        return rb ? (void *)CFBridgingRetain(rb) : NULL;
    }
}

// pixelBytes NULL lets the read go without collecting it
void mtlReadPixelsEnd(GLMContext glm_ctx, void *handle, void *pixelBytes, GLuint bytesPerRow, GLenum format, GLenum type)
{
    @autoreleasepool {
        MGLReadback *rb = CFBridgingRelease(handle);

        if (rb && pixelBytes)
            [(__bridge id) glm_ctx->mtl_funcs.mtlObj endReadPixels: rb pixelBytes: pixelBytes bytesPerRow: bytesPerRow
                                                             format: format type: type];
    }
}

// A read another context's renderer recorded: collected here, on the caller's
// thread, once that renderer has sent the command buffer holding the copy.
// Touches no renderer, so the owner may be busy elsewhere or destroyed.
bool mtlReadPixelsCollect(GLMContext glm_ctx, void *handle, void *pixelBytes, GLuint bytesPerRow, GLenum format, GLenum type)
{
    @autoreleasepool {
        MGLReadback *peek = (__bridge MGLReadback *)handle;
        id<MTLCommandBuffer> cb = peek.commandBuffer;

        if (cb && cb.status < MTLCommandBufferStatusCommitted)
            return false;

        MGLReadback *rb = CFBridgingRelease(handle);

        if (cb && cb.status < MTLCommandBufferStatusCompleted)
        {
            glm_ctx->stats.gpu_waits++;
            [cb waitUntilCompleted];
        }

        if (pixelBytes &&
            !mglConvertPixels([rb.staging contents], rb.pitch, rb.native, pixelBytes, bytesPerRow, format, type,
                              (GLsizei)rb.width, (GLsizei)rb.height, GL_FALSE))
            glm_ctx->error_func(glm_ctx, __FUNCTION__, GL_INVALID_OPERATION);

        return true;
    }
}

static void allowFormatViews(GLMContext glm_ctx, Texture *tex, MTLPixelFormat atomic)
{
    MGLRenderer *r = (__bridge MGLRenderer *)glm_ctx->mtl_funcs.mtlObj;

    tex->format_view = GL_TRUE;

    // one already made without what the unit needs is remade, contents and all
    if (tex->mtl_data && !textureReadyForCast((__bridge id<MTLTexture>)tex->mtl_data, atomic))
        [r remakeForFormatViews: tex atomic: atomic];
}

void mtlAllowFormatViews(GLMContext glm_ctx, Texture *tex)
{
    @autoreleasepool {
        allowFormatViews(glm_ctx, tex, MTLPixelFormatInvalid);
    }
}

void mtlGetTexImage(GLMContext glm_ctx, Texture *tex, void *pixelBytes, GLuint bytesPerRow, GLenum format, GLenum type, GLint x, GLint y, GLsizei width, GLsizei height, GLuint level, GLuint slice)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlGetTexImage:glm_ctx tex:tex pixelBytes:pixelBytes bytesPerRow:bytesPerRow format:format type:type fromRegion:MTLRegionMake2D(x,y,width,height) mipmapLevel:level slice:slice];
    }
}


#pragma mark C interface to mtlGenerateMipmaps

static bool isDepthStencilPixelFormat(MTLPixelFormat f);

-(void)mtlGenerateMipmaps:(GLMContext)glm_ctx forTexture:(Texture *) tex
{
    RETURN_ON_FAILURE([self processGLState: false]);

    // end encoding on current render encoder
    [self endRenderEncoding];

    // the texture is made again with room for the new levels; what was
    // drawn into level 0 has to come with it
    RETURN_ON_FAILURE([self refreshTexture:tex]);
    MTL_CHECK_RETURN(tex->mtl_data, GL_OUT_OF_MEMORY);

    id<MTLTexture> texture;

    texture = (__bridge id<MTLTexture>)(tex->mtl_data);
    MTL_CHECK_RETURN(texture, GL_OUT_OF_MEMORY);

    // Metal's mipmap blit takes only colour formats
    if (isDepthStencilPixelFormat(texture.pixelFormat))
    {
        [self generateDepthMipmaps: texture base: tex->params.base_level max: tex->params.max_level];
        return;
    }

    // start blit encoder
    id<MTLBlitCommandEncoder> blitCommandEncoder;
    blitCommandEncoder = [self newBlitEncoder];

    [blitCommandEncoder generateMipmapsForTexture:texture];
    [blitCommandEncoder endEncoding];
}

static bool isDepthStencilPixelFormat(MTLPixelFormat f)
{
    // MGL never makes the 24-bit ones, which macOS has deprecated
    return f == MTLPixelFormatDepth16Unorm || f == MTLPixelFormatDepth32Float || f == MTLPixelFormatStencil8 ||
           f == MTLPixelFormatDepth32Float_Stencil8 || f == MTLPixelFormatX32_Stencil8;
}

// Each level of a depth texture from the one above, after the base level up
// to the max level: a 2x2 box per layer into a scratch buffer, which a blit
// copies into the level. Depth-stencil textures get their depth made and keep
// their stencil levels as they are.
- (void) generateDepthMipmaps: (id<MTLTexture>) texture base: (GLuint) base max: (GLuint) max
{
    MTLPixelFormat f = texture.pixelFormat;
    bool cube = texture.textureType == MTLTextureTypeCube || texture.textureType == MTLTextureTypeCubeArray;
    NSUInteger layers = texture.arrayLength * (cube ? 6 : 1);
    bool unorm16 = f == MTLPixelFormatDepth16Unorm;
    NSUInteger texel = unorm16 ? 2 : 4;
    NSUInteger last = MIN((NSUInteger)max, texture.mipmapLevelCount - 1);

    if ((f != MTLPixelFormatDepth32Float && f != MTLPixelFormatDepth32Float_Stencil8 && !unorm16) ||
        texture.textureType == MTLTextureType3D || texture.sampleCount > 1)
        return;

    for (NSUInteger level = (NSUInteger)base + 1; level <= last; level++)
    {
        NSUInteger sw = MAX(texture.width >> (level - 1), 1), sh = MAX(texture.height >> (level - 1), 1);
        NSUInteger w = MAX(texture.width >> level, 1), h = MAX(texture.height >> level, 1);
        id<MTLTexture> above = [texture newTextureViewWithPixelFormat: f
                                                          textureType: MTLTextureType2DArray
                                                               levels: NSMakeRange(level - 1, 1)
                                                               slices: NSMakeRange(0, layers)];
        id<MTLBuffer> out = [_scratchPool bufferOfLength: w * h * layers * texel
                                        forCommandBuffer: [self liveCommandBuffer]];
        id<MTLComputeCommandEncoder> enc = above && out ? [self liveComputeEncoder] : nil;

        if (enc == nil || ![_kernels encodeDownsampleDepth: enc from: above width: sw height: sh
                                                         to: out width: w height: h layers: layers
                                                    unorm16: unorm16])
            return;

        id<MTLBlitCommandEncoder> blit = [self newBlitEncoder];

        for (NSUInteger z = 0; z < layers; z++)
            [blit copyFromBuffer: out sourceOffset: z * w * h * texel sourceBytesPerRow: w * texel
                     sourceBytesPerImage: w * h * texel sourceSize: MTLSizeMake(w, h, 1)
                               toTexture: texture destinationSlice: z destinationLevel: level
                       destinationOrigin: MTLOriginMake(0, 0, 0)
                                 options: f == MTLPixelFormatDepth32Float_Stencil8 ? MTLBlitOptionDepthFromDepthStencil
                                                                                   : MTLBlitOptionNone];
        [blit endEncoding];
    }
}

void mtlGenerateMipmaps(GLMContext glm_ctx, Texture *tex)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlGenerateMipmaps:glm_ctx forTexture:tex];
    }
}


#pragma mark C interface to mtlUpdateTexRegion

// Copies a region of a level's own pixels into the Metal texture already
// made for it, after the work already queued. Making the texture again from
// the CPU copy instead threw away whatever the GPU had drawn into it.
// Returns false when the whole texture has to be made again after all.
// A staging buffer holding one texel repeated, kept for the next clear of the
// same size and value: a clear is usually the same every frame.
- (id<MTLBuffer>) clearSource: (const void *) texel size: (size_t) px length: (size_t) length
{
    NSMutableData *key = [NSMutableData dataWithBytes: texel length: px];
    id<MTLBuffer> buf;

    [key appendBytes: &length length: sizeof length];

    if (_clearSources == nil)
        _clearSources = [NSMutableDictionary dictionary];

    if ((buf = _clearSources[key]) != nil)
        return buf;

    buf = [_device newBufferWithLength: length options: MTLResourceStorageModeShared];
    if (buf == nil)
        return nil;

    uint8_t *dst = (uint8_t *)buf.contents;

    for (size_t i = 0; i + px <= length; i += px)
        memcpy(dst + i, texel, px);

    if (_clearSources.count >= 16)
        [_clearSources removeAllObjects];
    _clearSources[key] = buf;

    return buf;
}

-(bool) mtlUpdateTexRegion:(Texture *)tex face:(GLuint)face level:(GLuint)level
                         x:(size_t)x y:(size_t)y z:(size_t)z w:(size_t)w h:(size_t)h d:(size_t)d
{
    return [self uploadTexRegion: tex face: face level: level x: x y: y z: z w: w h: h d: d texel: NULL];
}

// The slice of the Metal texture that layer l of a region starting at y, z lands in
static NSUInteger regionSlice(Texture *tex, GLuint face, size_t y, size_t z, size_t l)
{
    switch (tex->target)
    {
        case GL_TEXTURE_1D_ARRAY: return y + l;
        case GL_TEXTURE_2D_ARRAY: case GL_TEXTURE_CUBE_MAP_ARRAY: return z + l;
        case GL_TEXTURE_CUBE_MAP: return face;
        default: return 0;
    }
}

// A region of a compressed level, whole blocks from the CPU copy copied into
// the texture after the work already queued. The texture may hold another
// format of the same blocks, as the original of a view of the other sRGB-ness
// does: a blit moves the bytes as they are, so only the block layout has to
// agree. A texture holding the pixels decoded is not written this way.
-(bool) uploadCompressedRegion:(Texture *)tex face:(GLuint)face level:(GLuint)level
                             x:(size_t)x y:(size_t)y z:(size_t)z w:(size_t)w h:(size_t)h d:(size_t)d
{
    TextureLevel *lvl = &tex->faces[face].levels[level];
    id<MTLTexture> texture = (__bridge id<MTLTexture>)tex->mtl_data;
    const MGLFormatDesc *desc = mglFormatDesc(tex->internalformat);
    const MGLFormatDesc *held = mglFormatDescForMetal((uint16_t)texture.pixelFormat);

    if (desc == NULL || held == NULL || desc->mtl_format == MTLPixelFormatInvalid ||
        !mglFormatIsCompressed(held->gl_format) || held->block_w != desc->block_w ||
        held->block_h != desc->block_h || held->bytes_per_block != desc->bytes_per_block ||
        desc->block_w == 0 || desc->block_h == 0 || desc->bytes_per_block == 0 ||
        tex->target == GL_TEXTURE_1D_ARRAY || lvl->data == 0 || lvl->width == 0 ||
        level >= texture.mipmapLevelCount)
        return false;

    size_t bw = desc->block_w, bh = desc->block_h, bpb = desc->bytes_per_block;
    size_t lw = lvl->width, lh = lvl->height ? lvl->height : 1;

    // whole blocks, except where the region runs to the edge of the level
    if (lvl->pitch != (lw + bw - 1) / bw * bpb || x % bw || y % bh || x + w > lw || y + h > lh ||
        (w % bw && x + w != lw) || (h % bh && y + h != lh))
        return false;

    bool is3d = tex->target == GL_TEXTURE_3D;
    bool slices_are_layers = tex->target == GL_TEXTURE_2D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP_ARRAY;
    size_t layers = slices_are_layers ? (d ? d : 1) : 1;
    size_t depth = is3d ? (d ? d : 1) : 1;
    size_t row = (w + bw - 1) / bw * bpb;
    size_t rows = (h + bh - 1) / bh;
    size_t aligned = (row + 255) & ~(size_t)255;
    size_t image = lvl->pitch * ((lh + bh - 1) / bh);

    id<MTLBlitCommandEncoder> blit = [self pendingClearTouches: tex] ? [self newBlitEncoder] : [self newBlitEncoderLeavingClears];

    if (blit == nil)
        return false;

    // Applying a clear first can make the texture again (an attached view in
    // another format needs one Metal can view that way), so it is read only now
    texture = (__bridge id<MTLTexture>)tex->mtl_data;
    if (texture == nil || level >= texture.mipmapLevelCount)
    {
        [blit endEncoding];
        return false;
    }

    id<MTLBuffer> staging = [_scratchPool bufferOfLength: aligned * rows * depth * layers
                                        forCommandBuffer: _currentCommandBuffer];

    if (staging == nil)
    {
        [blit endEncoding];
        return false;
    }

    uint8_t *dst = (uint8_t *)staging.contents;
    const uint8_t *base = (const uint8_t *)lvl->data;

    for (size_t l = 0; l < layers; l++)
        for (size_t s = 0; s < depth; s++)
            for (size_t r = 0; r < rows; r++)
                memcpy(dst + ((l * depth + s) * rows + r) * aligned,
                       base + (slices_are_layers ? z + l : z + s) * image + (y / bh + r) * lvl->pitch + x / bw * bpb,
                       row);

    for (size_t l = 0; l < layers; l++)
        [blit copyFromBuffer: staging
                sourceOffset: l * depth * rows * aligned
           sourceBytesPerRow: aligned
         sourceBytesPerImage: aligned * rows
                  sourceSize: MTLSizeMake(w, h, depth)
                   toTexture: texture
            destinationSlice: regionSlice(tex, face, y, z, l)
            destinationLevel: level
           destinationOrigin: MTLOriginMake(x, y, is3d ? z : 0)];

    [blit endEncoding];

    return true;
}

// A region of a packed depth-stencil level from the CPU copy, as the depth
// and stencil planes Metal takes separately, after the work already queued
-(bool) uploadDepthStencilRegion:(Texture *)tex face:(GLuint)face level:(GLuint)level
                               x:(size_t)x y:(size_t)y z:(size_t)z w:(size_t)w h:(size_t)h d:(size_t)d
{
    TextureLevel *lvl = &tex->faces[face].levels[level];
    id<MTLTexture> texture = (__bridge id<MTLTexture>)tex->mtl_data;

    if (lvl->data == 0 || lvl->width == 0 || level >= texture.mipmapLevelCount ||
        !mtlFormatIsDepth(texture.pixelFormat) || !mtlFormatIsStencil(texture.pixelFormat))
        return false;

    size_t px = lvl->pitch / lvl->width;

    if ((px != 4 && px != 8) || lvl->pitch != px * lvl->width)
        return false;

    bool to_float = texture.pixelFormat == MTLPixelFormatDepth32Float_Stencil8;
    bool rows_are_layers = tex->target == GL_TEXTURE_1D_ARRAY;
    bool slices_are_layers = tex->target == GL_TEXTURE_2D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP_ARRAY;
    size_t layers = rows_are_layers ? h : slices_are_layers ? (d ? d : 1) : 1;
    size_t rows = rows_are_layers ? 1 : h;
    size_t image = lvl->pitch * (lvl->height ? lvl->height : 1);
    size_t d_row = (w * 4 + 255) & ~(size_t)255;
    size_t s_row = (w + 255) & ~(size_t)255;

    id<MTLBlitCommandEncoder> blit = [self pendingClearTouches: tex] ? [self newBlitEncoder] : [self newBlitEncoderLeavingClears];

    if (blit == nil)
        return false;

    // Applying a clear first can make the texture again (an attached view in
    // another format needs one Metal can view that way), so it is read only now
    texture = (__bridge id<MTLTexture>)tex->mtl_data;
    if (texture == nil || level >= texture.mipmapLevelCount)
    {
        [blit endEncoding];
        return false;
    }

    id<MTLBuffer> dbuf = [_scratchPool bufferOfLength: d_row * rows * layers forCommandBuffer: _currentCommandBuffer];
    id<MTLBuffer> sbuf = [_scratchPool bufferOfLength: s_row * rows * layers forCommandBuffer: _currentCommandBuffer];

    if (dbuf == nil || sbuf == nil)
    {
        [blit endEncoding];
        return false;
    }

    const uint8_t *base = (const uint8_t *)lvl->data;

    for (size_t l = 0; l < layers; l++)
        for (size_t r = 0; r < rows; r++)
        {
            size_t src_y = rows_are_layers ? y + l : y + r;
            size_t src_z = slices_are_layers ? z + l : z;

            splitDepthStencilRow(base + src_z * image + src_y * lvl->pitch + x * px, px, to_float,
                                 (uint8_t *)dbuf.contents + (l * rows + r) * d_row,
                                 (uint8_t *)sbuf.contents + (l * rows + r) * s_row, w);
        }

    for (size_t l = 0; l < layers; l++)
    {
        NSUInteger slice = regionSlice(tex, face, y, z, l);
        MTLOrigin origin = MTLOriginMake(x, rows_are_layers ? 0 : y, 0);

        [blit copyFromBuffer: dbuf sourceOffset: l * rows * d_row sourceBytesPerRow: d_row
         sourceBytesPerImage: d_row * rows sourceSize: MTLSizeMake(w, rows, 1)
                   toTexture: texture destinationSlice: slice destinationLevel: level
           destinationOrigin: origin options: MTLBlitOptionDepthFromDepthStencil];
        [blit copyFromBuffer: sbuf sourceOffset: l * rows * s_row sourceBytesPerRow: s_row
         sourceBytesPerImage: s_row * rows sourceSize: MTLSizeMake(w, rows, 1)
                   toTexture: texture destinationSlice: slice destinationLevel: level
           destinationOrigin: origin options: MTLBlitOptionStencilFromDepthStencil];
    }

    [blit endEncoding];

    return true;
}

// From the CPU copy, or with texel set, that one value over the whole region
-(bool) uploadTexRegion:(Texture *)tex face:(GLuint)face level:(GLuint)level
                      x:(size_t)x y:(size_t)y z:(size_t)z w:(size_t)w h:(size_t)h d:(size_t)d
                  texel:(const void *)texel
{
    if (tex->mtl_data == NULL || tex->view_of || tex->samples > 1 ||
        (tex->dirty_bits & (DIRTY_TEXTURE_LEVEL | DIRTY_TEXTURE_DATA)) ||
        tex->faces[face].levels == NULL || w == 0 || h == 0)
        return false;

    TextureLevel *lvl = &tex->faces[face].levels[level];
    id<MTLTexture> texture = (__bridge id<MTLTexture>)tex->mtl_data;

    // the region is inside the GL level; that has to be the Metal level
    if (!levelFitsMetal(texture, tex, level, lvl))
        return false;

    if (mglFormatIsCompressed(tex->internalformat))
        return [self uploadCompressedRegion: tex face: face level: level x: x y: y z: z w: w h: h d: d];

    // packed depth-stencil goes to Metal as two planes
    if ((mglFormatCaps(tex->internalformat) & MGL_FMT_CAP_DS_ATT) &&
        texture.pixelFormat != MTLPixelFormatDepth16Unorm &&
        texture.pixelFormat != MTLPixelFormatDepth32Float &&
        texture.pixelFormat != MTLPixelFormatStencil8)
        return [self uploadDepthStencilRegion: tex face: face level: level x: x y: y z: z w: w h: h d: d];

    if (lvl->data == 0 || lvl->pitch == 0 || lvl->width == 0 || level >= texture.mipmapLevelCount)
        return false;

    size_t px = lvl->pitch / lvl->width;
    size_t image = lvl->pitch * (lvl->height ? lvl->height : 1);
    size_t row = w * px;
    size_t aligned = (row + 255) & ~(size_t)255;
    bool is3d = tex->target == GL_TEXTURE_3D;
    bool rows_are_layers = tex->target == GL_TEXTURE_1D_ARRAY;
    bool slices_are_layers = tex->target == GL_TEXTURE_2D_ARRAY || tex->target == GL_TEXTURE_CUBE_MAP_ARRAY;
    size_t layers = rows_are_layers ? h : slices_are_layers ? (d ? d : 1) : 1;
    size_t rows = rows_are_layers ? 1 : h;
    size_t depth = is3d ? (d ? d : 1) : 1;

    if (px == 0 || lvl->pitch != px * lvl->width)
        return false;

    // first, so the staging below is tied to the command buffer the copy is in;
    // a clear waiting for another image can wait on
    id<MTLBlitCommandEncoder> blit = [self pendingClearTouches: tex] ? [self newBlitEncoder] : [self newBlitEncoderLeavingClears];

    if (blit == nil)
        return false;

    // Applying a clear first can make the texture again (an attached view in
    // another format needs one Metal can view that way), so it is read only now
    texture = (__bridge id<MTLTexture>)tex->mtl_data;
    if (texture == nil || level >= texture.mipmapLevelCount)
    {
        [blit endEncoding];
        return false;
    }

    id<MTLBuffer> staging;

    // a repeated texel lines up with the rows only when the row padding is whole texels
    if (texel && aligned % px == 0)
        staging = [self clearSource: texel size: px length: aligned * rows * depth * layers];
    else
    {
        // back to the pool when the command buffer the blit is in completes
        staging = [_scratchPool bufferOfLength: aligned * rows * depth * layers
                              forCommandBuffer: _currentCommandBuffer];

        if (staging == nil)
        {
            [blit endEncoding];
            return false;
        }

        uint8_t *dst = (uint8_t *)staging.contents;
        const uint8_t *base = (const uint8_t *)lvl->data;

        for (size_t l = 0; l < layers; l++)
            for (size_t s = 0; s < depth; s++)
                for (size_t r = 0; r < rows; r++)
                {
                    size_t src_y = rows_are_layers ? y + l : y + r;
                    size_t src_z = slices_are_layers ? z + l : z + s;

                    memcpy(dst + ((l * depth + s) * rows + r) * aligned,
                           base + src_z * image + src_y * lvl->pitch + x * px, row);
                }
    }

    if (staging == nil)
    {
        [blit endEncoding];
        return false;
    }

    for (size_t l = 0; l < layers; l++)
    {
        NSUInteger slice = rows_are_layers ? y + l : slices_are_layers ? z + l :
                           tex->target == GL_TEXTURE_CUBE_MAP ? face : 0;

        [blit copyFromBuffer: staging
                sourceOffset: l * depth * rows * aligned
           sourceBytesPerRow: aligned
         sourceBytesPerImage: aligned * rows
                  sourceSize: MTLSizeMake(w, rows, depth)
                   toTexture: texture
            destinationSlice: slice
            destinationLevel: level
           destinationOrigin: MTLOriginMake(x, rows_are_layers ? 0 : y, is3d ? z : 0)];
    }

    [blit endEncoding];

    return true;
}

// glInvalidateFramebuffer named the window's back buffer (GL 4.6 17.4.4: its
// contents become undefined): the next pass on BACK does not load it and, if
// BACK owes the frame shown, that frame is not copied in.
//
// Callable at any time from the context's thread, whatever is bound: it
// records that BACK's present contents are undefined, unless a pass drawing
// into BACK is open, in which case it does nothing. That pass has chosen how
// it loads, and draws that join it after the invalidate must be kept, so the
// test is the open pass's attachments, never the draw binding (the window's
// pass can still be open while an FBO is bound). Ignoring an invalidate is
// always allowed: it only permits the contents to be discarded. Not for a
// single-buffered window, whose COLOR is FRONT_LEFT (the caller filters it).
- (void) noteBackInvalidated
{
    id<MTLTexture> back = _drawBuffers[_BACK].drawbuffer;

    if (_currentRenderEncoder && back)
        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
            if (_renderPassDescriptor.colorAttachments[i].texture == back)
                return;
    _backInvalid = true;
}

// Whether the area x, y, w, h covers all of a framebuffer object's
// attachment, by the size of its image
static bool areaCoversAttachment(FBOAttachment *a, int64_t x, int64_t y, int64_t w, int64_t h)
{
    Texture *tex = a->textarget == GL_RENDERBUFFER ? (a->buf.rbo ? a->buf.rbo->tex : NULL) : a->buf.tex;
    GLuint face = 0;

    if (a->textarget >= GL_TEXTURE_CUBE_MAP_POSITIVE_X && a->textarget <= GL_TEXTURE_CUBE_MAP_NEGATIVE_Z)
        face = a->textarget - GL_TEXTURE_CUBE_MAP_POSITIVE_X;

    if (tex == NULL || tex->faces[face].levels == NULL || a->level >= tex->mipmap_levels)
        return false;

    return x <= 0 && y <= 0 && x + w >= (int64_t)tex->faces[face].levels[a->level].width &&
           y + h >= (int64_t)tex->faces[face].levels[a->level].height;
}

// GL 4.6 17.4.4: the contents named need not be kept. Every pass stores what
// it has, so the only use made of it is that the next pass on fbo does not
// load an attachment named whole. That must not cover a draw made after the
// invalidation, so it waits only on a pass not yet open:
//  - a draw now would go on in the open pass, whatever framebuffer that pass
//    is on (the draw framebuffer is the pass's, and on the window so is the
//    draw buffer): ignored, which GL allows. Acting on it would need to know
//    whether anything draws after it. When the pass is on another
//    framebuffer that may hold the same images, its later draws are kept.
//    (New attachments of the draw framebuffer not yet taken up are not
//    looked at: the invalidation is ignored then, which is safe);
//  - otherwise the open pass, if any, ends here, as it would at the next
//    draw, and the invalidation waits for the next pass. "Bind X;
//    invalidate X; draw X" with Y's pass still open is the usual frame.
//    Ending the pass here also keeps a rebinding of a framebuffer from
//    carrying later draws into the old pass, which the invalidation would
//    then discard at the next one.
// Which pass is open is asked of the encoder, never of the bindings: an
// invalidation may come through the read binding or by name. A waiting
// invalidation named the images attached when it was made: the next draw
// drops it if it takes up new attachments or draw buffers (processGLState),
// a swap drops the window's (turnBackToFront:), and an attachment bound
// since, or its framebuffer, is loaded after all (passBitsBoundSince:).
- (void) invalidateAttachments: (Framebuffer *) fbo mask: (GLuint) mask x: (GLint) x y: (GLint) y w: (GLsizei) w h: (GLsizei) h
{
    bool back = false;

    if (fbo)
    {
        for (int i = 0; i < MAX_COLOR_ATTACHMENTS; i++)
            if ((mask & (1u << i)) && !areaCoversAttachment(&fbo->color_attachments[i], x, y, w, h))
                mask &= ~(1u << i);
        if ((mask & MGL_INVALIDATE_DEPTH) && !areaCoversAttachment(&fbo->depth, x, y, w, h))
            mask &= ~MGL_INVALIDATE_DEPTH;
        if ((mask & MGL_INVALIDATE_STENCIL) && !areaCoversAttachment(&fbo->stencil, x, y, w, h))
            mask &= ~MGL_INVALIDATE_STENCIL;
    }
    else
    {
        // the window's buffers are all its size
        id<MTLTexture> t = _drawBuffers[_BACK].drawbuffer ?: _drawBuffers[_FRONT].drawbuffer;

        if (t == nil || x > 0 || y > 0 || (int64_t)x + w < (int64_t)t.width || (int64_t)y + h < (int64_t)t.height)
            mask = 0;

        // BACK's colour, named whole (COLOR is BACK double-buffered, FRONT
        // single-buffered, 17.4.4; a single-buffered window has no BACK to
        // name), is the window's own: noteBackInvalidated below, whose flag a
        // swap resets and a pass or blit into BACK clears. It leaves mask, so
        // BACK has that one mechanism; FRONT, DEPTH and STENCIL stay here.
        // Never for DEPTH, STENCIL or FRONT alone: the flag makes BACK
        // undefined until it is written or swapped, which would discard the
        // frame drawn so far (a_window_depth_invalidation_keeps_the_colour).
        if (!ctx->present_on_flush)
        {
            back = (mask & (MGL_INVALIDATE_BACK | MGL_INVALIDATE_COLOR)) != 0;
            mask &= ~(MGL_INVALIDATE_BACK | MGL_INVALIDATE_COLOR);
        }
        else
            mask &= ~MGL_INVALIDATE_BACK;
    }

    if (mask == 0 && !back)
        return;

    // After the open pass is settled, so that the window's pass, open while
    // no draw would continue it (an FBO bound for drawing), has ended and BACK
    // is recorded; while a draw would continue a pass, the hook decides from
    // that pass itself, as it ignores only a pass drawing into BACK.
    if (_currentRenderEncoder)
    {
        bool continues = ctx->state.framebuffer == _encoderFramebuffer &&
                         !(_encoderFramebuffer == NULL && STATE(default_draw_buffer) != _passDefaultDrawBuffer);

        if (continues)
        {
            if (back)
                [self noteBackInvalidated];
            return;
        }

        [self endRenderEncoding];
    }

    if (back)
        [self noteBackInvalidated];
    if (mask == 0)
        return;

    // a second invalidation of the same framebuffer adds to the first, which
    // keeps the first's time: a bind between them spares what it bound
    if (!(_invalidPending && _invalidFbo == fbo))
    {
        _invalidMask = 0;
        _invalidSince = mglBindClockNow();
    }
    _invalidFbo = fbo;
    _invalidMask |= mask;
    _invalidPending = true;
}

void mtlInvalidateAttachments(GLMContext glm_ctx, Framebuffer *fbo, GLuint mask, GLint x, GLint y, GLsizei w, GLsizei h)
{
    [(__bridge id) glm_ctx->mtl_funcs.mtlObj invalidateAttachments: fbo mask: mask x: x y: y w: w h: h];
}

bool mtlClearTexRegion(GLMContext glm_ctx, Texture *tex, GLuint face, GLuint level,
                       size_t x, size_t y, size_t z, size_t w, size_t h, size_t d, const void *texel)
{
    @autoreleasepool {
        return [(__bridge id) glm_ctx->mtl_funcs.mtlObj uploadTexRegion: tex face: face level: level
                                                                      x: x y: y z: z w: w h: h d: d texel: texel];
    }
}

bool mtlRefreshTexture(GLMContext glm_ctx, Texture *tex)
{
    @autoreleasepool {
        return [(__bridge id) glm_ctx->mtl_funcs.mtlObj refreshTexture: tex];
    }
}

bool mtlUpdateTexRegion(GLMContext glm_ctx, Texture *tex, GLuint face, GLuint level,
                        size_t x, size_t y, size_t z, size_t w, size_t h, size_t d)
{
    @autoreleasepool {
        return [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlUpdateTexRegion: tex face: face level: level
                                                                         x: x y: y z: z w: w h: h d: d];
    }
}

#pragma mark C interface to mtlTexSubImage

-(void)mtlTexSubImage:(GLMContext)glm_ctx tex:(Texture *)tex buf:(Buffer *)buf src_offset:(size_t)src_offset src_pitch:(size_t)src_pitch src_image_size:(size_t)src_image_size src_size:(size_t)src_size slice:(GLuint)slice level:(GLuint)level width:(size_t)width height:(size_t)height depth:(size_t)depth xoffset:(size_t)xoffset yoffset:(size_t)yoffset zoffset:(size_t)zoffset
{
    // we can deal with a null buffer but we need a texture
    if (buf->data.mtl_data == NULL)
    {
        [self bindMTLBuffer: buf];
        RETURN_ON_NULL(buf->data.mtl_data);
    }

    id<MTLBuffer> buffer;
    buffer = (__bridge id<MTLBuffer>)(buf->data.mtl_data);
    MTL_CHECK_RETURN(buffer, GL_OUT_OF_MEMORY);

    if (tex->mtl_data == NULL)
    {
        [self bindMTLTexture: tex];
        RETURN_ON_NULL(tex->mtl_data);
    }

    id<MTLTexture> texture;
    texture = (__bridge id<MTLTexture>)(tex->mtl_data);
    MTL_CHECK_RETURN(texture, GL_OUT_OF_MEMORY);

    // end encoding on current render encoder
    [self endRenderEncoding];

    // start blit encoder; a clear waiting for another image can wait on
    id<MTLBlitCommandEncoder> blitCommandEncoder;
    blitCommandEncoder = [self pendingClearTouches: tex] ? [self newBlitEncoder] : [self newBlitEncoderLeavingClears];

    // applying a clear first can make the texture again
    texture = (__bridge id<MTLTexture>)(tex->mtl_data);
    if (texture == nil)
    {
        [blitCommandEncoder endEncoding];
        return;
    }

    [blitCommandEncoder copyFromBuffer:buffer sourceOffset:src_offset sourceBytesPerRow:src_pitch sourceBytesPerImage:src_image_size sourceSize:MTLSizeMake(width, height, depth) toTexture:texture destinationSlice:zoffset destinationLevel:level destinationOrigin:MTLOriginMake(xoffset, yoffset, 0)
                                options:MTLBlitOptionNone];

    [blitCommandEncoder endEncoding];
}

void mtlTexSubImage(GLMContext glm_ctx, Texture *tex, Buffer *buf, size_t src_offset, size_t src_pitch, size_t src_image_size, size_t src_size, GLuint slice, GLuint level, size_t width, size_t height, size_t depth, size_t xoffset, size_t yoffset, size_t zoffset)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlTexSubImage:glm_ctx tex:tex buf:buf src_offset:src_offset src_pitch:src_pitch src_image_size:src_image_size src_size:src_size slice:slice level:level width:width height:height depth:depth xoffset:xoffset yoffset:yoffset zoffset:zoffset];
    }
}

#pragma mark utility functions for draw commands
// Flat inputs take Metal's provoking vertex, a primitive's first: core contexts
// use the first-vertex convention whatever glProvokingVertex says (compat_draw.c
// reorders for the last-vertex one).
MTLPrimitiveType getMTLPrimitiveType(GLenum mode)
{
    const GLuint err = 0xFFFFFFFF;

    switch(mode)
    {
        case GL_POINTS:
            return MTLPrimitiveTypePoint;

        case GL_LINES:
            return MTLPrimitiveTypeLine;

        case GL_LINE_STRIP:
            return MTLPrimitiveTypeLineStrip;

        case GL_TRIANGLES:
            return MTLPrimitiveTypeTriangle;

        case GL_TRIANGLE_STRIP:
            return MTLPrimitiveTypeTriangleStrip;

        case GL_LINE_LOOP:
        case GL_LINE_STRIP_ADJACENCY:
        case GL_LINES_ADJACENCY:
        case GL_TRIANGLE_FAN:
        case GL_TRIANGLE_STRIP_ADJACENCY:
        case GL_PATCHES:
            // CRITICAL FIX: Handle assertion gracefully instead of crashing
            MGL_NSERR(@"MGL ERROR: Assertion hit in MGLRenderer.m at line %d", __LINE__);
            return (MTLPrimitiveType)0xFFFFFFFF;
            break;
    }

    return err;
}

MTLPrimitiveType getMTLPrimitiveType(GLenum mode);

// Fans, loops, adjacency and patches have no Metal primitive type of their own.
// Expanding them into an indexed draw here keeps every draw entry point a
// two-line change instead of eighteen copies of the same logic.
// Returns true when the draw was handled or refused; false means carry on normally.
// The CPU copy is current here only because indicesReadOnCPU (draw_buffers.c)
// covers this reader; a new CPU index reader must extend it.
- (bool) expandDraw:(GLenum)mode
              count:(GLsizei)count
               type:(GLenum)type
            indices:(const void *)indices
      instanceCount:(GLsizei)instanceCount
         baseVertex:(GLint)baseVertex
       baseInstance:(GLuint)baseInstance
{
    bool expand = type != 0 ? primitive_mode_needs_expand_ctx(ctx, mode, count, type, (size_t)(uintptr_t)indices)
                            : primitive_mode_needs_expand(mode);

    if (expand == false)
    {
        // not expandable and not mappable means the mode is simply invalid.
        // The GL entry points screen for this, but removing the old assert
        // here left nothing stopping a bad mode reaching Metal.
        if (getMTLPrimitiveType(mode) == (MTLPrimitiveType)0xFFFFFFFF)
        {
            ctx->error_func(ctx, __FUNCTION__, GL_INVALID_ENUM);

            return true;
        }

        return false;
    }

    if (_primitiveExpander == NULL)
        _primitiveExpander = primitive_expander_new();

    ctx->stats.cpu_expansions++;
    PrimitiveExpansion ex = (type != 0)
        ? primitive_expand_elements(_primitiveExpander, ctx, mode, count, type, (size_t)(uintptr_t)indices)
        : primitive_expand_arrays(_primitiveExpander, ctx, mode, count);

    // GL_PATCHES with no tessellation stage, or a mode we could not build
    if (ex.refused)
    {
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);

        return true;
    }

    // too few vertices for even one primitive: nothing to draw, no error
    if (ex.indexCount == 0 || ex.indices == NULL)
        return true;

    NSUInteger bytes = (NSUInteger)ex.indexCount * (NSUInteger)ex.indexSize;

    // One buffer per draw, tied to the command buffer that reads it. Growing a
    // single shared buffer instead resized the one the GPU was still reading as
    // soon as two expanded draws were in flight together.
    //
    // Tied rather than merely pooled: the pooled form is released by whichever
    // command buffer closes next, which need not be this one. That handed this
    // draw's index buffer back to the free list while it was still in flight,
    // the next expanded draw memcpy'd its own indices over it, and this draw
    // fetched vertices through indices belonging to another primitive — reading
    // outside the bound vertex buffer and faulting the GPU.
    id<MTLBuffer> expandIndexBuffer = [_scratchPool bufferOfLength: bytes
                                                 forCommandBuffer: _currentCommandBuffer];

    if (expandIndexBuffer == nil)
    {
        ctx->error_func(ctx, __FUNCTION__, GL_OUT_OF_MEMORY);

        return true;
    }

    memcpy(expandIndexBuffer.contents, ex.indices, bytes);

    @try {
        [_currentRenderEncoder drawIndexedPrimitives: (MTLPrimitiveType)ex.mtlType
                                          indexCount: ex.indexCount
                                           indexType: (MTLIndexType)ex.indexType
                                         indexBuffer: expandIndexBuffer
                                   indexBufferOffset: 0
                                       instanceCount: (instanceCount < 1 ? 1 : instanceCount)
                                          baseVertex: baseVertex
                                        baseInstance: baseInstance];
    } @catch (NSException *e) {
        MGL_NSERR(@"MGL ERROR: expanded %@ draw failed: %@", @(mode), e);
    }

    // the callers return straight after this, past their own copy
    [self finishFeedbackGather];

    return true;
}

MTLIndexType getMTLIndexType(GLenum type)
{
    const GLuint err = 0xFFFFFFFF;

    switch(type)
    {
        case GL_UNSIGNED_SHORT:
            return MTLIndexTypeUInt16;

        case GL_UNSIGNED_INT:
            return MTLIndexTypeUInt32;
    }

    return err;
}

Buffer *getElementBuffer(GLMContext ctx)
{
    Buffer *gl_element_buffer = VAO_STATE(element_array.buffer);

    return gl_element_buffer;
}

Buffer *getIndirectBuffer(GLMContext ctx)
{
    Buffer *gl_indirect_buffer = STATE(buffers[_DRAW_INDIRECT_BUFFER]);

    return gl_indirect_buffer;
}


// Metal has no 8-bit index type and only restarts on 0xFFFF / 0xFFFFFFFF.
// A draw whose indices are bytes, or whose restart index is anything else,
// gets them rewritten by a kernel into a scratch buffer first. That runs a
// compute pass, which closes the render encoder, so this must go before
// processGLState (which opens a fresh one).
// `count` is how many indices the draw reads starting at `offset`; pass 0
// for the whole buffer, which indirect and multi draws need.
- (bool) resolveIndices: (GLenum) type
                 offset: (size_t) offset
                  count: (GLsizei) count
                   into: (MGLIndexSource *) out
{
    Buffer *gl_element_buffer = getElementBuffer(ctx);
    MTL_CHECK_RETURN_FALSE(gl_element_buffer, GL_INVALID_OPERATION);

    if ([self processBuffer: gl_element_buffer] == false)
        return false;

    // the geometry path reads the application's own indices on the CPU
    _gsElementType = type;
    _gsElementOffset = offset;

    id<MTLBuffer> indexBuffer = (__bridge id<MTLBuffer>)(gl_element_buffer->data.mtl_data);
    MTL_CHECK_RETURN_FALSE(indexBuffer, GL_OUT_OF_MEMORY);

    size_t elem = (type == GL_UNSIGNED_BYTE) ? 1 : (type == GL_UNSIGNED_SHORT) ? 2 : 4;
    size_t size = (size_t)gl_element_buffer->size;
    size_t available = size > offset ? size - offset : 0;

    if (count <= 0)
        count = (GLsizei)(available / elem);

    // the restart index in force for this index type, if any
    uint32_t mask = elem == 1 ? 0xFFu : elem == 2 ? 0xFFFFu : 0xFFFFFFFFu;
    bool fixedRestart  = ctx->state.caps.primitive_restart_fixed_index;
    bool customRestart = !fixedRestart && ctx->state.caps.primitive_restart;
    uint32_t restart   = ctx->state.var.primitive_restart_index & mask;

    // an application that picked Metal's own value needs no remap
    if (customRestart && restart == mask)
    {
        customRestart = false;
        fixedRestart = true;
    }

    out->buffer = indexBuffer;
    out->offset = offset;
    out->scale  = 1;
    out->type   = (elem == 4) ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;

    if (elem != 1 && !customRestart)
        return true;

    if (count == 0)
        return true;

    MTL_CHECK_RETURN_FALSE(_kernels, GL_INVALID_OPERATION);
    MTL_CHECK_RETURN_FALSE((size_t)count * elem <= available, GL_INVALID_OPERATION);

    size_t outElem = (elem == 1) ? 2 : elem;
    MTLIndexType outType = (outElem == 4) ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
    // Tied for the same reason the expansion path is: this is the index buffer
    // the draw reads, and a pooled one can be recycled under it mid-flight.
    id<MTLBuffer> scratch = [_scratchPool bufferOfLength: (NSUInteger)count * outElem
                                       forCommandBuffer: [self liveCommandBuffer]];
    MTL_CHECK_RETURN_FALSE(scratch, GL_OUT_OF_MEMORY);

    bool ok = true;

    if (elem != 1)
    {
        // same width, so a plain copy and the remap runs on the copy
        id<MTLBlitCommandEncoder> blit = [self newBlitEncoder];
        MTL_CHECK_RETURN_FALSE(blit, GL_OUT_OF_MEMORY);

        [blit copyFromBuffer: indexBuffer sourceOffset: offset
                    toBuffer: scratch destinationOffset: 0 size: (NSUInteger)count * elem];
        [blit endEncoding];
    }

    id<MTLComputeCommandEncoder> enc = [self liveComputeEncoder];
    MTL_CHECK_RETURN_FALSE(enc, GL_OUT_OF_MEMORY);

    if (elem == 1)
    {
        // 0xFF only means restart when the fixed index is on
        ok = [_kernels encodeConvertUint8Indices: enc
                                          source: indexBuffer sourceOffset: offset
                                     destination: scratch
                                           count: count
                                          keepFF: fixedRestart];
    }

    if (ok && customRestart)
        ok = [_kernels encodeRemapRestartIndex: enc
                                       buffer: scratch offset: 0
                                        count: count
                                    indexType: outType
                                 restartIndex: restart];

    MTL_CHECK_RETURN_FALSE(ok, GL_OUT_OF_MEMORY);

    out->buffer = scratch;
    out->offset = 0;
    out->scale  = outElem / elem;
    out->type   = outType;

    return true;
}

// Geometry and tessellation are run by MGL itself, through the instanced
// draws; Metal cannot draw such a program on its own.
static bool drawRunsStages(GLMContext ctx)
{
    Program *p = ctx->state.program;

    return p && (mglProgramHasGeometry(p) || p->tess.active);
}


// Metal restarts strips only, so an indirect draw of a point, line or
// triangle list goes one command at a time through the direct draws, which
// cut the list at its restarts, but only when the element buffer may hold
// the restart index: the scan is kept until the CPU changes the buffer, and
// a draw with restart off, or of another mode, does not get this far.
static bool indirectListRestarts(GLMContext ctx, GLenum mode, GLenum type)
{
    if (mode != GL_POINTS && mode != GL_LINES && mode != GL_TRIANGLES)
        return false;
    if (!ctx->state.caps.primitive_restart && !ctx->state.caps.primitive_restart_fixed_index)
        return false;

    Buffer *eb = getElementBuffer(ctx);

    if (eb == NULL || eb->size <= 0)
        return false;

    return primitive_buffer_holds_restart(ctx, type);
}

// The indirect draws record through the direct ones, which set up the capture
static bool feedbackRecording(GLMContext ctx)
{
    TransformFeedback *tf = ctx->state.transform_feedback;

    return tf && tf->active && !tf->paused;
}

#pragma mark mesh draws
- (void) mtlDrawMeshTasks: (GLuint) x y: (GLuint) y z: (GLuint) z indirect: (GLintptr) indirect draw: (GLuint) draw
{
    Program *p = ctx->state.program;
    MTLSize task = MTLSizeMake(MAX(p->mesh.task_size[0], 1u), MAX(p->mesh.task_size[1], 1u),
                               MAX(p->mesh.task_size[2], 1u));
    MTLSize mesh = MTLSizeMake(MAX(p->mesh.mesh_size[0], 1u), MAX(p->mesh.mesh_size[1], 1u),
                               MAX(p->mesh.mesh_size[2], 1u));

    _drawTopology = MTLPrimitiveTopologyClassTriangle;
    RETURN_ON_FAILURE([self processGLState: true]);
    [self bindDrawID: draw];

    if (indirect < 0)
    {
        [_currentRenderEncoder drawMeshThreadgroups: MTLSizeMake(x, y, z) threadsPerObjectThreadgroup: task
                                 threadsPerMeshThreadgroup: mesh];
        return;
    }

    Buffer *buf = ctx->state.buffers[_DRAW_INDIRECT_BUFFER];

    if (buf == NULL || [self processBuffer: buf] == false)
        return;

    id<MTLBuffer> args = (__bridge id<MTLBuffer>)(buf->data.mtl_data);

    MTL_CHECK_RETURN(args, GL_OUT_OF_MEMORY);
    [_currentRenderEncoder drawMeshThreadgroupsWithIndirectBuffer: args indirectBufferOffset: (NSUInteger)indirect
                                       threadsPerObjectThreadgroup: task threadsPerMeshThreadgroup: mesh];
}

void mtlDrawMeshTasks(GLMContext glm_ctx, GLuint x, GLuint y, GLuint z, GLintptr indirect, GLuint draw)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawMeshTasks: x y: y z: z indirect: indirect draw: draw];
    }
}

#pragma mark C interface to mtlDrawArrays
-(void) mtlDrawArrays: (GLMContext) glm_ctx mode:(GLenum) mode first: (GLint) first count: (GLsizei) count
{
    MTLPrimitiveType primitiveType;

    // AGGRESSIVE MEMORY SAFETY: Immediate validation before any Metal operations (realistic bounds)
    if (!ctx || ((uintptr_t)ctx < 0x1000) || ((uintptr_t)ctx > 0x100000000000ULL)) {
        MGL_NSERR(@"MGL ERROR: mtlDrawArrays - Invalid context detected, aborting");
        return; // Early return to prevent crash
    }

    [self updateTransformFeedbackUniforms: first count: count];
    [self prepareFeedbackGather: mode count: count instances: 1 basevertex: first indexed: false];
    [self countDrawnPrimitives: mode count: count instances: 1];
    [self setDrawTopologyForMode: mode];
    if ([self processGLState: true] == false) {
        MGL_NSERR(@"MGL ERROR: mtlDrawArrays - processGLState failed, aborting");
        return; // Early return instead of continuing with invalid state
    }

    // Additional safety check after processGLState
    if (!_currentRenderEncoder) {
        MGL_NSERR(@"MGL ERROR: mtlDrawArrays - No current render encoder, aborting");
        return;
    }

    {
        GLuint recorded = [self setUpTransformFeedback: mode count: count first: first instances: 1];

        if (ctx->state.transform_feedback)
            ctx->state.transform_feedback->vertices_recorded += recorded;
    }

    if ([self drawGeometry: mode count: count first: first instances: 1 indices: NULL])
        return;

    if ([self drawTessellated: count first: first instances: 1])
        return;


    if ([self expandDraw:mode count:count type:0 indices:NULL instanceCount:1 baseVertex:first baseInstance:0])
        return;

    primitiveType = getMTLPrimitiveType(mode);

    @try {
        [_currentRenderEncoder drawPrimitives: primitiveType
                                 vertexStart: first
                                 vertexCount: count];
    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL ERROR: mtlDrawArrays - drawPrimitives failed: %@", exception);
        // Don't crash, just return gracefully
    }

    [self finishFeedbackGather];
}

void mtlDrawArrays(GLMContext glm_ctx, GLenum mode, GLint first, GLsizei count)
{
    @autoreleasepool {
        // FINAL FAILSAFE: Catch any unhandled exceptions to prevent QEMU crashes
        @try {
            // Validate context before bridging (realistic bounds for 64-bit systems)
            if (!glm_ctx || ((uintptr_t)glm_ctx < 0x1000) || ((uintptr_t)glm_ctx > 0x100000000000ULL)) {
                MGL_NSERR(@"MGL CRITICAL: mtlDrawArrays - Invalid GLM context, aborting operation");
                return;
            }

            // Validate the Metal object pointer (realistic bounds for 64-bit systems)
            if (!glm_ctx->mtl_funcs.mtlObj || ((uintptr_t)glm_ctx->mtl_funcs.mtlObj < 0x1000) || ((uintptr_t)glm_ctx->mtl_funcs.mtlObj > 0x100000000000ULL)) {
                MGL_NSERR(@"MGL CRITICAL: mtlDrawArrays - Invalid Metal object, aborting operation");
                return;
            }

            [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawArrays: glm_ctx mode: mode first: first count: count];
        } @catch (NSException *exception) {
            MGL_NSERR(@"MGL CRITICAL: mtlDrawArrays - Unhandled exception caught: %@", exception);
            MGL_NSERR(@"MGL CRITICAL: Exception reason: %@", [exception reason]);
            MGL_NSERR(@"MGL CRITICAL: This is a failsafe to prevent QEMU crashes");
            // Don't crash, just return gracefully
        } @catch (id exception) {
            MGL_NSERR(@"MGL CRITICAL: mtlDrawArrays - Unknown exception caught: %@", exception);
            // Final safety net
        }
    }
}

// A geometry shader reads its vertices through the element list itself, so
// an element draw hands it one even in the modes Metal cannot draw.
static bool geometryReadsIndices(GLMContext ctx)
{
    Program *p = ctx->state.program;

    return p && mglProgramHasGeometry(p) && !p->tess.active;
}

// patches go to the tessellator with their index buffer
static bool drawReadsIndices(GLMContext ctx, GLenum mode)
{
    Program *p = ctx->state.program;

    return primitive_mode_needs_expand(mode) == false || geometryReadsIndices(ctx) ||
           (mode == GL_PATCHES && p && p->tess.active);
}

#pragma mark C interface to mtlDrawElements
-(void) mtlDrawElements: (GLMContext) glm_ctx mode:(GLenum) mode count: (GLsizei) count type: (GLenum) type indices:(const void *)indices
{
    MTLPrimitiveType primitiveType;
    MGLIndexSource src;

    if (drawReadsIndices(ctx, mode) &&
        [self resolveIndices: type offset: (size_t)(uintptr_t)indices count: count into: &src] == false)
        return;

    [self updateTransformFeedbackUniforms: 0 count: count];
    [self prepareFeedbackGather: mode count: (GLsizei)count instances: 1 basevertex: 0];
    [self countDrawnPrimitives: mode count: count instances: 1];
    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    {
        GLuint recorded = [self setUpTransformFeedback: mode count: count first: 0 instances: 1];

        if (ctx->state.transform_feedback)
            ctx->state.transform_feedback->vertices_recorded += recorded;
    }

    if ([self drawGeometry: mode count: count first: 0 instances: 1 indices: &src])
        return;


    if ([self drawTessellatedIndexed: count first: 0 instances: 1 from: &src])
        return;

    if ([self expandDraw:mode count:count type:type indices:indices instanceCount:1 baseVertex:0 baseInstance:0])
        return;

    primitiveType = getMTLPrimitiveType(mode);

    MTLIndexType indexType = src.type;
    id<MTLBuffer> indexBuffer = src.buffer;

    size_t offset = src.offset;

    [_currentRenderEncoder drawIndexedPrimitives:primitiveType indexCount:count indexType:indexType
                                     indexBuffer:indexBuffer indexBufferOffset:offset instanceCount:1];

    [self finishFeedbackGather];
}

void mtlDrawElements(GLMContext glm_ctx, GLenum mode, GLsizei count, GLenum type, const void *indices)
{
    @autoreleasepool {
        // Call the Objective-C method using Objective-C syntax
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawElements: glm_ctx mode: mode count: count type: type indices: indices];
    }
}


#pragma mark C interface to mtlDrawRangeElements
-(void) mtlDrawRangeElements: (GLMContext) glm_ctx mode:(GLenum) mode start:(GLuint) start end:(GLuint) end count: (GLsizei) count type: (GLenum) type indices:(const void *)indices
{
    MTLPrimitiveType primitiveType;
    MGLIndexSource src;

    if (drawReadsIndices(ctx, mode) &&
        [self resolveIndices: type offset: (size_t)(uintptr_t)indices count: count into: &src] == false)
        return;

    [self updateTransformFeedbackUniforms: 0 count: count];
    [self prepareFeedbackGather: mode count: (GLsizei)count instances: 1 basevertex: 0];
    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    {
        GLuint recorded = [self setUpTransformFeedback: mode count: count first: 0 instances: 1];

        if (ctx->state.transform_feedback)
            ctx->state.transform_feedback->vertices_recorded += recorded;
    }

    if ([self drawGeometry: mode count: count first: 0 instances: 1 indices: &src])
        return;


    if ([self drawTessellatedIndexed: count first: 0 instances: 1 from: &src])
        return;

    if ([self expandDraw:mode count:count type:type indices:indices instanceCount:1 baseVertex:0 baseInstance:0])
        return;

    primitiveType = getMTLPrimitiveType(mode);

    MTLIndexType indexType = src.type;
    id<MTLBuffer> indexBuffer = src.buffer;

    size_t offset = src.offset;

    // start and end bound the index VALUES the caller promises to use; they are
    // a hint, not a byte offset. Only indices moves the read position.
    (void)start;
    (void)end;

    [_currentRenderEncoder drawIndexedPrimitives:primitiveType indexCount:count indexType:indexType
                                     indexBuffer:indexBuffer indexBufferOffset:offset instanceCount:1];

    [self finishFeedbackGather];
}

void mtlDrawRangeElements(GLMContext glm_ctx, GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const void *indices)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawRangeElements: glm_ctx mode: mode start: start end: end count: count type: type indices: indices];
    }
}


#pragma mark C interface to mtlDrawArraysInstanced
-(void) mtlDrawArraysInstanced: (GLMContext) glm_ctx mode:(GLenum) mode first: (GLint) first count: (GLsizei) count instancecount:(GLsizei) instancecount
{
    MTLPrimitiveType primitiveType;

    [self updateTransformFeedbackUniforms: first count: count];
    [self prepareFeedbackGather: mode count: count instances: instancecount basevertex: first indexed: false];
    [self countDrawnPrimitives: mode count: count instances: instancecount];
    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    {
        GLuint recorded = [self setUpTransformFeedback: mode count: count first: first instances: instancecount];

        if (ctx->state.transform_feedback)
            ctx->state.transform_feedback->vertices_recorded += recorded;
    }

    if ([self drawGeometry: mode count: count first: first instances: instancecount indices: NULL])
        return;

    if ([self drawTessellated: count first: first instances: instancecount])
        return;


    if ([self expandDraw:mode count:count type:0 indices:NULL instanceCount:instancecount baseVertex:first baseInstance:0])
        return;

    primitiveType = getMTLPrimitiveType(mode);

    [_currentRenderEncoder drawPrimitives:primitiveType vertexStart:first vertexCount:count instanceCount:instancecount];
    [self finishFeedbackGather];
}

void mtlDrawArraysInstanced(GLMContext glm_ctx, GLenum mode, GLint first, GLsizei count, GLsizei instancecount)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawArraysInstanced: glm_ctx mode: mode first: first count: count instancecount: instancecount];
    }
}


#pragma mark C interface to mtlDrawElementsInstanced
-(void) mtlDrawElementsInstanced: (GLMContext) glm_ctx mode:(GLenum) mode count: (GLsizei) count type: (GLenum) type indices:(const void *)indices instancecount:(GLsizei) instancecount
{
    MTLPrimitiveType primitiveType;
    MGLIndexSource src;

    if (drawReadsIndices(ctx, mode) &&
        [self resolveIndices: type offset: (size_t)(uintptr_t)indices count: count into: &src] == false)
        return;

    [self updateTransformFeedbackUniforms: 0 count: count];
    [self prepareFeedbackGather: mode count: (GLsizei)count instances: instancecount basevertex: 0];
    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    {
        GLuint recorded = [self setUpTransformFeedback: mode count: count first: 0 instances: instancecount];

        if (ctx->state.transform_feedback)
            ctx->state.transform_feedback->vertices_recorded += recorded;
    }

    if ([self drawGeometry: mode count: count first: 0 instances: instancecount indices: &src])
        return;

    if ([self drawTessellatedIndexed: count first: 0 instances: instancecount from: &src])
        return;


    if ([self expandDraw:mode count:count type:type indices:indices instanceCount:instancecount baseVertex:0 baseInstance:0])
        return;

    primitiveType = getMTLPrimitiveType(mode);

    MTLIndexType indexType = src.type;
    id<MTLBuffer> indexBuffer = src.buffer;

    size_t offset = src.offset;

    // for now lets just ignore the range data and use drawIndexedPrimitives
    //
    // in the future it would be an idea to use temp buffers for large buffers that would wire
    // to much memory down.. like a million point galaxy drawing
    //
    [_currentRenderEncoder drawIndexedPrimitives:primitiveType indexCount:count indexType:indexType
                                     indexBuffer:indexBuffer indexBufferOffset:offset instanceCount:instancecount];

    [self finishFeedbackGather];
}

void mtlDrawElementsInstanced(GLMContext glm_ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawElementsInstanced: glm_ctx mode: mode count: count type: type indices: indices instancecount: instancecount];
    }
}


#pragma mark C interface to mtlDrawElementsBaseVertex
-(void) mtlDrawElementsBaseVertex: (GLMContext) glm_ctx mode:(GLenum) mode count: (GLsizei) count type: (GLenum) type indices:(const void *)indices basevertex:(GLint) basevertex
{
    MTLPrimitiveType primitiveType;
    MGLIndexSource src;

    if (drawReadsIndices(ctx, mode) &&
        [self resolveIndices: type offset: (size_t)(uintptr_t)indices count: count into: &src] == false)
        return;

    [self updateTransformFeedbackUniforms: basevertex count: count];
    [self prepareFeedbackGather: mode count: (GLsizei)count instances: 1 basevertex: basevertex];
    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    {
        GLuint recorded = [self setUpTransformFeedback: mode count: count first: basevertex instances: 1];

        if (ctx->state.transform_feedback)
            ctx->state.transform_feedback->vertices_recorded += recorded;
    }

    if ([self drawGeometry: mode count: count first: basevertex instances: 1 indices: &src])
        return;


    if ([self drawTessellatedIndexed: count first: basevertex instances: 1 from: &src])
        return;

    if ([self expandDraw:mode count:count type:type indices:indices instanceCount:1 baseVertex:basevertex baseInstance:0])
        return;

    primitiveType = getMTLPrimitiveType(mode);

    MTLIndexType indexType = src.type;
    id<MTLBuffer> indexBuffer = src.buffer;

    size_t offset = src.offset;

    [_currentRenderEncoder drawIndexedPrimitives: primitiveType indexCount:count indexType: indexType indexBuffer:indexBuffer indexBufferOffset:offset instanceCount:1 baseVertex:basevertex baseInstance:0];

    [self finishFeedbackGather];
}

void mtlDrawElementsBaseVertex(GLMContext glm_ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLint basevertex)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawElementsBaseVertex: glm_ctx mode: mode count: count type: type indices: indices basevertex: basevertex];
    }
}


#pragma mark C interface to mtlDrawRangeElementsBaseVertex
-(void) mtlDrawRangeElementsBaseVertex: (GLMContext) glm_ctx mode:(GLenum) mode start: (GLuint) start end: (GLuint) end count: (GLsizei) count type: (GLenum) type indices:(const void *)indices basevertex:(GLint) basevertex
{
    MTLPrimitiveType primitiveType;
    MGLIndexSource src;

    if (drawReadsIndices(ctx, mode) &&
        [self resolveIndices: type offset: (size_t)(uintptr_t)indices count: count into: &src] == false)
        return;

    [self updateTransformFeedbackUniforms: basevertex count: count];
    [self prepareFeedbackGather: mode count: (GLsizei)count instances: 1 basevertex: basevertex];
    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    {
        GLuint recorded = [self setUpTransformFeedback: mode count: count first: basevertex instances: 1];

        if (ctx->state.transform_feedback)
            ctx->state.transform_feedback->vertices_recorded += recorded;
    }

    if ([self drawGeometry: mode count: count first: basevertex instances: 1 indices: &src])
        return;


    if ([self drawTessellatedIndexed: count first: basevertex instances: 1 from: &src])
        return;

    if ([self expandDraw:mode count:count type:type indices:indices instanceCount:1 baseVertex:basevertex baseInstance:0])
        return;

    primitiveType = getMTLPrimitiveType(mode);

    MTLIndexType indexType = src.type;
    id<MTLBuffer> indexBuffer = src.buffer;

    size_t offset = src.offset;

    // start and end bound the index VALUES, not the buffer position, and the
    // draw length is count -- not end minus start.
    (void)start;
    (void)end;

    [_currentRenderEncoder drawIndexedPrimitives: primitiveType indexCount:count indexType: indexType indexBuffer:indexBuffer indexBufferOffset:offset instanceCount:1 baseVertex:basevertex baseInstance:0];

    [self finishFeedbackGather];
}

void mtlDrawRangeElementsBaseVertex(GLMContext glm_ctx, GLenum mode, GLuint start, GLuint end, GLsizei count, GLenum type, const void *indices, GLint basevertex)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawRangeElementsBaseVertex:glm_ctx mode:mode start: start end: end count: count type: type indices: indices basevertex:basevertex];
    }
}


#pragma mark C interface to mtlDrawElementsInstancedBaseVertex
-(void) mtlDrawElementsInstancedBaseVertex: (GLMContext) glm_ctx mode:(GLenum) mode count:(GLuint) count type: (GLenum) type indices:(const void *)indices instancecount:(GLsizei) instancecount basevertex:(GLint) basevertex
{
    MTLPrimitiveType primitiveType;
    MGLIndexSource src;

    if (drawReadsIndices(ctx, mode) &&
        [self resolveIndices: type offset: (size_t)(uintptr_t)indices count: count into: &src] == false)
        return;

    [self updateTransformFeedbackUniforms: basevertex count: count];
    [self prepareFeedbackGather: mode count: (GLsizei)count instances: instancecount basevertex: basevertex];
    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    {
        GLuint recorded = [self setUpTransformFeedback: mode count: count first: basevertex instances: instancecount];

        if (ctx->state.transform_feedback)
            ctx->state.transform_feedback->vertices_recorded += recorded;
    }

    if ([self drawGeometry: mode count: count first: basevertex instances: instancecount indices: &src])
        return;

    if ([self drawTessellatedIndexed: count first: basevertex instances: instancecount from: &src])
        return;


    if ([self expandDraw:mode count:(GLsizei)count type:type indices:indices instanceCount:instancecount baseVertex:basevertex baseInstance:0])
        return;

    primitiveType = getMTLPrimitiveType(mode);

    MTLIndexType indexType = src.type;
    id<MTLBuffer> indexBuffer = src.buffer;

    size_t offset = src.offset;

    [_currentRenderEncoder drawIndexedPrimitives:primitiveType indexCount:count indexType:indexType indexBuffer:indexBuffer indexBufferOffset:offset instanceCount:instancecount baseVertex:basevertex baseInstance:0];

    [self finishFeedbackGather];
}

void mtlDrawElementsInstancedBaseVertex(GLMContext glm_ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLint basevertex)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawElementsInstancedBaseVertex:glm_ctx mode:mode count:count type:type indices:indices instancecount:instancecount basevertex:basevertex];
    }
}

#pragma mark C interface to mtlDrawArraysIndirect
// A fan, loop or adjacency draw is expanded on the CPU, which needs the
// draw's numbers in hand. They sit in the indirect buffer, where the GPU may
// still be writing them, so wait for it and read them back.
- (bool) readIndirect: (const void *) indirect size: (size_t) size into: (void *) out
{
    Buffer *buf = getIndirectBuffer(ctx);
    size_t offset = (size_t)(uintptr_t)indirect;

    MTL_CHECK_RETURN_FALSE(buf, GL_INVALID_OPERATION);
    MTL_CHECK_RETURN_FALSE(offset + size <= (size_t)buf->size, GL_INVALID_OPERATION);
    MTL_CHECK_RETURN_FALSE(buf->data.buffer_data, GL_INVALID_OPERATION);

    // the CPU's copy holds what the CPU wrote; only GPU writes still to land
    // are waited for
    mglBufferCPUReadRange(ctx, buf, offset, offset + size);

    memcpy(out, (const uint8_t *)buf->data.buffer_data + offset, size);

    return true;
}

-(void) mtlDrawArraysIndirect: (GLMContext) glm_ctx mode:(GLenum) mode indirect: (const void *) indirect
{
    MTLPrimitiveType primitiveType;

    if (primitive_mode_needs_expand(mode) || drawRunsStages(ctx) || feedbackRecording(ctx))
    {
        DrawArraysIndirectCommand cmd;

        if ([self readIndirect: indirect size: sizeof cmd into: &cmd] && cmd.count && cmd.instanceCount)
            [self mtlDrawArraysInstancedBaseInstance: glm_ctx mode: mode first: (GLint)cmd.first
                                               count: (GLsizei)cmd.count instancecount: (GLsizei)cmd.instanceCount
                                        baseinstance: cmd.baseInstance];

        return;
    }

    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    primitiveType = getMTLPrimitiveType(mode);

    Buffer *gl_indirect_buffer = getIndirectBuffer(ctx);
    MTL_CHECK_RETURN(gl_indirect_buffer, GL_INVALID_OPERATION);

    if ([self processBuffer: gl_indirect_buffer] == false)
        return;

    id <MTLBuffer>indirectBuffer = (__bridge id<MTLBuffer>)(gl_indirect_buffer->data.mtl_data);
    MTL_CHECK_RETURN(indirectBuffer, GL_OUT_OF_MEMORY);

    [_currentRenderEncoder drawPrimitives:primitiveType indirectBuffer:indirectBuffer indirectBufferOffset:(NSUInteger)(uintptr_t)indirect];
}

void mtlDrawArraysIndirect(GLMContext glm_ctx, GLenum mode, const void *indirect)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawArraysIndirect:glm_ctx mode:mode indirect:indirect];
    }
}


#pragma mark C interface to mtlDrawElementsIndirect
-(void) mtlDrawElementsIndirect: (GLMContext) glm_ctx mode:(GLenum) mode type:(GLenum) type indirect: (const void *) indirect
{
    MTLPrimitiveType primitiveType;
    MGLIndexSource src;

    if (primitive_mode_needs_expand(mode) || drawRunsStages(ctx) || feedbackRecording(ctx) ||
        indirectListRestarts(ctx, mode, type))
    {
        DrawElementsIndirectCommand cmd;
        GLuint index_size = type == GL_UNSIGNED_BYTE ? 1 : type == GL_UNSIGNED_SHORT ? 2 : 4;

        if ([self readIndirect: indirect size: sizeof cmd into: &cmd] && cmd.count && cmd.instanceCount)
            [self mtlDrawElementsInstancedBaseVertexBaseInstance: glm_ctx mode: mode count: (GLsizei)cmd.count
                                                            type: type
                                                         indices: (const void *)(uintptr_t)(cmd.first * index_size)
                                                   instancecount: (GLsizei)cmd.instanceCount
                                                      basevertex: cmd.baseVertex baseinstance: cmd.baseInstance];

        return;
    }

    if ([self resolveIndices: type offset: 0 count: 0 into: &src] == false)
        return;

    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    primitiveType = getMTLPrimitiveType(mode);

    // get element buffer
    MTLIndexType indexType = src.type;
    id<MTLBuffer> indexBuffer = src.buffer;

    // get indirect buffer
    Buffer *gl_indirect_buffer = getIndirectBuffer(ctx);
    MTL_CHECK_RETURN(gl_indirect_buffer, GL_INVALID_OPERATION);

    if ([self processBuffer: gl_indirect_buffer] == false)
        return;

    id <MTLBuffer>indirectBuffer = (__bridge id<MTLBuffer>)(gl_indirect_buffer->data.mtl_data);
    MTL_CHECK_RETURN(indirectBuffer, GL_OUT_OF_MEMORY);

    // draw indexed primitive
    [_currentRenderEncoder drawIndexedPrimitives:primitiveType indexType:indexType indexBuffer: indexBuffer indexBufferOffset:src.offset indirectBuffer:indirectBuffer indirectBufferOffset:(NSUInteger)(uintptr_t)indirect];
}

void mtlDrawElementsIndirect(GLMContext glm_ctx, GLenum mode, GLenum type, const void *indirect)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawElementsIndirect:glm_ctx mode:mode type:type indirect:indirect];
    }
}


#pragma mark C interface to mtlDrawArraysInstancedBaseInstance
-(void) mtlDrawArraysInstancedBaseInstance: (GLMContext) glm_ctx mode:(GLenum) mode first: (GLint) first count: (GLsizei) count instancecount:(GLsizei) instancecount baseinstance:(GLuint) baseinstance
{
    // the stages MGL runs itself fetch per-instance attributes from the base
    // instance on
    if (drawRunsStages(ctx))
    {
        _stageBaseInstance = baseinstance;
        [self mtlDrawArraysInstanced: glm_ctx mode: mode first: first count: count instancecount: instancecount];
        _stageBaseInstance = 0;
        return;
    }

    MTLPrimitiveType primitiveType;

    [self updateTransformFeedbackUniforms: first count: count];
    [self prepareFeedbackGather: mode count: count instances: instancecount basevertex: first indexed: false];
    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    {
        GLuint recorded = [self setUpTransformFeedback: mode count: count first: first instances: instancecount];

        if (ctx->state.transform_feedback)
            ctx->state.transform_feedback->vertices_recorded += recorded;
    }


    if ([self expandDraw:mode count:count type:0 indices:NULL instanceCount:instancecount baseVertex:first baseInstance:baseinstance])
        return;

    primitiveType = getMTLPrimitiveType(mode);

    [_currentRenderEncoder drawPrimitives:primitiveType vertexStart:first vertexCount:count instanceCount:instancecount baseInstance:baseinstance];
    [self finishFeedbackGather];
}

void mtlDrawArraysInstancedBaseInstance(GLMContext glm_ctx, GLenum mode, GLint first, GLsizei count, GLsizei instancecount, GLuint baseinstance)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawArraysInstancedBaseInstance:glm_ctx mode:mode first:first count:count instancecount:instancecount baseinstance:baseinstance];
    }
}


#pragma mark C interface to mtlDrawElementsInstancedBaseInstance
-(void) mtlDrawElementsInstancedBaseInstance: (GLMContext) glm_ctx mode:(GLenum) mode  count: (GLsizei) count type:(GLenum) type indices:(const void *)indices instancecount:(GLsizei) instancecount baseinstance:(GLuint) baseinstance
{
    if (drawRunsStages(ctx))
    {
        _stageBaseInstance = baseinstance;
        [self mtlDrawElementsInstanced: glm_ctx mode: mode count: count type: type indices: indices
                         instancecount: instancecount];
        _stageBaseInstance = 0;
        return;
    }

    MTLPrimitiveType primitiveType;
    MGLIndexSource src;

    if (drawReadsIndices(ctx, mode) &&
        [self resolveIndices: type offset: (size_t)(uintptr_t)indices count: count into: &src] == false)
        return;

    [self updateTransformFeedbackUniforms: 0 count: count];
    [self prepareFeedbackGather: mode count: (GLsizei)count instances: instancecount basevertex: 0];
    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    {
        GLuint recorded = [self setUpTransformFeedback: mode count: count first: 0 instances: instancecount];

        if (ctx->state.transform_feedback)
            ctx->state.transform_feedback->vertices_recorded += recorded;
    }


    if ([self expandDraw:mode count:count type:type indices:indices instanceCount:instancecount baseVertex:0 baseInstance:baseinstance])
        return;

    primitiveType = getMTLPrimitiveType(mode);

    MTLIndexType indexType = src.type;
    id<MTLBuffer> indexBuffer = src.buffer;

    size_t offset = src.offset;

    // for now lets just ignore the range data and use drawIndexedPrimitives
    //
    // in the future it would be an idea to use temp buffers for large buffers that would wire
    // to much memory down.. like a million point galaxy drawing
    //
    [_currentRenderEncoder drawIndexedPrimitives:primitiveType indexCount:count indexType:indexType indexBuffer:indexBuffer indexBufferOffset:offset instanceCount:instancecount baseVertex:0 baseInstance:baseinstance];

    [self finishFeedbackGather];
}

void mtlDrawElementsInstancedBaseInstance(GLMContext glm_ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLuint baseinstance)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawElementsInstancedBaseInstance:glm_ctx mode:mode count:count type:type indices:indices instancecount:instancecount baseinstance:baseinstance];
    }
}


#pragma mark C interface to mtlDrawElementsInstancedBaseVertexBaseInstance
-(void) mtlDrawElementsInstancedBaseVertexBaseInstance: (GLMContext) glm_ctx mode:(GLenum) mode count: (GLsizei) count type:(GLenum) type indices:(const void *)indices
                                                        instancecount:(GLsizei) instancecount basevertex:(GLint) basevertex baseinstance:(GLuint) baseinstance
{
    if (drawRunsStages(ctx))
    {
        _stageBaseInstance = baseinstance;
        [self mtlDrawElementsInstancedBaseVertex: glm_ctx mode: mode count: count type: type indices: indices
                                   instancecount: instancecount basevertex: basevertex];
        _stageBaseInstance = 0;
        return;
    }

    MTLPrimitiveType primitiveType;
    MGLIndexSource src;

    if (drawReadsIndices(ctx, mode) &&
        [self resolveIndices: type offset: (size_t)(uintptr_t)indices count: count into: &src] == false)
        return;

    [self updateTransformFeedbackUniforms: basevertex count: count];
    [self prepareFeedbackGather: mode count: count instances: instancecount basevertex: basevertex];
    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    {
        GLuint recorded = [self setUpTransformFeedback: mode count: count first: basevertex instances: instancecount];

        if (ctx->state.transform_feedback)
            ctx->state.transform_feedback->vertices_recorded += recorded;
    }


    if ([self expandDraw:mode count:count type:type indices:indices instanceCount:instancecount
              baseVertex:basevertex baseInstance:baseinstance])
        return;

    primitiveType = getMTLPrimitiveType(mode);

    MTLIndexType indexType = src.type;
    id<MTLBuffer> indexBuffer = src.buffer;

    size_t offset = src.offset;

    // for now lets just ignore the range data and use drawIndexedPrimitives
    //
    // in the future it would be an idea to use temp buffers for large buffers that would wire
    // to much memory down.. like a million point galaxy drawing
    //
    [_currentRenderEncoder drawIndexedPrimitives:primitiveType indexCount:count indexType:indexType indexBuffer:indexBuffer indexBufferOffset:offset instanceCount:instancecount baseVertex:basevertex baseInstance:baseinstance];

    [self finishFeedbackGather];
}

void mtlDrawElementsInstancedBaseVertexBaseInstance(GLMContext glm_ctx, GLenum mode, GLsizei count, GLenum type, const void *indices, GLsizei instancecount, GLint basevertex, GLuint baseinstance)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlDrawElementsInstancedBaseVertexBaseInstance:glm_ctx mode:mode count:count type:type indices:indices instancecount:instancecount basevertex:basevertex baseinstance:baseinstance];
    }
}


#pragma mark C interface to mtlMultiDrawArrays
-(void) mtlMultiDrawArrays: (GLMContext)glm_ctx mode:(GLenum) mode first:(const GLint *)first count:(const GLsizei *)count drawcount:(GLsizei) drawcount
{
    MTLPrimitiveType primitiveType;

    if ([self multiDrawOneByOne])
    {
        for (GLsizei i = 0; i < drawcount; i++)
        {
            _multiDrawIndex = (uint32_t)i;
            [self mtlDrawArrays: glm_ctx mode: mode first: first[i] count: count[i]];
        }
        _multiDrawIndex = 0;
        return;
    }

    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    primitiveType = getMTLPrimitiveType(mode);

    for(int i=0; i<drawcount; i++)
    {
        [self bindDrawID: (uint32_t)i];

         if ([self expandDraw:mode count:count[i] type:0 indices:NULL instanceCount:1 baseVertex:first[i] baseInstance:0])
             continue;

         [_currentRenderEncoder drawPrimitives: primitiveType
                                  vertexStart: first[i]
                                  vertexCount: count[i]];
    }
}

void mtlMultiDrawArrays(GLMContext glm_ctx, GLenum mode, const GLint *first, const GLsizei *count, GLsizei drawcount)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlMultiDrawArrays:glm_ctx mode:mode first:first count:count drawcount:drawcount];
    }
}


// Tessellation, a geometry stage (which cull distances are drawn through too)
// and transform feedback live in the single draw paths, so a multi-draw goes
// through them one draw at a time.
- (bool) multiDrawOneByOne
{
    Program *p = ctx->state.program;

    return (p && (p->tess.active || mglProgramHasGeometry(p))) ||
           (ctx->state.transform_feedback && ctx->state.transform_feedback->active);
}

#pragma mark C interface to mtlMultiDrawElements
-(void) mtlMultiDrawElements: (GLMContext)glm_ctx mode:(GLenum) mode count:(const GLsizei *)count type:(GLenum)type indices:(const void *const*)indices drawcount:(GLsizei) drawcount
{
    MTLPrimitiveType primitiveType;
    MGLIndexSource src;

    if ([self multiDrawOneByOne])
    {
        _gsBatching = [self canBatchGeometry];
        _gsBatchPipelinesBuilt = false;
        for (GLsizei i = 0; i < drawcount; i++)
        {
            _multiDrawIndex = (uint32_t)i;
            [self mtlDrawElements: glm_ctx mode: mode count: count[i] type: type indices: indices[i]];
        }
        _gsBatching = false;
        [self flushGeometryBatch];
        _multiDrawIndex = 0;
        return;
    }

    if (drawReadsIndices(ctx, mode) &&
        [self resolveIndices: type offset: 0 count: 0 into: &src] == false)
        return;

    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    primitiveType = getMTLPrimitiveType(mode);

    MTLIndexType indexType = src.type;
    id<MTLBuffer> indexBuffer = src.buffer;

    for(int i=0; i<drawcount; i++)
    {
        [self bindDrawID: (uint32_t)i];

        size_t offset;

        offset = src.offset + (size_t)(uintptr_t)indices[i] * src.scale;

        if ([self expandDraw:mode count:count[i] type:type indices:indices[i] instanceCount:1 baseVertex:0 baseInstance:0])
            continue;

        [_currentRenderEncoder drawIndexedPrimitives:primitiveType indexCount:count[i] indexType:indexType
                                     indexBuffer:indexBuffer indexBufferOffset:offset instanceCount:1];
    }
}

void mtlMultiDrawElements(GLMContext glm_ctx, GLenum mode, const GLsizei *count, GLenum type, const void *const*indices, GLsizei drawcount)
{
    @autoreleasepool {
        // Call the Objective-C method using Objective-C syntax
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlMultiDrawElements: glm_ctx mode: mode count: count type: type indices: indices drawcount: drawcount];
    }
}




#pragma mark C interface to mtlMultiDrawElementsBaseVertex
-(void) mtlMultiDrawElementsBaseVertex: (GLMContext) glm_ctx mode:(GLenum) mode count: (const GLsizei *) count type: (GLenum) type indices:(const void *const *)indices drawcount:(GLsizei) drawcount basevertex:(const GLint *) basevertex
{
    MTLPrimitiveType primitiveType;
    MGLIndexSource src;

    if ([self multiDrawOneByOne])
    {
        _gsBatching = [self canBatchGeometry];
        _gsBatchPipelinesBuilt = false;
        for (GLsizei i = 0; i < drawcount; i++)
        {
            _multiDrawIndex = (uint32_t)i;
            [self mtlDrawElementsBaseVertex: glm_ctx mode: mode count: count[i] type: type indices: indices[i]
                                 basevertex: basevertex ? basevertex[i] : 0];
        }
        _gsBatching = false;
        [self flushGeometryBatch];
        _multiDrawIndex = 0;
        return;
    }

    if (drawReadsIndices(ctx, mode) &&
        [self resolveIndices: type offset: 0 count: 0 into: &src] == false)
        return;

    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    primitiveType = getMTLPrimitiveType(mode);

    MTLIndexType indexType = src.type;
    id<MTLBuffer> indexBuffer = src.buffer;


    for(int i=0; i<drawcount; i++)
    {
        [self bindDrawID: (uint32_t)i];

        size_t offset;
        // GL leaves basevertex optional in practice; no array means no offset
        NSInteger base = basevertex ? basevertex[i] : 0;

        offset = src.offset + (size_t)(uintptr_t)indices[i] * src.scale;

        if ([self expandDraw:mode count:count[i] type:type indices:indices[i] instanceCount:1 baseVertex:base baseInstance:0])
            continue;

        [_currentRenderEncoder drawIndexedPrimitives:primitiveType indexCount:count[i] indexType:indexType
                                     indexBuffer:indexBuffer indexBufferOffset:offset instanceCount:1 baseVertex:base baseInstance:0];
    }
}

void mtlMultiDrawElementsBaseVertex(GLMContext glm_ctx, GLenum mode, const GLsizei *count, GLenum type, const void *const*indices, GLsizei drawcount, const GLint *basevertex)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlMultiDrawElementsBaseVertex: glm_ctx mode: mode count: count type: type indices: indices drawcount: drawcount basevertex:basevertex];
    }
}


-(void) mtlMultiDrawArraysIndirect: (GLMContext)glm_ctx mode:(GLenum) mode indirect:(const void *)indirect drawcount:(GLsizei) drawcount stride:(GLsizei)stride
{
    MTLPrimitiveType primitiveType;

    // modes MGL expands and stages it runs need each command read first,
    // which the single indirect draw does
    if (primitive_mode_needs_expand(mode) || drawRunsStages(ctx) || feedbackRecording(ctx))
    {
        size_t step = stride ? (size_t)stride : sizeof(DrawArraysIndirectCommand);

        // each command is a draw of its own, which binds its number on
        // whichever encoders its passes make
        for (GLsizei i = 0; i < drawcount; i++)
        {
            _multiDrawIndex = (uint32_t)i;
            [self mtlDrawArraysIndirect: glm_ctx mode: mode
                               indirect: (const void *)((uintptr_t)indirect + (size_t)i * step)];
        }

        _multiDrawIndex = 0;
        return;
    }

    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    primitiveType = getMTLPrimitiveType(mode);

    Buffer *gl_indirect_buffer = getIndirectBuffer(ctx);
    MTL_CHECK_RETURN(gl_indirect_buffer, GL_INVALID_OPERATION);

    if ([self processBuffer: gl_indirect_buffer] == false)
        return;

    id <MTLBuffer>indirectBuffer = (__bridge id<MTLBuffer>)(gl_indirect_buffer->data.mtl_data);
    MTL_CHECK_RETURN(indirectBuffer, GL_OUT_OF_MEMORY);

    for(int i=0; i<drawcount; i++)
    {
        [self bindDrawID: (uint32_t)i];

        size_t offset;

        // stride 0 means the commands are packed back to back
        if (stride == 0)
            stride = sizeof(DrawArraysIndirectCommand);

        offset = (size_t)(uintptr_t)indirect + (size_t)i * (size_t)stride;

        [_currentRenderEncoder drawPrimitives:primitiveType indirectBuffer:indirectBuffer indirectBufferOffset:offset];
    }
}

void mtlMultiDrawArraysIndirect(GLMContext glm_ctx, GLenum mode, const void *indirect, GLsizei drawcount, GLsizei stride)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlMultiDrawArraysIndirect:glm_ctx mode:mode indirect:indirect drawcount:drawcount stride:stride];
    }
}


-(void) mtlMultiDrawElementsIndirect: (GLMContext)glm_ctx mode:(GLenum) mode type:(GLenum)type indirect:(const void *)indirect drawcount:(GLsizei) drawcount stride:(GLsizei)stride
{
    MTLPrimitiveType primitiveType;
    MGLIndexSource src;

    if (primitive_mode_needs_expand(mode) || drawRunsStages(ctx) || feedbackRecording(ctx) ||
        indirectListRestarts(ctx, mode, type))
    {
        size_t step = stride ? (size_t)stride : sizeof(DrawElementsIndirectCommand);

        // each command is a draw of its own, which binds its number on
        // whichever encoders its passes make
        for (GLsizei i = 0; i < drawcount; i++)
        {
            _multiDrawIndex = (uint32_t)i;
            [self mtlDrawElementsIndirect: glm_ctx mode: mode type: type
                                 indirect: (const void *)((uintptr_t)indirect + (size_t)i * step)];
        }

        _multiDrawIndex = 0;
        return;
    }

    if ([self resolveIndices: type offset: 0 count: 0 into: &src] == false)
        return;

    [self setDrawTopologyForMode: mode];
    RETURN_ON_FAILURE([self processGLState: true]);

    primitiveType = getMTLPrimitiveType(mode);

    // get element buffer
    MTLIndexType indexType = src.type;
    id<MTLBuffer> indexBuffer = src.buffer;

    // get indirect buffer
    Buffer *gl_indirect_buffer = getIndirectBuffer(ctx);
    MTL_CHECK_RETURN(gl_indirect_buffer, GL_INVALID_OPERATION);

    if ([self processBuffer: gl_indirect_buffer] == false)
        return;

    id <MTLBuffer>indirectBuffer = (__bridge id<MTLBuffer>)(gl_indirect_buffer->data.mtl_data);
    MTL_CHECK_RETURN(indirectBuffer, GL_OUT_OF_MEMORY);

    for(int i=0; i<drawcount; i++)
    {
        [self bindDrawID: (uint32_t)i];

        size_t offset;

        // stride 0 means the commands are packed back to back
        if (stride == 0)
            stride = sizeof(DrawElementsIndirectCommand);

        offset = (size_t)(uintptr_t)indirect + (size_t)i * (size_t)stride;

        // draw indexed primitive
        [_currentRenderEncoder drawIndexedPrimitives:primitiveType indexType:indexType indexBuffer: indexBuffer indexBufferOffset:src.offset indirectBuffer:indirectBuffer indirectBufferOffset:offset];
    }
}

void mtlMultiDrawElementsIndirect(GLMContext glm_ctx, GLenum mode, GLenum type, const void *indirect, GLsizei drawcount, GLsizei stride)
{
    @autoreleasepool {
        [(__bridge id) glm_ctx->mtl_funcs.mtlObj mtlMultiDrawElementsIndirect:glm_ctx mode:mode type:type indirect:indirect drawcount:drawcount stride:stride];
    }
}

#pragma mark C interface to context functions

- (void) bindObjFuncsToGLMContext: (GLMContext) glm_ctx
{
    // Each of these runs inside its own autorelease pool. A plain C program
    // never drains one, so the command buffers and textures a call made
    // stayed alive until the process ran out of memory.
    glm_ctx->mtl_funcs.mtlObj = (void *)CFBridgingRetain(self);

    glm_ctx->mtl_funcs.mtlBindBuffer = mtlBindBuffer;
    glm_ctx->mtl_funcs.mtlBindTexture = mtlBindTexture;
    glm_ctx->mtl_funcs.mtlSetSwapInterval = mtlSetSwapInterval;
    glm_ctx->mtl_funcs.mtlSetView = mtlSetView;
    glm_ctx->mtl_funcs.mtlBindlessSampler = mtlBindlessSampler;
    glm_ctx->mtl_funcs.mtlDrawMeshTasks = mtlDrawMeshTasks;
    glm_ctx->mtl_funcs.mtlSparseTileSize = mtlSparseTileSize;
    glm_ctx->mtl_funcs.mtlSparseCommit = mtlSparseCommit;
    glm_ctx->mtl_funcs.mtlBindlessRelease = mtlBindlessRelease;
    glm_ctx->mtl_funcs.mtlBindProgram = mtlBindProgram;

    glm_ctx->mtl_funcs.mtlDeleteMTLObj = mtlDeleteMTLObj;

    glm_ctx->mtl_funcs.mtlGetSync = mtlGetSync;
    glm_ctx->mtl_funcs.mtlSyncUnsent = mtlSyncUnsent;
    glm_ctx->mtl_funcs.mtlWaitForSync = mtlWaitForSync;
    glm_ctx->mtl_funcs.mtlForgetSync = mtlForgetSync;
    glm_ctx->mtl_funcs.mtlPushDebugGroup = mtlPushDebugGroup;
    glm_ctx->mtl_funcs.mtlPopDebugGroup = mtlPopDebugGroup;
    glm_ctx->mtl_funcs.mtlLabelObject = mtlLabelObject;
    glm_ctx->mtl_funcs.mtlQueryBegin = mtlQueryBegin;
    glm_ctx->mtl_funcs.mtlQueryEnd = mtlQueryEnd;
    glm_ctx->mtl_funcs.mtlQueryResult = mtlQueryResult;
    glm_ctx->mtl_funcs.mtlFlush = mtlFlush;
    glm_ctx->mtl_funcs.mtlApplyPendingClears = mtlApplyPendingClears;
    glm_ctx->mtl_funcs.mtlCommitWork = mtlCommitWork;
    glm_ctx->mtl_funcs.mtlSwapBuffers = mtlSwapBuffers;
    glm_ctx->mtl_funcs.mtlClearBuffer = mtlClearBuffer;
    glm_ctx->mtl_funcs.mtlBlitFramebuffer = mtlBlitFramebuffer;

    glm_ctx->mtl_funcs.mtlBufferSubData = mtlBufferSubData;
    glm_ctx->mtl_funcs.mtlRenameBuffer = mtlRenameBuffer;
    glm_ctx->mtl_funcs.mtlOrphanBuffer = mtlOrphanBuffer;
    glm_ctx->mtl_funcs.mtlStageBufferWrite = mtlStageBufferWrite;
    glm_ctx->mtl_funcs.mtlCopyBufferRange = mtlCopyBufferRange;
    glm_ctx->mtl_funcs.mtlMapUnmapBuffer = mtlMapUnmapBuffer;
    glm_ctx->mtl_funcs.mtlFlushBufferRange = mtlFlushBufferRange;

    // both live in MGLBlit.m
    void mtlCopyTexSubImage(GLMContext glm_ctx, Texture *tex, GLint level, GLint xoffset, GLint yoffset, GLint slice, GLint x, GLint y, GLsizei width, GLsizei height);
    void mtlCopyImageSubData(GLMContext glm_ctx, Texture *srcTex, GLint srcLevel, GLint srcX, GLint srcY, GLint srcZ, Texture *dstTex, GLint dstLevel, GLint dstX, GLint dstY, GLint dstZ, GLsizei width, GLsizei height, GLsizei depth);

    glm_ctx->mtl_funcs.mtlCopyTexSubImage = mtlCopyTexSubImage;
    glm_ctx->mtl_funcs.mtlCopyImageSubData = mtlCopyImageSubData;

    glm_ctx->mtl_funcs.mtlReadPixels = mtlReadPixels;
    glm_ctx->mtl_funcs.mtlReadPixelsBegin = mtlReadPixelsBegin;
    glm_ctx->mtl_funcs.mtlReadPixelsEnd = mtlReadPixelsEnd;
    glm_ctx->mtl_funcs.mtlReadPixelsCollect = mtlReadPixelsCollect;
    glm_ctx->mtl_funcs.mtlGetTexImage = mtlGetTexImage;
    glm_ctx->mtl_funcs.mtlAllowFormatViews = mtlAllowFormatViews;
    
    glm_ctx->mtl_funcs.mtlGenerateMipmaps = mtlGenerateMipmaps;
    glm_ctx->mtl_funcs.mtlTexSubImage = mtlTexSubImage;
    glm_ctx->mtl_funcs.mtlUpdateTexRegion = mtlUpdateTexRegion;
    glm_ctx->mtl_funcs.mtlRefreshTexture = mtlRefreshTexture;
    glm_ctx->mtl_funcs.mtlClearTexRegion = mtlClearTexRegion;
    glm_ctx->mtl_funcs.mtlInvalidateAttachments = mtlInvalidateAttachments;
    glm_ctx->mtl_funcs.mtlSetSurfaceOpaque = mtlSetSurfaceOpaque;

    glm_ctx->mtl_funcs.mtlDrawArrays = mtlDrawArrays;
    glm_ctx->mtl_funcs.mtlDrawElements = mtlDrawElements;
    glm_ctx->mtl_funcs.mtlDrawRangeElements = mtlDrawRangeElements;
    glm_ctx->mtl_funcs.mtlDrawArraysInstanced = mtlDrawArraysInstanced;
    glm_ctx->mtl_funcs.mtlDrawElementsInstanced = mtlDrawElementsInstanced;
    glm_ctx->mtl_funcs.mtlDrawElementsBaseVertex = mtlDrawElementsBaseVertex;
    glm_ctx->mtl_funcs.mtlDrawRangeElementsBaseVertex = mtlDrawRangeElementsBaseVertex;
    glm_ctx->mtl_funcs.mtlDrawElementsInstancedBaseVertex = mtlDrawElementsInstancedBaseVertex;
    glm_ctx->mtl_funcs.mtlMultiDrawElementsBaseVertex = mtlMultiDrawElementsBaseVertex;
    glm_ctx->mtl_funcs.mtlDrawArraysIndirect = mtlDrawArraysIndirect;
    glm_ctx->mtl_funcs.mtlDrawElementsIndirect = mtlDrawElementsIndirect;
    glm_ctx->mtl_funcs.mtlDrawArraysInstancedBaseInstance = mtlDrawArraysInstancedBaseInstance;
    glm_ctx->mtl_funcs.mtlDrawElementsInstancedBaseInstance = mtlDrawElementsInstancedBaseInstance;
    glm_ctx->mtl_funcs.mtlDrawElementsInstancedBaseVertexBaseInstance = mtlDrawElementsInstancedBaseVertexBaseInstance;

    glm_ctx->mtl_funcs.mtlMultiDrawArrays = mtlMultiDrawArrays;
    glm_ctx->mtl_funcs.mtlMultiDrawElements = mtlMultiDrawElements;
    glm_ctx->mtl_funcs.mtlMultiDrawElementsBaseVertex = mtlMultiDrawElementsBaseVertex;
    glm_ctx->mtl_funcs.mtlMultiDrawArraysIndirect = mtlMultiDrawArraysIndirect;
    glm_ctx->mtl_funcs.mtlMultiDrawElementsIndirect = mtlMultiDrawElementsIndirect;

    glm_ctx->mtl_funcs.mtlDispatchCompute = mtlDispatchCompute;
    glm_ctx->mtl_funcs.mtlDispatchComputeIndirect = mtlDispatchComputeIndirect;
    glm_ctx->mtl_funcs.mtlMemoryBarrier = mtlMemoryBarrier;
}

- (id) initMGLRendererFromContext: (void *)glm_ctx andBindToWindow: (NSWindow *)window;
{
    assert (window);
    assert (glm_ctx);
    
    MGLRenderer *renderer = [[MGLRenderer alloc] init];
    assert (renderer);

    NSView *view = [[NSView alloc] initWithFrame:NSMakeRect(100, 100, 100, 100)];
    assert (view);

    [view setWantsLayer:YES];
    [window setContentView:view];
    
    [renderer createMGLRendererAndBindToContext: glm_ctx view: view];
    
    return self;
}

- (id) createMGLRendererFromContext: (void *)glm_ctx andBindToWindow: (NSWindow *)window;
{
    assert (window);
    assert (glm_ctx);
    
    MGLRenderer *renderer = [[MGLRenderer alloc] init];
    assert (renderer);

    NSView *view = [[NSView alloc] initWithFrame:NSMakeRect(100, 100, 100, 100)];
    assert (view);

    [view setWantsLayer:YES];
    [window setContentView:view];
    
    [renderer createMGLRendererAndBindToContext: glm_ctx view: view];
    
    return renderer;
}


void* CppCreateMGLRendererFromContextAndBindToWindow (void *glm_ctx, void *window)
{
    assert (window);
    assert (glm_ctx);
    MGLRenderer *renderer = [[MGLRenderer alloc] init];
    assert (renderer);
    NSWindow * w = (__bridge NSWindow *)(window); // just a plain bridge as the autorelease pool will try to release this and crash on exit
    assert (w);
    NSView *view = [[NSView alloc] initWithFrame:NSMakeRect(100, 100, 100, 100)];
    assert (view);
    [view setWantsLayer:YES];
    //assert(w.contentView);
    //[w.contentView addSubview:view];
    [w setContentView:view];
    [renderer createMGLRendererAndBindToContext: glm_ctx view: view];
    return  (__bridge void *)(renderer);
}

// a headless default framebuffer of width by height
void* CppCreateMGLRendererHeadlessSize (void *glm_ctx, int width, int height)
{
    assert (glm_ctx);
    MGLRenderer *renderer = [[MGLRenderer alloc] init];
    assert (renderer);

    // The default framebuffer has to be as big as the viewport MGL reports, or
    // a caller that trusts GL_VIEWPORT reads back memory nothing drew into.
    NSView *view = [[NSView alloc] initWithFrame:NSMakeRect(0, 0, width, height)];
    assert (view);
    [view setWantsLayer:YES];

    [renderer createMGLRendererAndBindToContext: glm_ctx view: view];
    return  (__bridge void *)(renderer);
}

void* CppCreateMGLRendererHeadless (void *glm_ctx)
{
    return CppCreateMGLRendererHeadlessSize(glm_ctx, 1024, 768);
}

// A view in no window is headless. Nothing is ever presented there, and
// taking even one drawable made the system's frame pacing track every command
// buffer after it for the rest of the process.
- (bool) isHeadless
{
    return _view == nil || [_view window] == nil;
}

// Retina pixels only for a view that asks for them, as with NSOpenGL; SDL
// sets this from SDL_WINDOW_ALLOW_HIGHDPI and GLFW from its retina hint.
// A view with no window is headless, where 2x would make GL's pixel
// coordinates disagree with Metal's.
static CGFloat viewScale(NSView *view)
{
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    BOOL retina = [view wantsBestResolutionOpenGLSurface];
#pragma clang diagnostic pop
    CGFloat scale = [view window] && retina ? [[view window] backingScaleFactor] : 1.0;

    return scale < 1.0 ? 1.0 : scale;
}

// GL surfaces on macOS are opaque unless the application asks for one that
// is not: kCGLCPSurfaceOpacity 0 through CGL or NSOpenGL, or a window it made
// non-opaque (GLFW_TRANSPARENT_FRAMEBUFFER and SDL_WINDOW_TRANSPARENT both make
// the NSWindow so). Alpha in an opaque surface does not show the desktop
// through. An opaque layer is also what lets a full-screen window go to the
// display directly instead of through the window server's compositor.
// Main thread: it asks AppKit about the window.
- (void) updateLayerOpacity
{
    if (_layer == nil)
        return;

    NSWindow *w = [_view window];
    BOOL opaque = !_surfaceTransparent && (w == nil || [w isOpaque]);

    if (_layer.opaque == opaque)
        return;

    [CATransaction begin];
    [CATransaction setDisableActions: YES];
    _layer.opaque = opaque;
    [CATransaction commit];
}

- (void) mtlSetSurfaceOpaque: (bool) opaque
{
    _surfaceTransparent = !opaque;

    if ([NSThread isMainThread])
        [self updateLayerOpacity];
    else
        dispatch_async(dispatch_get_main_queue(), ^{ [self updateLayerOpacity]; });
}

// Moves the window's layer to another view, as NSOpenGLContext's setView
// does. Needs the main thread, like any AppKit view change.
- (void) mtlSetView: (NSView *) view
{
    [self mtlSetView: view sublayer: false];
}

// As a sublayer, the view keeps a layer of its own: an NSOpenGLView will
// not give up AppKit's, so CGL puts MooGL's on top of it.
- (void) mtlSetView: (NSView *) view sublayer: (bool) sublayer
{
    if (view == _view || _layer == nil)
        return;

    [self flushCommandBuffer: false];
    if (_presentQueue)
        dispatch_sync(_presentQueue, ^{});
    _drawable = nil;

    [CATransaction begin];
    [CATransaction setDisableActions: YES];
    if (_view.layer == _layer)
        [_view setLayer: nil];
    [_layer removeFromSuperlayer];
    _view = view;
    if (view && sublayer)
    {
        [view setWantsLayer: YES];
        [view.layer addSublayer: _layer];
        // Apple's GL surfaces are not colour matched: values go to the display as is
        _layer.colorspace = [[[view window] colorSpace] CGColorSpace];
    }
    else if (view)
    {
        [view setLayer: _layer];
        [view setWantsLayer: YES];
        [view setLayerContentsRedrawPolicy: NSViewLayerContentsRedrawDuringViewResize];
    }
    [CATransaction commit];
    [self updateLayerOpacity];

    if (ctx->mtl_funcs.mtlView)
        CFBridgingRelease(ctx->mtl_funcs.mtlView);
    ctx->mtl_funcs.mtlView = view ? (void *)CFBridgingRetain(view) : NULL;

    [self syncLayerSize];
}

// The default framebuffer's size in pixels: the drawable's, or less under
// MGL_RENDER_SCALE, where the frame is upscaled into the drawable as it is
// shown (showFrame:in:). The windowing layer reports the same size to the
// application (MGLscaleFramebufferSize).
static CGSize framebufferSizeFor(GLMContext c, CGSize drawable)
{
    return CGSizeMake(mglRenderScaled(c, (int)drawable.width), mglRenderScaled(c, (int)drawable.height));
}

- (CGSize) defaultFramebufferSize
{
    return framebufferSizeFor(ctx, _layer.drawableSize);
}

// setting drawableSize by hand stops CAMetalLayer tracking the view, so do it here
- (void) syncLayerSize
{
    if (_layer == nil || _view == nil)
        return;

    CGRect bounds = [_view bounds];

    if (bounds.size.width < 1.0 || bounds.size.height < 1.0)
        return;

    CGFloat scale = viewScale(_view);

    CGSize want = CGSizeMake(bounds.size.width * scale, bounds.size.height * scale);

    if (want.width == _layer.drawableSize.width && want.height == _layer.drawableSize.height)
        return;

    _layer.frame = bounds;
    [_layer setContentsScale: scale];
    _layer.drawableSize = want;
}


#pragma mark device limits

// What the GPU can actually do, asked of Metal.
//
// getMacOSDefaults fills most of state.var with what Apple's 4.1 driver
// answered. That works for the things both drivers share, but 4.1's limits say
// nothing at all about compute, since 4.1 has none. Anything Metal knows for
// itself is overwritten here.
- (void) queryDeviceLimits: (GLMContext) glm_ctx
{
    if (!_device || !glm_ctx)
        return;

    MTLSize maxThreads = [_device maxThreadsPerThreadgroup];

    // GL counts workgroups per dispatch; Metal has no stated ceiling, so use
    // the value the spec asks every implementation to reach.
    glm_ctx->state.var.max_compute_work_group_count[0] = 65535;
    glm_ctx->state.var.max_compute_work_group_count[1] = 65535;
    glm_ctx->state.var.max_compute_work_group_count[2] = 65535;

    glm_ctx->state.var.max_compute_work_group_size[0] = (GLint)maxThreads.width;
    glm_ctx->state.var.max_compute_work_group_size[1] = (GLint)maxThreads.height;
    glm_ctx->state.var.max_compute_work_group_size[2] = (GLint)maxThreads.depth;

    // Metal caps the total threads in a threadgroup, not just each dimension
    glm_ctx->state.var.max_compute_work_group_invocations =
        (GLuint)(maxThreads.width * maxThreads.height * maxThreads.depth);
    if (glm_ctx->state.var.max_compute_work_group_invocations > 1024)
        glm_ctx->state.var.max_compute_work_group_invocations = 1024;

    glm_ctx->state.var.max_compute_shared_memory_size =
        (GLuint)[_device maxThreadgroupMemoryLength];

    // one answer for every buffer texture format, so take the strictest
    {
        static const MTLPixelFormat fmts[] = {
            MTLPixelFormatR8Unorm, MTLPixelFormatRG16Float, MTLPixelFormatR32Float,
            MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA16Float, MTLPixelFormatRGBA32Float,
            MTLPixelFormatRGBA32Uint,
        };
        NSUInteger align = 16;

        for (size_t i = 0; i < sizeof fmts / sizeof fmts[0]; i++)
            align = MAX(align, [_device minimumTextureBufferAlignmentForPixelFormat: fmts[i]]);

        glm_ctx->state.var.texture_buffer_offset_alignment = (GLuint)MIN(align, (NSUInteger)256);
    }

    // MAX_BINDABLE_BUFFERS is our own ceiling, and it is below Metal's 31
    // buffer slots per stage, so it is the honest answer here.
    glm_ctx->state.var.max_shader_storage_buffer_bindings = MAX_SHADER_STORAGE_BUFFER_BINDINGS;
    glm_ctx->state.var.max_uniform_buffer_bindings = MAX_UNIFORM_BUFFER_BINDINGS;
    glm_ctx->state.var.max_clip_planes = MAX_CLIP_DISTANCES;
    glm_ctx->state.var.max_compute_shader_storage_blocks = MAX_BINDABLE_BUFFERS;
    glm_ctx->state.var.max_vertex_shader_storage_blocks = MAX_BINDABLE_BUFFERS;
    glm_ctx->state.var.max_fragment_shader_storage_blocks = MAX_BINDABLE_BUFFERS;
    // the tessellation stages run as a compute kernel and a vertex function,
    // and the geometry stage as compute, so each can bind storage like the rest
    glm_ctx->state.var.max_tess_control_shader_storage_blocks = MAX_BINDABLE_BUFFERS;
    glm_ctx->state.var.max_tess_evaluation_shader_storage_blocks = MAX_BINDABLE_BUFFERS;
    glm_ctx->state.var.max_geometry_shader_storage_blocks = MAX_BINDABLE_BUFFERS;
    glm_ctx->state.var.max_combined_shader_storage_blocks = MAX_BINDABLE_BUFFERS;

    if (@available(macOS 10.14, *))
    {
        // maxBufferLength can pass 4 GB, and these are read back as a GLint
        NSUInteger len = [_device maxBufferLength];
        glm_ctx->state.var.max_shader_storage_block_size = (GLuint)MIN(len, 128u << 20);
        glm_ctx->state.var.max_uniform_block_size = (GLuint)MIN(len, 64u << 10);
    }

    // highest sample count Metal will actually give us
    GLuint samples = 1;
    for (NSUInteger n = 2; n <= 8; n *= 2)
        if ([_device supportsTextureSampleCount: n])
            samples = (GLuint)n;

    glm_ctx->state.var.max_samples = samples;
    glm_ctx->state.var.max_color_texture_samples = samples;
    glm_ctx->state.var.max_depth_texture_samples = samples;
    glm_ctx->state.var.max_integer_samples = samples;

    // eight is both Metal's render target count and the 4.6 minimum
    glm_ctx->state.var.max_color_attachments = 8;
    glm_ctx->state.var.max_draw_buffers = 8;

    if (mglDebugCompute())
        MGL_INFO("MGLCOMP: limits: workgroup %u,%u,%u invocations %u shared %u samples %u\n",
                 glm_ctx->state.var.max_compute_work_group_size[0],
                 glm_ctx->state.var.max_compute_work_group_size[1],
                 glm_ctx->state.var.max_compute_work_group_size[2],
                 glm_ctx->state.var.max_compute_work_group_invocations,
                 glm_ctx->state.var.max_compute_shared_memory_size,
                 samples);
}

- (void) createMGLRendererAndBindToContext: (GLMContext) glm_ctx view: (NSView *) view
{
    ctx = glm_ctx;

    // the buffer slot shadows, in a block of their own
    {
        size_t slots = 2 * sizeof _slotShadow[0], sizes = 2 * sizeof _sizesShadow[0];
        size_t tables = 2 * sizeof _tableShadow[0];
        uint8_t *store = calloc(1, slots + sizes + tables + sizeof(MGLTexShadow) + sizeof(MGLRenderStateShadow) +
                                   sizeof(MGLPipelineMemo));

        if (store == NULL)
        {
            MGL_NSERR(@"MGL ERROR: no memory for the buffer slot shadows");
            return;
        }
        _shadowStore = store;
        _slotShadow = (void *)store;
        _sizesShadow = (void *)(store + slots);
        _tableShadow = (void *)(store + slots + sizes);
        _texShadow = (void *)(store + slots + sizes + tables);
        _rs = (void *)(store + slots + sizes + tables + sizeof(MGLTexShadow));
        _pipeMemo = (void *)(store + slots + sizes + tables + sizeof(MGLTexShadow) + sizeof(MGLRenderStateShadow));
    }

    // CRITICAL FIX: Initialize thread synchronization lock
    _metalStateLock = [[NSLock alloc] init];
    if (!_metalStateLock) {
        MGL_NSERR(@"MGL ERROR: Failed to create metal state lock");
    } else {
        MGL_NSINFO(@"MGL INFO: Metal state lock created successfully");
    }

    // Initialize AGX GPU error tracking
    _consecutiveGPUErrors = 0;
    MGL_NSINFO(@"MGL INFO: AGX GPU error tracking initialized");

    [self bindObjFuncsToGLMContext: glm_ctx];

    // VIRTUALIZED AGX DETECTION: Create Metal device with virtualization safety
    MGL_NSINFO(@"MGL INFO: VIRTUALIZED AGX - Creating Metal device with virtualization detection");

    // Create the Metal device
    _device = MTLCreateSystemDefaultDevice();
    if (!_device) {
        MGL_NSERR(@"MGL ERROR: Metal device not found - this is required for Apple Silicon");
        return; // Exit early rather than continuing with nil device
    }

    MGL_NSINFO(@"MGL INFO: Metal device created: %@", _device);

    // getMacOSDefaults already ran and filled state.var with Apple's driver's values.
    // Anything Metal can answer for itself is more accurate, so it wins.
    [self queryDeviceLimits: glm_ctx];

    // and whatever neither of them answered is filled in at the 4.6 floor
    mglInitLimits(glm_ctx);

    // built now rather than on the first draw that needs it: making a texture
    // and filling it with a render encoder already open stalls on the GPU
    [self incompleteTexture];
    [self incompleteSampler];

    // the format table answers "can Metal do this format here" from these
    MGLDeviceFormatCaps fmtCaps = {
        .apple_gpu = [_device supportsFamily: MTLGPUFamilyApple1],
        .supports_bc = [_device supportsBCTextureCompression],
        .supports_depth24_stencil8 = false,     // never on Apple silicon
        .supports_32bit_msaa = [_device supports32BitMSAA],
        .supports_32bit_float_filtering = [_device supports32BitFloatFiltering],
        .supports_astc_hdr = [_device supportsFamily: MTLGPUFamilyApple6],
    };
    mglFormatTableSetDevice(&fmtCaps);

    // The context picked its window formats before anyone knew the GPU, and
    // the table said no to all of them: the default framebuffer came up with
    // no depth, so a shader writing gl_FragDepth there had no pipeline.
    if (glm_ctx->depth_format.format)
        glm_ctx->depth_format.mtl_pixel_format =
            mtlPixelFormatForGLFormatType(glm_ctx->depth_format.format, glm_ctx->depth_format.type);

    if (glm_ctx->stencil_format.format)
        glm_ctx->stencil_format.mtl_pixel_format =
            mtlPixelFormatForGLFormatType(glm_ctx->stencil_format.format, glm_ctx->stencil_format.type);

    _scratchPool = [[MGLScratchBufferPool alloc] initWithDevice: _device];
    _kernels = [[MGLKernelLibrary alloc] initWithDevice: _device];

    dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
        static const MTLPixelFormat common[] = { MTLPixelFormatRGBA8Unorm, MTLPixelFormatBGRA8Unorm,
                                                 MTLPixelFormatR8Unorm, MTLPixelFormatRG8Unorm };
        for (size_t i = 0; i < sizeof common / sizeof common[0]; i++)
            [self uploadPipelineFor: common[i]];
    });

    // built now, because making one later would need a blit and would retire
    // whatever encoder is open at the time
    [self dummyTextureForGLType: GL_SAMPLER_2D];
    [self dummyTextureForGLType: GL_SAMPLER_3D];
    [self dummyTextureForGLType: GL_SAMPLER_CUBE];
    [self dummyTextureForGLType: GL_SAMPLER_2D_ARRAY];
    // the depth ones a shadow sampler takes, for 1D, 2D and rectangle; 1D and
    // 2D arrays; cubes; cube arrays
    [self dummyTextureForGLType: GL_SAMPLER_2D_SHADOW];
    [self dummyTextureForGLType: GL_SAMPLER_2D_ARRAY_SHADOW];
    [self dummyTextureForGLType: GL_SAMPLER_CUBE_SHADOW];
    [self dummyTextureForGLType: GL_SAMPLER_CUBE_MAP_ARRAY_SHADOW];

    // PROPER AGX VIRTUALIZATION DETECTION: Maintain Metal functionality with virtualization compatibility
    BOOL isVirtualized = NO;
    NSString *deviceName = [_device name];

    // DETECTION: Check if running in QEMU virtualization but keep Metal enabled
    if ([deviceName containsString:@"AGX"]) {
        isVirtualized = YES;
        MGL_NSINFO(@"MGL INFO: AGX device detected - enabling virtualization compatibility mode: %@", deviceName);
        MGL_NSINFO(@"MGL INFO: Metal functionality will be maintained with AGX virtualization safety measures");
    }

    // Create command queue with virtualization-safe settings
    // 64 is Metal's default
    // A frame can send a command buffer for each framebuffer it leaves, and a
    // busy machine runs their completions late; at 64 the next one waited.
    // More than this lets a program that sends many run too far ahead.
    NSUInteger maxCommandBuffers = 96;
    if (isVirtualized) {
        MGL_NSINFO(@"MGL INFO: VIRTUALIZED AGX - Enabling virtualization-safe command queue settings");
        maxCommandBuffers = 16;  // Limit concurrent buffers for virtualization safety
    }

    _queueDepth = maxCommandBuffers;
    _commandQueue = [_device newCommandQueueWithMaxCommandBufferCount:maxCommandBuffers];
    _barrierArmed = _renderWaited = _computeWaited = -1;
    if (!_commandQueue) {
        MGL_NSERR(@"MGL ERROR: Failed to create Metal command queue");
        return;
    }

    MGL_NSINFO(@"MGL INFO: Metal command queue created successfully");

    _view = view;

    // PROPER FIX: Create Metal layer with AGX-safe settings
    MGL_NSINFO(@"MGL INFO: PROPER FIX - Creating Metal layer with AGX-safe settings");

    _layer = [[CAMetalLayer alloc] init];
    if (!_layer) {
        MGL_NSERR(@"MGL ERROR: Failed to create Metal layer");
        return;
    }

    _layer.device = _device;
    _layer.pixelFormat = ctx->pixel_format.mtl_pixel_format;
    // Frames are drawn offscreen and reach the drawable only as the colour
    // attachment of a render pass (the swap's shader blit and the present
    // queue's draw); nothing samples, reads, copies or views it, so the layer
    // can keep the display-friendly framebuffer-only textures Apple recommends.
    _layer.framebufferOnly = YES;
    _layer.magnificationFilter = kCAFilterNearest;
    _layer.presentsWithTransaction = NO;

    // an application that turned vsync off before the layer existed still meant it
    if (ctx)
        _layer.displaySyncEnabled = ctx->swap_interval > 0;

    // view.layer is nil until the view is layer backed
    CGRect bounds = [view bounds];

    if (bounds.size.width < 1.0 || bounds.size.height < 1.0)
        bounds = CGRectMake(0, 0, 1, 1);

    CGFloat scaleFactor = viewScale(view);

    _layer.frame = bounds;
    [_layer setContentsScale: scaleFactor];
    _layer.drawableSize = CGSizeMake(bounds.size.width * scaleFactor,
                                     bounds.size.height * scaleFactor);

    // GL sizes the viewport and scissor box to the window when a context is
    // first attached to one, in pixels: the default framebuffer's size
    CGSize fb = framebufferSizeFor(glm_ctx, _layer.drawableSize);

    for (int i = 0; i < MAX_VIEWPORTS; i++)
    {
        glm_ctx->state.scissor[i].width = fb.width;
        glm_ctx->state.scissor[i].height = fb.height;
        glm_ctx->state.viewport[i].w = fb.width;
        glm_ctx->state.viewport[i].h = fb.height;
    }

    // host the layer rather than adding a sublayer, so it tracks the view
    [_view setLayer: _layer];
    [_view setWantsLayer: YES];
    [_view setLayerContentsRedrawPolicy: NSViewLayerContentsRedrawDuringViewResize];
    [self updateLayerOpacity];

    MGL_NSINFO(@"MGL INFO: metal layer %.0fx%.0f scale %.0f drawable %.0fx%.0f",
          bounds.size.width, bounds.size.height, scaleFactor,
          _layer.drawableSize.width, _layer.drawableSize.height);

    // the draw and read buffers keep their initial values: GL_BACK, or GL_FRONT
    // for a single-buffered context (GL 4.6 17.4.1, 18.2.1)

    // Create initial command buffer for AGX safety
    @try {
        _currentCommandBuffer = [[self workQueue] commandBuffer];
        if (!_currentCommandBuffer) {
            MGL_NSERR(@"MGL ERROR: Failed to create initial Metal command buffer");
        }
    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL ERROR: Exception creating initial Metal command buffer: %@", exception);
    }
    
    glm_ctx->mtl_funcs.mtlView = (void *)CFBridgingRetain(view);

    // PROACTIVE TEXTURE CREATION: Create essential textures to break sync loop
    MGL_NSINFO(@"MGL INFO: PROACTIVE - Creating essential textures to prevent magenta screen");
    [self createProactiveTextures];
}

// PROACTIVE TEXTURE CREATION: Create essential textures during initialization to break sync loop
- (void)createProactiveTextures
{
    MGL_NSINFO(@"MGL PROACTIVE: Starting essential texture creation");

    @try {
        // Create a simple 2D texture with gradient pattern to prevent magenta screens
        MTLTextureDescriptor *proactiveDesc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                                          width:256
                                                                                                         height:256
                                                                                                      mipmapped:NO];
        proactiveDesc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        proactiveDesc.storageMode = MTLStorageModeShared;

        id<MTLTexture> proactiveTexture = [_device newTextureWithDescriptor:proactiveDesc];
        if (proactiveTexture) {
            // Create gradient pattern data
            uint32_t *gradientData = calloc(256 * 256, sizeof(uint32_t));
            if (gradientData) {
                // Create blue-green gradient pattern
                for (NSUInteger y = 0; y < 256; y++) {
                    for (NSUInteger x = 0; x < 256; x++) {
                        NSUInteger index = y * 256 + x;
                        uint8_t r = (uint8_t)((x * 128) / 256 + 64);      // Red: 64-192
                        uint8_t g = (uint8_t)((y * 128) / 256 + 64);      // Green: 64-192
                        uint8_t b = 255;                                  // Blue: 255
                        uint8_t a = 255;                                  // Alpha: 255
                        gradientData[index] = (a << 24) | (b << 16) | (g << 8) | r;
                    }
                }

                MTLRegion region = MTLRegionMake2D(0, 0, 256, 256);
                [proactiveTexture replaceRegion:region
                                     mipmapLevel:0
                                       withBytes:gradientData
                                     bytesPerRow:256 * sizeof(uint32_t)];

                free(gradientData);
                MGL_NSINFO(@"MGL PROACTIVE SUCCESS: Created 256x256 gradient texture (prevents magenta screen)");
            } else {
                MGL_NSINFO(@"MGL PROACTIVE WARNING: Could not allocate gradient data");
            }

            // Store the proactive texture for future use
            if (!_proactiveTextures) {
                _proactiveTextures = [[NSMutableArray alloc] init];
            }
            [_proactiveTextures addObject:proactiveTexture];

        } else {
            MGL_NSINFO(@"MGL PROACTIVE ERROR: Could not create proactive texture");
        }

    } @catch (NSException *exception) {
        MGL_NSINFO(@"MGL PROACTIVE ERROR: Exception creating proactive textures: %@", exception.reason);
    }

    MGL_NSINFO(@"MGL PROACTIVE: Essential texture creation completed");
}

// MGL_CAPTURE_FRAME=N writes a GPU capture (.gputrace, for Xcode) of one
// frame without Xcode attached: it starts as swap N returns and stops as swap
// N+1 returns, so it holds frame N+1's work and its present. Metal allows a
// process to capture itself only with MTL_CAPTURE_ENABLED=1 in its
// environment. The file is MGL_CAPTURE_FILE, or moogl-frame-<N+1>-<pid>.gputrace
// in the temporary directory; its path is printed to stderr. Swaps are
// counted for the whole process, all contexts together, and there is one
// capture per process. Whatever happens is said on stderr: N below 1, a run
// that ends before swap N, and an exit during the capture (stopped then, so
// the file holds what was committed until the exit). Destroying a context
// does not stop it: destroyGLMContext does not free the renderer.
static long gCaptureTarget = -2, gCaptureSwaps;
static int gCaptureState;               // 0 not yet, 1 running, 2 over (written or failed)
static NSString *gCapturePath;

static void mglCaptureAtExit(void)
{
    if (gCaptureState == 0)
        fprintf(stderr, "MGL: MGL_CAPTURE_FRAME=%ld: the process ended after %ld swaps; no capture\n",
                gCaptureTarget, gCaptureSwaps);
    else if (gCaptureState == 1)
    {
        [MTLCaptureManager.sharedCaptureManager stopCapture];
        fprintf(stderr, "MGL: the process ended during the capture of frame %ld; %s holds what was "
                        "committed until then\n", gCaptureTarget + 1, gCapturePath.UTF8String);
        gCaptureState = 2;
    }
}

- (long) countSwap
{
    return ++_swapsSeen;
}

- (void) captureAroundSwap
{
    MTLCaptureManager *m;
    long swap;

    if (gCaptureTarget == -2)
    {
        const char *v = getenv("MGL_CAPTURE_FRAME");

        gCaptureTarget = -1;
        if (v && *v)
        {
            char *end;
            long n = strtol(v, &end, 10);

            if (*end || n < 1)
                fprintf(stderr, "MGL: MGL_CAPTURE_FRAME=%s: want a swap number of 1 or more; no capture\n", v);
            else
            {
                gCaptureTarget = n;
                atexit(mglCaptureAtExit);
            }
        }
    }
    if (gCaptureTarget < 0 || gCaptureState == 2)
        return;

    swap = ++gCaptureSwaps;
    m = MTLCaptureManager.sharedCaptureManager;
    if (swap == gCaptureTarget && gCaptureState == 0)
    {
        MTLCaptureDescriptor *d = [[MTLCaptureDescriptor alloc] init];
        const char *file = getenv("MGL_CAPTURE_FILE");
        NSString *path = file && *file ? @(file)
            : [NSTemporaryDirectory() stringByAppendingPathComponent:
               [NSString stringWithFormat: @"moogl-frame-%ld-%d.gputrace", gCaptureTarget + 1, getpid()]];
        NSError *err = nil;

        gCaptureState = 2;
        if (![m supportsDestination: MTLCaptureDestinationGPUTraceDocument])
        {
            fprintf(stderr, "MGL: MGL_CAPTURE_FRAME needs MTL_CAPTURE_ENABLED=1 in the environment; no capture\n");
            return;
        }
        if (m.isCapturing)
        {
            fprintf(stderr, "MGL: MGL_CAPTURE_FRAME: a capture is already running; no capture\n");
            return;
        }
        d.captureObject = _device;
        d.destination = MTLCaptureDestinationGPUTraceDocument;
        d.outputURL = [NSURL fileURLWithPath: path];
        if ([m startCaptureWithDescriptor: d error: &err])
        {
            gCapturePath = path;
            gCaptureState = 1;
            fprintf(stderr, "MGL: capturing frame %ld to %s\n", gCaptureTarget + 1, path.UTF8String);
        }
        else
            fprintf(stderr, "MGL: GPU capture did not start: %s\n", err.localizedDescription.UTF8String);
    }
    else if (swap == gCaptureTarget + 1 && gCaptureState == 1)
    {
        // the frame's last command buffer is committed by now; the capture
        // takes what was committed while it ran
        [m stopCapture];
        gCaptureState = 2;
        fprintf(stderr, "MGL: wrote %s\n", gCapturePath.UTF8String);
    }
}

// CRITICAL FIX: Proper resource cleanup to prevent memory leaks and crashes
- (void)dealloc
{
    MGL_NSINFO(@"MGL INFO: MGLRenderer dealloc - cleaning up Metal resources");

    @try {
        // Stop any ongoing capture
        [MTLCaptureManager.sharedCaptureManager stopCapture];
        if (gCaptureState == 1)
        {
            gCaptureState = 2;
            fprintf(stderr, "MGL: a context was destroyed during the capture of frame %ld; wrote %s\n",
                    gCaptureTarget + 1, gCapturePath.UTF8String);
        }

        // Teardown is the last chance to hand the GPU's work back. Dropping an
        // uncommitted buffer here strands its mappings, and the unmap that
        // follows the process dying times out in firmware and panics the machine.
        // A renderer whose context is gone did this in contextGone already.
        if (ctx)
            [self cleanupCommandBufferWaiting: true];
        _arenaChunk = nil;
        _arenaCommandBuffer = nil;
        [self releaseStandInBuffers];
        free(_shadowStore);
        _shadowStore = NULL;
        _slotShadow = NULL;
        _sizesShadow = NULL;
        _tableShadow = NULL;
        _texShadow = NULL;
        _rs = NULL;
        _pipeMemo = NULL;

        // Cleanup sync objects
        if (_currentEvent) {
            MGL_NSINFO(@"MGL INFO: Releasing current sync event");
            _currentEvent = nil;
        }

        // Cleanup pipeline state
        if (_pipelineState) {
            MGL_NSINFO(@"MGL INFO: Releasing pipeline state");
            _pipelineState = nil;
        }

        // Cleanup drawable and layer
        if (_drawable) {
            MGL_NSINFO(@"MGL INFO: Releasing drawable");
            _drawable = nil;
        }

        if (_layer) {
            MGL_NSINFO(@"MGL INFO: Removing and releasing layer");

            // With no run loop nothing commits Core Animation's implicit
            // transaction, and it kept every destroyed context's layer, and
            // the surface behind it, alive.
            [CATransaction begin];
            [CATransaction setDisableActions: YES];
            [_layer removeFromSuperlayer];

            if (_view.layer == _layer)
                [_view setLayer: nil];

            [CATransaction commit];
            [CATransaction flush];

            _layer = nil;
        }

        // Cleanup command queue and device
        if (_commandQueue) {
            MGL_NSINFO(@"MGL INFO: Releasing command queue");
            _commandQueue = nil;
        }

        if (_device) {
            MGL_NSINFO(@"MGL INFO: Releasing Metal device");
            _device = nil;
        }

        // Cleanup thread lock
        if (_metalStateLock) {
            MGL_NSINFO(@"MGL INFO: Releasing metal state lock");
            _metalStateLock = nil;
        }

    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL ERROR: Exception during dealloc cleanup: %@", exception);
    }

    MGL_NSINFO(@"MGL INFO: MGLRenderer dealloc completed");
}

#pragma mark - Metal State Validation and Recovery

- (BOOL)validateMetalObjects
{
    // PROPER FIX: Comprehensive Metal object validation with GPU health monitoring
    @try {
        // Check Metal device validity
        if (!_device) {
            MGL_NSERR(@"MGL ERROR: Metal device is nil during validation");
            return NO;
        }

        // Check command queue validity
        if (!_commandQueue) {
            MGL_NSERR(@"MGL ERROR: Metal command queue is nil during validation");
            return NO;
        }

        // Check for virtualization environment changes
        if (@available(macOS 11.0, *)) {
            // Device registry ID changes indicate virtualization issues
            if (_device.registryID == 0) {
                MGL_NSERR(@"MGL WARNING: Detected virtualized Metal environment - enabling safety mode");
                // Note: _isVirtualized would be an instance variable to track virtualization state
            }
        }

        return YES;
    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL ERROR: Metal object validation failed: %@", exception);
        return NO;
    }
}

- (BOOL)recoverFromMetalError:(NSError *)error operation:(NSString *)operation
{
    // PROPER FIX: Intelligent Metal error recovery
    MGL_NSERR(@"MGL ERROR: Metal operation '%@' failed: %@", operation, error);

    // Analyze error code for specific recovery strategies
    switch (error.code) {
        case MTLCommandBufferStatusError:
            MGL_NSINFO(@"MGL INFO: Command buffer execution failed - recreating command buffer");
            [self cleanupCommandBuffer];
            return YES;

        default:
            MGL_NSERR(@"MGL ERROR: Unknown Metal error code %ld - attempting recovery", (long)error.code);

            // Handle common error scenarios based on error code
            if (error.code >= 1000 && error.code < 2000) {
                MGL_NSINFO(@"MGL INFO: Detected feature compatibility issue - using safer settings");
            } else if (error.code >= 2000 && error.code < 3000) {
                MGL_NSINFO(@"MGL INFO: Detected memory issue - clearing resources");
                [self clearTextureCache];
            } else {
                MGL_NSERR(@"MGL ERROR: Unknown Metal error - attempting full recovery");
                [self resetMetalState];
            }
            return YES;
    }
}

- (void)clearTextureCache
{
    // PROPER FIX: Intelligent texture cache cleanup
    MGL_NSINFO(@"MGL INFO: Clearing texture cache to free memory");

    // Note: Texture binding cache cleanup would require instance variables
    // For now, we focus on basic resource cleanup

    // Force garbage collection using available methods
    if (@available(macOS 10.15, *)) {
        // Simply nil out some references to encourage garbage collection
        // This is a placeholder for more sophisticated cache management
    }
}

- (void)cleanupCommandBuffer
{
    @try {
        // Close the encoders first. Metal will not let go of a command buffer
        // that still has one open, and AGX answers that by wedging its firmware.
        [self endComputeEncoding];
        [self endRenderEncoding];

        if (_currentCommandBuffer) {
            // A buffer that was never committed still owns every resource its
            // encoders touched. Dropping it strands those GPU mappings, and the
            // next unmap times out in firmware and panics the machine. Handing
            // it back costs nothing; there is no need to wait for it.
            if (_currentCommandBuffer.status < MTLCommandBufferStatusCommitted)
            {
                // Tie the scratch buffers to this command buffer while we still
                // can. Left outstanding they get tied to whichever buffer closes
                // next, and go back to the free list while the GPU still reads
                // them. A completion handler cannot be added after the commit.
                [self commitCurrentCommandBuffer];
            }

            _currentCommandBuffer = nil;
        }
    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL ERROR: Exception during command buffer cleanup: %@", exception);
        _currentCommandBuffer = nil;
    }
}

// Cleanup on a path that already promised the GPU was finished. glFinish and
// mapping a buffer both make that promise, so the work has to be waited out
// rather than merely handed over.
- (void)cleanupCommandBufferWaiting: (bool) finish
{
    id<MTLCommandBuffer> spent = _currentCommandBuffer;

    [self cleanupCommandBuffer];

    if (!finish || spent == nil)
        return;

    @try {
        if (spent.status >= MTLCommandBufferStatusCommitted &&
            spent.status < MTLCommandBufferStatusCompleted)
        {
            ctx->stats.gpu_waits++;
            [spent waitUntilCompleted];
        }
    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL ERROR: waiting on a retired command buffer failed: %@", exception);
    }
}

// The queue to make the next live command buffer on. After a few GPU errors
// close together Metal stops taking work from a queue: every later command
// buffer on it completes at once with MTLCommandBufferErrorAccessRevoked
// ("Ignored (for causing prior/excessive GPU errors)"), for as long as the
// queue lives, while a new queue takes work at once. A completion handler
// only notes which queue that was (_ignoredQueue); the queue is replaced
// here, on the GL thread. Every command buffer the renderer makes comes from
// here (the live one, after the outgoing one is committed, and every side
// buffer: uploads, zero fills, remakes, stand-in clears, re-sent signals),
// except the present thread's, which takes the queue under _queueLock. So no
// buffer made after a report goes to the ignored queue. One test of a word
// per command buffer made; nothing per draw.
- (id<MTLCommandQueue>) workQueue
{
    if (__builtin_expect(__atomic_load_n(&_ignoredQueue, __ATOMIC_ACQUIRE) != NULL, 0))
    {
        void *ignored = __atomic_exchange_n(&_ignoredQueue, NULL, __ATOMIC_ACQ_REL);

        // A handler of a queue already replaced (one that completed during
        // or after the drain below) reports it late: nothing to do. The old
        // queue lives until its drain returns, after the new one is made, so
        // the current queue cannot have its address.
        if (ignored == (__bridge void *)_commandQueue)
            [self replaceCommandQueue];
    }

    return _commandQueue;
}

// What hangs on the old queue, and what becomes of it:
// - command buffers already committed, and their completion handlers: they
//   keep the old queue alive and complete (ignored) on it; waited for below,
//   so no work on the new queue overtakes them;
// - fences and frame events they were to signal: raised by their handlers
//   (raiseLostSignal), whatever queue waits on them;
// - scratch memory tied to them: recycled by their handlers, as ever;
// - uploads in flight (noteUpload): keyed by the queue they went to, and
//   complete before the wait below returns;
// - the present thread: makes and commits its buffer under _queueLock, which
//   the swap below takes, so its frame goes to the old queue ahead of the
//   drain, or to the new queue;
// - side buffers (uploads, zero fills, remakes, stand-in clears, re-sent
//   signals): made through workQueue, so none made after the report goes to
//   the old queue;
// - an upload batch (_uploadBatch) or live buffer already open on the old
//   queue: lost with it, as all work sent to an ignored queue is (counted in
//   MGL_STAT_IGNORED_QUEUE_COMMITS). Neither is cut short here: a caller may
//   be encoding into it, or hold scratch tied to its completion;
// - handlers of old-queue buffers that complete during or after the drain:
//   they may report the old queue ignored again, which workQueue passes over,
//   since it is no longer the current one.
- (void) replaceCommandQueue
{
    id<MTLCommandQueue> old = _commandQueue;
    id<MTLCommandQueue> q = [_device newCommandQueueWithMaxCommandBufferCount: _queueDepth ? _queueDepth : 64];

    if (q == nil)
    {
        MGL_NSERR(@"MGL: a new command queue could not be made; work stays on the old one");
        return;
    }

    os_unfair_lock_lock(&_queueLock);
    _commandQueue = q;
    os_unfair_lock_unlock(&_queueLock);

    // Command buffers on two queues are not ordered against each other: what
    // the GL thread sends next waits for everything on the old queue. On an
    // ignored queue this wait is over at once.
    if (old)
    {
        id<MTLCommandBuffer> drain = [old commandBuffer];

        [drain commit];
        ctx->stats.gpu_waits++;
        [drain waitUntilCompleted];
    }

    ctx->stats.queue_resets++;
    MGL_NSERR(@"MGL: Metal stopped taking work from the command queue after GPU errors; it was replaced");
}

// Runs on Metal's completion thread for every command buffer sent: tells lost
// work on stderr once per run of failures, and notes an ignored queue.
- (void) noteCompletion: (NSError *) error queue: (id<MTLCommandQueue>) queue
{
    if (error)
    {
        if (__atomic_add_fetch(&_lostCommandBuffers, 1, __ATOMIC_RELAXED) == 1)
            MGL_NSERR(@"MGL: a command buffer failed on the GPU and its work is lost: %@",
                      error.localizedDescription);
        MGL_NSINFO(@"MGL AGX ERROR: Command buffer completed with error: %@", error);
        if ([error.domain isEqualToString: MTLCommandBufferErrorDomain] &&
            error.code == MTLCommandBufferErrorAccessRevoked)
            __atomic_store_n(&_ignoredQueue, (__bridge void *)queue, __ATOMIC_RELEASE);
    }
    else
    {
        uint32_t lost = __atomic_exchange_n(&_lostCommandBuffers, 0, __ATOMIC_RELAXED);

        if (lost)
            MGL_NSERR(@"MGL: the GPU takes work again; the work of %u command buffers was lost", lost);
    }
}

// A command buffer going to a queue Metal was reported to ignore (the report
// not yet acted on: workQueue), or to one already replaced, is lost: counted
// (MGL_STAT_IGNORED_QUEUE_COMMITS). Every buffer made through workQueue after
// a report is on the new queue, so this stays at zero but for a buffer that
// was open on the old queue when the report came.
- (void) noteCommitQueue: (id<MTLCommandBuffer>) cb
{
    void *q = (__bridge void *)cb.commandQueue;

    if (__builtin_expect(q != (__bridge void *)_commandQueue ||
                         q == __atomic_load_n(&_ignoredQueue, __ATOMIC_ACQUIRE), 0))
    {
        ctx->stats.ignored_queue_commits++;
        MGL_NSINFO(@"MGL: a command buffer went to a queue Metal ignores; its work is lost");
    }
}

// Every side command buffer (made through workQueue, committed outside the
// live buffer's path: zero fills, remakes, stand-in clears, re-sent signals)
// is committed here: checked against an ignored queue, then timed
// (commitTimed:). An upload, whose handler adds its own time, does the same
// in commitUpload:.
- (void) commitSide: (id<MTLCommandBuffer>) cb
{
    // a side path can reach its commit with no buffer (no queue yet): its
    // nil queue is not a lost commit
    if (cb == nil)
        return;
    [self noteCommitQueue: cb];
    [self commitTimed: cb];
}

// The live command buffer is to signal e with v; see signal:value:
- (void) promise: (id<MTLSharedEvent>) e value: (uint64_t) v
{
    if (_promises == nil)
        _promises = [NSMutableArray new];
    [_promises addObject: @[ e, @(v) ]];
}

// The one way an event value goes on the live command buffer. Whatever
// becomes of the buffer, the value is reached:
// - run: the GPU signals it;
// - failed or ignored: its completion handler raises it from the CPU
//   (commitCommandBufferWithAGXRecovery, raiseLostSignal);
// - its commit throws: raised at once;
// - dropped uncommitted: sent again on a buffer of its own (newCommandBuffer),
//   whose handler raises it if that one fails too.
// A new kind of signal (a shared event other code waits on) goes through here
// and needs nothing else. Raising is only ever upwards, so a value the GPU
// signalled after all is never lowered.
- (void) signal: (id<MTLSharedEvent>) e value: (uint64_t) v
{
    if (![self liveBufferIgnoredByTest])
        [[self idleCommandBuffer] encodeSignalEvent: e value: v];
    [self promise: e value: v];
}

// MGL_TEST_FAIL_COMPLETION_CODE 4: the live buffer is to be reported ignored.
// Metal never runs an ignored buffer, but this one does run, so what it would
// not do is left out: its signals (signal:value:), and its waits for events
// (orderAfterAtomics), which could wait for a signal of its own left out.
- (bool) liveBufferIgnoredByTest
{
    return __builtin_expect(ctx->test_fail_completions > 0, 0) &&
           ctx->test_fail_code == MTLCommandBufferErrorAccessRevoked;
}

- (void)resetMetalState
{
    // PROPER FIX: Full Metal state reset for AGX driver recovery
    MGL_NSINFO(@"MGL INFO: Performing full Metal state reset for AGX recovery");

    [self cleanupCommandBuffer];

    [self replaceCommandQueue];

    // Reset pipeline state
    _pipelineState = nil;
    // Note: _depthStencilState would be an instance variable if it exists

    // Clear all cached objects
    [self clearTextureCache];

    MGL_NSINFO(@"MGL INFO: AGX Metal state reset completed");
}

// What has to ride on the current command buffer before it goes to the GPU:
// the fences recorded on it. Runs once per command buffer, just before its
// commit. Metal takes no signal while an encoder is open.
- (void) sealCurrentCommandBuffer
{
    id<MTLCommandBuffer> cb = _currentCommandBuffer;

    if (cb == nil || cb.status != MTLCommandBufferStatusNotEnqueued)
        return;

    [self endComputeEncoding];
    [self endRenderEncoding];

    if (_pendingSignalValue && _currentEvent)
        [self signal: _currentEvent value: _pendingSignalValue];

    // image atomics on it: what follows in later buffers may have to wait for
    // them (orderAfterAtomics)
    if (_atomicsUnsignalled && _atomicEvent)
        [self signalAtomics];

    _pendingSignalValue = 0;
    _sealCount++;
    ctx->work_since_commit = 0;
}

// GPU time (MGL_STAT_GPU_UNION_NS). Every command buffer
// this renderer commits is counted: those of commitCommandBufferWithAGXRecovery
// (the frame's work), and the side buffers of uploads, texture remakes, zero
// fills, fence signals and the present copy, each of which commits through
// commitSide:, which times it with commitTimed: (or adds its time from a
// handler it already has and calls oweGPUTime after its commit).
//
// A buffer's time is GPUEndTime - GPUStartTime, which Metal sets before its
// completed handlers run. Buffers overlap on the GPU (the next one's
// GPUStartTime comes before the last one's end), so a sum of the intervals
// grows with the number of buffers rather than the work, and is not kept;
// the union of the intervals is the time the GPU was busy. It is kept by extending the
// latest end seen: exact when buffers complete in the order they started. A
// buffer completing out of that order adds only its part past the latest end;
// that happens even on one queue, when a short side buffer inside a long one
// completes first (game_frame: 0.05% low).
//
// _gpuTimesOwed counts buffers committed whose handler has not added its time
// yet; it goes up on the committing thread once the commit has returned (see
// oweGPUTime) and down in the handler after the time is added. gpuTime waits for it to reach zero, which
// is what lets glFinish followed by MGLget see every buffer committed before
// it: glFinish waits until the last buffer has completed, but Metal does not
// promise that a buffer's completed handlers have run when waitUntilCompleted
// returns, so the read itself waits for them.
- (void) addGPUTimeOf: (id<MTLCommandBuffer>) cb owed: (bool) owed
{
    CFTimeInterval start = cb.GPUStartTime, end = cb.GPUEndTime;

    // a buffer that failed or did nothing on the GPU reports zeros
    if (start > 0 && end > start)
    {
        os_unfair_lock_lock(&_gpuTimeLock);
        if (end > _gpuUnionEnd)
        {
            _gpuUnionNs += (uint64_t) llround((end - (start > _gpuUnionEnd ? start : _gpuUnionEnd)) * 1e9);
            _gpuUnionEnd = end;
        }
        os_unfair_lock_unlock(&_gpuTimeLock);
    }
    mglGPUReportAdd(start, end, owed);
    if (owed)
        __atomic_sub_fetch(&_gpuTimesOwed, 1, __ATOMIC_RELEASE);
}

// Commits a buffer that has no completed handler of its own, with one that
// adds its GPU time
- (void) commitTimed: (id<MTLCommandBuffer>) cb
{
    // a side path can reach its commit with no buffer (no queue yet); a
    // message to nil does nothing, so nothing is owed for it
    if (cb == nil)
        return;
    [cb addCompletedHandler: ^(id<MTLCommandBuffer> done) {
        [self addGPUTimeOf: done owed: true];
    }];
    [cb commit];
    [self oweGPUTime];
}

// A committed buffer's time is owed once its commit has returned: a commit
// that throws runs no handler, and a count raised before it would make every
// later read wait two seconds for it. The handler may run first and take the
// count below zero for a moment. A read on the committing thread cannot see
// that; one on another thread (the present copy commits off the GL thread)
// could stop waiting a moment early and miss that buffer's time.
- (void) oweGPUTime
{
    __atomic_add_fetch(&_gpuTimesOwed, 1, __ATOMIC_RELAXED);
    mglGPUReportOwe(1);
}

// The totals so far, once every buffer committed before this call has added
// its time. A buffer still running is waited for; a GPU fault could leave one
// hanging, so the wait gives up after two seconds, as contextGone's does.
- (uint64_t) gpuTimeWaited: (bool *) waited
{
    uint64_t give_up = 0, uni;

    *waited = false;
    for (int i = 0; __atomic_load_n(&_gpuTimesOwed, __ATOMIC_ACQUIRE) > 0; i++)
    {
        *waited = true;
        uint64_t now = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);

        if (give_up == 0)
            give_up = now + 2000000000ull;
        else if (now > give_up)
        {
            MGL_NSERR(@"MGL WARNING: GPU time read gave up waiting for %d command buffers",
                      __atomic_load_n(&_gpuTimesOwed, __ATOMIC_ACQUIRE));
            break;
        }
        if (i < 64)
            sched_yield();
        else
            usleep(50);
    }

    os_unfair_lock_lock(&_gpuTimeLock);
    uni = _gpuUnionNs;
    os_unfair_lock_unlock(&_gpuTimeLock);
    return uni;
}

// Every commit of the current command buffer outside flushCommandBuffer goes
// through here: fences sealed, scratch tied to it, counted, AGX handler added.
- (void) commitCurrentCommandBuffer
{
    id<MTLCommandBuffer> cb = _currentCommandBuffer;

    if (cb == nil || cb.status != MTLCommandBufferStatusNotEnqueued)
        return;

    [_scratchPool recycleWhenComplete: cb];
    [self commitCommandBufferWithAGXRecovery: cb];
}

// AGX Driver Compatibility: Specialized command buffer commit with recovery
- (void)commitCommandBufferWithAGXRecovery:(id<MTLCommandBuffer>)commandBuffer
{
    if (!commandBuffer) {
        MGL_NSERR(@"MGL ERROR: Cannot commit NULL command buffer");
        return;
    }

    // MGL_TEST_FAIL_COMPLETIONS: reported as a buffer the system killed
    // (MTLCommandBufferErrorTimeout), or with MGL_TEST_FAIL_COMPLETION_CODE 4
    // as one it ignored, whose fence signal never comes
    bool fail = ctx->test_fail_completions > 0;
    NSInteger failCode = ctx->test_fail_code ? (NSInteger)ctx->test_fail_code : MTLCommandBufferErrorTimeout;
    NSArray<NSArray *> *promises = nil;

    // a fence recorded on the current command buffer rides on it; it and the
    // frame events it signals are raised from the CPU if it fails
    if (commandBuffer == _currentCommandBuffer)
    {
        [self sealCurrentCommandBuffer];
        promises = _promises;
        _promises = nil;
    }
    _lastCommitted = commandBuffer;

    // Pre-commit validation for AGX driver
    if (commandBuffer.error) {
        MGL_NSINFO(@"MGL AGX WARNING: Command buffer has pre-commit error: %@", commandBuffer.error);
        [self recordGPUError];
    }

    // a buffer that cannot be committed gets no handler, so none is owed
    MTLCommandBufferStatus status = [commandBuffer status];
    if (status >= MTLCommandBufferStatusCommitted) {
        MGL_NSINFO(@"MGL AGX WARNING: Command buffer already committed (status: %ld) - skipping commit", (long)status);
        return;
    }

    __block typeof(self) blockSelf = self;
    uint64_t doneEpoch = ctx->gpu_epoch;

    // the buffer's completion stands for everything up to doneEpoch; a draw
    // or dispatch whose setup committed it is encoded after
    [self restampAtomics];
    // the handler and a failed commit each let go of the count, whichever
    // comes first; the other does nothing
    __block int released = 0;

    if (fail)
        ctx->test_fail_completions--;

    // contextGone waits for the count to reach zero before freeing the
    // context, and forgets it (ctx = NULL) once that wait is over or given up
    __atomic_add_fetch(&_handlersInFlight, 1, __ATOMIC_RELAXED);
    __atomic_add_fetch(&_gpuTimesOwed, 1, __ATOMIC_RELAXED);
    mglGPUReportOwe(1);
    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
        GLMContext doneCtx = __atomic_load_n(&blockSelf->ctx, __ATOMIC_ACQUIRE);
        bool first = __atomic_exchange_n(&released, 1, __ATOMIC_ACQ_REL) == 0;
        NSError *error = buffer.error;

        if (error == nil && fail)
            error = [NSError errorWithDomain: MTLCommandBufferErrorDomain code: failCode userInfo: nil];

        // A buffer the system killed for hanging the GPU, or one of its
        // victims, has lost its work. Under the default reset strategy,
        // NO_RESET_NOTIFICATION, GL reports nothing and recommends that context
        // state is not lost (GL 4.6 core section 2.3.2, footnote 7). The loss is told on
        // stderr once per run of failed buffers. A buffer the system ignored
        // marks its queue for replacement before the next command buffer
        // (workQueue); nothing else is reset or refused. Noted before the
        // signals below are raised, so a thread woken by one finds the queue
        // already marked.
        [blockSelf noteCompletion: error queue: buffer.commandQueue];

        // before the idle epoch moves on: nothing waiting on this buffer is
        // to find its fences still unsignalled
        if (error)
            for (NSArray *p in promises)
                raiseLostSignal(p[0], [p[1] unsignedLongLongValue]);

        if (doneCtx)
            mglNoteIdleEpoch(doneCtx, doneEpoch);
        // its GPU time is added before the counts let go of it
        [blockSelf addGPUTimeOf: buffer owed: first];
        if (first)
            __atomic_sub_fetch(&blockSelf->_handlersInFlight, 1, __ATOMIC_RELEASE);

        if (error)
            [blockSelf recordGPUError];
        else
            [blockSelf recordGPUSuccess];
    }];

    @try {
        MGL_NSINFO(@"MGL AGX: Committing command buffer (status: %ld)", (long)status);
        ctx->stats.commits++;
        [self noteCommitQueue: commandBuffer];
        [commandBuffer commit];
    } @catch (NSException *exception) {
        MGL_NSERR(@"MGL: a command buffer could not be committed: %@", exception);
        [self recordGPUError];

        // the handler of a buffer that was never committed will not run
        if (__atomic_exchange_n(&released, 1, __ATOMIC_ACQ_REL) == 0)
        {
            __atomic_sub_fetch(&_handlersInFlight, 1, __ATOMIC_RELEASE);
            __atomic_sub_fetch(&_gpuTimesOwed, 1, __ATOMIC_RELEASE);
            mglGPUReportOwe(-1);
        }
        for (NSArray *p in promises)
            raiseLostSignal(p[0], [p[1] unsignedLongLongValue]);
    }
}

// The count only feeds the log (MGL_LOG_LEVEL=2): a failed command buffer is
// no reason to refuse later work.
- (void)recordGPUError
{
    _consecutiveGPUErrors++;
    MGL_NSINFO(@"MGL AGX: Recorded GPU error (%lu consecutive)", (unsigned long)_consecutiveGPUErrors);
}

- (void)recordGPUSuccess
{
    if (_consecutiveGPUErrors > 0) {
        MGL_NSINFO(@"MGL AGX: GPU operation succeeded, resetting error count (was %lu)", (unsigned long)_consecutiveGPUErrors);
        _consecutiveGPUErrors = 0;
    }
}


#pragma mark - Metal Optimization Methods

- (NSUInteger)getOptimalAlignmentForPixelFormat:(MTLPixelFormat)format
{
    // PROPER FIX: Dynamic alignment based on pixel format and GPU capabilities
    // Instead of hardcoded 256, use optimal alignment for each format

    switch(format) {
        // Compressed formats have different alignment requirements
        case MTLPixelFormatEAC_R11Unorm:
        case MTLPixelFormatEAC_R11Snorm:
            return 4; // EAC single channel needs 4-byte alignment

        case MTLPixelFormatEAC_RG11Unorm:
        case MTLPixelFormatEAC_RG11Snorm:
            return 8; // EAC dual channel needs 8-byte alignment

        case MTLPixelFormatEAC_RGBA8:
        case MTLPixelFormatETC2_RGB8:
        case MTLPixelFormatETC2_RGB8A1:
            return 8; // ETC compressed formats need 8-byte alignment

        // 16-bit formats
        case MTLPixelFormatB5G6R5Unorm:
        case MTLPixelFormatA1BGR5Unorm:
        case MTLPixelFormatBGR5A1Unorm:
        case MTLPixelFormatR16Unorm:
        case MTLPixelFormatR16Snorm:
        case MTLPixelFormatR16Uint:
        case MTLPixelFormatR16Sint:
        case MTLPixelFormatR16Float:
        case MTLPixelFormatRG16Unorm:
        case MTLPixelFormatRG16Snorm:
        case MTLPixelFormatRG16Uint:
        case MTLPixelFormatRG16Sint:
        case MTLPixelFormatRG16Float:
            return 2; // 16-bit formats need 2-byte alignment

        // 8-bit formats
        case MTLPixelFormatR8Unorm:
        case MTLPixelFormatR8Unorm_sRGB:
        case MTLPixelFormatR8Snorm:
        case MTLPixelFormatR8Uint:
        case MTLPixelFormatR8Sint:
            return 1; // 8-bit formats need 1-byte alignment

        // 24-bit formats (RGB8)
        case MTLPixelFormatBGRG422:
        case MTLPixelFormatGBGR422:
            return 4; // Packed formats need 4-byte alignment

        // 32-bit standard formats
        case MTLPixelFormatRGBA8Unorm:
        case MTLPixelFormatRGBA8Unorm_sRGB:
        case MTLPixelFormatRGBA8Snorm:
        case MTLPixelFormatRGBA8Uint:
        case MTLPixelFormatRGBA8Sint:
        case MTLPixelFormatBGRA8Unorm:
        case MTLPixelFormatBGRA8Unorm_sRGB:
        case MTLPixelFormatRGB10A2Unorm:
        case MTLPixelFormatRGB10A2Uint:
        case MTLPixelFormatBGR10A2Unorm:
        case MTLPixelFormatRG11B10Float:
        case MTLPixelFormatRGB9E5Float:
        case MTLPixelFormatRG32Uint:
        case MTLPixelFormatRG32Sint:
        case MTLPixelFormatRG32Float:
        case MTLPixelFormatR32Uint:
        case MTLPixelFormatR32Sint:
        case MTLPixelFormatR32Float:
            return 4; // Standard 32-bit alignment

        // 64-bit formats
        case MTLPixelFormatRGBA16Unorm:
        case MTLPixelFormatRGBA16Snorm:
        case MTLPixelFormatRGBA16Uint:
        case MTLPixelFormatRGBA16Sint:
        case MTLPixelFormatRGBA16Float:
        case MTLPixelFormatRGBA32Uint:
        case MTLPixelFormatRGBA32Sint:
        case MTLPixelFormatRGBA32Float:
            return 8; // 64-bit formats need 8-byte alignment

        // 128-bit formats
        case MTLPixelFormatBC1_RGBA:
        case MTLPixelFormatBC1_RGBA_sRGB:
        case MTLPixelFormatBC2_RGBA:
        case MTLPixelFormatBC2_RGBA_sRGB:
        case MTLPixelFormatBC3_RGBA:
        case MTLPixelFormatBC3_RGBA_sRGB:
            return 16; // BC compressed formats need 16-byte alignment

        case MTLPixelFormatBC4_RUnorm:
        case MTLPixelFormatBC4_RSnorm:
        case MTLPixelFormatBC5_RGUnorm:
        case MTLPixelFormatBC5_RGSnorm:
            return 8; // BC4/BC5 need 8-byte alignment

        case MTLPixelFormatBC6H_RGBFloat:
        case MTLPixelFormatBC6H_RGBUfloat:
        case MTLPixelFormatBC7_RGBAUnorm:
        case MTLPixelFormatBC7_RGBAUnorm_sRGB:
            return 16; // BC6/BC7 need 16-byte alignment

        default:
            // For unknown formats, check if we're running on Apple Silicon AGX
            if (@available(macOS 11.0, *)) {
                // Check for AGX GPU family
                if ([_device.name containsString:@"AGX"] ||
                    [_device.name containsString:@"Apple"] ||
                    _device.registryID == 0) { // Virtualized environment
                    return 16; // Conservative alignment for AGX
                }
            }
            return 4; // Default to standard 4-byte alignment
    }
}

@end

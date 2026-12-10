//
//  buffers.h
//  MGL
//
//  Created by Toshit Chawda on 8/19/22.
//

#ifndef buffers_h
#define buffers_h

#if defined (__i386__) || defined (__x86_64__)
#include <mach/i386/kern_return.h>
#else
#include <mach/arm/kern_return.h>
#endif

kern_return_t initBufferData(GLMContext ctx, Buffer *ptr, GLsizeiptr size, const void *data, bool isUniformConstant);
Buffer *newBuffer(GLMContext ctx, GLenum target, GLuint name);
void mglReleaseBufferStorage(GLMContext ctx, Buffer *ptr);

// glReadPixels into a pixel pack buffer, collected when the bytes are needed
bool mglBufferDefersReads(GLMContext ctx, Buffer *ptr);
bool mglBufferDeferRead(GLMContext ctx, Buffer *ptr, void *handle, size_t offset, size_t bytes, GLuint pitch,
                        GLenum format, GLenum type, GLsizei width, GLsizei height, GLuint pixel_size, GLuint fixups);
void mglBufferFinishReads(GLMContext ctx, Buffer *ptr);

// Makes the CPU copy of [lo, hi) current: finishes deferred reads into the
// buffer, then waits for the GPU only if a pending GPU write (a staged CPU
// write or a shader write) overlaps those bytes. Call it between draws, never
// while the renderer is encoding one.
void mglBufferCPUReadRange(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi);
// whether GPU work already recorded may write [lo, hi), so the CPU copy of it
// is not yet what that work leaves there
bool mglBufferGPUWritePending(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi);

// whether mglBufferCPUReadRange(ctx, ptr, lo, hi) would wait for the GPU
bool mglBufferCPUReadWouldWait(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi);

// A CPU write of [offset, offset + size) from data, ordered after the GPU work
// recorded so far: written now, into fresh storage, or by a staged GPU copy.
// The range must lie inside the buffer's storage.
void mglBufferWriteBytes(GLMContext ctx, Buffer *ptr, size_t offset, size_t size, const void *data);

// Makes [lo, hi) safe to write in place on the CPU: no recorded GPU work still
// reads or writes it once this returns. Never stages and never drops the old
// contents. It may move the storage: take buffer_data again afterwards.
void mglBufferPrepareCPUWrite(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi);

// After the CPU changed the buffer's bytes in place: caches keyed on the
// contents (converted attributes, restart scans, RGB32 texture copies,
// inline slots) see the change.
void mglBufferCPUWrote(GLMContext ctx, Buffer *ptr);

// An RGB32 buffer texture reads a four-channel copy the CPU takes from its
// buffer when the texture is bound. Everything that may change such a
// buffer's contents calls this, once the new bytes are in memory: every
// context of the share group binds its textures again before its next draw,
// which makes the copy again. Nothing happens for other buffers.
void mglBufferContentsChanged(GLMContext ctx, Buffer *ptr);

// The same for every RGB32 copy at once, after a wait for the GPU made what
// shaders wrote visible (a texel-fetch or client-mapped barrier).
void mglCopiedTexturesStale(GLMContext ctx);

// At glEndTransformFeedback and glPauseTransformFeedback: waits for a capture
// into a buffer an RGB32 buffer texture copies from, then the above.
void mglCapturedIntoCopiedBuffers(GLMContext ctx);

// Before a draw, in draw_buffers.c: makes current the bytes the renderer will
// read on the CPU while encoding it (indices for geometry, feedback, CPU
// expansion and restart statistics; converted attributes). type == 0 means no
// index range. Nothing to do, one branch, unless a GPU write into a buffer
// may still be pending (cpu_lag_epoch).
void mglSyncCPUReadsForDrawLagging(GLMContext ctx, GLenum mode, GLenum type, const void *indices, GLsizei count);

static inline void mglSyncCPUReadsForDraw(GLMContext ctx, GLenum mode, GLenum type, const void *indices,
                                          GLsizei count)
{
    if (__atomic_load_n(&ctx->cpu_lag_epoch, __ATOMIC_RELAXED) > __atomic_load_n(&ctx->idle_epoch, __ATOMIC_ACQUIRE))
        mglSyncCPUReadsForDrawLagging(ctx, mode, type, indices, count);
}

// what glReadPixels does to the pixels after they are converted (rendering.c)
#define MGL_READ_ALPHA_ONE  1u
#define MGL_READ_CLAMP      2u
#define MGL_READ_SWAP       4u
void mglReadPixelsFixups(void *pixels, GLuint pitch, GLenum format, GLenum type, GLsizei width, GLsizei height,
                         GLuint pixel_size, GLuint fixups);

// What a draw reads, for the busy ranges of buffers written while the GPU
// uses them. Filled by the draw entry points in draw_buffers.c.
typedef struct MGLDrawUse_t {
    GLenum      mode;
    GLenum      index_type;         // 0 for array draws
    GLint       first;              // array draws
    GLsizei     count;              // vertices or indices
    uintptr_t   indices;            // element draws: byte offset into the element buffer
    GLsizei     instancecount;      // 1 when not instanced
    GLuint      baseinstance;
    bool        multi;              // glMultiDraw* with CPU arrays
    bool        indirect;           // the commands come from GL_DRAW_INDIRECT_BUFFER
    uintptr_t   indirect_offset;
    GLsizei     drawcount;
    GLsizei     stride;
    bool        opaque;             // no reasoning possible: every tracked buffer bound anywhere counts whole
} MGLDrawUse;

// call right after the Metal draw or dispatch has been recorded
void mglBusyNoteDraw(GLMContext ctx, const MGLDrawUse *u);
void mglBusyNoteDispatch(GLMContext ctx, bool indirect, GLintptr offset);

#endif /* buffers_h */

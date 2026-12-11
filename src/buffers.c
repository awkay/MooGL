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
 * buffers.c
 * MGL
 *
 */

#include <mach/mach_vm.h>
#include <mach/mach_init.h>
#include <mach/vm_map.h>
#include <limits.h>
#include <stdlib.h>
#include <unistd.h>
#include <stdint.h>

#include "glm_context.h"
#include "buffers.h"
#include "pixel_utils.h"
#include "mgl_format_table.h"
#include "pixel_convert.h"
#include "mgl_safety.h"
#include "mgl_log.h"
#include "primitive_expand.h"

// Used to recover from a corrupted context pointer (e.g. small non-NULL values like 0x2f)
extern void mgl_lazy_init(void);
extern __thread GLMContext _ctx;

#pragma mark Utility Functions

GLuint bufferIndexFromTarget(GLMContext ctx, GLenum target)
{
    switch(target)
    {
        case GL_ARRAY_BUFFER: return _ARRAY_BUFFER;
        case GL_ELEMENT_ARRAY_BUFFER: return _ELEMENT_ARRAY_BUFFER;
        case GL_UNIFORM_BUFFER: return _UNIFORM_BUFFER;
        case GL_TEXTURE_BUFFER: return _TEXTURE_BUFFER;
        case GL_TRANSFORM_FEEDBACK_BUFFER: return _TRANSFORM_FEEDBACK_BUFFER;
        case GL_QUERY_BUFFER: return _QUERY_BUFFER;
        case GL_PIXEL_PACK_BUFFER: return _PIXEL_PACK_BUFFER;
        case GL_PIXEL_UNPACK_BUFFER: return _PIXEL_UNPACK_BUFFER;
        case GL_ATOMIC_COUNTER_BUFFER: return _ATOMIC_COUNTER_BUFFER;
        case GL_COPY_READ_BUFFER: return _COPY_READ_BUFFER;
        case GL_COPY_WRITE_BUFFER: return _COPY_WRITE_BUFFER;
        case GL_DISPATCH_INDIRECT_BUFFER: return _DISPATCH_INDIRECT_BUFFER;
        case GL_PARAMETER_BUFFER: return _PARAMETER_BUFFER;
        case GL_DRAW_INDIRECT_BUFFER: return _DRAW_INDIRECT_BUFFER;
        case GL_SHADER_STORAGE_BUFFER: return _SHADER_STORAGE_BUFFER;

        default:
            break;
    }

    // callers gate on checkTarget, so this means an unsupported target slipped through
    return 0xFFFFFFFF;
}

uint64_t mglBindSerialLast = 0;

uint64_t mglNextBindSerial(void)
{
    return __atomic_add_fetch(&mglBindSerialLast, 1, __ATOMIC_RELAXED);
}

Buffer *newBuffer(GLMContext ctx, GLenum target, GLuint name)
{
    Buffer *ptr;

    ptr = (Buffer *)malloc(sizeof(Buffer));

    if (ptr == NULL)
    {
        MGL_ERR("MGL Error: %s: out of memory allocating a Buffer\n", __FUNCTION__);
        ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, NULL);
    }

    bzero(ptr, sizeof(Buffer));
    ptr->data.bind_serial = mglNextBindSerial();

    static uint64_t next_uid;
    ptr->uid = __atomic_add_fetch(&next_uid, 1, __ATOMIC_RELAXED);

    ptr->name = name;
    ptr->target = target;
    ptr->usage = GL_STATIC_DRAW;   // GL's starting value, before any glBufferData
    ptr->access = GL_READ_WRITE;

    // create buffers doesn't provide a target
    if (target)
    {
        ptr->index = bufferIndexFromTarget(ctx, target);
    }

    return ptr;
}

// A glReadPixels into a pixel pack buffer is the way to read pixels without
// waiting for them: the application collects the bytes a frame or two later.
// So the copy is only recorded, and the bytes are brought into the buffer the
// first time something could see them -- a read, a write, a map, or the buffer
// being used for anything but packing. Project Zomboid's Viewpoint mod reads
// several pixels this way each frame, and every one waited for the GPU.
typedef struct PendingRead_t {
    struct PendingRead_t *next;
    uint64_t    owner_id;   // busyId() of the context whose renderer recorded the read
    void        *handle;
    size_t      offset, bytes;
    GLuint      pitch, pixel_size, fixups;
    GLenum      format, type;
    GLsizei     width, height;
} PendingRead;

#define MGL_PENDING_READS_MAX 16

static uint64_t busyId(GLMContext ctx);

static PendingRead *landReads(GLMContext ctx, Buffer *ptr, PendingRead *r);

// a landing on this thread, which a nested one must not wait for
static __thread int landingDepth;

static void waitForLandings(Buffer *ptr)
{
    while (landingDepth == 0 && __atomic_load_n(&ptr->pending_landing, __ATOMIC_ACQUIRE) > 0)
        usleep(50);
}

// Reads are deferred only while a context is alone in its group, but ones
// left from then can be landed by two contexts on two threads at once, which
// would take the same list and release each handle twice. So the list is
// taken whole under the group's lock, and the buffer counted as landing; the
// lock is let go before the bytes arrive, since that may wait for the GPU and
// every hash lookup of another context takes the same lock. With company an
// empty list does not mean the bytes are there: another context may be
// landing them, and the count is what waits for it. A context alone with no
// reads waiting skips all of it.
void mglBufferFinishReads(GLMContext ctx, Buffer *ptr)
{
    MGLShareGroup *g = ctx->state.share;
    PendingRead *r, *left;

    if (g == NULL)
    {
        PendingRead **tail;

        r = ptr->pending_reads;
        ptr->pending_reads = NULL;
        left = landReads(ctx, ptr, r);
        for (tail = &left; *tail; tail = &(*tail)->next)
            ;
        *tail = ptr->pending_reads;
        ptr->pending_reads = left;
        return;
    }

    if (__atomic_load_n(&ptr->pending_reads, __ATOMIC_ACQUIRE) == NULL &&
        __atomic_load_n(&g->context_count, __ATOMIC_ACQUIRE) < 2)
        return;

    pthread_mutex_lock(&g->lock);
    r = ptr->pending_reads;
    ptr->pending_reads = NULL;
    if (r)
        __atomic_add_fetch(&ptr->pending_landing, 1, __ATOMIC_ACQ_REL);
    pthread_mutex_unlock(&g->lock);

    if (r == NULL)
    {
        waitForLandings(ptr);
        return;
    }

    landingDepth++;
    left = landReads(ctx, ptr, r);
    landingDepth--;

    // reads another context has still to send go back first, ahead of any
    // recorded meanwhile
    if (left)
    {
        PendingRead **tail = &left;

        pthread_mutex_lock(&g->lock);
        while (*tail)
            tail = &(*tail)->next;
        *tail = ptr->pending_reads;
        ptr->pending_reads = left;
        pthread_mutex_unlock(&g->lock);
    }

    __atomic_sub_fetch(&ptr->pending_landing, 1, __ATOMIC_ACQ_REL);
}

// Lands the list r, oldest first; returns the reads from the first that
// cannot land yet on.
static PendingRead *landReads(GLMContext ctx, Buffer *ptr, PendingRead *r)
{
    bool landed = false;

    while (r)
    {
        PendingRead *next = r->next;
        GLubyte *base = (GLubyte *)ptr->data.buffer_data;
        bool fits = base && r->offset <= ptr->data.buffer_size && r->bytes <= ptr->data.buffer_size - r->offset;
        void *at = fits ? base + r->offset : NULL;

        if (r->owner_id == busyId(ctx))
            ctx->mtl_funcs.mtlReadPixelsEnd(ctx, r->handle, at, r->pitch, r->format, r->type);
        // another context's read: until its owner sends the copy, GL does not
        // make it visible here (GL 4.6 section 5.3), and its renderer belongs
        // to another thread and may be gone
        else if (!ctx->mtl_funcs.mtlReadPixelsCollect(ctx, r->handle, at, r->pitch, r->format, r->type))
            break;

        if (fits)
            mglReadPixelsFixups(at, r->pitch, r->format, r->type, r->width, r->height, r->pixel_size, r->fixups);

        free(r);
        r = next;
        landed = true;
    }

    if (landed)
    {
        ptr->data.version++;
        ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
        ctx->state.dirty_bits |= DIRTY_BUFFER;
    }

    return r;
}

// the storage is going away, and the reads with it
static void dropPendingReads(GLMContext ctx, Buffer *ptr)
{
    MGLShareGroup *g = ctx->state.share;
    bool company = g && __atomic_load_n(&g->context_count, __ATOMIC_ACQUIRE) >= 2;
    PendingRead *r;

    // taken whole under the same lock a landing takes its list under, so
    // only one of them ever has it; a context alone needs no lock
    if (company)
        pthread_mutex_lock(&g->lock);
    r = ptr->pending_reads;
    ptr->pending_reads = NULL;
    if (company)
        pthread_mutex_unlock(&g->lock);

    // a landing on another thread is still writing into the storage
    if (company)
        waitForLandings(ptr);

    while (r)
    {
        PendingRead *next = r->next;

        // with no destination this only lets go of the handle; it never
        // reaches a renderer, so any context's table will do
        ctx->mtl_funcs.mtlReadPixelsEnd(ctx, r->handle, NULL, 0, 0, 0);
        free(r);
        r = next;
    }
}

// Whether a read into this pack buffer can be left for later: only while
// nothing but a CPU read or write of the buffer can see its contents.
bool mglBufferDefersReads(GLMContext ctx, Buffer *ptr)
{
    return ctx->mtl_funcs.mtlReadPixelsBegin && ctx->mtl_funcs.mtlReadPixelsEnd &&
           !ptr->beyond_pack && !ptr->mapped && SHARED(context_count) <= 1 &&
           !(ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_MAP_PERSISTENT_BIT));
}

bool mglBufferDeferRead(GLMContext ctx, Buffer *ptr, void *handle, size_t offset, size_t bytes, GLuint pitch,
                        GLenum format, GLenum type, GLsizei width, GLsizei height, GLuint pixel_size, GLuint fixups)
{
    PendingRead *r = (PendingRead *)calloc(1, sizeof *r), **tail = &ptr->pending_reads;
    int n = 0;

    if (r == NULL)
        return false;

    r->owner_id = busyId(ctx);
    r->handle = handle;
    r->offset = offset;
    r->bytes = bytes;
    r->pitch = pitch;
    r->format = format;
    r->type = type;
    r->width = width;
    r->height = height;
    r->pixel_size = pixel_size;
    r->fixups = fixups;

    // a context joining the group now could be landing this list already
    if (ctx->state.share)
        pthread_mutex_lock(&ctx->state.share->lock);
    for (; *tail; tail = &(*tail)->next)
        n++;
    *tail = r;
    if (ctx->state.share)
        pthread_mutex_unlock(&ctx->state.share->lock);

    // an application that never collects its reads should not keep them all
    if (n + 1 > MGL_PENDING_READS_MAX)
        mglBufferFinishReads(ctx, ptr);

    return true;
}

static void usedBeyondPack(GLMContext ctx, Buffer *ptr)
{
    ptr->beyond_pack = GL_TRUE;
    mglBufferFinishReads(ctx, ptr);
}

Buffer *getBuffer(GLMContext ctx, GLenum target, GLuint buffer)
{
    Buffer *ptr;

    ptr = (Buffer *)searchHashTable(&SHARED(buffer_table), buffer);

    if (!ptr)
    {
        ptr = newBuffer(ctx, target, buffer);

        insertHashElement(&SHARED(buffer_table), buffer, ptr);
    }

    if (ptr && target != GL_PIXEL_PACK_BUFFER)
        usedBeyondPack(ctx, ptr);

    return ptr;
}

Buffer *findBuffer(GLMContext ctx, GLuint buffer);

// a name glGenBuffers handed out gets its object the first time it is bound
Buffer *mglGeneratedBuffer(GLMContext ctx, GLuint buffer)
{
    Buffer *ptr = findBuffer(ctx, buffer);

    if (ptr == NULL && buffer < SHARED(buffer_table.current_name) && !isFreeName(&SHARED(buffer_table), buffer))
        ptr = getBuffer(ctx, GL_ARRAY_BUFFER, buffer);

    return ptr;
}

bool isBuffer(GLMContext ctx, GLuint buffer)
{
    Buffer *ptr;

    ptr = (Buffer *)searchHashTable(&SHARED(buffer_table), buffer);

    if (ptr)
        return true;

    return false;
}

Buffer *findBuffer(GLMContext ctx, GLuint buffer)
{
    Buffer *ptr;

    ptr = (Buffer *)searchHashTable(&SHARED(buffer_table), buffer);

    // a buffer reached by name can be put to any use
    if (ptr && !ptr->beyond_pack)
        usedBeyondPack(ctx, ptr);

    return ptr;
}

bool checkTarget(GLMContext ctx, GLenum target)
{
    switch(target)
    {
        case GL_ARRAY_BUFFER:
        case GL_ELEMENT_ARRAY_BUFFER:
        case GL_UNIFORM_BUFFER:
        case GL_TEXTURE_BUFFER:
        case GL_TRANSFORM_FEEDBACK_BUFFER:
        case GL_QUERY_BUFFER:
        case GL_PIXEL_PACK_BUFFER:
        case GL_PIXEL_UNPACK_BUFFER:
        case GL_ATOMIC_COUNTER_BUFFER:
        case GL_COPY_READ_BUFFER:
        case GL_COPY_WRITE_BUFFER:
        case GL_DISPATCH_INDIRECT_BUFFER:
        case GL_DRAW_INDIRECT_BUFFER:
        case GL_PARAMETER_BUFFER:
        case GL_SHADER_STORAGE_BUFFER:
            return true;
    }

    return false;
}

bool checkUsage(GLMContext ctx, GLenum usage)
{
    switch(usage)
    {
        case GL_STREAM_DRAW:
        case GL_STREAM_READ:
        case GL_STREAM_COPY:
        case GL_STATIC_DRAW:
        case GL_STATIC_READ:
        case GL_STATIC_COPY:
        case GL_DYNAMIC_DRAW:
        case GL_DYNAMIC_READ:
        case GL_DYNAMIC_COPY:
            return true;
    }

    return false;
}

static inline bool mgl_range_ok_glsize(GLintptr offset, GLsizeiptr size, GLsizeiptr total)
{
    if (offset < 0 || size < 0 || total < 0)
        return false;

    uint64_t uoffset = (uint64_t)offset;
    uint64_t usize = (uint64_t)size;
    uint64_t utotal = (uint64_t)total;

    if (uoffset > utotal)
        return false;
    if (usize > utotal - uoffset)
        return false;

    return true;
}

static inline bool mgl_range_ok_size_t(GLintptr offset, GLsizeiptr size, size_t total)
{
    if (offset < 0 || size < 0)
        return false;

    uint64_t uoffset = (uint64_t)offset;
    uint64_t usize = (uint64_t)size;
    uint64_t utotal = (uint64_t)total;

    if (uoffset > utotal)
        return false;
    if (usize > utotal - uoffset)
        return false;

    return true;
}

static inline GLMContext mgl_sanitize_ctx(GLMContext ctx, const char *func)
{
    // A valid heap pointer will never be a tiny value like 0x2f.
    if (ctx != NULL && (uintptr_t)ctx >= 0x10000u)
        return ctx;

    MGL_ERR("MGL ERROR: %s received invalid ctx=%p; attempting to recover\n", func, (void *)ctx);

    mgl_lazy_init();

    if (_ctx != NULL && (uintptr_t)_ctx >= 0x10000u)
        return _ctx;

    MGL_ERR("MGL ERROR: %s recovery failed; dropping call\n", func);
    return NULL;
}

size_t page_size_align(size_t size)
{
    // Ask for the real page size rather than assuming 4K. Apple silicon uses
    // 16K, and newBufferWithBytesNoCopy wants a length that is a whole number
    // of pages -- a 4K-rounded one is not, and the GPU ends up with a mapping
    // that does not match the allocation behind it.
    size_t page = (size_t)getpagesize();

    if (size & (page - 1))
        size += page - (size & (page - 1));

    return size;
}

// Lets go of a buffer's data store. A Metal buffer, once made, owns the
// memory: one wrapping the pages frees them itself, and one that copied them
// freed the originals already. Before that the pages are the buffer's own.
// what goes with the contents whether or not the store itself does
static void releaseBufferDerived(GLMContext ctx, Buffer *ptr)
{
    dropPendingReads(ctx, ptr);

    for (int i = 0; i < 4; i++)
    {
        if (ptr->data.converted[i].mtl_data)
            ctx->mtl_funcs.mtlDeleteMTLObj(ctx, ptr->data.converted[i].mtl_data);
        ptr->data.converted[i].mtl_data = NULL;
    }
}

static void busyFree(GLMContext ctx, Buffer *ptr);

void mglUncountCopied(GLMContext ctx, Buffer *ptr);

// The store goes, not the object: re-specification keeps what views the
// buffer and where it is bound, so a count for texel-fetch barriers stays;
// mglForgetBufferViews ends it when the object itself is freed
void mglReleaseBufferStorage(GLMContext ctx, Buffer *ptr)
{
    busyFree(ctx, ptr);
    releaseBufferDerived(ctx, ptr);

    if (ptr->data.mtl_data)
        ctx->mtl_funcs.mtlDeleteMTLObj(ctx, ptr->data.mtl_data);
    else if (ptr->data.buffer_data)
        vm_deallocate(mach_task_self(), ptr->data.buffer_data, ptr->data.buffer_size);

    ptr->data.mtl_data = NULL;
    ptr->data.mtl_length = 0;
    ptr->data.buffer_data = 0;
    ptr->data.buffer_size = 0;
}

void *getBufferData(GLMContext ctx, Buffer *ptr)
{
    void *buffer_data;

    // this used to throw the caller's buffer away and read whatever was bound
    // to GL_PIXEL_UNPACK_BUFFER instead
    ERROR_CHECK_RETURN_VALUE(ptr, GL_INVALID_OPERATION, NULL);

    // a persistent mapping stays mapped while the GPU reads through it
    ERROR_CHECK_RETURN_VALUE(ptr->mapped == false ||
                             (ptr->access & GL_MAP_PERSISTENT_BIT),
                             GL_INVALID_OPERATION, NULL);

    buffer_data = (void *)ptr->data.buffer_data;

    ERROR_CHECK_RETURN_VALUE(buffer_data, GL_INVALID_OPERATION, NULL);

    return buffer_data;
}

void bufferStorage(GLMContext ctx, Buffer *ptr, GLenum target, GLuint index, GLsizeiptr size, const void *data, GLbitfield storage_flags, GLenum usage)
{
    kern_return_t err;
    vm_address_t buffer_data;
    size_t buffer_size;

    // glBufferData may have given it a store already
    mglReleaseBufferStorage(ctx, ptr);

    // a buffer texture views the storage that goes here, as in initBufferData
    if (ptr->data.texture_view)
        ctx->state.dirty_bits |= DIRTY_TEX;

    buffer_size = page_size_align(size);

    // Allocate directly from VM
    err = vm_allocate((vm_map_t) mach_task_self(),
                      (vm_address_t*) &buffer_data,
                      buffer_size,
                      VM_FLAGS_ANYWHERE);
    if (err)
    {
        ERROR_RETURN(GL_OUT_OF_MEMORY);
    }

    ptr->data.buffer_data = buffer_data;
    ptr->data.version++;

    // copy to new buffer
    if (data)
    {
        memcpy((void *)ptr->data.buffer_data, data, size);

        ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
    }

    // init
    ptr->data.buffer_data = buffer_data;
    ptr->data.version++;
    ptr->data.buffer_size = buffer_size;
    ptr->index = index;
    ptr->target = target;
    ptr->size = size;
    if (usage == 0)
    {
        ptr->immutable_storage = BUFFER_IMMUTABLE_STORAGE_FLAG;
        ptr->usage = usage;
    }
    else
    {
        ptr->immutable_storage = 0;
        ptr->usage = usage;
    }

    ptr->mapped = GL_FALSE;
    ptr->data.version++;
    ptr->access = 0;
    ptr->access_flags = 0;
    ptr->storage_flags = storage_flags;

    ptr->data.dirty_bits |= DIRTY_BUFFER_ADDR;

    if (data)
    {
        if (storage_flags & (GL_CLIENT_STORAGE_BIT | GL_DYNAMIC_STORAGE_BIT))
        {
            memcpy((void *)ptr->data.buffer_data, data, ptr->size);
        }
        else
        {
            ctx->mtl_funcs.mtlBufferSubData(ctx, ptr, 0, ptr->size, data);
        }
    }
}

// The sized internal formats glClearBuffer*Data accepts (GL 4.6 table 8.19).
static bool checkClearInternalFormat(GLenum internalformat)
{
    switch(internalformat)
    {
        case GL_R8_SNORM:
        case GL_R16_SNORM:
        case GL_RG8_SNORM:
        case GL_RG16_SNORM:
        case GL_RGB8_SNORM:
        case GL_RGB16_SNORM:
        case GL_RGBA8_SNORM:
        case GL_RGBA16_SNORM:
        case GL_RGB10_A2:
        case GL_RGB10_A2UI:
        case GL_R11F_G11F_B10F:
        case GL_SRGB8:
        case GL_SRGB8_ALPHA8:
        case GL_RGB8:
        case GL_RGB16:
        case GL_RGB16F:
        case GL_RGB8I:
        case GL_RGB8UI:
        case GL_RGB16I:
        case GL_RGB16UI:
        case GL_R8:
        case GL_R16:
        case GL_R16F:
        case GL_R32F:
        case GL_R8I:
        case GL_R16I:
        case GL_R32I:
        case GL_R8UI:
        case GL_R16UI:
        case GL_R32UI:
        case GL_RG8:
        case GL_RG16:
        case GL_RG16F:
        case GL_RG32F:
        case GL_RG8I:
        case GL_RG16I:
        case GL_RG32I:
        case GL_RG8UI:
        case GL_RG16UI:
        case GL_RG32UI:
        case GL_RGB32F:
        case GL_RGB32I:
        case GL_RGB32UI:
        case GL_RGBA8:
        case GL_RGBA16:
        case GL_RGBA16F:
        case GL_RGBA32F:
        case GL_RGBA8I:
        case GL_RGBA16I:
        case GL_RGBA32I:
        case GL_RGBA8UI:
        case GL_RGBA16UI:
        case GL_RGBA32UI:
            return true;
    }

    return false;
}

// Fills [offset, offset+size) with one texel, converted from the client's
// format/type into the layout internalformat lives in, repeated over the range.
// ClearBufferData calls a format or type it does not know GL_INVALID_VALUE,
// where the texture calls say GL_INVALID_ENUM
static bool clearFormatKnown(GLenum f)
{
    switch (f)
    {
        case GL_RED: case GL_RG: case GL_RGB: case GL_BGR: case GL_RGBA: case GL_BGRA:
        case GL_RED_INTEGER: case GL_RG_INTEGER: case GL_RGB_INTEGER: case GL_BGR_INTEGER:
        case GL_RGBA_INTEGER: case GL_BGRA_INTEGER:
        case GL_STENCIL_INDEX: case GL_DEPTH_COMPONENT: case GL_DEPTH_STENCIL:
            return true;
    }
    return false;
}

static bool clearTypeKnown(GLenum t)
{
    switch (t)
    {
        case GL_UNSIGNED_BYTE: case GL_BYTE: case GL_UNSIGNED_SHORT: case GL_SHORT:
        case GL_UNSIGNED_INT: case GL_INT: case GL_HALF_FLOAT: case GL_FLOAT:
        case GL_UNSIGNED_BYTE_3_3_2: case GL_UNSIGNED_BYTE_2_3_3_REV:
        case GL_UNSIGNED_SHORT_5_6_5: case GL_UNSIGNED_SHORT_5_6_5_REV:
        case GL_UNSIGNED_SHORT_4_4_4_4: case GL_UNSIGNED_SHORT_4_4_4_4_REV:
        case GL_UNSIGNED_SHORT_5_5_5_1: case GL_UNSIGNED_SHORT_1_5_5_5_REV:
        case GL_UNSIGNED_INT_8_8_8_8: case GL_UNSIGNED_INT_8_8_8_8_REV:
        case GL_UNSIGNED_INT_10_10_10_2: case GL_UNSIGNED_INT_2_10_10_10_REV:
        case GL_UNSIGNED_INT_24_8: case GL_UNSIGNED_INT_10F_11F_11F_REV:
        case GL_UNSIGNED_INT_5_9_9_9_REV: case GL_FLOAT_32_UNSIGNED_INT_24_8_REV:
            return true;
    }
    return false;
}

#define MGL_RENAME_LIMIT (256 * 1024)

// GPU work already recorded may still read this buffer, so the CPU writes into
// fresh storage when it can and waits for the GPU when it cannot
static bool hasConvertedCopies(Buffer *ptr)
{
    for (int i = 0; i < 4; i++)
        if (ptr->data.converted[i].mtl_data)
            return true;

    return false;
}

#pragma mark busy ranges
/* A buffer written while the GPU may be using it starts keeping the byte
   ranges recorded GPU work can read or write. A later CPU write that touches
   none of them changes bytes no pending command can see, so it goes straight
   into memory; one that touches them keeps the ordered paths. Only the
   context that owns the record keeps it; a second context poisons it. */

static uint64_t g_busy_ids;

static uint64_t busyId(GLMContext ctx)
{
    if (ctx->busy_id == 0)
        ctx->busy_id = __atomic_add_fetch(&g_busy_ids, 1, __ATOMIC_RELAXED);
    return ctx->busy_id;
}

static inline uint64_t idleEpoch(GLMContext ctx)
{
    return __atomic_load_n(&ctx->idle_epoch, __ATOMIC_ACQUIRE);
}

static void busyPrune(MGLBusyRange *r, int *n, uint64_t idle)
{
    int k = 0;

    for (int i = 0; i < *n; i++)
        if (r[i].serial > idle)
            r[k++] = r[i];
    *n = k;
}

// adds [lo, hi); when the set is full the nearest range grows over the new
// one, so the set only ever covers more than what was recorded
static void busyAdd(MGLBusyRange *r, int *n, int cap, size_t lo, size_t hi, uint64_t serial, uint64_t idle)
{
    if (lo >= hi)
        return;

    busyPrune(r, n, idle);

    for (bool merged = true; merged; )
    {
        merged = false;
        for (int i = 0; i < *n; i++)
        {
            if (r[i].lo <= hi && lo <= r[i].hi)     // overlaps or touches
            {
                lo = r[i].lo < lo ? r[i].lo : lo;
                hi = r[i].hi > hi ? r[i].hi : hi;
                serial = r[i].serial > serial ? r[i].serial : serial;
                r[i] = r[--*n];
                merged = true;
                break;
            }
        }
    }

    if (*n < cap)
    {
        r[(*n)++] = (MGLBusyRange){ lo, hi, serial };
        return;
    }

    int best = 0;
    size_t gap = SIZE_MAX;

    for (int i = 0; i < *n; i++)
    {
        size_t g = r[i].hi < lo ? lo - r[i].hi : r[i].lo - hi;

        if (g < gap)
        {
            gap = g;
            best = i;
        }
    }

    MGLBusyRange m = r[best];

    r[best] = r[--*n];
    busyAdd(r, n, cap, m.lo < lo ? m.lo : lo, m.hi > hi ? m.hi : hi,
            m.serial > serial ? m.serial : serial, idle);
}

static bool busyHits(const MGLBusyRange *r, int n, size_t lo, size_t hi, uint64_t idle)
{
    for (int i = 0; i < n; i++)
        if (r[i].serial > idle && r[i].lo < hi && lo < r[i].hi)
            return true;
    return false;
}

static void busyClear(MGLBufferBusy *b)
{
    b->nuse = b->nwrite = 0;
    b->all_use = b->all_write = 0;
    b->edge.valid = false;
}

// the record this context may reason with, or NULL
static MGLBufferBusy *busyOf(GLMContext ctx, Buffer *ptr)
{
    MGLBufferBusy *b = ptr->data.busy;

    if (b == NULL || b->poisoned)
        return NULL;

    if (b->owner != busyId(ctx) || SHARED(context_count) > 1)
    {
        b->poisoned = true;
        return NULL;
    }

    // new storage (rename, orphan, reallocation): nothing recorded touches it
    if (b->storage != ptr->data.mtl_data)
    {
        busyClear(b);
        b->storage = ptr->data.mtl_data;
    }

    return b;
}

static MGLBufferBusy *busyStart(GLMContext ctx, Buffer *ptr, bool all_idle)
{
    MGLBufferBusy *b = (MGLBufferBusy *)calloc(1, sizeof *b);

    if (b == NULL)
        return NULL;

    b->owner = busyId(ctx);
    b->storage = ptr->data.mtl_data;

    // what was recorded before now was not tracked
    if (!all_idle)
    {
        b->all_use = ctx->gpu_epoch;
        b->all_write = ptr->data.gpu_written ? ctx->gpu_epoch : 0;
    }

    ptr->data.busy = b;
    SHARED(busy_buffers)++;
    return b;
}

static void busyFree(GLMContext ctx, Buffer *ptr)
{
    if (ptr->data.busy == NULL)
        return;

    free(ptr->data.busy);
    ptr->data.busy = NULL;
    if (ctx->state.share)
        SHARED(busy_buffers)--;
}

static bool busyForCPUWrite(GLMContext ctx, MGLBufferBusy *b, size_t lo, size_t hi)
{
    uint64_t idle = idleEpoch(ctx);

    return b->all_use > idle || busyHits(b->use, b->nuse, lo, hi, idle);
}

static bool busyGPUWrites(GLMContext ctx, MGLBufferBusy *b, size_t lo, size_t hi)
{
    uint64_t idle = idleEpoch(ctx);

    return b->all_write > idle || busyHits(b->write, b->nwrite, lo, hi, idle);
}

static bool wordIn(size_t w, size_t lo, size_t hi)
{
    return w < hi && lo < w + 4;
}

// records a GPU use of [lo, hi); hi == SIZE_MAX means to the end
static void busyUse(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi, bool writes, uint64_t serial)
{
    MGLBufferBusy *b;

    if (ptr == NULL || ptr->data.busy == NULL || (b = busyOf(ctx, ptr)) == NULL)
        return;

    if (hi > ptr->data.buffer_size)
        hi = ptr->data.buffer_size;

    if (lo >= hi)
        return;

    uint64_t idle = idleEpoch(ctx);

    busyAdd(b->use, &b->nuse, MGL_BUSY_USE_RANGES, lo, hi, serial, idle);

    if (writes)
    {
        busyAdd(b->write, &b->nwrite, MGL_BUSY_WRITE_RANGES, lo, hi, serial, idle);

        // a shader write may land on the newest blit's end words after it
        if (b->edge.valid && (wordIn(b->edge.first_off, lo, hi) || wordIn(b->edge.last_off, lo, hi)))
            b->edge.valid = false;
    }
}

static void busyUseAll(GLMContext ctx, Buffer *ptr, bool writes, uint64_t serial)
{
    busyUse(ctx, ptr, 0, SIZE_MAX, writes, serial);
}

// storage the CPU may write under pending GPU work it does not touch
static bool busyDirectOK(Buffer *ptr)
{
    return !(ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_MAP_PERSISTENT_BIT)) && !ptr->mapped &&
           !ptr->data.texture_copied && !ptr->data.bindless && !hasConvertedCopies(ptr);
}

// the bytes [a, b) (at most 3, inside one word) as the GPU will hold them
// when a blit recorded now runs; false when that is not known
static bool edgeBytes(GLMContext ctx, Buffer *ptr, MGLBufferBusy *b, size_t a, size_t e, uint8_t *out)
{
    if (a == e)
        return true;

    if (!busyGPUWrites(ctx, b, a, e))
    {
        memcpy(out, (const uint8_t *)ptr->data.buffer_data + a, e - a);
        return true;
    }

    size_t w = a & ~(size_t)3;

    // the newest staged blit writes this whole word, so its bytes are what
    // the word holds after every GPU write recorded so far
    if (b->edge.valid && b->edge.serial > idleEpoch(ctx))
    {
        if (w == b->edge.last_off)
        {
            memcpy(out, b->edge.last + (a - w), e - a);
            return true;
        }
        if (w == b->edge.first_off)
        {
            memcpy(out, b->edge.first + (a - w), e - a);
            return true;
        }
    }

    return false;
}

// The write done by a blit ordered after the work recorded so far, widened to
// whole words when needed. True when the blit was recorded.
static bool stageWrite(GLMContext ctx, Buffer *ptr, MGLBufferBusy *b, size_t lo, size_t hi, const void *data)
{
    if (b == NULL && ptr->data.busy == NULL && busyDirectOK(ptr) && SHARED(context_count) <= 1)
        b = busyStart(ctx, ptr, false);

    size_t alo = lo & ~(size_t)3, ahi = (hi + 3) & ~(size_t)3;
    const uint8_t *src = (const uint8_t *)data;
    uint8_t *wide = NULL;

    if (alo != lo || ahi != hi)
    {
        if (b == NULL || ahi > ptr->data.buffer_size || (wide = (uint8_t *)malloc(ahi - alo)) == NULL)
            return false;

        if (!edgeBytes(ctx, ptr, b, alo, lo, wide) || !edgeBytes(ctx, ptr, b, hi, ahi, wide + (hi - alo)))
        {
            free(wide);
            return false;
        }

        memcpy(wide + (lo - alo), data, hi - lo);
        src = wide;
    }

    bool ok = ctx->mtl_funcs.mtlStageBufferWrite(ctx, ptr, alo, ahi - alo, src);

    if (ok && b)
    {
        uint64_t serial = ctx->gpu_epoch;       // after the blit was recorded
        uint64_t idle = idleEpoch(ctx);

        busyAdd(b->use, &b->nuse, MGL_BUSY_USE_RANGES, alo, ahi, serial, idle);
        busyAdd(b->write, &b->nwrite, MGL_BUSY_WRITE_RANGES, alo, ahi, serial, idle);

        b->edge.valid = true;
        b->edge.serial = serial;
        b->edge.first_off = alo;
        b->edge.last_off = ahi - 4;
        memcpy(b->edge.first, src, 4);
        memcpy(b->edge.last, src + (ahi - alo) - 4, 4);
    }

    free(wide);
    return ok;
}

#pragma mark busy ranges: recording uses

static void noteBase(GLMContext ctx, const BufferBaseTarget *t, bool writes, uint64_t serial)
{
    Buffer *buf = t->buf;

    if (buf == NULL || buf->data.busy == NULL)
        return;

    if (t->whole)
        busyUseAll(ctx, buf, writes, serial);
    else
        busyUse(ctx, buf, (size_t)t->offset, (size_t)t->offset + (size_t)t->size, writes, serial);
}

static void noteTexelBuffer(GLMContext ctx, Texture *tex, bool writes, uint64_t serial)
{
    Buffer *buf = NULL;
    GLintptr off = 0;
    GLsizeiptr size = 0;

    if (tex == NULL || tex->target != GL_TEXTURE_BUFFER ||
        !mglBufferTextureSource(ctx, tex, &buf, &off, &size) || buf == NULL || buf->data.busy == NULL)
        return;

    busyUse(ctx, buf, (size_t)off, (size_t)off + (size_t)size, writes, serial);
}

// uniform and storage blocks, atomic counters, buffer textures and image
// buffers: what any shader stage can reach
static void noteShaderBindings(GLMContext ctx, uint64_t serial, bool draw)
{
    for (int i = 0; i < MAX_UNIFORM_BUFFER_BINDINGS; i++)
        noteBase(ctx, &STATE(buffer_base[_UNIFORM_BUFFER]).buffers[i], false, serial);
    // whether a shader writes a storage block is not known here
    for (int i = 0; i < MAX_SHADER_STORAGE_BUFFER_BINDINGS; i++)
        noteBase(ctx, &STATE(buffer_base[_SHADER_STORAGE_BUFFER]).buffers[i], true, serial);
    for (int i = 0; i < MAX_ATOMIC_COUNTER_BUFFER_BINDINGS; i++)
        noteBase(ctx, &STATE(buffer_base[_ATOMIC_COUNTER_BUFFER]).buffers[i], true, serial);

    for (int u = 0; u < TEXTURE_UNITS; u++)
    {
        noteTexelBuffer(ctx, STATE(texture_units[u].textures[_TEXTURE_BUFFER_TARGET]), false, serial);
        noteTexelBuffer(ctx, STATE(image_units[u].tex), true, serial);
    }

    if (draw)
    {
        TransformFeedback *tf = STATE(transform_feedback);

        if (tf && tf->active)
        {
            for (int i = 0; i < MAX_TF_BUFFERS; i++)
                if (tf->buffers[i].buf && tf->buffers[i].buf->data.busy)
                    busyUseAll(ctx, tf->buffers[i].buf, true, serial);
            for (int i = 0; i < MAX_TRANSFORM_FEEDBACK_BUFFERS; i++)
                noteBase(ctx, &STATE(buffer_base[_TRANSFORM_FEEDBACK_BUFFER]).buffers[i], true, serial);
        }
    }
}

static bool drawIsPlain(GLMContext ctx, GLenum mode)
{
    Program *p = STATE(program);
    TransformFeedback *tf = STATE(transform_feedback);

    if (p == NULL || mglProgramHasGeometry(p) || p->tess.active || (tf && tf->active))
        return false;
    if (primitive_mode_needs_expand(mode) || STATE(var.polygon_mode) != GL_FILL)
        return false;

    switch (mode)
    {
        case GL_POINTS: case GL_TRIANGLES: case GL_TRIANGLE_STRIP:
            return true;
        case GL_LINES: case GL_LINE_STRIP:
            return STATE(var.line_width) <= 1.0f;
    }
    return false;
}

// bytes one element of an attribute occupies; 0 when not known
static size_t attribBytes(const VertexAttrib *a)
{
    size_t comps, each;

    switch (a->type)
    {
        case GL_INT_2_10_10_10_REV: case GL_UNSIGNED_INT_2_10_10_10_REV:
        case GL_UNSIGNED_INT_10F_11F_11F_REV:
            return 4;
    }

    comps = a->size == GL_BGRA ? 4 : a->size;
    if (comps < 1 || comps > 4)
        return 0;

    switch (a->type)
    {
        case GL_BYTE: case GL_UNSIGNED_BYTE: each = 1; break;
        case GL_SHORT: case GL_UNSIGNED_SHORT: case GL_HALF_FLOAT: each = 2; break;
        case GL_INT: case GL_UNSIGNED_INT: case GL_FLOAT: case GL_FIXED: each = 4; break;
        case GL_DOUBLE: each = 8; break;
        default: return 0;
    }
    return comps * each;
}

#define MGL_BUSY_MAX_COMMANDS 4096

static bool commandsOnCPU(GLMContext ctx, Buffer *ind, size_t lo, size_t hi)
{
    MGLBufferBusy *b;

    if (ind == NULL || ind->data.buffer_data == 0 || hi > ind->data.buffer_size)
        return false;
    if ((b = busyOf(ctx, ind)) != NULL)
        return !busyGPUWrites(ctx, b, lo, hi);
    return !ind->data.gpu_written || idleEpoch(ctx) == ctx->gpu_epoch;
}

void mglBusyNoteDraw(GLMContext ctx, const MGLDrawUse *u)
{
    if (ctx->state.share == NULL || SHARED(busy_buffers) == 0)
        return;

    uint64_t serial = ctx->gpu_epoch;
    VertexArray *vao = STATE(vao);
    Buffer *ind = STATE(buffers[_DRAW_INDIRECT_BUFFER]);
    bool plain = !u->opaque && !u->multi && drawIsPlain(ctx, u->mode);
    size_t isz = u->index_type == GL_UNSIGNED_BYTE ? 1 : u->index_type == GL_UNSIGNED_SHORT ? 2 :
                 u->index_type == GL_UNSIGNED_INT ? 4 : 0;
    size_t cmd_size = u->index_type ? sizeof(DrawElementsIndirectCommand) : sizeof(DrawArraysIndirectCommand);
    size_t step = u->stride ? (size_t)u->stride : cmd_size;
    size_t clo = u->indirect_offset, chi = 0;
    bool cmds = false;

    // Whether the CPU holds the commands asks about GPU writes recorded by
    // earlier work, so it is answered before this draw's own uses are noted:
    // its storage ranges may merge over the commands, but GL reads them when
    // the draw starts, and a write to them by the draw itself is undefined.
    if (u->indirect && u->drawcount > 0)
    {
        chi = clo + (size_t)(u->drawcount - 1) * step + cmd_size;
        cmds = plain && u->drawcount <= MGL_BUSY_MAX_COMMANDS && commandsOnCPU(ctx, ind, clo, chi);
    }

    noteShaderBindings(ctx, serial, true);

    // the commands themselves
    if (u->indirect && u->drawcount > 0)
    {
        if (ind && ind->data.busy)
            busyUse(ctx, ind, clo, chi, false, serial);
    }
    else if (u->opaque && ind && ind->data.busy)
        busyUseAll(ctx, ind, false, serial);

    if (vao == NULL)
        return;

    // indices
    Buffer *eb = vao->element_array.buffer;

    if (eb && eb->data.busy && (u->index_type || u->opaque))
    {
        if (!plain || isz == 0 || (u->indirect && !cmds))
            busyUseAll(ctx, eb, false, serial);
        else if (!u->indirect)
            busyUse(ctx, eb, u->indices, u->indices + (size_t)u->count * isz, false, serial);
        else
        {
            size_t lo = SIZE_MAX, hi = 0;

            for (GLsizei i = 0; i < u->drawcount; i++)
            {
                DrawElementsIndirectCommand c;

                memcpy(&c, (const uint8_t *)ind->data.buffer_data + clo + (size_t)i * step, sizeof c);
                if (c.count == 0 || c.instanceCount == 0)
                    continue;
                if ((size_t)c.first * isz < lo) lo = (size_t)c.first * isz;
                if (((size_t)c.first + c.count) * isz > hi) hi = ((size_t)c.first + c.count) * isz;
            }
            busyUse(ctx, eb, lo, hi, false, serial);
        }
    }

    // vertex buffers
    for (GLuint b = 0; b < MAX_BINDABLE_BUFFERS; b++)
    {
        const BufferBinding *bind = &vao->bindings[b];
        Buffer *buf = bind->buffer;
        size_t ext = 0;
        bool known = true, used = false;

        if (buf == NULL || buf->data.busy == NULL)
            continue;

        for (int i = 0; i < MAX_ATTRIBS; i++)
        {
            const VertexAttrib *a = &vao->attrib[i];
            size_t n;

            if (!(vao->enabled_attribs & (1u << i)) || a->buffer_bindingindex != b)
                continue;
            used = true;
            if ((n = attribBytes(a)) == 0)
                known = false;
            else if ((size_t)a->relativeoffset + n > ext)
                ext = (size_t)a->relativeoffset + n;
        }

        if (!used && !u->opaque)
            continue;                       // nothing fetches from it

        size_t off = (size_t)bind->offset, stride = (size_t)bind->stride;
        size_t d = bind->divisor;

        if (!plain || !known)
        {
            busyUse(ctx, buf, off, SIZE_MAX, false, serial);
            continue;
        }

        // elements [e0, e1) of this binding
        size_t e0 = SIZE_MAX, e1 = 0;

        if (d == 0 && u->index_type)
        {
            // the index values decide: everything from the binding on
            busyUse(ctx, buf, off, SIZE_MAX, false, serial);
            continue;
        }
        else if (!u->indirect)
        {
            if (d == 0)
            {
                if (u->count > 0) { e0 = (size_t)u->first; e1 = (size_t)u->first + (size_t)u->count; }
            }
            else if (u->instancecount > 0)
            {
                e0 = u->baseinstance / d;
                e1 = (size_t)u->baseinstance + ((size_t)u->instancecount + d - 1) / d;
            }
        }
        else if (!cmds)
        {
            busyUse(ctx, buf, off, SIZE_MAX, false, serial);
            continue;
        }
        else
        {
            for (GLsizei i = 0; i < u->drawcount; i++)
            {
                const uint8_t *at = (const uint8_t *)ind->data.buffer_data + clo + (size_t)i * step;
                GLuint count, ic, first, bi;

                if (u->index_type)
                {
                    DrawElementsIndirectCommand c;
                    memcpy(&c, at, sizeof c);
                    count = c.count; ic = c.instanceCount; first = c.first; bi = c.baseInstance;
                }
                else
                {
                    DrawArraysIndirectCommand c;
                    memcpy(&c, at, sizeof c);
                    count = c.count; ic = c.instanceCount; first = c.first; bi = c.baseInstance;
                }

                if (count == 0 || ic == 0)
                    continue;

                size_t lo = d == 0 ? first : bi / d;
                size_t hi = d == 0 ? (size_t)first + count : (size_t)bi + ((size_t)ic + d - 1) / d;

                if (lo < e0) e0 = lo;
                if (hi > e1) e1 = hi;
            }
        }

        if (e0 < e1)
            busyUse(ctx, buf, off + e0 * stride, off + (e1 - 1) * stride + ext, false, serial);
    }
}

void mglBusyNoteDispatch(GLMContext ctx, bool indirect, GLintptr offset)
{
    if (ctx->state.share == NULL || SHARED(busy_buffers) == 0)
        return;

    uint64_t serial = ctx->gpu_epoch;
    Buffer *ind = STATE(buffers[_DISPATCH_INDIRECT_BUFFER]);

    noteShaderBindings(ctx, serial, false);

    if (indirect && ind && ind->data.busy)
        busyUse(ctx, ind, (size_t)offset, (size_t)offset + 3 * sizeof(GLuint), false, serial);
}

// an atomic max: joinShareGroup may store UINT64_MAX here from another
// thread, and a plain read-modify-write could lower it
static void raiseCPULag(GLMContext ctx)
{
    uint64_t lag = __atomic_load_n(&ctx->cpu_lag_epoch, __ATOMIC_RELAXED);

    while (lag < ctx->gpu_epoch &&
           !__atomic_compare_exchange_n(&ctx->cpu_lag_epoch, &lag, ctx->gpu_epoch, true,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        ;
}

// Makes a CPU write safe while the GPU may still use the buffer. Given the
// bytes, it may do the write itself on the GPU and return true.
// cpuWriteWouldWait mirrors its branch order for data == NULL, may_discard ==
// true: keep the two in step
static bool prepareCPUWriteEx(GLMContext ctx, Buffer *ptr, GLintptr offset, GLsizeiptr size, const void *data,
                              bool may_discard)
{
    // reads recorded earlier land first, so this write comes after them
    mglBufferFinishReads(ctx, ptr);

    ptr->data.version++;
    mglBufferContentsChanged(ctx, ptr);

    if (ptr->data.mtl_data && ptr->data.write_epoch != ctx->gpu_epoch && ctx->idle_epoch != ctx->gpu_epoch)
    {
        // a buffer texture views the Metal buffer it was made from, so that
        // one cannot be swapped for another, but the GPU can still write it
        bool unshared = !(ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_MAP_PERSISTENT_BIT)) && !ptr->mapped;
        bool own_memory = unshared && !ptr->data.texture_view;
        // a whole-buffer write may drop the old contents; one that leaves
        // gaps (pack row padding) or reads them back (uniforms) may not
        bool whole = may_discard && offset == 0 && size >= ptr->size;
        size_t lo = (size_t)offset, hi = (size_t)offset + (size_t)size;
        // a mapping passes size 0 and is then written anywhere: never direct
        MGLBufferBusy *busy = size > 0 && busyDirectOK(ptr) ? busyOf(ctx, ptr) : NULL;

        // no recorded work that is still pending reads or writes these
        // bytes, so they can change under it; the storage stays shared, so
        // write_epoch keeps its old value
        if (busy && !busyForCPUWrite(ctx, busy, lo, hi))
        {
            ctx->stats.direct_buffer_writes++;
            return false;
        }

        if (own_memory && whole)
            ctx->mtl_funcs.mtlRenameBuffer(ctx, ptr, false);
        else if (own_memory && !ptr->data.gpu_written && ptr->data.buffer_size <= MGL_RENAME_LIMIT)
            ctx->mtl_funcs.mtlRenameBuffer(ctx, ptr, true);
        // buffers under 4 KB are sent with setBytes from the CPU copy, so only
        // larger ones can take the write on the GPU
        // attribute conversion reads the CPU copy, which a GPU write leaves behind
        // nor one whose texture is a copy made from the CPU's bytes
        else if (unshared && !ptr->data.texture_copied && data && ptr->size >= 4096 && !hasConvertedCopies(ptr) &&
                 stageWrite(ctx, ptr, busy, lo, hi, data))
        {
            // the CPU copy is behind until the GPU has done it, and write_epoch
            // stays old so later writes queue behind it too
            ptr->data.gpu_written = true;
            raiseCPULag(ctx);
            ctx->stats.staged_buffer_writes++;
            return true;
        }
        else
        {
            ctx->mtl_funcs.mtlFlush(ctx, true);

            // all work is done: from here on the ranges are exact
            if (ptr->data.busy == NULL && data && size > 0 && unshared && ptr->size >= 4096 &&
                busyDirectOK(ptr) && SHARED(context_count) <= 1)
                busyStart(ctx, ptr, true);
        }
    }

    ptr->data.write_epoch = ctx->gpu_epoch;
    return false;
}

static bool prepareCPUWrite(GLMContext ctx, Buffer *ptr, GLintptr offset, GLsizeiptr size, const void *data)
{
    return prepareCPUWriteEx(ctx, ptr, offset, size, data, true);
}

// whether prepareCPUWrite(ctx, ptr, lo, hi - lo, NULL) would wait for the GPU:
// it would not if the bytes are free (direct), or the buffer can be renamed
// keep this in step with prepareCPUWriteEx
static bool cpuWriteWouldWait(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    if (!(ptr->data.mtl_data && ptr->data.write_epoch != ctx->gpu_epoch && ctx->idle_epoch != ctx->gpu_epoch))
        return false;

    bool unshared = !(ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_MAP_PERSISTENT_BIT)) && !ptr->mapped;
    bool own_memory = unshared && !ptr->data.texture_view;
    bool whole = lo == 0 && hi >= (size_t)ptr->size;
    MGLBufferBusy *busy = hi > lo && busyDirectOK(ptr) ? busyOf(ctx, ptr) : NULL;

    if (busy && !busyForCPUWrite(ctx, busy, lo, hi))
        return false;

    if (own_memory && (whole || (!ptr->data.gpu_written && ptr->data.buffer_size <= MGL_RENAME_LIMIT)))
        return false;

    return true;
}

// whether a CPU read of [lo, hi) would have to wait for a pending GPU write
static bool cpuReadWouldWait(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    if (!(ptr->data.mtl_data && ptr->data.gpu_written && ctx->idle_epoch != ctx->gpu_epoch))
        return false;

    MGLBufferBusy *busy = busyOf(ctx, ptr);

    // CPU writes are in the CPU copy already, unless they were staged, and
    // staged writes are recorded as GPU writes like shader ones
    return !(busy && lo < hi && !busyGPUWrites(ctx, busy, lo, hi));
}

bool mglBufferCPUReadWouldWait(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    return ptr && ptr->data.buffer_data && cpuReadWouldWait(ctx, ptr, lo, hi);
}

// a CPU read of [lo, hi), which the GPU may still be writing
static void prepareCPUReadRange(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    mglBufferFinishReads(ctx, ptr);

    if (cpuReadWouldWait(ctx, ptr, lo, hi))
        ctx->mtl_funcs.mtlFlush(ctx, true);
}

static void prepareCPURead(GLMContext ctx, Buffer *ptr)
{
    prepareCPUReadRange(ctx, ptr, 0, ptr->data.buffer_size);
}

void mglBufferCPUReadRange(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    if (ptr == NULL || ptr->data.buffer_data == 0)
        return;

    if (hi > ptr->data.buffer_size)
        hi = ptr->data.buffer_size;

    if (lo < hi)
        prepareCPUReadRange(ctx, ptr, lo, hi);
}

bool mglBufferGPUWritePending(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    if (ptr == NULL || ptr->data.buffer_data == 0)
        return false;

    if (hi > ptr->data.buffer_size)
        hi = ptr->data.buffer_size;

    return lo < hi && cpuReadWouldWait(ctx, ptr, lo, hi);
}

// the buffer's contents, safe to read on the CPU
const void *mglBufferCPUData(GLMContext ctx, Buffer *ptr)
{
    prepareCPURead(ctx, ptr);
    return (const void *)ptr->data.buffer_data;
}

void mglBufferWriteBytes(GLMContext ctx, Buffer *ptr, size_t offset, size_t size, const void *data)
{
    if (ptr == NULL || ptr->data.buffer_data == 0 || size == 0)
        return;

    if (!prepareCPUWrite(ctx, ptr, (GLintptr)offset, (GLsizeiptr)size, data))
        memcpy((GLubyte *)ptr->data.buffer_data + offset, data, size);

    ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
    ctx->state.dirty_bits |= DIRTY_BUFFER;
}

void mglBufferPrepareCPUWrite(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    if (ptr == NULL || ptr->data.buffer_data == 0)
        return;

    if (hi > ptr->data.buffer_size)
        hi = ptr->data.buffer_size;

    if (lo >= hi)
    {
        mglBufferFinishReads(ctx, ptr);
        return;
    }

    prepareCPUWriteEx(ctx, ptr, (GLintptr)lo, (GLsizeiptr)(hi - lo), NULL, false);
}

void mglBufferCPUWrote(GLMContext ctx, Buffer *ptr)
{
    if (ptr == NULL)
        return;

    ptr->data.version++;
    ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
    ctx->state.dirty_bits |= DIRTY_BUFFER;
    mglBufferContentsChanged(ctx, ptr);
}

// A buffer an RGB32 buffer texture copies, which the GPU may now write: the
// share group counts it until the buffer goes.
void mglNoteCopiedWritable(GLMContext ctx, Buffer *ptr)
{
    if (ptr && ptr->data.writable_bound && ptr->data.copy_views && !ptr->data.copy_counted &&
        ctx->state.share)
    {
        ptr->data.copy_counted = GL_TRUE;
        __atomic_add_fetch(&ctx->state.share->copied_writable, 1, __ATOMIC_RELEASE);
    }
}

// The buffer's last RGB32 view went, or the buffer itself: a GPU write into
// it no longer reaches any copy.
void mglUncountCopied(GLMContext ctx, Buffer *ptr)
{
    if (ptr->data.copy_counted && ctx->state.share)
    {
        ptr->data.copy_counted = GL_FALSE;
        __atomic_sub_fetch(&ctx->state.share->copied_writable, 1, __ATOMIC_RELEASE);
    }
}

void mglCopiedTexturesStale(GLMContext ctx)
{
    ctx->state.dirty_bits |= DIRTY_TEX;
    if (ctx->state.share)
        __atomic_add_fetch(&ctx->state.share->copied_epoch, 1, __ATOMIC_RELEASE);
}

void mglBufferContentsChanged(GLMContext ctx, Buffer *ptr)
{
    if (ptr && ptr->data.texture_copied)
        mglCopiedTexturesStale(ctx);
}

static bool clearBufferData(GLMContext ctx, Buffer *ptr, GLenum internalformat, GLintptr offset, GLsizeiptr size, GLenum format, GLenum type, const void *data)
{
    ERROR_CHECK_RETURN_VALUE(checkClearInternalFormat(internalformat), GL_INVALID_ENUM, false);
    ERROR_CHECK_RETURN_VALUE(clearFormatKnown(format), GL_INVALID_VALUE, false);
    ERROR_CHECK_RETURN_VALUE(clearTypeKnown(type), GL_INVALID_VALUE, false);

    MGLNativeFormat native = mglNativeFormatForGLInternalFormat(internalformat);
    ERROR_CHECK_RETURN_VALUE(native != MGL_NF_UNKNOWN, GL_INVALID_ENUM, false);

    GLuint native_size = mglNativeFormatBytesPerPixel(native);
    ERROR_CHECK_RETURN_VALUE(native_size > 0 && native_size <= 16, GL_INVALID_ENUM, false);

    // A buffer texel is packed the way GL counts the format's own channels,
    // with no padding. Metal's nearest format may be wider -- RGB32F lives in
    // an RGBA32Float -- and a buffer must not inherit that extra channel.
    const MGLFormatDesc *fd = mglFormatDesc(internalformat);
    GLuint texel_bits = (GLuint)fd->bits[0] + fd->bits[1] + fd->bits[2] + fd->bits[3];
    GLuint texel_size = texel_bits ? (texel_bits + 7) / 8 : native_size;

    if (texel_size > native_size)
        texel_size = native_size;

    ERROR_CHECK_RETURN_VALUE(texel_size > 0, GL_INVALID_ENUM, false);

    // format/type has to describe a legal client pixel
    ERROR_CHECK_RETURN_VALUE(mglPackedPixelSize(format, type) > 0, GL_INVALID_ENUM, false);

    ERROR_CHECK_RETURN_VALUE(ptr->size >= 0, GL_INVALID_OPERATION, false);

    if (!mgl_range_ok_glsize(offset, size, ptr->size))
    {
        ERROR_RETURN_VALUE(GL_INVALID_VALUE, false);
    }

    // the range has to land on whole texels
    if ((offset % texel_size) || (size % texel_size))
    {
        ERROR_RETURN_VALUE(GL_INVALID_VALUE, false);
    }

    if (ptr->mapped && !(ptr->access & GL_MAP_PERSISTENT_BIT))
    {
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
    }

    // a null data pointer means clear to zero
    GLubyte texel[16] = { 0 };

    if (data)
    {
        if (!mglConvertPixelsToNative(data, 0, format, type, texel, 0, native, 1, 1))
        {
            ERROR_RETURN_VALUE(GL_INVALID_OPERATION, false);
        }
    }

    if (size == 0)
        return true;

    ERROR_CHECK_RETURN_VALUE(ptr->data.buffer_data, GL_INVALID_OPERATION, false);

    if (!mgl_range_ok_size_t(offset, size, ptr->data.buffer_size))
    {
        ERROR_RETURN_VALUE(GL_INVALID_VALUE, false);
    }

    prepareCPUWrite(ctx, ptr, offset, size, NULL);

    GLubyte *dst = (GLubyte *)ptr->data.buffer_data + offset;

    for(GLsizeiptr i=0; i<size; i+=texel_size)
    {
        memcpy(dst + i, texel, texel_size);
    }

    // the backing aliases the Metal buffer once one exists, so this only has to
    // tell Metal the bytes moved
    if (ptr->data.mtl_data)
    {
        ctx->mtl_funcs.mtlFlushBufferRange(ctx, ptr, offset, size);
    }
    else
    {
        ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
        ctx->state.dirty_bits |= DIRTY_BUFFER;
    }

    return true;
}


#pragma mark GL Buffer Functions
void mglGenBuffers(GLMContext ctx, GLsizei n, GLuint *buffers)
{
    // negative n would run past the caller's array
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    while(n--)
    {
        *buffers++ = getNewName(&SHARED(buffer_table));
    }
}

void mglCreateBuffers(GLMContext ctx, GLsizei n, GLuint *buffers)
{
    // negative n would run past the caller's array
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    GLuint name;

    while(n--)
    {
        name = getNewName(&SHARED(buffer_table));

        // create an unbound buffer
        getBuffer(ctx, 0, name);

        *buffers++ = name;
    }
}

void mglDeleteBuffers(GLMContext ctx, GLsizei n, const GLuint *buffers)
{
    // negative n would run past the caller's array
    ERROR_CHECK_RETURN(n >= 0, GL_INVALID_VALUE);

    GLuint buffer;

    if (n < 0)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
        return;
    }

    while(n--)
    {
        buffer = *buffers++;

        if (isBuffer(ctx, buffer))
        {
            Buffer *ptr;

            ptr = (Buffer *)searchHashTable(&SHARED(buffer_table), buffer);

            deleteHashElement(&SHARED(buffer_table), buffer);
            mglForgetObjectLabel(ctx, GL_BUFFER, buffer, NULL);

            // Drop every reference to this buffer. ptr->target is a GL enum, so
            // it can never be used directly as an array index.
            for(int t=0; t<_MAX_BUFFER_TYPES; t++)
            {
                if (STATE(buffers[t]) == ptr)
                    STATE(buffers[t]) = NULL;
            }

            // whether a binding the next draw reads lost the buffer
            bool unbound = false;

            if (VAO())
            {
                for(int a=0; a<MAX_BINDABLE_BUFFERS; a++)
                {
                    if (VAO_STATE(bindings[a]).buffer == ptr)
                    {
                        VAO_STATE(bindings[a]).buffer = NULL;
                        VAO()->dirty_bits |= DIRTY_VAO_BUFFER_BASE;
                        unbound = true;
                    }
                }

                if (VAO()->element_array.buffer == ptr)
                    VAO()->element_array.buffer = NULL;
            }

            for(int b=0; b<_MAX_BUFFER_TYPES; b++)
            {
                for(int i=0; i<MAX_BUFFER_BASE_BINDINGS; i++)
                {
                    if (ctx->state.buffer_base[b].buffers[i].buf == ptr)
                    {
                        // the range goes with the buffer: START and SIZE read 0
                        bzero(&ctx->state.buffer_base[b].buffers[i], sizeof(BufferBaseTarget));
                        unbound = true;
                    }
                }
            }

            // the per-stage maps hand these straight to Metal on the next draw,
            // so a deleted buffer left in one is bound after it is freed
            BufferMapList *maps[] = {
                &ctx->state.vertex_buffer_map_list,
                &ctx->state.fragment_buffer_map_list,
                &ctx->state.compute_buffer_map_list,
                &ctx->state.tess_control_buffer_map_list,
                &ctx->state.tess_eval_buffer_map_list,
                &ctx->state.geometry_buffer_map_list,
                &ctx->state.task_buffer_map_list,
                &ctx->state.mesh_buffer_map_list,
            };

            for(size_t m=0; m<sizeof maps / sizeof maps[0]; m++)
                for(int i=0; i<maps[m]->count; i++)
                    if (maps[m]->buffers[i].buf == ptr)
                    {
                        maps[m]->buffers[i].buf = NULL;
                        unbound = true;
                    }

            // the binders put the stand-in where it was; they only run when
            // something is dirty
            if (unbound)
                ctx->state.dirty_bits |= DIRTY_BUFFER | DIRTY_BUFFER_BASE_STATE;

            // another context drawing with it keeps it until it lets go
            if (!mglHoldIfUsedElsewhere(ctx, GL_BUFFER, ptr))
            {
                mglForgetBufferViews(ctx, ptr);
                mglReleaseBufferStorage(ctx, ptr);
                free(ptr);
            }
        } // if (isBuffer(ctx, buffer))
        // a name that was generated but never bound has no object, only its name
        else if (buffer && buffer < SHARED(buffer_table.current_name) && !isFreeName(&SHARED(buffer_table), buffer))
        {
            deleteHashElement(&SHARED(buffer_table), buffer);
        }
    } // while(--n)

    mglSweepHeldObjects(ctx);
}

GLboolean mglIsBuffer(GLMContext ctx, GLuint buffer)
{
    if (isBuffer(ctx, buffer))
    {
        return GL_TRUE;
    }

    return GL_FALSE;
}

void mglBindBuffer(GLMContext ctx, GLenum target, GLuint buffer)
{
    GLint index;
    Buffer *ptr;

    // GL_INVALID_ENUM is generated if target is not supported.
    ERROR_CHECK_RETURN(checkTarget(ctx, target), GL_INVALID_ENUM);

    if (buffer)
    {
        // core GL binds only names glGenBuffers handed out (GL 4.6 core 6.1,
        // E.2.2). The compatibility profile has no such error: "Buffer objects
        // created by binding an unused name to any of the valid targets are
        // formally equivalent" (GL 4.6 compatibility 6.1). ES binds any name.
        bool any_name = false;
#ifdef MGL_COMPAT_CONTEXTS
        any_name = ctx->compat != NULL;
#endif
#ifdef MGL_OGL_ES
        any_name = any_name || ctx->es != NULL;
#endif
        ERROR_CHECK_RETURN(any_name || isBuffer(ctx, buffer) ||
                           (buffer < SHARED(buffer_table.current_name) && !isFreeName(&SHARED(buffer_table), buffer)),
                           GL_INVALID_OPERATION);

        ptr = getBuffer(ctx, target, buffer);
        ERROR_CHECK_RETURN(ptr, GL_INVALID_VALUE);
    }
    else
    {
        ptr = NULL;
    }

    index = bufferIndexFromTarget(ctx, target);

    if (STATE(buffers[index]) != ptr)
    {
        STATE(buffers[index]) = ptr;
        STATE(dirty_bits) |= DIRTY_BUFFER;
    }

    // the element array binding belongs to the VAO, not the context
    if (target == GL_ELEMENT_ARRAY_BUFFER && VAO())
    {
        if (VAO()->element_array.buffer != ptr)
        {
            VAO()->element_array.buffer = ptr;
            VAO()->dirty_bits |= DIRTY_VAO_BUFFER_BASE;
        }
    }
}

// the targets that have an array of indexed binding points
static bool checkIndexedTarget(GLenum target)
{
    switch(target)
    {
        case GL_UNIFORM_BUFFER:
        case GL_TRANSFORM_FEEDBACK_BUFFER:
        case GL_SHADER_STORAGE_BUFFER:
        case GL_ATOMIC_COUNTER_BUFFER:
            return true;
    }

    return false;
}

// Each indexed target has its own binding space with its own ceiling: the
// one glGetIntegerv reports, within the room MGL's tables have.
GLuint maxBindingsForIndexedTarget(GLMContext ctx, GLenum target)
{
    GLint reported = 0;
    GLuint room = 0;

    switch(target)
    {
        case GL_UNIFORM_BUFFER:
            reported = STATE_VAR(max_uniform_buffer_bindings); room = MAX_UNIFORM_BUFFER_BINDINGS; break;
        case GL_SHADER_STORAGE_BUFFER:
            reported = STATE_VAR(max_shader_storage_buffer_bindings); room = MAX_SHADER_STORAGE_BUFFER_BINDINGS; break;
        case GL_ATOMIC_COUNTER_BUFFER:
            reported = STATE_VAR(max_atomic_counter_buffer_bindings); room = MAX_ATOMIC_COUNTER_BUFFER_BINDINGS; break;
        case GL_TRANSFORM_FEEDBACK_BUFFER:
            reported = STATE_VAR(max_transform_feedback_buffers); room = MAX_TRANSFORM_FEEDBACK_BUFFERS; break;
    }

    return reported > 0 && (GLuint)reported < room ? (GLuint)reported : room;
}

static bool checkBindBuffersSpan(GLMContext ctx, GLenum target, GLuint first, GLsizei count)
{
    GLuint max = maxBindingsForIndexedTarget(ctx, target);

    if (first > max)
        return false;

    return (GLuint)count <= max - first;
}

// GL will not let a feedback buffer change under a recording that is running
static bool feedbackBusy(GLMContext ctx, GLenum target)
{
    return target == GL_TRANSFORM_FEEDBACK_BUFFER && ctx->state.transform_feedback &&
           ctx->state.transform_feedback->active;
}

static void keepInFeedbackObject(GLMContext ctx, GLenum target, GLuint index);

static void noteGPUWrites(GLMContext ctx, Buffer *ptr, GLenum target)
{
    if (target == GL_SHADER_STORAGE_BUFFER || target == GL_ATOMIC_COUNTER_BUFFER ||
        target == GL_TRANSFORM_FEEDBACK_BUFFER)
    {
        ptr->data.gpu_written = ptr->data.shader_bound = ptr->data.writable_bound = GL_TRUE;
        __atomic_store_n(&ctx->cpu_lag_epoch, UINT64_MAX, __ATOMIC_RELAXED);
        mglNoteCopiedWritable(ctx, ptr);
    }
}

void mglBindBufferBase(GLMContext ctx, GLenum target, GLuint index, GLuint buffer)
{
    Buffer  *ptr;
    GLuint buffer_index;

    ERROR_CHECK_RETURN(checkIndexedTarget(target), GL_INVALID_ENUM);

    ERROR_CHECK_RETURN(index < maxBindingsForIndexedTarget(ctx, target), GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(!feedbackBusy(ctx, target), GL_INVALID_OPERATION);

    buffer_index = bufferIndexFromTarget(ctx, target);

    if (buffer)
    {
        // "Buffer objects may be created and bound to indexed targets": a name
        // straight out of glGenBuffers is fine here, and getBuffer makes it real.
        ptr = getBuffer(ctx, target, buffer);
        ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

        // A buffer with no storage yet is a legal thing to bind -- callers
        // routinely bind first and call glBufferData afterwards.
        ctx->state.buffer_base[buffer_index].buffers[index].buffer = buffer;
        ctx->state.buffer_base[buffer_index].buffers[index].offset = 0;
        ctx->state.buffer_base[buffer_index].buffers[index].size = ptr->size;
        ctx->state.buffer_base[buffer_index].buffers[index].buf = ptr;
        ctx->state.buffer_base[buffer_index].buffers[index].whole = GL_TRUE;

        ptr->target = target;
        noteGPUWrites(ctx, ptr, target);
    }
    else
    {
        ptr = NULL;
        bzero(&ctx->state.buffer_base[buffer_index].buffers[index], sizeof(BufferBaseTarget));
    }

    // BindBufferBase also binds to the generic target, so a following
    // glBufferData on that target lands on this buffer.
    if (STATE(buffers[buffer_index]) != ptr)
        STATE(buffers[buffer_index]) = ptr;

    keepInFeedbackObject(ctx, target, index);

    ctx->state.dirty_bits |= (DIRTY_BUFFER | DIRTY_BUFFER_BASE_STATE);
}


// The indexed feedback bindings belong to the bound feedback object, so what
// is bound there is kept in it too.
static void keepInFeedbackObject(GLMContext ctx, GLenum target, GLuint index)
{
    TransformFeedback *t = ctx->state.transform_feedback;

    if (target == GL_TRANSFORM_FEEDBACK_BUFFER && t && index < MAX_TF_BUFFERS)
        t->buffers[index] = ctx->state.buffer_base[_TRANSFORM_FEEDBACK_BUFFER].buffers[index];
}

void mglBindBuffersBase(GLMContext ctx, GLenum target, GLuint first, GLsizei count, const GLuint *buffers)
{
    ERROR_CHECK_RETURN(checkIndexedTarget(target), GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(checkBindBuffersSpan(ctx, target, first, count), GL_INVALID_OPERATION);

    for (GLsizei i = 0; i < count; i++)
    {
        // a bad name is an error for its own binding only; the rest still bind
        if (buffers && buffers[i] && !isBuffer(ctx, buffers[i]))
        {
            ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
            continue;
        }

        // a null array unbinds the whole span
        mglBindBufferBase(ctx, target, first + i, buffers ? buffers[i] : 0);
    }
}

void mglBindBufferRange(GLMContext ctx, GLenum target, GLuint index, GLuint buffer, GLintptr offset, GLsizeiptr size)
{
    Buffer  *ptr;
    GLuint  buffer_index;

    ERROR_CHECK_RETURN(checkIndexedTarget(target), GL_INVALID_ENUM);

    ERROR_CHECK_RETURN(index < maxBindingsForIndexedTarget(ctx, target), GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(!feedbackBusy(ctx, target), GL_INVALID_OPERATION);

    buffer_index = bufferIndexFromTarget(ctx, target);

    // unbinding takes no notice of size, but the offset still has to sit on
    // the target's alignment, as other drivers check it
    if (buffer == 0)
    {
        GLint align = target == GL_UNIFORM_BUFFER ? STATE_VAR(uniform_buffer_offset_alignment) :
                      target == GL_SHADER_STORAGE_BUFFER ? STATE_VAR(shader_storage_buffer_offset_alignment) : 1;

        ERROR_CHECK_RETURN(align <= 1 || (offset % align) == 0, GL_INVALID_VALUE);

        bzero(&ctx->state.buffer_base[buffer_index].buffers[index], sizeof(BufferBaseTarget));
        STATE(buffers[buffer_index]) = NULL;
        keepInFeedbackObject(ctx, target, index);
        ctx->state.dirty_bits |= (DIRTY_BUFFER | DIRTY_BUFFER_BASE_STATE);
        return;
    }

    // ERROR_CHECK_RETURN(offset >= 0, GL_INVALID_VALUE);
    if (offset < 0) {
        MGL_ERR("MGL Error: mglBindBufferRange: offset < 0 (%ld)\n", offset);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    // ERROR_CHECK_RETURN(size > 0, GL_INVALID_VALUE);
    if (size <= 0) {
        MGL_ERR("MGL Error: mglBindBufferRange: size <= 0 (%ld)\n", size);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    // each target has its own alignment for where a range may start
    {
        GLint align = 1;

        switch (target)
        {
            case GL_UNIFORM_BUFFER:        align = STATE_VAR(uniform_buffer_offset_alignment); break;
            case GL_SHADER_STORAGE_BUFFER: align = STATE_VAR(shader_storage_buffer_offset_alignment); break;
            case GL_ATOMIC_COUNTER_BUFFER: align = 4; break;
            case GL_TRANSFORM_FEEDBACK_BUFFER:
                ERROR_CHECK_RETURN((size % 4) == 0, GL_INVALID_VALUE);
                align = 4;
                break;
        }

        ERROR_CHECK_RETURN(align <= 1 || (offset % align) == 0, GL_INVALID_VALUE);
    }

    ptr = getBuffer(ctx, target, buffer);
    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    // a buffer with no storage yet may be bound and filled afterwards, like
    // BindBufferBase; one that has storage keeps the range inside it
    if (ptr->data.buffer_data && !mgl_range_ok_size_t(offset, size, ptr->data.buffer_size)) {
        MGL_ERR("MGL Error: mglBindBufferRange: range overflow (offset=%ld size=%ld buffer_size=%ld)\n", offset, size, (long)ptr->data.buffer_size);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    ctx->state.buffer_base[buffer_index].buffers[index].buffer = buffer;
    ctx->state.buffer_base[buffer_index].buffers[index].offset = offset;
    ctx->state.buffer_base[buffer_index].buffers[index].size = size;
    ctx->state.buffer_base[buffer_index].buffers[index].buf = ptr;
    ctx->state.buffer_base[buffer_index].buffers[index].whole = GL_FALSE;

    ptr->target = target;
    noteGPUWrites(ctx, ptr, target);

    // like BindBufferBase, this also takes the generic binding
    STATE(buffers[buffer_index]) = ptr;

    keepInFeedbackObject(ctx, target, index);

    ctx->state.dirty_bits |= (DIRTY_BUFFER | DIRTY_BUFFER_BASE_STATE);
}

#pragma mark GL Buffer Data Functions
kern_return_t initBufferData(GLMContext ctx, Buffer *ptr, GLsizeiptr size, const void *data, bool isUniformConstant)
{
    kern_return_t err;
    vm_address_t buffer_data;
    size_t buffer_size;

    if (ptr->data.buffer_data)
    {
        if (isUniformConstant)
        {
            // if its a uniform constant then lets not delete and create a buffer
            // check the old size.. then if it can fit new size then reuse.
            if (size <= ptr->data.buffer_size)
            {
                // the renderer binds ptr->size bytes, so keep it current
                ptr->size = size;

                if (data)
                {
                    // a recorded draw may still read the Metal storage
                    if (ptr->data.mtl_data)
                        prepareCPUWriteEx(ctx, ptr, 0, size, NULL, false);

                    memcpy((void *)ptr->data.buffer_data, data, size);

                    ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
                }

                return 0;
            }
        }
    }

    // An orphan of a buffer that already has a Metal buffer takes pooled
    // storage: draws recorded so far keep the old one, and nothing is
    // allocated in the steady state. Not for memory the app or a texture
    // views directly, nor while mapped.
    if (!isUniformConstant && size > 0 && ptr->data.mtl_data && !ptr->mapped &&
        !ptr->data.texture_view &&
        !(ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_MAP_PERSISTENT_BIT)) &&
        ctx->mtl_funcs.mtlOrphanBuffer)
    {
        releaseBufferDerived(ctx, ptr);

        if (ctx->mtl_funcs.mtlOrphanBuffer(ctx, ptr, (size_t)size))
        {
            ptr->size = size;
            ptr->data.version++;
            // staged writes went to the old store; a binding that lets
            // shaders write it may still be in place
            ptr->data.gpu_written = ptr->data.shader_bound;
            ptr->data.write_epoch = ctx->gpu_epoch;
            ptr->data.dirty_bits |= DIRTY_BUFFER_ADDR;

            if (data)
            {
                memcpy((void *)ptr->data.buffer_data, data, size);
                ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
            }

            return 0;
        }
    }

    // a Metal buffer made with no data behind it has no pages but still owns
    // memory, so this runs whatever the pages say
    mglReleaseBufferStorage(ctx, ptr);

    // a buffer texture views the storage that goes here: the next draw has
    // it look at the new one, rebound or not
    if (ptr->data.texture_view)
        ctx->state.dirty_bits |= DIRTY_TEX;

    buffer_size = page_size_align(size);

    // Allocate directly from VM
    err = vm_allocate((vm_map_t) mach_task_self(),
                      (vm_address_t*) &buffer_data,
                      buffer_size,
                      VM_FLAGS_ANYWHERE);
    if (err)
    {
        ERROR_RETURN_VALUE(GL_OUT_OF_MEMORY, err);
    }

    ptr->size = size;
    ptr->data.buffer_data = buffer_data;
    ptr->data.version++;
    ptr->data.buffer_size = buffer_size;

    ptr->data.dirty_bits |= DIRTY_BUFFER_ADDR;

    // copy to new buffer
    if (data)
    {
        memcpy((void *)ptr->data.buffer_data, data, size);

        ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
    }

    return err;
}

void mglBufferData(GLMContext ctx, GLenum target, GLsizeiptr size, const void *data, GLenum usage)
{
    GLuint index;
    Buffer *ptr;

    // GL_INVALID_ENUM is generated if target is not supported.
    ERROR_CHECK_RETURN(checkTarget(ctx, target), GL_INVALID_ENUM);

    // GL_INVALID_ENUM is generated if target is not one of the allowable values.
    ERROR_CHECK_RETURN(checkUsage(ctx, usage), GL_INVALID_ENUM);

    if (size < 0)
    {
        MGL_ERR("MGL Error: mglBufferData: size < 0 (%ld)\n", size);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    index = bufferIndexFromTarget(ctx, target);

    ptr = STATE(buffers[index]);
    // some apps call this with nothing bound; it still does nothing, but says so
    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    // buffer was created via buffer storage call for immutable storage
    if (ptr->immutable_storage)
    {
        // ERROR_RETURN(GL_INVALID_OPERATION);
        // return;
        // Workaround: Allow re-allocation even if immutable, to support guests that violate spec
        // MGL_ERR("MGL WARNING: glBufferData called on immutable buffer %d\n", ptr->name);
    }

    initBufferData(ctx, ptr, size, data, false);

    // init fields local to buffer data
    ptr->index = index;
    ptr->target = target;
    ptr->usage = usage;
    ptr->storage_flags = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_DYNAMIC_STORAGE_BIT;
 }

void mglNamedBufferData(GLMContext ctx, GLuint buffer, GLsizeiptr size, const void *data, GLenum usage)
{
    Buffer *ptr;

    ptr = findBuffer(ctx, buffer);

    ERROR_CHECK_RETURN((ptr != NULL), GL_INVALID_OPERATION);

    if (size < 0)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    // GL_INVALID_ENUM is generated if target is not one of the allowable values.
    ERROR_CHECK_RETURN(checkUsage(ctx, usage), GL_INVALID_ENUM);


    // buffer was created via buffer storage call for immutable storage
    if (ptr->immutable_storage & BUFFER_IMMUTABLE_STORAGE_FLAG)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    initBufferData(ctx, ptr, size, data,false);

    // init fields local to buffer data
    ptr->usage = usage;
    ptr->storage_flags = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_DYNAMIC_STORAGE_BIT;
}

// A write may not touch the part of a buffer that is mapped, unless the
// mapping is persistent (GL 4.6 section 6.2.1)
static bool writeHitsMapping(const Buffer *ptr, GLintptr offset, GLsizeiptr size)
{
    if (!ptr->mapped || (ptr->access & GL_MAP_PERSISTENT_BIT))
        return false;

    return offset < ptr->mapped_offset + ptr->mapped_length && ptr->mapped_offset < offset + size;
}

void mglBufferSubData(GLMContext ctx, GLenum target, GLintptr offset, GLsizeiptr size, const void *data)
{
    // Absolute first check - validate ctx before ANY access
    ctx = mgl_sanitize_ctx(ctx, __FUNCTION__);
    if (!ctx)
        return;
    
    GLuint index;
    Buffer * volatile ptr;  // volatile to prevent compiler optimizations

    // GL_INVALID_ENUM is generated if target is not supported.
    if (!checkTarget(ctx, target)) {
        ctx->error_func(ctx, __FUNCTION__, GL_INVALID_ENUM);
        return;
    }

    if (offset < 0 || size < 0)
    {
        MGL_ERR("MGL Error: mglBufferSubData: offset (%ld) or size (%ld) < 0\n", offset, size);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    index = bufferIndexFromTarget(ctx, target);
    if (index >= _MAX_BUFFER_TYPES) {
        MGL_ERR("MGL Error: mglBufferSubData: invalid target index %d\n", index);
        ERROR_RETURN(GL_INVALID_ENUM);
    }
    
    ptr = ctx->state.buffers[index];

    // nothing bound to the target
    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);

    // COMPREHENSIVE BUFFER SAFETY: Validate buffer pointer and get size safely (void function)
    GLsizeiptr buffer_size;
    MGL_GET_BUFFER_SIZE_SAFE_VOID(ptr, buffer_size, "mglBufferSubData");

    if (!mgl_range_ok_glsize(offset, size, buffer_size)) {
        MGL_ERR("MGL Error: mglBufferSubData out of bounds: offset %ld size %ld buffer size %ld\n", offset, size, buffer_size);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (writeHitsMapping(ptr, offset, size))
    {
        MGL_ERR("MGL Error: mglBufferSubData: buffer is mapped\n");
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    // GL_INVALID_OPERATION for immutable storage without dynamic bit
    if ((ptr->immutable_storage & BUFFER_IMMUTABLE_STORAGE_FLAG) &&
        !(ptr->storage_flags & GL_DYNAMIC_STORAGE_BIT))
    {
        MGL_ERR("MGL Error: mglBufferSubData: immutable storage without dynamic bit\n");
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    // checked, but nothing to copy
    if (size == 0 || data == NULL)
        return;

    if (ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_DYNAMIC_STORAGE_BIT))
    {
        // CRITICAL SECURITY FIX: Proper NULL pointer check with correct type handling
        // buffer_data is vm_address_t (unsigned long), not void*
        if (ptr->data.buffer_data == 0)  // Compare to 0 for vm_address_t
        {
            MGL_ERR("MGL Error: mglBufferSubData: buffer_data is NULL (buffer %u, target 0x%x)\n", ptr->name, target);
            ERROR_RETURN(GL_INVALID_OPERATION);
        }

        if (!mgl_range_ok_size_t(offset, size, ptr->data.buffer_size))
        {
            MGL_ERR("MGL Error: mglBufferSubData out of backing store bounds: offset %ld size %ld backing %ld\n",
                    offset, size, (long)ptr->data.buffer_size);
            ERROR_RETURN(GL_INVALID_VALUE);
        }
        
        if (!prepareCPUWrite(ctx, ptr, offset, size, data))
            memcpy((char*)ptr->data.buffer_data + offset, data, size);
        ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
        ctx->state.dirty_bits |= DIRTY_BUFFER;
    }
    else
    {
        if (ctx->mtl_funcs.mtlBufferSubData && !prepareCPUWrite(ctx, ptr, offset, size, data))
            ctx->mtl_funcs.mtlBufferSubData(ctx, ptr, offset, size, data);
    }
}

void mglNamedBufferSubData(GLMContext ctx, GLuint buffer, GLintptr offset, GLsizeiptr size, const void *data)
{
    Buffer *ptr;

    ptr = findBuffer(ctx, buffer);

    ERROR_CHECK_RETURN((ptr != NULL), GL_INVALID_OPERATION);

    if (offset < 0)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (size < 0)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (!mgl_range_ok_glsize(offset, size, ptr->size))
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (writeHitsMapping(ptr, offset, size))
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    // GL_INVALID_OPERATION is generated if the value of the GL_BUFFER_IMMUTABLE_STORAGE flag of the buffer object is GL_TRUE and the value of GL_BUFFER_STORAGE_FLAGS for the buffer object does not have the GL_DYNAMIC_STORAGE_BIT bit set.
    if ((ptr->immutable_storage & BUFFER_IMMUTABLE_STORAGE_FLAG) &&
        !(ptr->storage_flags & GL_DYNAMIC_STORAGE_BIT))
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    if (ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_DYNAMIC_STORAGE_BIT))
    {
        // CRITICAL SECURITY FIX: Proper NULL pointer validation for vm_address_t
        // buffer_data is vm_address_t (unsigned long), not void*
        if (ptr->data.buffer_data == 0)
        {
            MGL_ERR("MGL WARNING: mglNamedBufferSubData - buffer %u has NULL buffer_data\n", ptr->name);
            ERROR_RETURN(GL_INVALID_OPERATION);
        }

        if (!mgl_range_ok_size_t(offset, size, ptr->data.buffer_size))
        {
            MGL_ERR("MGL Error: mglNamedBufferSubData out of backing store bounds: offset %ld size %ld backing %ld\n",
                    offset, size, (long)ptr->data.buffer_size);
            ERROR_RETURN(GL_INVALID_VALUE);
        }
        
        if (prepareCPUWrite(ctx, ptr, offset, size, data))
            return;

        // copy it to the backing and use processGLState to upload new data
        memcpy((char*)ptr->data.buffer_data + offset, data, size);

        if (ptr->data.mtl_data)
        {
            // use use metal to do the subdata call
            ctx->mtl_funcs.mtlBufferSubData(ctx, ptr, offset, size, data);
        }
        else
        {
            ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;

            // probably shouldn't have to do this... if its not bound its an excess
            ctx->state.dirty_bits |= DIRTY_BUFFER;
        }
    }
    else if (!prepareCPUWrite(ctx, ptr, offset, size, data))
    {
        // use use metal to do the subdata call
        ctx->mtl_funcs.mtlBufferSubData(ctx, ptr, offset, size, data);
    }
}

// storage whose bytes the CPU path must not have changed behind it by a GPU copy
static bool gpuCopySideOK(Buffer *ptr)
{
    return !(ptr->storage_flags & (GL_CLIENT_STORAGE_BIT | GL_MAP_PERSISTENT_BIT)) && !ptr->mapped &&
           !ptr->data.bindless;
}

// A copy the CPU would have to wait for, done by the GPU in command order
// instead. True when it was recorded.
static bool copyOnGPU(GLMContext ctx, Buffer *src, Buffer *dst, size_t r, size_t w, size_t size)
{
    if (ctx->mtl_funcs.mtlCopyBufferRange == NULL || ((r | w | size) & 3) || SHARED(context_count) > 1)
        return false;

    // a buffer under 4096 bytes is read from its CPU copy as draws are encoded;
    // so is an RGB32 buffer texture's copy and a converted attribute
    if (src->data.mtl_data == NULL || !gpuCopySideOK(src) || !gpuCopySideOK(dst) ||
        dst->size < 4096 || dst->data.texture_copied || hasConvertedCopies(dst))
        return false;

    if (!cpuReadWouldWait(ctx, src, r, r + size) && !cpuWriteWouldWait(ctx, dst, w, w + size))
        return false;

    // what was recorded before now: whole-buffer use until it is done, as a
    // staged write starts a record
    if (src->data.busy == NULL && busyDirectOK(src))
        busyStart(ctx, src, false);
    if (dst->data.busy == NULL && busyDirectOK(dst))
        busyStart(ctx, dst, false);

    if (!ctx->mtl_funcs.mtlCopyBufferRange(ctx, src, r, dst, w, size))
        return false;

    uint64_t serial = ctx->gpu_epoch;       // after the blit was recorded

    busyUse(ctx, src, r, r + size, false, serial);
    busyUse(ctx, dst, w, w + size, true, serial);

    // dst's CPU copy is behind until the GPU has done it; write_epoch stays
    // old so later CPU writes queue behind the copy
    dst->data.version++;
    dst->data.gpu_written = true;
    raiseCPULag(ctx);

    return true;
}

void copyBufferSubData(GLMContext ctx, Buffer *src_buf, Buffer *dst_buf, GLintptr readOffset, GLintptr writeOffset, GLsizeiptr size)
{
    GLuint *src_data, *dst_data;

    if (size < 0)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (!mgl_range_ok_glsize(readOffset, size, src_buf->size))
    {
        MGL_ERR("MGL Error: copyBufferSubData: read overflow (readOffset=%ld size=%ld src_size=%ld)\n", readOffset, size, src_buf->size);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (!mgl_range_ok_glsize(writeOffset, size, dst_buf->size))
    {
        MGL_ERR("MGL Error: copyBufferSubData: write overflow (writeOffset=%ld size=%ld dst_size=%ld)\n", writeOffset, size, dst_buf->size);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (src_buf == dst_buf)
    {
        if (readOffset == writeOffset)
        {
            ERROR_RETURN(GL_INVALID_VALUE);
        }

        uint64_t r0 = (uint64_t)readOffset;
        uint64_t w0 = (uint64_t)writeOffset;
        uint64_t usize = (uint64_t)size;

        if (writeOffset > readOffset)
        {
            if (r0 + usize > w0)
            {
                ERROR_RETURN(GL_INVALID_VALUE);
            }
        }
        else
        {
            if (w0 + usize > r0)
            {
                ERROR_RETURN(GL_INVALID_VALUE);
            }
        }
    }

    if (src_buf->mapped && !(src_buf->access & GL_MAP_PERSISTENT_BIT))
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    if (dst_buf->mapped && !(dst_buf->access & GL_MAP_PERSISTENT_BIT))
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    if (size == 0)
        return;

    // deferred reads land first, so neither copy path is undone by them
    mglBufferFinishReads(ctx, src_buf);
    if (dst_buf != src_buf)
        mglBufferFinishReads(ctx, dst_buf);

    if (copyOnGPU(ctx, src_buf, dst_buf, (size_t)readOffset, (size_t)writeOffset, (size_t)size))
        return;

    prepareCPUReadRange(ctx, src_buf, (size_t)readOffset, (size_t)readOffset + (size_t)size);
    prepareCPUWrite(ctx, dst_buf, writeOffset, size, NULL);

    src_data = ctx->mtl_funcs.mtlMapUnmapBuffer(ctx, src_buf, readOffset, size, GL_READ_ONLY, true);
    assert(src_data);

    dst_data = ctx->mtl_funcs.mtlMapUnmapBuffer(ctx, dst_buf, writeOffset, size, GL_WRITE_ONLY, true);
    assert(dst_data);

    memcpy(dst_data, src_data, size);

    ctx->mtl_funcs.mtlMapUnmapBuffer(ctx, dst_buf, writeOffset, size, GL_WRITE_ONLY, false);

    // a block small enough to go inline is sent from these bytes again
    dst_buf->data.dirty_bits |= DIRTY_BUFFER_DATA;
    ctx->state.dirty_bits |= DIRTY_BUFFER;
}

void mglCopyBufferSubData(GLMContext ctx, GLenum readTarget, GLenum writeTarget, GLintptr readOffset, GLintptr writeOffset, GLsizeiptr size)
{
    GLuint index;
    Buffer *src_buf, *dst_buf;

    // GL_INVALID_ENUM is generated if target is not supported.
    ERROR_CHECK_RETURN(checkTarget(ctx, readTarget), GL_INVALID_ENUM);

    // GL_INVALID_ENUM is generated if target is not supported.
    ERROR_CHECK_RETURN(checkTarget(ctx, writeTarget), GL_INVALID_ENUM);

    index = bufferIndexFromTarget(ctx, readTarget);
    src_buf = STATE(buffers[index]);

    if (src_buf == NULL)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    index = bufferIndexFromTarget(ctx, writeTarget);
    dst_buf = STATE(buffers[index]);

    if (dst_buf == NULL)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    copyBufferSubData(ctx, src_buf, dst_buf, readOffset, writeOffset, size);
}

void mglCopyNamedBufferSubData(GLMContext ctx, GLuint readBuffer, GLuint writeBuffer, GLintptr readOffset, GLintptr writeOffset, GLsizeiptr size)
{
    Buffer *src_buf, *dst_buf;

    if (readBuffer == 0)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    if (writeBuffer == 0)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    src_buf = findBuffer(ctx, readBuffer);

    if (src_buf == NULL)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    dst_buf = findBuffer(ctx, writeBuffer);

    if (dst_buf == NULL)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    // the DSA form takes buffer names, so the buffers need no target at all

    copyBufferSubData(ctx, src_buf, dst_buf, readOffset, writeOffset, size);
}

void mglClearBufferData(GLMContext ctx, GLenum target, GLenum internalformat, GLenum format, GLenum type, const void *data)
{
    GLuint index;
    Buffer *ptr;

    // GL_INVALID_ENUM is generated if target is not supported.
    ERROR_CHECK_RETURN(checkTarget(ctx, target), GL_INVALID_ENUM);

    index = bufferIndexFromTarget(ctx, target);
    ptr = STATE(buffers[index]);

    if (ptr == NULL)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    clearBufferData(ctx, ptr, internalformat, 0, ptr->size, format, type, data);
}

void mglClearBufferSubData(GLMContext ctx, GLenum target, GLenum internalformat, GLintptr offset, GLsizeiptr size, GLenum format, GLenum type, const void *data)
{
    GLuint index;
    Buffer *ptr;

    // GL_INVALID_ENUM is generated if target is not supported.
    ERROR_CHECK_RETURN(checkTarget(ctx, target), GL_INVALID_ENUM);

    index = bufferIndexFromTarget(ctx, target);
    ptr = STATE(buffers[index]);

    if (ptr == NULL)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    clearBufferData(ctx, ptr, internalformat, offset, size, format, type, data);
}

void mglClearNamedBufferData(GLMContext ctx, GLuint buffer, GLenum internalformat, GLenum format, GLenum type, const void *data)
{
    Buffer *ptr;

    ptr = findBuffer(ctx, buffer);

    if (ptr == NULL)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    clearBufferData(ctx, ptr, internalformat, 0, ptr->size, format, type, data);
}

void mglClearNamedBufferSubData(GLMContext ctx, GLuint buffer, GLenum internalformat, GLintptr offset, GLsizeiptr size, GLenum format, GLenum type, const void *data)
{
    Buffer *ptr;

    ptr = findBuffer(ctx, buffer);

    if (ptr == NULL)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    clearBufferData(ctx, ptr, internalformat, offset, size, format, type, data);
}

#pragma mark GL Buffer Map Functions
static void *mapBufferRange(GLMContext ctx, Buffer *ptr, GLintptr offset, GLsizeiptr length, GLbitfield access_flags);

// GL_BUFFER_ACCESS: read-write when unmapped, otherwise what the mapping allows
static GLint bufferAccess(Buffer *ptr)
{
    GLbitfield rw = ptr->access_flags & (GL_MAP_READ_BIT | GL_MAP_WRITE_BIT);

    if (!ptr->mapped || rw == (GL_MAP_READ_BIT | GL_MAP_WRITE_BIT))
        return GL_READ_WRITE;

    return rw == GL_MAP_READ_BIT ? GL_READ_ONLY : rw == GL_MAP_WRITE_BIT ? GL_WRITE_ONLY : GL_READ_WRITE;
}

/* A read of buffer contents has to see everything already submitted. The CPU
   copy is only current once the GPU is done writing it. */
// a read only waits when the GPU may still be writing the buffer
static void waitForGPUWrites(GLMContext ctx, Buffer *ptr)
{
    prepareCPURead(ctx, ptr);
}

// An unsynchronized map skips the write guard, which GL allows for bytes no
// pending command touches. But a staged write is widened to whole words, and
// the bytes it adds on either side are the ones the CPU held when it was
// recorded. If the map shares such a word, the blit would put those old bytes
// back over what the application writes now. Only a partial first or last word
// can be shared; wait there if a pending GPU write may cover it.
static void unsyncMapEdges(GLMContext ctx, Buffer *ptr, size_t lo, size_t hi)
{
    if (((lo | hi) & 3) == 0 || ptr->data.busy == NULL || ptr->data.mtl_data == NULL ||
        !ptr->data.gpu_written || idleEpoch(ctx) == ctx->gpu_epoch)
        return;

    MGLBufferBusy *b = busyOf(ctx, ptr);
    bool hit = b == NULL;       // a poisoned record no longer says where blits are

    if (b && (lo & 3))
        hit = busyGPUWrites(ctx, b, lo & ~(size_t)3, (lo & ~(size_t)3) + 4);
    if (b && !hit && (hi & 3))
        hit = busyGPUWrites(ctx, b, hi & ~(size_t)3, (hi & ~(size_t)3) + 4);

    if (hit)
        ctx->mtl_funcs.mtlFlush(ctx, true);
}

void *mglMapBuffer(GLMContext ctx, GLenum target, GLenum access)
{
    GLuint index;
    Buffer *ptr;

    // GL_INVALID_ENUM is generated if target is not supported.
    ERROR_CHECK_RETURN_VALUE(checkTarget(ctx, target), GL_INVALID_ENUM, NULL);

    switch(access)
    {
        case GL_READ_ONLY:
        case GL_WRITE_ONLY:
        case GL_READ_WRITE:
            break;

        default:
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, NULL);
    }

    index = bufferIndexFromTarget(ctx, target);
    ptr = STATE(buffers[index]);

    ERROR_CHECK_RETURN_VALUE((ptr != NULL), GL_INVALID_OPERATION, NULL);

    if (ptr->mapped)
    {
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL);
    }

    // storage made with glBufferStorage maps only the ways it was made for
    if (ptr->immutable_storage)
    {
        GLbitfield need = access == GL_READ_ONLY ? GL_MAP_READ_BIT :
                          access == GL_WRITE_ONLY ? GL_MAP_WRITE_BIT : GL_MAP_READ_BIT | GL_MAP_WRITE_BIT;

        ERROR_CHECK_RETURN_VALUE((need & ~ptr->storage_flags) == 0, GL_INVALID_OPERATION, NULL);
    }

    if (access == GL_READ_ONLY || access == GL_READ_WRITE)
        waitForGPUWrites(ctx, ptr);
    if (access == GL_WRITE_ONLY || access == GL_READ_WRITE)
        prepareCPUWrite(ctx, ptr, 0, 0, NULL);

    ptr->mapped = GL_TRUE;
    ptr->access = access;
    ptr->access_flags = access == GL_READ_ONLY ? GL_MAP_READ_BIT :
                        access == GL_WRITE_ONLY ? GL_MAP_WRITE_BIT : GL_MAP_READ_BIT | GL_MAP_WRITE_BIT;
    ptr->mapped_offset = 0;
    ptr->mapped_length = ptr->size;

    return ctx->mtl_funcs.mtlMapUnmapBuffer(ctx, ptr, 0, ptr->size, access, true);
}

void *mglMapNamedBuffer(GLMContext ctx, GLuint buffer, GLenum access)
{
    Buffer *ptr = findBuffer(ctx, buffer);
    GLbitfield flags;

    ERROR_CHECK_RETURN_VALUE(ptr, GL_INVALID_OPERATION, NULL);

    switch(access)
    {
        case GL_READ_ONLY:  flags = GL_MAP_READ_BIT; break;
        case GL_WRITE_ONLY: flags = GL_MAP_WRITE_BIT; break;
        case GL_READ_WRITE: flags = GL_MAP_READ_BIT | GL_MAP_WRITE_BIT; break;

        default:
            ERROR_RETURN_VALUE(GL_INVALID_ENUM, NULL);
    }

    return mapBufferRange(ctx, ptr, 0, ptr->size, flags);
}

// An RGB32 buffer texture reads a copy made when the texture is bound, and a
// write through a mapping goes past prepareCPUWrite when it is unsynchronized
// or persistent: an unmap or flush has the next draw make the copy again
static void noteMappedWrite(GLMContext ctx, Buffer *ptr)
{
    mglBufferContentsChanged(ctx, ptr);
}

GLboolean mglUnmapBuffer(GLMContext ctx, GLenum target)
{
    GLuint index;
    Buffer *ptr;

    // GL_INVALID_ENUM is generated if target is not supported.
    ERROR_CHECK_RETURN_VALUE(checkTarget(ctx, target), GL_INVALID_ENUM, GL_FALSE);

    index = bufferIndexFromTarget(ctx, target);
    ptr = STATE(buffers[index]);

    ERROR_CHECK_RETURN_VALUE((ptr != NULL), GL_INVALID_OPERATION, GL_FALSE);

    // GL says unmapping a buffer that is NOT mapped is the error. Unmapping
    // one that is mapped is what the call is for, and this test had it
    // backwards, so every persistent unmap failed.
    if (ptr->mapped == GL_FALSE)
    {
        MGL_ERR("MGL Error: %s: buffer %u is not mapped\n", __FUNCTION__, ptr->name);
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, GL_FALSE);
    }

    noteMappedWrite(ctx, ptr);

    if ((ptr->storage_flags & GL_MAP_PERSISTENT_BIT) &&
        (ptr->access & GL_MAP_PERSISTENT_BIT))
    {
        // the app wrote through a live pointer, so the buffer has to go back
        // to the GPU before the next draw reads it
        ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;

        ptr->mapped = GL_FALSE;
        ptr->data.version++;
        ptr->access = 0;
        ptr->access_flags = 0;
        ptr->mapped_offset = 0;
        ptr->mapped_length = 0;

        return GL_TRUE;
    }

    ptr->mapped = GL_FALSE;
    ptr->data.version++;
    ptr->access = 0;
    ptr->access_flags = 0;
    ptr->mapped_offset = 0;
    ptr->mapped_length = 0;

    ctx->mtl_funcs.mtlMapUnmapBuffer(ctx, ptr, 0, ptr->size, 0, false);

    return GL_TRUE;
}

GLboolean mglUnmapNamedBuffer(GLMContext ctx, GLuint buffer)
{
    Buffer *ptr = findBuffer(ctx, buffer);

    ERROR_CHECK_RETURN_VALUE(ptr, GL_INVALID_OPERATION, GL_FALSE);
    ERROR_CHECK_RETURN_VALUE(ptr->mapped, GL_INVALID_OPERATION, GL_FALSE);

    noteMappedWrite(ctx, ptr);
    ptr->mapped = GL_FALSE;
    ptr->data.version++;
    ptr->access = 0;
    ptr->access_flags = 0;
    ptr->mapped_offset = 0;
    ptr->mapped_length = 0;

    ctx->mtl_funcs.mtlMapUnmapBuffer(ctx, ptr, 0, 0, 0, false);

    return GL_TRUE;
}

static void *mapBufferRange(GLMContext ctx, Buffer *ptr, GLintptr offset, GLsizeiptr length, GLbitfield access_flags)
{
    if (offset < 0)
    {
        MGL_ERR("MGL Error: mglMapBufferRange: offset < 0 (%ld)\n", offset);
        ERROR_RETURN_VALUE(GL_INVALID_VALUE, NULL);
    }

    if (length < 0)
    {
        MGL_ERR("MGL Error: mglMapBufferRange: length < 0 (%ld)\n", length);
        ERROR_RETURN_VALUE(GL_INVALID_VALUE, NULL);
    }

    ERROR_CHECK_RETURN_VALUE((ptr != NULL), GL_INVALID_OPERATION, NULL);

    if (offset + length > ptr->size)
    {
        MGL_ERR("MGL Error: mglMapBufferRange: range overflow (offset=%ld length=%ld buffer_size=%ld)\n", offset, length, ptr->size);
        ERROR_RETURN_VALUE(GL_INVALID_VALUE, NULL);
    }

    if (access_flags & ~(GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT |
                   GL_MAP_INVALIDATE_RANGE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT | GL_MAP_FLUSH_EXPLICIT_BIT |
                   GL_MAP_UNSYNCHRONIZED_BIT))
    {
        ERROR_RETURN_VALUE(GL_INVALID_VALUE, NULL);
    }

    if (ptr->mapped)
    {
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL);
    }

    // GL 4.6 section 6.3: the rules about which bits go together
    ERROR_CHECK_RETURN_VALUE(length != 0, GL_INVALID_OPERATION, NULL);
    ERROR_CHECK_RETURN_VALUE(access_flags & (GL_MAP_READ_BIT | GL_MAP_WRITE_BIT), GL_INVALID_OPERATION, NULL);
    ERROR_CHECK_RETURN_VALUE(!((access_flags & GL_MAP_READ_BIT) &&
                               (access_flags & (GL_MAP_INVALIDATE_RANGE_BIT | GL_MAP_INVALIDATE_BUFFER_BIT |
                                                GL_MAP_UNSYNCHRONIZED_BIT))), GL_INVALID_OPERATION, NULL);
    ERROR_CHECK_RETURN_VALUE(!((access_flags & GL_MAP_FLUSH_EXPLICIT_BIT) && !(access_flags & GL_MAP_WRITE_BIT)),
                             GL_INVALID_OPERATION, NULL);

    // storage made with glBufferStorage maps only the ways it was made for
    if (ptr->immutable_storage)
    {
        GLbitfield need = access_flags & (GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT |
                                          GL_MAP_COHERENT_BIT);

        ERROR_CHECK_RETURN_VALUE((need & ~ptr->storage_flags) == 0, GL_INVALID_OPERATION, NULL);
    }

    ptr->access = 0;
    ptr->mapped_offset = offset;
    ptr->mapped_length = length;

    if (access_flags & GL_MAP_PERSISTENT_BIT)
    {
        if (ptr->storage_flags & GL_MAP_PERSISTENT_BIT)
        {
            ptr->access_flags = access_flags;
            ptr->access = access_flags;

            ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;

            // A persistent mapping is still a mapping: GL_BUFFER_MAPPED reads
            // true and glUnmapBuffer has to work. What it does not do is stop
            // the buffer being used, which the checks elsewhere allow for.
            ptr->mapped = GL_TRUE;

            return (void *)(ptr->data.buffer_data + offset);
        }

        // if buffer was not marked with GL_MAP_PERSISTENT_BIT in storage flags
        // it is an error to map with persistant
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL);
    }
    else if (access_flags & GL_MAP_COHERENT_BIT)
    {
        // GL_MAP_PERSISTENT_BIT and GL_MAP_COHERENT_BIT need to be together
        ERROR_RETURN_VALUE(GL_INVALID_OPERATION, NULL);
    }

    if ((access_flags & GL_MAP_READ_BIT) && !(access_flags & GL_MAP_UNSYNCHRONIZED_BIT))
        waitForGPUWrites(ctx, ptr);
    if ((access_flags & GL_MAP_WRITE_BIT) && !(access_flags & GL_MAP_UNSYNCHRONIZED_BIT))
    {
        if (access_flags & GL_MAP_INVALIDATE_BUFFER_BIT)
            prepareCPUWrite(ctx, ptr, 0, ptr->size, NULL);
        else
            prepareCPUWrite(ctx, ptr, offset, 0, NULL);
    }
    if ((access_flags & GL_MAP_WRITE_BIT) && (access_flags & GL_MAP_UNSYNCHRONIZED_BIT))
        unsyncMapEdges(ctx, ptr, (size_t)offset, (size_t)offset + (size_t)length);

    ptr->access_flags = access_flags;
    ptr->mapped = GL_TRUE;

    return ctx->mtl_funcs.mtlMapUnmapBuffer(ctx, ptr, offset, length, access_flags, true);
}

void *mglMapBufferRange(GLMContext ctx, GLenum target, GLintptr offset, GLsizeiptr length, GLbitfield access_flags)
{
    ERROR_CHECK_RETURN_VALUE(checkTarget(ctx, target), GL_INVALID_ENUM, NULL);

    return mapBufferRange(ctx, STATE(buffers[bufferIndexFromTarget(ctx, target)]), offset, length, access_flags);
}


void *mglMapNamedBufferRange(GLMContext ctx, GLuint buffer, GLintptr offset, GLsizeiptr length, GLbitfield access)
{
    Buffer *ptr = findBuffer(ctx, buffer);

    ERROR_CHECK_RETURN_VALUE(ptr, GL_INVALID_OPERATION, NULL);

    return mapBufferRange(ctx, ptr, offset, length, access);
}


void mglFlushMappedBufferRange(GLMContext ctx, GLenum target, GLintptr offset, GLsizeiptr length)
{
    GLuint index;
    Buffer *ptr;

    // GL_INVALID_ENUM is generated if target is not supported.
    ERROR_CHECK_RETURN(checkTarget(ctx, target), GL_INVALID_ENUM);

    if (offset < 0)
    {
        MGL_ERR("MGL Error: mglFlushMappedBufferRange: offset < 0 (%ld)\n", offset);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (length < 0)
    {
        MGL_ERR("MGL Error: mglFlushMappedBufferRange: length < 0 (%ld)\n", length);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    index = bufferIndexFromTarget(ctx, target);
    ptr = STATE(buffers[index]);

    ERROR_CHECK_RETURN((ptr != NULL), GL_INVALID_OPERATION);

    bool isCoherent = ptr->access & GL_MAP_COHERENT_BIT;

    if ((ptr->mapped == false) && (isCoherent == false))
    {
        // not mapped by map buffer range
        MGL_ERR("MGL Error: mglFlushMappedBufferRange: buffer not mapped\n");
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    // offset counts from the start of the mapped range
    if (offset + length > ptr->mapped_length)
    {
        MGL_ERR("MGL Error: mglFlushMappedBufferRange: range overflow (offset=%ld length=%ld mapped_length=%ld)\n", offset, length, ptr->mapped_length);
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (ptr->access_flags & GL_MAP_FLUSH_EXPLICIT_BIT)
    {
        noteMappedWrite(ctx, ptr);
        ctx->mtl_funcs.mtlFlushBufferRange(ctx, ptr, ptr->mapped_offset + offset, length);
    }
    else
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }
}

void mglFlushMappedNamedBufferRange(GLMContext ctx, GLuint buffer, GLintptr offset, GLsizeiptr length)
{
    Buffer *ptr = findBuffer(ctx, buffer);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(offset >= 0 && length >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(ptr->mapped, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(ptr->access_flags & GL_MAP_FLUSH_EXPLICIT_BIT, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(offset + length <= ptr->mapped_length, GL_INVALID_VALUE);

    noteMappedWrite(ctx, ptr);
    ctx->mtl_funcs.mtlFlushBufferRange(ctx, ptr, ptr->mapped_offset + offset, length);
}

void mglBindBuffersRange(GLMContext ctx, GLenum target, GLuint first, GLsizei count, const GLuint *buffers, const GLintptr *offsets, const GLsizeiptr *sizes)
{
    ERROR_CHECK_RETURN(checkIndexedTarget(target), GL_INVALID_ENUM);
    ERROR_CHECK_RETURN(count >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(checkBindBuffersSpan(ctx, target, first, count), GL_INVALID_OPERATION);

    for (GLsizei i = 0; i < count; i++)
    {
        // a null array unbinds the whole span
        if (!buffers)
        {
            mglBindBufferRange(ctx, target, first + i, 0, 0, 0);
            continue;
        }

        // a bad name is an error for its own binding only; the rest still bind
        if (buffers[i] && !isBuffer(ctx, buffers[i]))
        {
            ctx->error_func(ctx, __FUNCTION__, GL_INVALID_OPERATION);
            continue;
        }

        mglBindBufferRange(ctx, target, first + i, buffers[i],
                           offsets ? offsets[i] : 0,
                           sizes ? sizes[i] : 0);
    }
}

#pragma mark GL Buffer Storage Functions
// What both storage calls refuse, GL 4.6 section 6.2
static GLenum storageError(Buffer *ptr, GLsizeiptr size, GLbitfield storage_flags)
{
    if (size <= 0)
        return GL_INVALID_VALUE;

    if (storage_flags & ~(GL_DYNAMIC_STORAGE_BIT | GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT |
                          GL_MAP_COHERENT_BIT | GL_CLIENT_STORAGE_BIT | GL_SPARSE_STORAGE_BIT_ARB))
        return GL_INVALID_VALUE;

    // GL_ARB_sparse_buffer: a sparse buffer is never mapped
    if ((storage_flags & GL_SPARSE_STORAGE_BIT_ARB) &&
        (storage_flags & (GL_MAP_READ_BIT | GL_MAP_WRITE_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT)))
        return GL_INVALID_VALUE;

    // persistent needs read or write, and coherent needs persistent
    if ((storage_flags & GL_MAP_PERSISTENT_BIT) && !(storage_flags & (GL_MAP_READ_BIT | GL_MAP_WRITE_BIT)))
        return GL_INVALID_VALUE;

    if ((storage_flags & GL_MAP_COHERENT_BIT) && !(storage_flags & GL_MAP_PERSISTENT_BIT))
        return GL_INVALID_VALUE;

    // storage is set once
    if (ptr->immutable_storage & BUFFER_IMMUTABLE_STORAGE_FLAG)
        return GL_INVALID_OPERATION;

    return GL_NO_ERROR;
}

void mglBufferStorage(GLMContext ctx, GLenum target, GLsizeiptr size, const void *data, GLbitfield storage_flags)
{
    Buffer *ptr;
    GLuint index;
    GLenum err;

    // GL_INVALID_ENUM is generated if target is not supported.
    ERROR_CHECK_RETURN(checkTarget(ctx, target), GL_INVALID_ENUM);

    index = bufferIndexFromTarget(ctx, target);

    ptr = STATE(buffers[index]);

    ERROR_CHECK_RETURN((ptr != NULL), GL_INVALID_OPERATION);

    err = storageError(ptr, size, storage_flags);

    ERROR_CHECK_RETURN(err == GL_NO_ERROR, err);

    bufferStorage(ctx, ptr, target, index, size, data, storage_flags, 0);
}

void mglNamedBufferStorage(GLMContext ctx, GLuint buffer, GLsizeiptr size, const void *data, GLbitfield storage_flags)
{
    Buffer *ptr;
    GLenum err;

    ptr = findBuffer(ctx, buffer);

    ERROR_CHECK_RETURN((ptr != NULL), GL_INVALID_OPERATION);

    err = storageError(ptr, size, storage_flags);

    ERROR_CHECK_RETURN(err == GL_NO_ERROR, err);

    bufferStorage(ctx, ptr, 0, 0, size, data, storage_flags, 0);
}

void mglInvalidateBufferData(GLMContext ctx, GLuint buffer)
{
    Buffer *ptr = findBuffer(ctx, buffer);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(ptr->mapped == GL_FALSE, GL_INVALID_OPERATION);

    // contents become undefined; keeping them is a legal choice
    ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
}

void mglInvalidateBufferSubData(GLMContext ctx, GLuint buffer, GLintptr offset, GLsizeiptr length)
{
    Buffer *ptr = findBuffer(ctx, buffer);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(offset >= 0 && length >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(offset + length <= ptr->size, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(ptr->mapped == GL_FALSE, GL_INVALID_OPERATION);

    ptr->data.dirty_bits |= DIRTY_BUFFER_DATA;
}

#pragma mark GL Buffer Get Functions
void mglGetBufferParameteriv(GLMContext ctx, GLenum target, GLenum pname, GLint *params)
{
    GLuint index;
    Buffer *ptr;

    // GL_INVALID_ENUM is generated if target is not supported.
    ERROR_CHECK_RETURN(checkTarget(ctx, target), GL_INVALID_ENUM);

    ERROR_CHECK_RETURN((params != NULL), GL_INVALID_OPERATION);

    index = bufferIndexFromTarget(ctx, target);
    ptr = STATE(buffers[index]);

    ERROR_CHECK_RETURN((ptr != NULL), GL_INVALID_OPERATION);

    switch(pname)
    {
        case GL_BUFFER_ACCESS:
            *params = bufferAccess(ptr);
            break;

        case GL_BUFFER_ACCESS_FLAGS:
            *params = ptr->access_flags;
            break;

        case GL_BUFFER_IMMUTABLE_STORAGE:
            *params = (ptr->immutable_storage & BUFFER_IMMUTABLE_STORAGE_FLAG) ? GL_TRUE : GL_FALSE;
            break;

        case GL_BUFFER_MAPPED:
            *params = ptr->mapped;
            break;

        case GL_BUFFER_MAP_LENGTH:
            assert(ptr->mapped_length < INT_MAX);
            *params = (GLint)ptr->mapped_length;
            break;

        case GL_BUFFER_MAP_OFFSET:
            assert(ptr->mapped_offset < INT_MAX);
            *params = (GLint)ptr->mapped_offset;
            break;

        case GL_BUFFER_SIZE:
            assert(ptr->size < INT_MAX);
            *params = (GLint)ptr->size;
            break;

        case GL_BUFFER_STORAGE_FLAGS:
            *params = ptr->storage_flags;
            break;

        case GL_BUFFER_USAGE:
            *params = ptr->usage;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            break;
    }
}

// where the application's mapping starts: the same address the map call handed
// back, which is Metal's copy of the buffer once it has one
static void *mappedPointer(GLMContext ctx, Buffer *ptr)
{
    if (!ptr->mapped)
        return NULL;

    return ctx->mtl_funcs.mtlMapUnmapBuffer(ctx, ptr, ptr->mapped_offset, 0, 0, true);
}

void mglGetBufferPointerv(GLMContext ctx, GLenum target, GLenum pname, void **params)
{
    GLuint index;
    Buffer *ptr;

    // GL_INVALID_ENUM is generated if target is not supported.
    ERROR_CHECK_RETURN(checkTarget(ctx, target), GL_INVALID_ENUM);

    switch(pname)
    {
        case GL_BUFFER_MAP_POINTER:
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
            break;
    }

    ERROR_CHECK_RETURN((params != NULL), GL_INVALID_OPERATION);

    index = bufferIndexFromTarget(ctx, target);
    ptr = STATE(buffers[index]);

    ERROR_CHECK_RETURN((ptr != NULL), GL_INVALID_OPERATION);

    *params = mappedPointer(ctx, ptr);
}

void mglGetBufferSubData(GLMContext ctx, GLenum target, GLintptr offset, GLsizeiptr size, void *data)
{
    GLuint index;
    Buffer *ptr;

    // GL_INVALID_ENUM is generated if target is not supported.
    ERROR_CHECK_RETURN(checkTarget(ctx, target), GL_INVALID_ENUM);

    if (offset < 0)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (size < 0)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    index = bufferIndexFromTarget(ctx, target);
    ptr = STATE(buffers[index]);

    if (ptr == NULL)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    if (!mgl_range_ok_glsize(offset, size, ptr->size))
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (ptr->mapped && !(ptr->access & GL_MAP_PERSISTENT_BIT))
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    if (data == NULL)
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    if (ptr->data.buffer_data == 0)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }

    if (!mgl_range_ok_size_t(offset, size, ptr->data.buffer_size))
    {
        ERROR_RETURN(GL_INVALID_VALUE);
    }

    prepareCPUReadRange(ctx, ptr, (size_t)offset, (size_t)offset + (size_t)size);

    memcpy(data, (const uint8_t *)((uintptr_t)ptr->data.buffer_data) + (uintptr_t)offset, (size_t)size);
}

void mglGetNamedBufferParameteriv(GLMContext ctx, GLuint buffer, GLenum pname, GLint *params)
{
    Buffer *ptr;

    ptr = findBuffer(ctx, buffer);
    if (ptr == NULL)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }


    ERROR_CHECK_RETURN(params != NULL, GL_INVALID_VALUE);

    switch(pname)
    {
        case GL_BUFFER_ACCESS:
            *params = bufferAccess(ptr);
            break;

        case GL_BUFFER_ACCESS_FLAGS:
            *params = ptr->access_flags;
            break;

        case GL_BUFFER_IMMUTABLE_STORAGE:
            *params = (ptr->immutable_storage & BUFFER_IMMUTABLE_STORAGE_FLAG) ? GL_TRUE : GL_FALSE;
            break;

        case GL_BUFFER_MAPPED:
            *params = ptr->mapped;
            break;

        case GL_BUFFER_MAP_LENGTH:
            *params = (GLint)ptr->mapped_length;
            break;

        case GL_BUFFER_MAP_OFFSET:
            *params = (GLint)ptr->mapped_offset;
            break;

        case GL_BUFFER_SIZE:
            *params = (GLint)ptr->size;
            break;

        case GL_BUFFER_STORAGE_FLAGS:
            *params = ptr->storage_flags;
            break;

        case GL_BUFFER_USAGE:
            *params = ptr->usage;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

void mglGetNamedBufferParameteri64v(GLMContext ctx, GLuint buffer, GLenum pname, GLint64 *params)
{
    Buffer *ptr;

    ptr = findBuffer(ctx, buffer);
    if (ptr == NULL)
    {
        ERROR_RETURN(GL_INVALID_OPERATION);
    }


    ERROR_CHECK_RETURN(params != NULL, GL_INVALID_VALUE);

    switch(pname)
    {
        case GL_BUFFER_ACCESS:
            *params = bufferAccess(ptr);
            break;

        case GL_BUFFER_ACCESS_FLAGS:
            *params = ptr->access_flags;
            break;

        case GL_BUFFER_IMMUTABLE_STORAGE:
            *params = (ptr->immutable_storage & BUFFER_IMMUTABLE_STORAGE_FLAG) ? GL_TRUE : GL_FALSE;
            break;

        case GL_BUFFER_STORAGE_FLAGS:
            *params = ptr->storage_flags;
            break;

        case GL_BUFFER_MAPPED:
            *params = ptr->mapped;
            break;

        case GL_BUFFER_MAP_LENGTH:
            *params = ptr->mapped_length;
            break;

        case GL_BUFFER_MAP_OFFSET:
            *params = ptr->mapped_offset;
            break;

        case GL_BUFFER_SIZE:
            *params = ptr->size;
            break;

        case GL_BUFFER_USAGE:
            *params = ptr->usage;
            break;

        default:
            ERROR_RETURN(GL_INVALID_ENUM);
    }
}

void mglGetNamedBufferPointerv(GLMContext ctx, GLuint buffer, GLenum pname, void **params)
{
    Buffer *ptr = findBuffer(ctx, buffer);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(pname == GL_BUFFER_MAP_POINTER, GL_INVALID_ENUM);

    *params = mappedPointer(ctx, ptr);
}

void mglGetNamedBufferSubData(GLMContext ctx, GLuint buffer, GLintptr offset, GLsizeiptr size, void *data)
{
    Buffer *ptr = findBuffer(ctx, buffer);

    ERROR_CHECK_RETURN(ptr, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(offset >= 0 && size >= 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(offset + size <= ptr->size, GL_INVALID_VALUE);
    // a persistent mapping leaves the buffer free to be read
    ERROR_CHECK_RETURN(ptr->mapped == GL_FALSE || (ptr->access & GL_MAP_PERSISTENT_BIT), GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(data || size == 0, GL_INVALID_VALUE);

    if (size == 0)
        return;

    ERROR_CHECK_RETURN(ptr->data.buffer_data, GL_INVALID_OPERATION);

    prepareCPUReadRange(ctx, ptr, (size_t)offset, (size_t)offset + (size_t)size);

    memcpy(data, (void *)(ptr->data.buffer_data + offset), (size_t)size);
}


void mglGetBufferParameteri64v(GLMContext ctx, GLenum target, GLenum pname, GLint64 *params)
{
    GLint tmp = 0;

    ERROR_CHECK_RETURN(params, GL_INVALID_VALUE);

    mglGetBufferParameteriv(ctx, target, pname, &tmp);

    *params = tmp;
}

#pragma mark GL_ARB_sparse_buffer
// A sparse buffer is backed in full. Reads of uncommitted pages are undefined,
// so committing only has to check its arguments.
static void pageCommitment(GLMContext ctx, Buffer *ptr, GLintptr offset, GLsizeiptr size)
{
    GLsizeiptr page = MGL_SPARSE_BUFFER_PAGE_SIZE;

    ERROR_CHECK_RETURN(ptr->storage_flags & GL_SPARSE_STORAGE_BIT_ARB, GL_INVALID_OPERATION);
    ERROR_CHECK_RETURN(offset >= 0 && size >= 0 && offset + size <= ptr->size, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(offset % page == 0, GL_INVALID_VALUE);
    ERROR_CHECK_RETURN(size % page == 0 || offset + size == ptr->size, GL_INVALID_VALUE);
}

void mglBufferPageCommitment(GLMContext ctx, GLenum target, GLintptr offset, GLsizeiptr size, GLboolean commit)
{
    Buffer *ptr;

    ERROR_CHECK_RETURN(checkTarget(ctx, target), GL_INVALID_ENUM);

    ptr = STATE(buffers[bufferIndexFromTarget(ctx, target)]);

    ERROR_CHECK_RETURN(ptr != NULL, GL_INVALID_OPERATION);

    pageCommitment(ctx, ptr, offset, size);
}

void mglNamedBufferPageCommitment(GLMContext ctx, GLuint buffer, GLintptr offset, GLsizeiptr size, GLboolean commit)
{
    Buffer *ptr = findBuffer(ctx, buffer);

    ERROR_CHECK_RETURN(ptr != NULL, GL_INVALID_OPERATION);

    pageCommitment(ctx, ptr, offset, size);
}

#ifdef MGL_GL_CORE
extern __thread GLMContext _ctx;
extern void mgl_lazy_init(void);

void glBufferPageCommitmentARB(GLenum target, GLintptr offset, GLsizeiptr size, GLboolean commit)
{
    mgl_lazy_init();
    mglBufferPageCommitment((mgl_lazy_init(), _ctx), target, offset, size, commit);
}

void glNamedBufferPageCommitmentARB(GLuint buffer, GLintptr offset, GLsizeiptr size, GLboolean commit)
{
    mgl_lazy_init();
    mglNamedBufferPageCommitment((mgl_lazy_init(), _ctx), buffer, offset, size, commit);
}

void glNamedBufferPageCommitmentEXT(GLuint buffer, GLintptr offset, GLsizeiptr size, GLboolean commit)
{
    glNamedBufferPageCommitmentARB(buffer, offset, size, commit);
}
#endif
